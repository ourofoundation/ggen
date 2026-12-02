"""Prototype-based crystal structure proposer for GGen.

Matches a target stoichiometry against a compact catalog of known inorganic
crystal prototypes (typically experimental / near-hull structures from MP and
Alexandria), ranks prototypes by chemical similarity (Pettifor/Mendeleev
number, electronegativity, and atomic radius), substitutes the target elements,
rescales the cell volume, and emits ``Candidate`` objects directly into GGen's
relaxation pipeline.

This unlocks large, complex structure types (16–60+ atoms/cell — spinels,
ThMn12, Th2Zn17, Nd2Fe14B, garnets, Zintl phases, Laves phases) where pure
random PyXtal generation hits a combinatorial wall.
"""

from __future__ import annotations

import gzip
import itertools
import json
import logging
import math
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pymatgen.core import Element, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .priors import check_structure_distances, element_radius

logger = logging.getLogger(__name__)

# Space-group ranges for crystal system filtering (matches GGen._get_crystal_system_name)
_CRYSTAL_SYSTEM_RANGES: Dict[str, Tuple[int, int]] = {
    "triclinic": (1, 2),
    "monoclinic": (3, 15),
    "orthorhombic": (16, 74),
    "tetragonal": (75, 142),
    "trigonal": (143, 167),
    "hexagonal": (168, 194),
    "cubic": (195, 230),
}


def formula_ratio_key(counts: Sequence[int]) -> str:
    """Canonical sorted reduced stoichiometry key, e.g. ``[4, 2] -> '1:2'``."""
    ints = [int(c) for c in counts if int(c) > 0]
    if not ints:
        return ""
    g = math.gcd(*ints)
    reduced = sorted(c // g for c in ints)
    return ":".join(str(c) for c in reduced)


@lru_cache(maxsize=4096)
def chemical_distance(el1: str, el2: str) -> float:
    """Dimensionless chemical dissimilarity in ``[0, ~1.5]`` (0 = identical).

    Combines periodic-table group (strongly favoring isovalent same-group
    substitutions like Mg<->Ca, O<->S, Si<->Ge), Mendeleev/Pettifor number,
    Pauling electronegativity, and atomic radius.
    """
    if el1 == el2:
        return 0.0
    e1, e2 = Element(el1), Element(el2)

    g1, g2 = int(e1.group), int(e2.group)
    dg = min(abs(g1 - g2), 8) / 8.0
    group_jump = 0.0 if g1 == g2 else 0.15

    m1 = float(e1.mendeleev_no or e1.Z)
    m2 = float(e2.mendeleev_no or e2.Z)
    dm = abs(m1 - m2) / 100.0

    x1 = e1.X if not math.isnan(e1.X) else 1.8
    x2 = e2.X if not math.isnan(e2.X) else 1.8
    dx = abs(x1 - x2) / 3.0

    r1 = element_radius(el1)
    r2 = element_radius(el2)
    dr = abs(r1 - r2) / 1.5

    return group_jump + 0.35 * dg + 0.15 * dm + 0.20 * dx + 0.15 * dr


def best_element_mappings(
    proto_elements: Sequence[str],
    proto_counts: Sequence[int],
    target_elements: Sequence[str],
    target_counts: Sequence[int],
    max_mappings: int = 4,
) -> List[Tuple[Dict[str, str], float]]:
    """Return valid species bijections from prototype to target, best first.

    Only maps prototype species to target species with the same reduced
    stoichiometry fraction. When multiple elements share a stoichiometry
    fraction (e.g. ``AB`` or ``ABC``), evaluates all permutations and ranks
    them by mean ``chemical_distance``.
    """
    if len(proto_elements) != len(target_elements):
        return []

    pg = math.gcd(*(int(c) for c in proto_counts))
    tg = math.gcd(*(int(c) for c in target_counts))

    proto_by_count: Dict[int, List[str]] = defaultdict(list)
    for el, c in zip(proto_elements, proto_counts):
        proto_by_count[int(c) // pg].append(str(el))

    target_by_count: Dict[int, List[str]] = defaultdict(list)
    for el, c in zip(target_elements, target_counts):
        target_by_count[int(c) // tg].append(str(el))

    if set(proto_by_count.keys()) != set(target_by_count.keys()):
        return []
    if any(len(proto_by_count[k]) != len(target_by_count[k]) for k in proto_by_count):
        return []

    # Build Cartesian product of permutations within each equal-count group.
    # For realistic inorganic stoichiometries (<=4-5 elements), this is tiny
    # (1 to 24 permutations). Cap degenerate high-arity groups just in case.
    group_keys = sorted(proto_by_count.keys())
    per_group_options: List[List[Tuple[Tuple[str, str], ...]]] = []
    for k in group_keys:
        p_els = proto_by_count[k]
        t_els = target_by_count[k]
        perms = list(itertools.islice(itertools.permutations(t_els), 24))
        per_group_options.append([tuple(zip(p_els, perm)) for perm in perms])

    scored: List[Tuple[float, Dict[str, str]]] = []
    for combo in itertools.product(*per_group_options):
        mapping: Dict[str, str] = {}
        dists: List[float] = []
        for pairs in combo:
            for p_el, t_el in pairs:
                mapping[p_el] = t_el
                dists.append(chemical_distance(p_el, t_el))
        mean_dist = sum(dists) / max(len(dists), 1)
        scored.append((mean_dist, mapping))

    scored.sort(key=lambda item: item[0])
    return [(mapping, dist) for dist, mapping in scored[:max_mappings]]


def substitute_prototype(
    structure: Structure,
    mapping: Dict[str, str],
) -> Structure:
    """Substitute elements on a prototype and isotropically rescale cell volume.

    Handles cyclic swaps (e.g. ``{"A": "B", "B": "A"}``) cleanly without
    colliding intermediate labels. Volume is scaled by ``sum(r_target^3) /
    sum(r_proto^3)`` using atomic radii so the initial cell starts near its
    equilibrium density.
    """
    old_species = [site.specie.symbol for site in structure]
    new_species = [mapping[sym] for sym in old_species]

    v_old = sum(element_radius(sym) ** 3 for sym in old_species)
    v_new = sum(element_radius(sym) ** 3 for sym in new_species)
    vol_ratio = v_new / v_old if v_old > 0 else 1.0
    vol_ratio = max(0.35, min(3.0, vol_ratio))
    scale = vol_ratio ** (1.0 / 3.0)

    scaled_lattice = structure.lattice.matrix * scale
    return Structure(
        lattice=scaled_lattice,
        species=new_species,
        coords=structure.frac_coords.copy(),
        coords_are_cartesian=False,
    )


@dataclass
class PrototypeRecord:
    """Metadata and lazy structure payload for a single crystal prototype."""

    id: str
    formula: str
    ratio_key: str
    elements: Tuple[str, ...]
    counts: Tuple[int, ...]
    num_atoms: int
    space_group: int
    space_group_symbol: str
    experimental: bool = False
    e_above_hull: Optional[float] = None
    cif_gz: Optional[bytes] = None
    structure: Optional[Structure] = None

    def get_structure(self) -> Structure:
        if self.structure is None:
            if self.cif_gz is None:
                raise ValueError(f"Prototype {self.id} has neither structure nor cif_gz")
            cif_text = gzip.decompress(self.cif_gz).decode("utf-8")
            self.structure = Structure.from_str(cif_text, fmt="cif")
        return self.structure


def default_catalog_path() -> Optional[Path]:
    """Locate the default prototype catalog if one exists on disk."""
    env_path = os.environ.get("GGEN_PROTOTYPE_CATALOG")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p

    bundled = Path(__file__).parent / "data" / "prototypes.db"
    if bundled.exists():
        return bundled

    home = Path("~/.ggen/prototypes.db").expanduser()
    if home.exists():
        return home

    return None


class PrototypeCatalog:
    """Fast lookup and chemical-similarity proposer over a prototype library.

    Can be backed either by a SQLite catalog built with
    :func:`build_catalog_from_dbs` or an in-memory list of structures built via
    :meth:`from_structures`.
    """

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        records: Optional[Sequence[PrototypeRecord]] = None,
    ):
        self.db_path = Path(db_path).expanduser() if db_path is not None else None
        self._records_by_ratio: Optional[Dict[str, List[PrototypeRecord]]] = None
        if records is not None:
            by_ratio: Dict[str, List[PrototypeRecord]] = defaultdict(list)
            for rec in records:
                by_ratio[rec.ratio_key].append(rec)
            self._records_by_ratio = dict(by_ratio)
        elif self.db_path is None or not self.db_path.exists():
            raise FileNotFoundError(
                f"Prototype catalog not found at {self.db_path}"
            )

    @classmethod
    def load_default(cls) -> Optional["PrototypeCatalog"]:
        """Load the default prototype catalog if present, else return None."""
        path = default_catalog_path()
        if path is None:
            return None
        try:
            return cls(db_path=path)
        except Exception as e:
            logger.warning("Failed to load default prototype catalog %s: %s", path, e)
            return None

    @classmethod
    def from_structures(
        cls,
        structures: Sequence[Structure],
        ids: Optional[Sequence[str]] = None,
        experimental: bool = True,
    ) -> "PrototypeCatalog":
        """Create an in-memory prototype catalog from pymatgen Structures."""
        records: List[PrototypeRecord] = []
        for idx, struct in enumerate(structures):
            try:
                spg = SpacegroupAnalyzer(struct, symprec=0.1)
                prim = spg.get_primitive_standard_structure()
                sg_num = int(spg.get_space_group_number())
                sg_sym = str(spg.get_space_group_symbol())
            except Exception:
                prim = struct.copy()
                sg_num = 1
                sg_sym = "P1"

            comp = prim.composition
            el_counts = sorted(
                ((el.symbol, int(round(amt))) for el, amt in comp.items()),
                key=lambda kv: kv[0],
            )
            elements = tuple(el for el, _ in el_counts)
            counts = tuple(c for _, c in el_counts)
            pid = ids[idx] if ids is not None else f"proto-{idx}"
            records.append(
                PrototypeRecord(
                    id=pid,
                    formula=comp.reduced_formula,
                    ratio_key=formula_ratio_key(counts),
                    elements=elements,
                    counts=counts,
                    num_atoms=len(prim),
                    space_group=sg_num,
                    space_group_symbol=sg_sym,
                    experimental=experimental,
                    e_above_hull=0.0,
                    structure=prim,
                )
            )
        return cls(records=records)

    def __len__(self) -> int:
        if self._records_by_ratio is not None:
            return sum(len(v) for v in self._records_by_ratio.values())
        assert self.db_path is not None
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT COUNT(*) FROM prototypes").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def query(
        self,
        ratio_key: str,
        *,
        max_atoms: Optional[int] = None,
        exact_atoms: Optional[int] = None,
        space_group: Optional[int] = None,
        crystal_systems: Optional[Sequence[str]] = None,
    ) -> List[PrototypeRecord]:
        """Return prototypes matching stoichiometry ratio and structural filters."""
        allowed_ranges: Optional[List[Tuple[int, int]]] = None
        if crystal_systems is not None:
            allowed_ranges = [
                _CRYSTAL_SYSTEM_RANGES[s.lower()]
                for s in crystal_systems
                if s.lower() in _CRYSTAL_SYSTEM_RANGES
            ]

        def _passes(rec: PrototypeRecord) -> bool:
            if exact_atoms is not None and rec.num_atoms != exact_atoms:
                return False
            if max_atoms is not None and rec.num_atoms > max_atoms:
                return False
            if space_group is not None and rec.space_group != int(space_group):
                return False
            if allowed_ranges is not None and not any(
                lo <= rec.space_group <= hi for lo, hi in allowed_ranges
            ):
                return False
            return True

        if self._records_by_ratio is not None:
            return [r for r in self._records_by_ratio.get(ratio_key, ()) if _passes(r)]

        assert self.db_path is not None
        where = ["ratio_key = ?"]
        params: List[Any] = [ratio_key]
        if exact_atoms is not None:
            where.append("num_atoms = ?")
            params.append(int(exact_atoms))
        elif max_atoms is not None:
            where.append("num_atoms <= ?")
            params.append(int(max_atoms))
        if space_group is not None:
            where.append("space_group = ?")
            params.append(int(space_group))

        sql = (
            "SELECT id, formula, ratio_key, elements, counts, num_atoms, "
            "space_group, space_group_symbol, experimental, e_above_hull, cif_gz "
            f"FROM prototypes WHERE {' AND '.join(where)}"
        )
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()

        out: List[PrototypeRecord] = []
        for r in rows:
            rec = PrototypeRecord(
                id=r[0],
                formula=r[1],
                ratio_key=r[2],
                elements=tuple(json.loads(r[3])),
                counts=tuple(int(c) for c in json.loads(r[4])),
                num_atoms=int(r[5]),
                space_group=int(r[6]),
                space_group_symbol=str(r[7]),
                experimental=bool(r[8]),
                e_above_hull=None if r[9] is None else float(r[9]),
                cif_gz=r[10],
            )
            if _passes(rec):
                out.append(rec)
        return out

    def propose(
        self,
        elements: Sequence[str],
        counts: Sequence[int],
        max_candidates: int = 8,
        *,
        max_atoms: Optional[int] = None,
        exact_atoms: Optional[int] = None,
        space_group: Optional[int] = None,
        crystal_systems: Optional[Sequence[str]] = None,
        min_distance_filter: Optional[float] = None,
        volume_bounds: Tuple[float, float] = (2.0, 100.0),
        max_mappings_per_prototype: int = 2,
    ) -> List[Any]:
        """Generate substituted ``Candidate`` structures for ``(elements, counts)``.

        Ranks matching prototypes by chemical similarity (with a modest bonus
        for experimentally synthesized prototypes), deduplicates by structure
        type ``(space_group, num_atoms, site_ordering)`` so every slot explores
        a distinct geometry or ordering, rescales cell volumes, and validates
        interatomic distances.
        """
        from .ggen import Candidate  # Local import avoids circularity at module load

        if max_candidates <= 0:
            return []

        ratio = formula_ratio_key(counts)
        matches = self.query(
            ratio,
            max_atoms=max_atoms,
            exact_atoms=exact_atoms,
            space_group=space_group,
            crystal_systems=crystal_systems,
        )
        if not matches:
            return []

        # Score every prototype by its best valid element mapping, keeping up to
        # max_mappings_per_prototype distinct site-ordering permutations for the
        # winning prototype of each (space_group, num_atoms) structure type.
        scored: List[Tuple[float, PrototypeRecord, List[Tuple[Dict[str, str], float]]]] = []
        for rec in matches:
            mappings = best_element_mappings(
                rec.elements,
                rec.counts,
                elements,
                counts,
                max_mappings=max_mappings_per_prototype,
            )
            if not mappings:
                continue
            best_dist = mappings[0][1]
            # Experimental prototypes get a mild priority bonus (L200)
            exp_bonus = -0.06 if rec.experimental else 0.0
            scored.append((best_dist + exp_bonus, rec, mappings))

        scored.sort(key=lambda item: (item[0], item[1].num_atoms, item[1].id))

        candidates: List[Candidate] = []
        seen_types: set[Tuple[int, int]] = set()
        vol_min, vol_max = volume_bounds

        for _, rec, mappings in scored:
            if len(candidates) >= max_candidates:
                break

            # One prototype per (space_group, num_atoms) structure type so every
            # budget slot explores a genuinely distinct geometry.
            type_key = (rec.space_group, rec.num_atoms)
            if type_key in seen_types:
                continue

            try:
                proto_struct = rec.get_structure()
            except Exception as e:
                logger.debug("Skipping prototype %s: %s", rec.id, e)
                continue

            added_any = False
            for mapping, chem_dist in mappings:
                if len(candidates) >= max_candidates:
                    break
                try:
                    sub_struct = substitute_prototype(proto_struct, mapping)
                except Exception as e:
                    logger.debug("Skipping prototype %s mapping: %s", rec.id, e)
                    continue

                vol_per_atom = sub_struct.volume / max(len(sub_struct), 1)
                if not (vol_min <= vol_per_atom <= vol_max):
                    continue

                ok, _ = check_structure_distances(
                    sub_struct, min_distance=min_distance_filter
                )
                if not ok:
                    continue

                atoms = AseAtomsAdaptor.get_atoms(sub_struct)
                added_any = True
                candidates.append(
                    Candidate(
                        atoms=atoms,
                        space_group_number=rec.space_group,
                        space_group_symbol=rec.space_group_symbol,
                        num_wyckoff_sites=len(rec.elements),
                        source="prototype",
                        metadata={
                            "prototype_id": rec.id,
                            "prototype_formula": rec.formula,
                            "chemical_distance": round(chem_dist, 4),
                            "experimental": rec.experimental,
                            "mapping": dict(mapping),
                        },
                    )
                )
            if added_any:
                seen_types.add(type_key)

        return candidates


def build_catalog_from_dbs(
    db_paths: Iterable[Union[str, Path]],
    out_path: Union[str, Path],
    *,
    max_atoms: int = 60,
    max_e_above_hull: float = 0.05,
    max_per_bucket: int = 5,
    sources: Sequence[str] = ("mp", "alexandria"),
) -> Dict[str, int]:
    """Build a compact deduplicated SQLite prototype catalog from crystal-db files.

    Scans one or more ``crystal-db`` SQLite databases, keeps valid published
    near-hull structures with ``num_atoms <= max_atoms``, and retains up to
    ``max_per_bucket`` chemically diverse exemplars per ``(ratio_key,
    space_group, num_atoms)`` bucket (preferring experimental structures and
    lowest ``e_above_hull``).

    Returns summary counts ``{"scanned": ..., "unique": ..., "written": ...}``.
    """
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.unlink(missing_ok=True)

    placeholders = ",".join("?" * len(sources))
    query = f"""
        SELECT s.id, s.source, s.source_id, s.reduced_formula, s.elements,
               s.num_atoms, s.space_group_number, s.space_group_symbol,
               c.e_above_hull, json_extract(s.metadata, '$.experimental'),
               COALESCE(
                 (SELECT g.cif FROM geometries g WHERE g.structure_id = s.id AND g.kind = 'source'),
                 (SELECT g.cif FROM geometries g WHERE g.structure_id = s.id ORDER BY g.kind LIMIT 1)
               ) AS cif
        FROM structures s
        JOIN calculations c ON c.structure_id = s.id AND c.surface = 'pbe'
        WHERE s.is_valid = 1
          AND s.source IN ({placeholders})
          AND s.num_atoms <= ?
          AND c.e_above_hull <= ?
    """

    # Collect unique structures by id across all input DBs
    by_id: Dict[str, Tuple[Any, ...]] = {}
    scanned = 0
    for path in db_paths:
        p = Path(path)
        if not p.exists():
            continue
        try:
            conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            rows = conn.execute(
                query, [*sources, int(max_atoms), float(max_e_above_hull)]
            ).fetchall()
            conn.close()
        except Exception as e:
            logger.debug("Skipping %s: %s", p, e)
            continue
        for row in rows:
            scanned += 1
            sid = row[0]
            if sid not in by_id and row[10] is not None:
                by_id[sid] = row

    # Bucket by (ratio_key, space_group, num_atoms) and pick chemically diverse exemplars
    from pymatgen.core import Composition

    buckets: Dict[Tuple[str, int, int], List[Tuple[int, float, Tuple[Any, ...]]]] = defaultdict(list)
    for row in by_id.values():
        formula = row[3]
        sg = int(row[6] or 1)
        natoms = int(row[5] or 0)
        if natoms <= 0:
            continue
        try:
            comp = Composition(formula)
            el_counts = sorted(
                ((el.symbol, int(round(amt))) for el, amt in comp.items()),
                key=lambda kv: kv[0],
            )
            rkey = formula_ratio_key([c for _, c in el_counts])
        except Exception:
            continue
        exp = 1 if row[9] else 0
        ehull = float(row[8]) if row[8] is not None else 1.0
        buckets[(rkey, sg, natoms)].append((0 if exp else 1, ehull, (row, el_counts, rkey, exp)))

    def _decompress_if_needed(blob: Any) -> bytes:
        if isinstance(blob, bytes):
            # crystal-db stores zlib-compressed or plain UTF-8 bytes
            if blob[:2] == b"\x1f\x8b":
                return blob
            import zlib
            try:
                text = zlib.decompress(blob).decode("utf-8")
                return gzip.compress(text.encode("utf-8"))
            except Exception:
                return gzip.compress(blob)
        return gzip.compress(str(blob).encode("utf-8"))

    conn = sqlite3.connect(tmp)
    conn.execute(
        """
        CREATE TABLE prototypes (
            id TEXT PRIMARY KEY,
            formula TEXT NOT NULL,
            ratio_key TEXT NOT NULL,
            elements TEXT NOT NULL,
            counts TEXT NOT NULL,
            num_atoms INT NOT NULL,
            space_group INT NOT NULL,
            space_group_symbol TEXT NOT NULL,
            experimental INT NOT NULL,
            e_above_hull REAL,
            cif_gz BLOB NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX idx_proto_ratio ON prototypes(ratio_key, num_atoms)")

    written = 0
    for (rkey, sg, natoms), items in buckets.items():
        items.sort(key=lambda t: (t[0], t[1], t[2][0][2]))
        # Greedy chemical diversity selection within each structure-type bucket:
        # always take the best (experimental, lowest hull) first, then pick
        # entries whose chemistry is distinct from already-picked exemplars.
        chosen_rows: List[Tuple[Tuple[Any, ...], List[Tuple[str, int]], str, int]] = []
        chosen_el_sets: List[frozenset[str]] = []
        for _, _, payload in items:
            if len(chosen_rows) >= max_per_bucket:
                break
            _, el_counts, _, _ = payload
            el_set = frozenset(el for el, _ in el_counts)
            # Avoid near-duplicate chemical systems in the same bucket
            if chosen_el_sets and any(
                len(el_set & prev) >= max(len(el_set) - 1, 1) and len(el_set) > 1
                for prev in chosen_el_sets
            ):
                if len(items) > max_per_bucket:
                    continue
            chosen_rows.append(payload)
            chosen_el_sets.append(el_set)

        # Backfill if diversity skip left room
        if len(chosen_rows) < min(max_per_bucket, len(items)):
            chosen_ids = {p[0][0] for p in chosen_rows}
            for _, _, payload in items:
                if len(chosen_rows) >= max_per_bucket:
                    break
                if payload[0][0] not in chosen_ids:
                    chosen_rows.append(payload)
                    chosen_ids.add(payload[0][0])

        for row, el_counts, rkey_val, exp in chosen_rows:
            pid = f"{row[1]}:{row[2]}"
            elements = [el for el, _ in el_counts]
            counts = [c for _, c in el_counts]
            cif_gz = _decompress_if_needed(row[10])
            conn.execute(
                "INSERT OR REPLACE INTO prototypes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    pid,
                    row[3],
                    rkey_val,
                    json.dumps(elements),
                    json.dumps(counts),
                    natoms,
                    sg,
                    str(row[7] or "P1"),
                    exp,
                    row[8],
                    cif_gz,
                ),
            )
            written += 1

    conn.commit()
    conn.close()
    os.replace(tmp, out)
    return {"scanned": scanned, "unique": len(by_id), "written": written}
