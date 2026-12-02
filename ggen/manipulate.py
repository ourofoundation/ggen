"""Symmetry-aware crystal cell manipulation generators for GGen.

Every generator accepts a pymatgen ``Structure`` and returns a deduplicated
list of ``Candidate`` objects ready to stream directly into ``GGen.relax_stream``
(or ``GGen.relax_atoms``).

Operations:
- :func:`enumerate_substitutions`: symmetry-distinct site substitutions or vacancies
- :func:`enumerate_interstitials`: Voronoi void detection + symmetry-distinct insertion
- :func:`enumerate_site_swaps`: symmetry-distinct antisite / chemical-ordering swaps
- :func:`rattle_and_strain`: symmetry-breaking atomic rattle + lattice strain
- :func:`supercell_variants`: small supercells with symmetry-breaking rattles / swaps
"""

from __future__ import annotations

import itertools
import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import Voronoi

from .priors import check_structure_distances, element_radius, min_pair_distance

logger = logging.getLogger(__name__)


def _site_permutations(
    structure: Structure,
    symprec: float = 0.1,
    tol: float = 1e-2,
) -> Tuple[List[Tuple[int, ...]], int, str]:
    """Compute site-index permutations for every space-group operation of ``structure``.

    Returns ``(permutations, sg_number, sg_symbol)``. Always includes the
    identity permutation so downstream deduplication works even if symmetry
    detection fails.
    """
    n = len(structure)
    identity = tuple(range(n))
    if n == 0:
        return [identity], 1, "P1"

    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec)
        sg_num = int(sga.get_space_group_number())
        sg_sym = str(sga.get_space_group_symbol())
        symm_ops = sga.get_symmetry_operations(cartesian=False)
    except Exception:
        return [identity], 1, "P1"

    frac = structure.frac_coords % 1.0
    perms: set[Tuple[int, ...]] = {identity}
    for op in symm_ops:
        mapped = op.operate_multi(frac) % 1.0
        # Pairwise periodic fractional distance matrix (n x n)
        diff = mapped[:, None, :] - frac[None, :, :]
        diff -= np.round(diff)
        dist_sq = np.sum(diff * diff, axis=2)
        targets = np.argmin(dist_sq, axis=1)
        min_d = np.sqrt(dist_sq[np.arange(n), targets])
        if np.all(min_d < tol) and len(set(targets.tolist())) == n:
            perms.add(tuple(int(t) for t in targets))

    return list(perms), sg_num, sg_sym


def _canonical_subset(
    subset: Tuple[int, ...],
    perms: Sequence[Tuple[int, ...]],
) -> Tuple[int, ...]:
    """Return the lexicographically smallest image of ``subset`` under ``perms``."""
    return min(tuple(sorted(p[i] for i in subset)) for p in perms)


def _canonical_ordered_pair(
    pair: Tuple[int, int],
    perms: Sequence[Tuple[int, ...]],
) -> Tuple[int, int]:
    """Canonical symmetry image of an unordered pair ``(i, j)``."""
    i, j = pair
    return min(
        (p[i], p[j]) if p[i] < p[j] else (p[j], p[i])
        for p in perms
    )


def _to_candidate(
    structure: Structure,
    *,
    source: str,
    metadata: Dict[str, Any],
    symprec: float = 0.1,
) -> Any:
    from .ggen import Candidate

    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec)
        sg_num = int(sga.get_space_group_number())
        sg_sym = str(sga.get_space_group_symbol())
        n_wyck = len(sga.get_symmetrized_structure().equivalent_sites)
    except Exception:
        sg_num, sg_sym, n_wyck = 1, "P1", len(structure)

    return Candidate(
        atoms=AseAtomsAdaptor.get_atoms(structure),
        space_group_number=sg_num,
        space_group_symbol=sg_sym,
        num_wyckoff_sites=n_wyck,
        source=source,
        metadata=metadata,
    )


def _rescale_volume_for_substitution(
    host: Structure,
    substituted: Structure,
) -> Structure:
    """Isotropically rescale lattice volume based on atomic radii³ ratio."""
    v_old = sum(element_radius(s.specie.symbol) ** 3 for s in host)
    v_new = sum(element_radius(s.specie.symbol) ** 3 for s in substituted)
    if v_old <= 0 or v_new <= 0:
        return substituted
    ratio = max(0.5, min(2.0, v_new / v_old))
    out = substituted.copy()
    out.scale_lattice(substituted.volume * ratio)
    return out


def enumerate_substitutions(
    structure: Structure,
    target_element: Optional[str],
    new_element: Optional[str],
    count: int = 1,
    *,
    supercell: Tuple[int, int, int] = (1, 1, 1),
    max_structures: int = 32,
    rescale_volume: bool = True,
    symprec: float = 0.1,
    min_distance: Optional[float] = None,
) -> List[Any]:
    """Enumerate symmetry-distinct substitutions (or vacancies) on ``structure``.

    Args:
        structure: Parent pymatgen ``Structure``.
        target_element: Element symbol to replace (e.g. ``"Fe"``), or ``None``
            to consider all sites.
        new_element: Replacement element symbol (e.g. ``"Ti"``), or ``None`` /
            ``"vacancy"`` to remove sites.
        count: Number of sites to substitute/remove simultaneously.
        supercell: Optional supercell multiplier applied before enumeration.
        max_structures: Maximum distinct candidates to return.
        rescale_volume: Scale cell volume isotropically by radii³ ratio.
        symprec: Symmetry tolerance for orbit deduplication.
        min_distance: Optional hard distance cutoff (None = species-aware).

    Returns:
        List of ``Candidate`` objects with ``source="substitution"`` (or
        ``"vacancy"``).
    """
    if count <= 0:
        raise ValueError("count must be >= 1")

    host = structure.copy()
    if tuple(supercell) != (1, 1, 1):
        host.make_supercell(list(supercell))

    is_vacancy = new_element is None or str(new_element).lower() in ("vacancy", "vac", "")
    eligible = [
        idx
        for idx, site in enumerate(host)
        if target_element is None or site.specie.symbol == target_element
    ]
    if len(eligible) < count:
        return []

    perms, host_sg, host_sg_sym = _site_permutations(host, symprec=symprec)

    # For large combinatorial spaces, fix the first site to one representative
    # per symmetry orbit so we don't iterate millions of equivalent tuples.
    n_elig = len(eligible)
    total_combos = 1
    for k in range(count):
        total_combos = total_combos * (n_elig - k) // (k + 1)

    if total_combos <= 10_000:
        raw_subsets = itertools.combinations(eligible, count)
    else:
        orbit_reps: Dict[int, int] = {}
        for idx in eligible:
            rep = min(p[idx] for p in perms)
            orbit_reps.setdefault(rep, idx)
        first_sites = list(orbit_reps.values())

        def _bounded_subsets():
            yielded = 0
            for first in first_sites:
                rest = [i for i in eligible if i > first]
                for tail in itertools.combinations(rest, count - 1):
                    yield (first, *tail)
                    yielded += 1
                    if yielded >= 20_000:
                        return

        raw_subsets = _bounded_subsets()

    seen_canonical: set[Tuple[int, ...]] = set()
    unique_subsets: List[Tuple[int, ...]] = []
    for subset in raw_subsets:
        canon = _canonical_subset(subset, perms)
        if canon not in seen_canonical:
            seen_canonical.add(canon)
            unique_subsets.append(subset)
            if len(unique_subsets) >= max_structures * 2:
                break

    candidates = []
    for subset in unique_subsets:
        if len(candidates) >= max_structures:
            break
        trial = host.copy()
        if is_vacancy:
            trial.remove_sites(list(subset))
            if len(trial) == 0:
                continue
        else:
            for idx in subset:
                trial.replace(idx, str(new_element))
            if rescale_volume:
                trial = _rescale_volume_for_substitution(host, trial)

        ok, _ = check_structure_distances(trial, min_distance=min_distance)
        if not ok:
            continue

        candidates.append(
            _to_candidate(
                trial,
                source="vacancy" if is_vacancy else "substitution",
                metadata={
                    "parent_formula": structure.composition.reduced_formula,
                    "parent_sg": host_sg,
                    "parent_sg_symbol": host_sg_sym,
                    "from_element": target_element,
                    "to_element": None if is_vacancy else str(new_element),
                    "site_indices": list(subset),
                    "supercell": list(supercell),
                },
                symprec=symprec,
            )
        )

    return candidates


def find_interstitial_voids(
    structure: Structure,
    *,
    min_host_distance: float = 1.2,
    cluster_tol: float = 0.35,
    symprec: float = 0.1,
) -> List[Dict[str, Any]]:
    """Locate symmetry-distinct interstitial voids via periodic 3D Voronoi tessellation.

    Returns one representative per symmetry orbit sorted by descending void
    radius (largest voids first), each with keys: ``frac_coords``,
    ``void_radius``, ``orbit_multiplicity``, and ``orbit_frac_coords``.
    """
    if len(structure) == 0:
        return []

    lattice = structure.lattice
    frac = structure.frac_coords % 1.0

    # Build a 3x3x3 periodic cloud of Cartesian host coordinates so Voronoi
    # vertices inside the central [0, 1)^3 unit cell see true periodic neighbors.
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    all_frac = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    all_cart = lattice.get_cartesian_coords(all_frac)

    try:
        vor = Voronoi(all_cart)
    except Exception as e:
        logger.debug("Voronoi tessellation failed: %s", e)
        return []

    verts_cart = vor.vertices
    verts_frac = lattice.get_fractional_coords(verts_cart)
    # Keep vertices inside [0, 1)^3 (with tiny epsilon to avoid missing boundary voids)
    in_cell = np.all((verts_frac >= -1e-6) & (verts_frac < 1.0 - 1e-6), axis=1)
    cand_frac = verts_frac[in_cell] % 1.0
    if len(cand_frac) == 0:
        return []

    # Compute distance from each candidate vertex to nearest host atom (periodic)
    cand_cart = lattice.get_cartesian_coords(cand_frac)
    diff_cart = cand_cart[:, None, :] - all_cart[None, :, :]
    nearest_dists = np.sqrt(np.min(np.sum(diff_cart * diff_cart, axis=2), axis=1))

    keep = nearest_dists >= min_host_distance
    cand_frac = cand_frac[keep]
    nearest_dists = nearest_dists[keep]
    if len(cand_frac) == 0:
        return []

    # Sort descending by void radius and greedily deduplicate close Voronoi vertices
    order = np.argsort(-nearest_dists)
    dedup_frac: List[np.ndarray] = []
    dedup_radii: List[float] = []
    for idx in order:
        f = cand_frac[idx]
        r = float(nearest_dists[idx])
        is_dup = False
        for prev in dedup_frac:
            df = f - prev
            df -= np.round(df)
            d_cart = float(np.linalg.norm(lattice.get_cartesian_coords(df)))
            if d_cart < cluster_tol:
                is_dup = True
                break
        if not is_dup:
            dedup_frac.append(f)
            dedup_radii.append(r)

    # Cluster remaining voids by space-group symmetry orbits
    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec)
        symm_ops = sga.get_symmetry_operations(cartesian=False)
    except Exception:
        symm_ops = []

    used = [False] * len(dedup_frac)
    orbits: List[Dict[str, Any]] = []
    for i, f_rep in enumerate(dedup_frac):
        if used[i]:
            continue
        used[i] = True
        orbit_members: List[np.ndarray] = [f_rep]
        if symm_ops:
            sym_images = np.array([op.operate(f_rep) % 1.0 for op in symm_ops])
            for j in range(i + 1, len(dedup_frac)):
                if used[j]:
                    continue
                df = sym_images - dedup_frac[j][None, :]
                df -= np.round(df)
                d_cart = np.linalg.norm(lattice.get_cartesian_coords(df), axis=1)
                if np.min(d_cart) < cluster_tol:
                    used[j] = True
                    orbit_members.append(dedup_frac[j])
        orbits.append(
            {
                "frac_coords": f_rep.tolist(),
                "void_radius": dedup_radii[i],
                "orbit_multiplicity": len(orbit_members),
                "orbit_frac_coords": [m.tolist() for m in orbit_members],
            }
        )

    orbits.sort(key=lambda o: -o["void_radius"])
    return orbits


def enumerate_interstitials(
    structure: Structure,
    interstitial_element: str,
    *,
    count: int = 1,
    min_host_distance: Optional[float] = None,
    max_structures: int = 16,
    symprec: float = 0.1,
    min_distance: Optional[float] = None,
) -> List[Any]:
    """Insert ``count`` interstitial atoms into symmetry-distinct Voronoi voids.

    Args:
        structure: Parent pymatgen ``Structure``.
        interstitial_element: Element to insert (e.g. ``"N"``, ``"C"``, ``"B"``, ``"H"``).
        count: Number of interstitial atoms to insert per candidate (1 or 2+).
        min_host_distance: Minimum distance from void center to nearest host atom.
            When None, computed automatically from species radii (``0.6 * (r_int + min_r_host)``).
        max_structures: Maximum distinct candidates to return.
        symprec: Symmetry tolerance for void orbit clustering.
        min_distance: Optional hard distance cutoff for final validation.
    """
    if count <= 0:
        raise ValueError("count must be >= 1")

    if min_host_distance is None:
        host_radii = [element_radius(s.specie.symbol) for s in structure]
        min_host_r = min(host_radii) if host_radii else 1.2
        min_host_distance = max(
            0.75, 0.55 * (element_radius(interstitial_element) + min_host_r)
        )

    orbits = find_interstitial_voids(
        structure,
        min_host_distance=min_host_distance,
        symprec=symprec,
    )
    if not orbits:
        return []

    candidates = []
    min_int_int = min_pair_distance(interstitial_element, interstitial_element)

    if count == 1:
        for orb_idx, orb in enumerate(orbits):
            if len(candidates) >= max_structures:
                break
            trial = structure.copy()
            trial.append(interstitial_element, orb["frac_coords"], coords_are_cartesian=False)
            ok, _ = check_structure_distances(trial, min_distance=min_distance)
            if not ok:
                continue
            candidates.append(
                _to_candidate(
                    trial,
                    source="interstitial",
                    metadata={
                        "parent_formula": structure.composition.reduced_formula,
                        "element": interstitial_element,
                        "count": 1,
                        "void_orbit": orb_idx,
                        "void_radius": round(orb["void_radius"], 3),
                        "orbit_multiplicity": orb["orbit_multiplicity"],
                        "frac_coords": [round(x, 4) for x in orb["frac_coords"]],
                    },
                    symprec=symprec,
                )
            )
    else:
        # Collect concrete void sites across the top orbits and enumerate
        # non-overlapping combinations, preferring largest voids first.
        void_sites: List[Tuple[np.ndarray, float, int]] = []
        for orb_idx, orb in enumerate(orbits[:8]):
            for fc in orb["orbit_frac_coords"]:
                void_sites.append((np.array(fc, dtype=float), orb["void_radius"], orb_idx))
                if len(void_sites) >= 24:
                    break
            if len(void_sites) >= 24:
                break

        lattice = structure.lattice
        for combo in itertools.combinations(range(len(void_sites)), count):
            if len(candidates) >= max_structures:
                break
            # Check interstitial-interstitial separation
            too_close = False
            for a_i, b_i in itertools.combinations(combo, 2):
                df = void_sites[a_i][0] - void_sites[b_i][0]
                df -= np.round(df)
                d = float(np.linalg.norm(lattice.get_cartesian_coords(df)))
                if d < min_int_int:
                    too_close = True
                    break
            if too_close:
                continue
            trial = structure.copy()
            for idx in combo:
                trial.append(
                    interstitial_element,
                    void_sites[idx][0].tolist(),
                    coords_are_cartesian=False,
                )
            ok, _ = check_structure_distances(trial, min_distance=min_distance)
            if not ok:
                continue
            candidates.append(
                _to_candidate(
                    trial,
                    source="interstitial",
                    metadata={
                        "parent_formula": structure.composition.reduced_formula,
                        "element": interstitial_element,
                        "count": count,
                        "void_orbits": [void_sites[idx][2] for idx in combo],
                        "min_void_radius": round(
                            min(void_sites[idx][1] for idx in combo), 3
                        ),
                    },
                    symprec=symprec,
                )
            )

    return candidates


def enumerate_site_swaps(
    structure: Structure,
    *,
    species_pair: Optional[Tuple[str, str]] = None,
    max_structures: int = 16,
    symprec: float = 0.1,
    min_distance: Optional[float] = None,
) -> List[Any]:
    """Enumerate symmetry-distinct pairwise swaps between different species."""
    n = len(structure)
    if n < 2:
        return []

    perms, host_sg, host_sg_sym = _site_permutations(structure, symprec=symprec)
    species = [s.specie.symbol for s in structure]

    seen: set[Tuple[int, int]] = set()
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            if species[i] == species[j]:
                continue
            if species_pair is not None and {species[i], species[j]} != set(species_pair):
                continue
            canon = _canonical_ordered_pair((i, j), perms)
            if canon in seen:
                continue
            seen.add(canon)

            trial = structure.copy()
            trial.replace(i, species[j])
            trial.replace(j, species[i])
            ok, _ = check_structure_distances(trial, min_distance=min_distance)
            if not ok:
                continue

            candidates.append(
                _to_candidate(
                    trial,
                    source="site_swap",
                    metadata={
                        "parent_formula": structure.composition.reduced_formula,
                        "parent_sg": host_sg,
                        "parent_sg_symbol": host_sg_sym,
                        "swapped_sites": [i, j],
                        "swapped_species": [species[i], species[j]],
                    },
                    symprec=symprec,
                )
            )
            if len(candidates) >= max_structures:
                return candidates

    return candidates


def rattle_and_strain(
    structure: Structure,
    *,
    n_variants: int = 8,
    rattle_std: float = 0.12,
    strain_std: float = 0.04,
    seed: Optional[int] = None,
    min_distance: Optional[float] = None,
) -> List[Any]:
    """Generate symmetry-breaking rattled and strained variants around ``structure``.

    Useful for escaping high-symmetry saddle points or finding Jahn-Teller /
    Peierls / tilting distortions during refinement.
    """
    rng = np.random.default_rng(seed)
    candidates = []
    attempts = 0
    max_attempts = max(n_variants * 4, 8)

    while len(candidates) < n_variants and attempts < max_attempts:
        attempts += 1
        # Symmetric random strain tensor (3x3)
        strain = rng.normal(0.0, strain_std, size=(3, 3))
        strain = 0.5 * (strain + strain.T)
        new_lattice = structure.lattice.matrix @ (np.eye(3) + strain)

        # Cartesian Gaussian displacements
        cart = structure.cart_coords @ (np.eye(3) + strain)
        cart = cart + rng.normal(0.0, rattle_std, size=cart.shape)

        try:
            trial = Structure(
                lattice=new_lattice,
                species=[s.specie for s in structure],
                coords=cart,
                coords_are_cartesian=True,
            )
        except Exception:
            continue

        ok, _ = check_structure_distances(trial, min_distance=min_distance)
        if not ok:
            continue

        candidates.append(
            _to_candidate(
                trial,
                source="rattle_strain",
                metadata={
                    "parent_formula": structure.composition.reduced_formula,
                    "variant_index": len(candidates),
                    "rattle_std": rattle_std,
                    "strain_std": strain_std,
                },
            )
        )

    return candidates


def supercell_variants(
    structure: Structure,
    *,
    supercells: Optional[Sequence[Tuple[int, int, int]]] = None,
    max_atoms: int = 32,
    rattle_std: float = 0.08,
    include_swaps: bool = True,
    max_structures: int = 12,
    seed: Optional[int] = None,
    min_distance: Optional[float] = None,
) -> List[Any]:
    """Build small supercells with symmetry-breaking rattles and optional site swaps.

    Enables finding superstructure orderings or symmetry-breaking distortions
    (e.g. dimerization, octahedral tilting, doubled magnetic/chemical cells)
    that cannot be represented in the primitive cell.
    """
    if supercells is None:
        supercells = ((2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 1))

    rng = np.random.default_rng(seed)
    candidates: List[Any] = []
    n_base = len(structure)
    if n_base == 0:
        return []

    # Deduplicate supercells that are equivalent by lattice length symmetry
    # (e.g. for a cubic cell (2,1,1), (1,2,1), (1,1,2) are identical).
    seen_shapes: set[Tuple[int, Tuple[float, ...]]] = set()

    for sc in supercells:
        if len(candidates) >= max_structures:
            break
        mult = int(sc[0]) * int(sc[1]) * int(sc[2])
        if mult <= 1 or n_base * mult > max_atoms:
            continue

        expanded = structure.copy()
        expanded.make_supercell(list(sc))
        shape_sig = (
            len(expanded),
            tuple(round(x, 2) for x in sorted(expanded.lattice.abc)),
        )
        if shape_sig in seen_shapes:
            continue
        seen_shapes.add(shape_sig)

        # 1. Rattled supercell (breaks translational symmetry so soft modes relax)
        rattled = rattle_and_strain(
            expanded,
            n_variants=1,
            rattle_std=rattle_std,
            strain_std=0.02,
            seed=int(rng.integers(0, 2**31 - 1)),
            min_distance=min_distance,
        )
        for cand in rattled:
            cand.source = "supercell_rattle"
            cand.metadata["supercell"] = list(sc)
            candidates.append(cand)
            if len(candidates) >= max_structures:
                return candidates

        # 2. Symmetry-distinct site swaps in the supercell (chemical ordering)
        if include_swaps and len(expanded.composition.elements) >= 2:
            swaps = enumerate_site_swaps(
                expanded,
                max_structures=min(2, max_structures - len(candidates)),
                min_distance=min_distance,
            )
            for cand in swaps:
                cand.source = "supercell_swap"
                cand.metadata["supercell"] = list(sc)
                candidates.append(cand)
                if len(candidates) >= max_structures:
                    return candidates

    return candidates
