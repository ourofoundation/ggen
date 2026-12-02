"""Structural quality and false-positive classification for relaxed crystals.

Identifies common failure modes in crystal structure search and screening:
- **inflated / collapsed**: unphysical atomic volume relative to expected
  covalent/metallic packing (catches the PyXtal inflated-cell artifact)
- **decoration**: an ordering on a simple parent lattice (BCC/FCC/HCP/SC)
  where stripping chemical identity collapses to < 6 primitive atoms
- **vacancy_decoration**: atoms sit on a finer Bravais lattice with >= 75%
  occupancy (e.g. 15 of 16 BCC/FCC sites filled)
- **ordering**: matches a supplied parent reference structure once two species
  are merged onto one sublattice (e.g. solid-solution ordering or site
  substitution on a known binary/ternary type)
- **distinct**: passes all structural checks cleanly
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .priors import element_radius

_TRANSITION_METALS = frozenset(
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au".split()
)


def expected_volume_per_atom(structure: Structure) -> float:
    """Rough expected volume per atom (Å³) from atomic radii (packing ~0.62)."""
    if len(structure) == 0:
        return 15.0
    sphere_vol = sum((4.0 / 3.0) * math.pi * (element_radius(s.specie.symbol) ** 3) for s in structure)
    # Typical inorganic packing fraction ~0.55-0.68 -> divide sphere volume by 0.60
    return (sphere_vol / len(structure)) / 0.60


def volume_anomaly(
    structure: Structure,
    reference_volume_per_atom: Optional[float] = None,
    *,
    inflated_ratio: float = 1.65,
    collapsed_ratio: float = 0.45,
) -> Dict[str, Any]:
    """Check whether ``structure`` has an anomalous volume per atom."""
    n = max(len(structure), 1)
    vpa = float(structure.volume) / n
    ref_vpa = (
        float(reference_volume_per_atom)
        if reference_volume_per_atom is not None and reference_volume_per_atom > 0
        else expected_volume_per_atom(structure)
    )
    ratio = vpa / ref_vpa if ref_vpa > 0 else 1.0
    if ratio > inflated_ratio:
        status = "inflated"
    elif ratio < collapsed_ratio:
        status = "collapsed"
    else:
        status = "normal"
    return {
        "status": status,
        "volume_per_atom": round(vpa, 3),
        "expected_volume_per_atom": round(ref_vpa, 3),
        "volume_ratio": round(ratio, 3),
    }


def parent_lattice_atoms(structure: Structure, symprec: float = 0.3) -> int:
    """Primitive atom count after replacing every species with one element.

    Values ``< 6`` indicate the structure is an ordering on a simple parent
    lattice (BCC, FCC, HCP, simple cubic, or closely related small cell)
    rather than a genuinely complex structure type.
    """
    if len(structure) == 0:
        return 0
    one = structure.copy()
    one.replace_species({e: "Fe" for e in structure.composition.elements})
    try:
        return len(SpacegroupAnalyzer(one, symprec=symprec).get_primitive_standard_structure())
    except Exception:
        return len(one)


def lattice_occupancy(
    structure: Structure,
    tol: float = 0.15,
) -> Optional[Tuple[int, int]]:
    """Return ``(num_atoms, lattice_points)`` when every atom sits on one
    Bravais lattice finer than the unit cell, else ``None``.

    For example, ``(15, 16)`` identifies a vacancy-ordered decoration on a
    simple lattice (which :func:`parent_lattice_atoms` alone misses).
    """
    n = len(structure)
    if n == 0:
        return None
    coords = structure.cart_coords
    lattice = structure.lattice
    neighbors = structure.get_neighbors(structure[0], 6.0)
    if not neighbors:
        return None
    nearest = min(nb.nn_distance for nb in neighbors)
    if nearest <= 0:
        return None

    vectors = [
        nb.coords - coords[0]
        for nb in structure.get_neighbors(structure[0], nearest * 1.25)
    ]
    best: Optional[Tuple[float, np.ndarray]] = None
    for triple in itertools.combinations(vectors, 3):
        mat = np.array(triple)
        vol = abs(float(np.linalg.det(mat)))
        if vol > 0.2 * (nearest ** 3) and (best is None or vol < best[0] - 1e-6):
            best = (vol, mat)
    if best is None:
        return None

    volume, basis = best
    try:
        inverse = np.linalg.inv(basis)
    except np.linalg.LinAlgError:
        return None

    def _on_lattice(points: np.ndarray) -> bool:
        fractional = points @ inverse
        return bool(np.all(np.abs(fractional - np.round(fractional)) < tol))

    if not _on_lattice(lattice.matrix) or not _on_lattice(coords - coords[0]):
        return None
    points = int(round(lattice.volume / volume))
    return (n, points) if points >= n else None


def find_sublattice_ordering(
    structure: Structure,
    reference_structures: Sequence[Tuple[str, Structure]],
    *,
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
) -> Optional[Dict[str, Any]]:
    """Check if ``structure`` matches a parent reference when two species are merged.

    Args:
        structure: Candidate structure to classify.
        reference_structures: Sequence of ``(label, Structure)`` parent references
            (e.g. binary/ternary hull structures from the same chemical system).

    Returns:
        Dict describing the first matched parent ordering, or ``None``.
    """
    elements = sorted(e.symbol for e in structure.composition.elements)
    if len(elements) < 2 or not reference_structures:
        return None

    own_formula = structure.composition.reduced_formula
    matcher = StructureMatcher(
        ltol=ltol, stol=stol, angle_tol=angle_tol, attempt_supercell=True
    )

    for keep, gone in itertools.combinations(elements, 2):
        merged = structure.copy()
        merged.replace_species({gone: keep})
        wanted = merged.composition.reduced_formula
        rest = set(elements) - {keep, gone}

        for ref_label, ref_struct in reference_structures:
            ref_els = {e.symbol for e in ref_struct.composition.elements}
            if ref_struct.composition.reduced_formula == own_formula:
                continue
            if ref_els - {keep, gone} != rest or not (ref_els & {keep, gone}):
                continue
            ref_merged = ref_struct.copy()
            if gone in ref_els:
                ref_merged.replace_species({gone: keep})
            if ref_merged.composition.reduced_formula != wanted:
                continue
            try:
                if matcher.fit(merged, ref_merged):
                    return {
                        "parent": ref_label,
                        "parent_formula": ref_struct.composition.reduced_formula,
                        "shared": f"{keep}/{gone}",
                        "kind": (
                            "two_transition_metals"
                            if {keep, gone} <= _TRANSITION_METALS
                            else "site_substitution"
                        ),
                    }
            except Exception:
                continue

    return None


def classify_structure(
    structure: Structure,
    *,
    reference_structures: Optional[Sequence[Tuple[str, Structure]]] = None,
    reference_volume_per_atom: Optional[float] = None,
    symprec: float = 0.1,
) -> Dict[str, Any]:
    """Run fast structural quality and false-positive checks on a relaxed cell.

    Returns a dictionary with ``label`` set to the highest-priority finding:
    ``"inflated"``, ``"collapsed"``, ``"decoration"``, ``"vacancy_decoration"``,
    ``"ordering_metals"``, ``"ordering_site"``, or ``"distinct"``.
    """
    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec)
        prim_atoms = len(sga.get_primitive_standard_structure())
        sg_num = int(sga.get_space_group_number())
        sg_sym = str(sga.get_space_group_symbol())
    except Exception:
        prim_atoms = len(structure)
        sg_num, sg_sym = 1, "P1"

    vol_info = volume_anomaly(
        structure, reference_volume_per_atom=reference_volume_per_atom
    )
    p_atoms = parent_lattice_atoms(structure)
    occ = lattice_occupancy(structure)
    ordering = None

    if vol_info["status"] in ("inflated", "collapsed"):
        label = vol_info["status"]
    elif p_atoms < 6 and len(structure.composition.elements) >= 2:
        label = "decoration"
    elif occ is not None and occ[1] > occ[0] and (occ[0] / occ[1]) >= 0.75:
        label = "vacancy_decoration"
    else:
        if reference_structures:
            ordering = find_sublattice_ordering(structure, reference_structures)
        if ordering is not None:
            label = (
                "ordering_metals"
                if ordering["kind"] == "two_transition_metals"
                else "ordering_site"
            )
        else:
            label = "distinct"

    return {
        "label": label,
        "formula": structure.composition.reduced_formula,
        "num_atoms_primitive": prim_atoms,
        "space_group_number": sg_num,
        "space_group_symbol": sg_sym,
        "parent_atoms": p_atoms,
        "lattice_occupancy": None if occ is None else {"atoms": occ[0], "points": occ[1]},
        "volume": vol_info,
        "ordering": ordering,
    }
