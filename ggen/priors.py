"""Crystallographic and chemical priors for structure search.

Lightweight (no torch/GPU imports) priors used during candidate proposal and
stoichiometry selection:

- Empirical inorganic space-group weights derived from near-hull Materials
  Project and Alexandria structures (tempered with a square-root power so
  common workhorse groups — including monoclinic C2/m, P2_1/c, C2/c — are
  sampled reliably while rare space groups retain non-zero probability).
- Species-aware interatomic distance bounds based on elemental radii, so
  hydrides are not rejected by a hard 1.0 Å floor and heavy-cation overlaps
  are caught before relaxation.
- Priority ordering for stoichiometry truncation, favoring low-integer ratios,
  common inorganic stoichiometry templates, and (softly) charge-neutral
  compositions when electronegative nonmetals are present.
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Composition, Element, Structure

# Tempered empirical relative weights for international space groups 1–230,
# derived from near-hull (<= 50 meV/atom PBE) Materials Project and Alexandria
# structures (sqrt-scaled; space groups omitted here get the floor weight 1.0).
#
# P1 (#1) is intentionally damped: starting in P1 gives 3N unconstrained DOFs
# that trap relaxation in high-energy local minima, whereas higher-symmetry
# starts freely relax into P1 whenever symmetry breaking is favorable.
EMPIRICAL_SG_WEIGHTS: Dict[int, float] = {
    1: 0.4,
    2: 3.0,
    3: 1.8,
    4: 3.5,
    5: 3.7,
    6: 3.9,
    7: 2.1,
    8: 5.1,
    9: 2.5,
    10: 4.2,
    11: 5.6,
    12: 13.9,
    13: 2.6,
    14: 7.6,
    15: 7.4,
    19: 2.7,
    20: 2.2,
    21: 1.3,
    25: 2.3,
    26: 2.7,
    29: 2.1,
    31: 2.5,
    33: 1.7,
    35: 1.1,
    36: 3.3,
    38: 6.3,
    40: 1.7,
    42: 1.8,
    43: 3.4,
    44: 3.5,
    46: 1.8,
    47: 3.4,
    51: 3.7,
    52: 1.2,
    55: 4.5,
    56: 1.2,
    57: 2.2,
    58: 4.4,
    59: 4.6,
    60: 3.3,
    61: 3.4,
    62: 12.7,
    63: 12.5,
    64: 5.1,
    65: 10.0,
    66: 1.5,
    67: 1.7,
    69: 3.3,
    70: 3.2,
    71: 7.9,
    72: 3.0,
    74: 4.6,
    76: 1.5,
    82: 3.3,
    83: 1.9,
    84: 1.2,
    86: 3.0,
    87: 4.1,
    88: 1.7,
    92: 3.5,
    96: 1.7,
    97: 1.9,
    99: 1.7,
    100: 1.1,
    107: 1.4,
    109: 1.2,
    111: 1.2,
    115: 2.0,
    118: 1.8,
    119: 2.5,
    121: 2.4,
    122: 1.5,
    123: 10.3,
    124: 2.2,
    125: 1.4,
    127: 5.1,
    128: 2.5,
    129: 4.7,
    130: 1.6,
    131: 2.4,
    135: 1.7,
    136: 4.9,
    137: 1.6,
    138: 1.2,
    139: 12.5,
    140: 7.7,
    141: 6.0,
    142: 1.1,
    146: 1.8,
    147: 1.8,
    148: 5.8,
    149: 1.3,
    150: 1.4,
    152: 1.9,
    154: 1.6,
    155: 1.8,
    156: 3.1,
    159: 1.2,
    160: 4.6,
    162: 3.7,
    163: 1.4,
    164: 7.6,
    165: 2.3,
    166: 11.5,
    167: 3.9,
    174: 2.5,
    176: 2.3,
    178: 1.1,
    180: 2.3,
    181: 1.4,
    182: 2.0,
    185: 2.3,
    186: 4.9,
    187: 4.6,
    189: 5.7,
    190: 1.2,
    191: 6.6,
    193: 8.6,
    194: 13.7,
    198: 2.4,
    200: 1.7,
    204: 2.4,
    205: 2.5,
    206: 3.3,
    212: 1.4,
    213: 1.6,
    215: 1.3,
    216: 4.8,
    217: 2.4,
    220: 4.4,
    221: 11.2,
    223: 3.7,
    224: 1.2,
    225: 11.5,
    226: 1.1,
    227: 7.1,
    229: 4.8,
    230: 1.9,
}

# Relative preference multiplier by crystal system when symmetry_bias > 0.
_HIGH_SYMMETRY_MULTIPLIER: List[Tuple[int, int, float]] = [
    (1, 2, 0.4),      # triclinic
    (3, 15, 0.7),     # monoclinic
    (16, 74, 1.0),    # orthorhombic
    (75, 142, 1.5),   # tetragonal
    (143, 167, 1.7),  # trigonal
    (168, 194, 2.0),  # hexagonal
    (195, 230, 2.5),  # cubic
]

# Common inorganic reduced stoichiometry ratios (sorted counts), weighted by
# empirical prevalence across stable binaries/ternaries/quaternaries (including
# classic intermetallic/magnet/oxide types like 1:12 ThMn12, 2:17 Th2Zn17,
# 1:2:4 spinel, 1:1:3 perovskite, 1:1:2 delafossite/chalcopyrite, 1:2:2 ThCr2Si2).
COMMON_STOICHIOMETRY_BONUS: Dict[Tuple[int, ...], float] = {
    (1, 1): 3.0,
    (1, 2): 3.2,
    (1, 3): 2.8,
    (2, 3): 2.4,
    (3, 4): 2.2,
    (3, 5): 2.2,
    (1, 4): 2.0,
    (2, 5): 1.9,
    (1, 5): 1.8,
    (4, 5): 1.8,
    (1, 6): 1.6,
    (2, 7): 1.6,
    (3, 7): 1.5,
    (1, 12): 1.6,
    (2, 17): 1.5,
    (1, 1, 1): 2.8,
    (1, 1, 2): 2.8,
    (1, 1, 3): 2.6,
    (1, 2, 2): 2.5,
    (1, 2, 3): 2.3,
    (1, 2, 4): 2.3,
    (1, 1, 4): 2.1,
    (2, 2, 7): 2.0,
    (1, 3, 4): 1.9,
    (1, 2, 5): 1.9,
    (1, 3, 5): 1.9,
    (1, 2, 6): 1.7,
    (2, 3, 4): 1.7,
    (1, 1, 1, 1): 2.2,
    (1, 1, 1, 2): 2.0,
    (1, 1, 1, 3): 2.0,
    (1, 1, 1, 4): 2.0,
    (1, 1, 2, 4): 1.8,
    (1, 2, 2, 4): 1.7,
}

# Electronegative nonmetals where formal charge balance is a useful soft prior.
_ANION_NONMETALS = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N", "P"})


def space_group_weight(sg_number: int, symmetry_bias: float = 0.0) -> float:
    """Empirical sampling weight for an international space group (1–230).

    At ``symmetry_bias=0.0`` returns the tempered empirical weight directly.
    Larger ``symmetry_bias`` (up to 1.0) shifts probability toward higher
    crystal systems (tetragonal/trigonal/hexagonal/cubic).
    """
    base = EMPIRICAL_SG_WEIGHTS.get(int(sg_number), 1.0)
    bias = max(0.0, min(1.0, float(symmetry_bias)))
    if bias == 0.0:
        return base
    mult = 1.0
    for low, high, m in _HIGH_SYMMETRY_MULTIPLIER:
        if low <= sg_number <= high:
            mult = m
            break
    return base * (1.0 + bias * (mult - 1.0))


def select_space_groups(
    compatible_groups: Sequence[Dict[str, Any]],
    k: int,
    rng: np.random.Generator,
    symmetry_bias: float = 0.0,
) -> List[int]:
    """Select up to ``k`` distinct space groups weighted by empirical frequency.

    When ``symmetry_bias >= 0.8``, deterministically prioritizes the highest
    weighted high-symmetry groups; otherwise draws without replacement from
    the empirical distribution so common inorganic groups (including
    monoclinic) appear reliably while rare groups still get sampled.
    """
    if not compatible_groups or k <= 0:
        return []

    k = min(int(k), len(compatible_groups))
    bias = max(0.0, min(1.0, float(symmetry_bias)))

    if bias >= 0.8:
        ranked = sorted(
            compatible_groups,
            key=lambda g: (
                space_group_weight(g["number"], symmetry_bias=bias),
                g["number"],
            ),
            reverse=True,
        )
        return [int(g["number"]) for g in ranked[:k]]

    weights = np.array(
        [space_group_weight(g["number"], symmetry_bias=bias) for g in compatible_groups],
        dtype=float,
    )
    probs = weights / weights.sum()
    chosen_indices = rng.choice(len(compatible_groups), size=k, replace=False, p=probs)
    return [int(compatible_groups[int(i)]["number"]) for i in chosen_indices]


@lru_cache(maxsize=128)
def element_radius(symbol: str) -> float:
    """Characteristic covalent/atomic radius (Å) for an element symbol."""
    el = Element(symbol)
    r = el.atomic_radius or el.atomic_radius_calculated or el.van_der_waals_radius
    if r is not None:
        return float(r)
    return 1.2


@lru_cache(maxsize=128)
def element_oxidation_states(symbol: str) -> Tuple[int, ...]:
    """Common oxidation states for an element (cached)."""
    el = Element(symbol)
    states = el.common_oxidation_states
    if states:
        return tuple(int(s) for s in states)
    # Fallback to broader pymatgen list if common_oxidation_states is empty
    return tuple(int(s) for s in el.oxidation_states[:4])


def min_pair_distance(el1: str, el2: str, scale: float = 0.55) -> float:
    """Minimum physically plausible interatomic distance (Å) between two species.

    Uses ``scale * (r1 + r2)`` clamped to at least 0.45 Å (so H-H / H-X bonds
    remain allowed while atomic overlaps are rejected).
    """
    return max(0.45, scale * (element_radius(el1) + element_radius(el2)))


def check_structure_distances(
    structure: Structure,
    min_distance: Optional[float] = None,
    radius_scale: float = 0.55,
) -> Tuple[bool, str]:
    """Check all interatomic pairs against a fixed or species-aware distance floor.

    Uses ``structure.distance_matrix`` (vectorized in pymatgen/numpy) instead of
    an O(N²) Python ``get_distance`` loop.
    """
    n = len(structure)
    if n <= 1:
        return True, "valid"

    dmat = structure.distance_matrix
    if min_distance is not None:
        # Mask diagonal
        off_diag = dmat + np.eye(n) * (min_distance + 1.0)
        idx = np.unravel_index(int(np.argmin(off_diag)), off_diag.shape)
        smallest = float(off_diag[idx])
        if smallest < min_distance:
            return (
                False,
                f"atoms {idx[0]} and {idx[1]} too close: {smallest:.3f} Å (< {min_distance:.2f} Å)",
            )
        return True, "valid"

    radii = np.array([element_radius(s.specie.symbol) for s in structure], dtype=float)
    thresholds = np.maximum(0.45, radius_scale * (radii[:, None] + radii[None, :]))
    np.fill_diagonal(thresholds, -1.0)
    violations = np.argwhere(dmat < thresholds)
    if len(violations) > 0:
        i, j = int(violations[0, 0]), int(violations[0, 1])
        return (
            False,
            f"atoms {i} ({structure[i].specie.symbol}) and {j} "
            f"({structure[j].specie.symbol}) too close: {dmat[i, j]:.3f} Å "
            f"(< {thresholds[i, j]:.2f} Å)",
        )
    return True, "valid"


def is_charge_balanced(stoich: Dict[str, int]) -> bool:
    """Return True if common oxidation states of the species can sum to zero."""
    if not stoich or len(stoich) < 2:
        return True
    items = sorted(stoich.items())
    state_lists = []
    for symbol, count in items:
        states = element_oxidation_states(symbol)
        if not states:
            return False
        state_lists.append([(s * count) for s in states])

    # Guard combinatorial blow-up for high-arity compositions
    total_combos = 1
    for sl in state_lists:
        total_combos *= len(sl)
    if total_combos > 4096:
        return False

    for combo in itertools.product(*state_lists):
        if sum(combo) == 0:
            return True
    return False


def _stoichiometry_score(
    stoich: Dict[str, int],
    *,
    has_anion_nonmetal: bool,
    large_cells: bool = False,
) -> float:
    """Higher score = higher priority stoichiometry to explore first.

    ``large_cells`` leaves out the two terms that reward small formula units
    (ratio simplicity and the common-template bonus).
    """
    comp = Composition(stoich)
    reduced = comp.reduced_composition
    reduced_counts = tuple(sorted(int(v) for v in reduced.get_el_amt_dict().values()))
    reduced_total = sum(reduced_counts)
    cell_total = sum(stoich.values())
    z = max(1, cell_total // max(1, reduced_total))

    # 1. Simplicity of the reduced ratio (small formula units first)
    score = 0.0
    if not large_cells:
        score += 10.0 / (1.0 + 0.35 * reduced_total)

        # 2. Bonus for common inorganic stoichiometry templates
        score += COMMON_STOICHIOMETRY_BONUS.get(reduced_counts, 0.0)

    # 3. Soft charge-neutrality bonus when electronegative anions are present
    if has_anion_nonmetal and is_charge_balanced(stoich):
        score += 2.0

    # 4. Mild preference for moderate Z tiers (Z=1, 2, 4 unlock the bulk of
    #    space groups) so one ratio doesn't monopolize early slots with Z=6, 8
    z_penalty = {1: 0.0, 2: 0.35, 3: 0.75, 4: 0.65, 6: 1.15, 8: 1.35}.get(
        z, 0.25 * math.log2(z + 1)
    )
    score -= z_penalty

    return score


# Above this window floor a search is after large cells, where the ratios
# worth trying are the complex ones (3:29, 2:17, 1:12) a simplicity prior
# ranks last.
LARGE_CELL_MIN_ATOMS = 16


def rank_stoichiometries(
    stoichiometries: Sequence[Dict[str, int]],
    max_count: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    min_atoms: int = 1,
) -> List[Dict[str, int]]:
    """Order stoichiometries by chemical plausibility rather than uniform chance.

    Favors low-integer reduced ratios, common inorganic templates, and (softly)
    charge-balanced compositions in systems containing electronegative anions.
    A small deterministic tie-breaking jitter keeps equal-priority ratios
    diverse across seeds without letting obscure prime ratios crowd out simple
    ones.

    Every reduced ratio gets one cell before any ratio gets a second, so a
    simple ratio cannot fill the list with its multiples.

    When ``min_atoms`` is above ``LARGE_CELL_MIN_ATOMS`` the simplicity and
    template terms are dropped and ratios are drawn evenly, leaning to few
    formula units per cell (charge balance still counts): a large-cell search
    wants the ratios that need a large cell.
    """
    if not stoichiometries:
        return []

    # Check if any element in the set is a strong anion-forming nonmetal
    all_elements = {el for s in stoichiometries for el in s}
    has_anion = bool(all_elements & _ANION_NONMETALS)
    large_cells = min_atoms > LARGE_CELL_MIN_ATOMS

    by_ratio: Dict[str, List[Tuple[float, int, int, Dict[str, int]]]] = {}
    for idx, stoich in enumerate(stoichiometries):
        base = _stoichiometry_score(
            stoich, has_anion_nonmetal=has_anion, large_cells=large_cells
        )
        ratio = Composition(stoich).reduced_formula
        by_ratio.setdefault(ratio, []).append(
            (base, -sum(stoich.values()), idx, stoich)
        )

    # One jitter per ratio, so it orders ratios and not a ratio's own cells.
    # With the simplicity term gone it is the main term, hence the wider draw.
    width = 1.0 if large_cells else 0.35
    ranked_ratios = []
    for cells in by_ratio.values():
        cells.sort(key=lambda item: (item[0], item[1]), reverse=True)
        jitter = float(rng.uniform(0.0, width)) if rng is not None else 0.0
        ranked_ratios.append((cells[0][0] + jitter, cells[0][1], cells[0][2], cells))
    ranked_ratios.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)

    ordered: List[Dict[str, int]] = []
    depth = 0
    while True:
        layer = [cells[depth][3] for *_, cells in ranked_ratios if len(cells) > depth]
        if not layer:
            break
        ordered.extend(layer)
        depth += 1
    if max_count is not None:
        return ordered[:max_count]
    return ordered


def recommended_trials(num_atoms: int, base_trials: int = 15) -> int:
    """Scale trial budget with primitive cell size.

    Empirical convergence (`docs/search_convergence.md`) shows small cells
    (<= 6 atoms) converge rapidly, whereas 12–20+ atom cells need several times
    as many trials to hit the ground state reliably.
    """
    if num_atoms <= 4:
        return max(8, base_trials)
    if num_atoms <= 8:
        return max(12, int(round(base_trials * 1.25)))
    if num_atoms <= 14:
        return max(20, int(round(base_trials * 2.0)))
    return max(30, min(100, int(round(base_trials * 3.0))))
