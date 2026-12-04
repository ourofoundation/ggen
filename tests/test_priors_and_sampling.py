"""Unit tests for empirical priors, species-aware distances, multi-Z sampling, and selection."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from pymatgen.core import Composition, Lattice, Structure
from pyxtal.symmetry import Group

from ggen import GGen
from ggen.ggen import Candidate, _centring_multiple
from ggen.priors import (
    EMPIRICAL_SG_WEIGHTS,
    check_structure_distances,
    is_charge_balanced,
    min_pair_distance,
    rank_stoichiometries,
    select_space_groups,
    space_group_weight,
)


def test_empirical_sg_weights_cover_all_230():
    weights = [space_group_weight(sg) for sg in range(1, 231)]
    assert all(w > 0 for w in weights)
    # Top inorganic groups should outweigh obscure triclinic/cubic groups
    assert space_group_weight(225) > space_group_weight(1)
    assert space_group_weight(12) > space_group_weight(1)
    assert space_group_weight(62) > space_group_weight(195)


def test_monoclinic_not_starved_by_space_group_selection():
    # Build synthetic compatible list spanning all 7 crystal systems
    compatible = [{"number": sg} for sg in range(1, 231)]
    rng = np.random.default_rng(42)
    monoclinic_hits = 0
    draws = 200
    for _ in range(draws):
        picked = select_space_groups(compatible, k=10, rng=rng, symmetry_bias=0.0)
        monoclinic_hits += sum(1 for sg in picked if 3 <= sg <= 15)
    # Monoclinic should account for a healthy share (~8-25% of picks), never 0
    frac = monoclinic_hits / (draws * 10)
    assert 0.05 < frac < 0.35


def test_symmetry_bias_shifts_space_group_weights():
    low_sg = 14  # P2_1/c (monoclinic)
    high_sg = 225  # Fm-3m (cubic)
    ratio_neutral = space_group_weight(high_sg, 0.0) / space_group_weight(low_sg, 0.0)
    ratio_mid = space_group_weight(high_sg, 0.5) / space_group_weight(low_sg, 0.5)
    ratio_high = space_group_weight(high_sg, 1.0) / space_group_weight(low_sg, 1.0)
    assert ratio_high > ratio_mid > ratio_neutral


def test_species_aware_distance_filter_hydrides_and_heavy_atoms():
    # H2 pair at 0.85 A: realistic hydride distance, accepted by species-aware filter
    # but would be rejected by a fixed 1.0 A cutoff.
    hydride = Structure(
        Lattice.cubic(6.0),
        ["Mg", "H", "H"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5 + 0.85 / 6.0, 0.5, 0.5]],
    )
    assert check_structure_distances(hydride, min_distance=None)[0] is True
    assert check_structure_distances(hydride, min_distance=1.0)[0] is False

    # Ba-Ba at 1.5 A: unphysical overlap (r_Ba ~ 2.15 A -> cutoff ~2.36 A),
    # rejected by species-aware filter even though > 1.0 A.
    heavy_overlap = Structure(
        Lattice.cubic(8.0),
        ["Ba", "Ba"],
        [[0.0, 0.0, 0.0], [1.5 / 8.0, 0.0, 0.0]],
    )
    assert min_pair_distance("Ba", "Ba") > 2.0
    assert check_structure_distances(heavy_overlap, min_distance=None)[0] is False
    assert check_structure_distances(heavy_overlap, min_distance=1.0)[0] is True


def test_rank_stoichiometries_prefers_simple_and_charge_balanced():
    assert is_charge_balanced({"Ti": 1, "O": 2}) is True
    assert is_charge_balanced({"Mg": 1, "Al": 2, "O": 4}) is True
    assert is_charge_balanced({"Ti": 5, "O": 1}) is False

    stoichs = [
        {"Ti": 5, "O": 7},
        {"Ti": 7, "O": 3},
        {"Ti": 1, "O": 2},
        {"Ti": 2, "O": 3},
        {"Ti": 1, "O": 1},
        {"Ti": 4, "O": 5},
    ]
    ranked = rank_stoichiometries(stoichs, max_count=3, rng=np.random.default_rng(7))
    assert {"Ti": 1, "O": 2} in ranked
    assert {"Ti": 1, "O": 1} in ranked
    assert {"Ti": 2, "O": 3} in ranked


def test_generate_candidates_multi_z_reaches_higher_z_cells():
    ggen = GGen(calculator=object(), random_seed=123)
    batch = ggen.generate_candidates(
        formula="TiO2",
        num_trials=12,
        multi_z=True,
        max_atoms=12,
    )
    atom_counts = {len(cand.atoms) for cand, _ in batch["candidates"]}
    # TiO2 has 3 atoms at Z=1; multi_z up to 12 atoms should sample multiple Z tiers
    assert len(atom_counts) >= 2
    assert any(n >= 6 for n in atom_counts)


def test_relax_and_select_picks_lowest_energy_per_atom_across_z():
    ggen = GGen(calculator=object(), random_seed=1)

    # 3-atom TiO2 cell at -27 eV (-9.0 eV/atom) vs 6-atom TiO2 cell at -48 eV (-8.0 eV/atom).
    # Total energy favors the 6-atom cell (-48 < -27), but energy/atom favors the 3-atom cell!
    s3 = Structure(
        Lattice.cubic(4.0),
        ["Ti", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
    )
    s6 = s3.copy()
    s6.make_supercell([2, 1, 1])

    c3 = Candidate(
        atoms=Atoms("TiO2", positions=s3.cart_coords, cell=s3.lattice.matrix, pbc=True),
        space_group_number=136,
        space_group_symbol="P4_2/mnm",
        num_wyckoff_sites=2,
    )
    c6 = Candidate(
        atoms=Atoms("Ti2O4", positions=s6.cart_coords, cell=s6.lattice.matrix, pbc=True),
        space_group_number=14,
        space_group_symbol="P2_1/c",
        num_wyckoff_sites=3,
    )

    batch = {
        "formula": "TiO2",
        "requested_space_group": None,
        "multi_spacegroup": True,
        "num_trials": 2,
        "compatible": [{"number": 136}, {"number": 14}],
        "target_space_groups": [136, 14],
        "was_randomly_selected": True,
        "generation_stats": {
            "total_attempts": 2,
            "valid_pyxtal": 2,
            "passed_prefilter": 2,
            "energy_evaluated": 0,
            "by_spacegroup": {},
        },
        "candidates": [(c3, 136), (c6, 14)],
    }
    relaxed_results = [
        (s3, -27.0, 10, 0.005),  # -9.0 eV/atom (better!)
        (s6, -48.0, 10, 0.005),  # -8.0 eV/atom (worse per atom, lower total)
    ]

    resp = ggen.relax_and_select(
        batch=batch,
        optimize_geometry=True,
        refine_symmetry=False,
        serialize_output=False,
        relaxed_results=relaxed_results,
    )
    assert len(resp["structure"]) == 3
    assert resp["best_crystal_energy"] == pytest.approx(-27.0)
    assert resp["selected_space_group"] == 136


def test_apply_rerelaxed_rejects_bad_symmetry_snap_and_accepts_good():
    ggen = GGen(calculator=object(), random_seed=1)
    s_orig = Structure(
        Lattice.cubic(4.0),
        ["Fe", "Fe"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    s_snapped = s_orig.copy()

    # Bad snap: raises energy by +0.05 eV/atom (> 2 meV/atom guard) -> rejected
    resp_bad = {
        "formula": "Fe",
        "structure": s_orig,
        "best_crystal_energy": -16.0,  # -8.0 eV/atom
        "selected_space_group": 1,
        "final_space_group": 1,
        "final_space_group_symbol": "P1",
        "space_group_changed": False,
        "optimization_steps": 50,
        "final_fmax": 0.004,
        "pending_rerelax": s_snapped,
        "_pending_rerelax_was_snapped": True,
    }
    out_bad = ggen.apply_rerelaxed(resp_bad, (s_snapped, -15.90, 20, 0.002))
    assert out_bad["best_crystal_energy"] == pytest.approx(-16.0)
    assert out_bad["optimization_steps"] == 50
    assert "_pending_rerelax_was_snapped" not in out_bad

    # Good snap: lowers energy by -0.02 eV/atom -> accepted
    resp_good = dict(resp_bad, _pending_rerelax_was_snapped=True, pending_rerelax=s_snapped)
    out_good = ggen.apply_rerelaxed(resp_good, (s_snapped, -16.04, 20, 0.002))
    assert out_good["best_crystal_energy"] == pytest.approx(-16.04)
    assert out_good["optimization_steps"] == 70


def test_centring_multiple_accepts_primitive_formula_for_centered_sg():
    group = Group(225, dim=3)  # Fm-3m (F-centered, multiple = 4)
    mult = _centring_multiple(group)
    assert mult == 4
    # Primitive {1, 1} fails unscaled in Fm-3m, succeeds with centring multiple
    compat_raw, _ = group.check_compatible([1, 1])
    compat_scaled, _ = group.check_compatible([1 * mult, 1 * mult])
    assert compat_raw is False
    assert compat_scaled is True


def test_enumerate_stoichiometries_respects_min_atoms():
    from ggen.explorer import ChemistryExplorer

    explorer = ChemistryExplorer.__new__(ChemistryExplorer)
    stoichs = explorer.enumerate_stoichiometries(
        ["Fe", "Ti", "Y"], max_atoms=32, min_atoms=21
    )
    totals = [sum(s.values()) for s in stoichs]
    assert totals and min(totals) >= 21 and max(totals) <= 32
    # A simple ratio is still reachable through a multiple that fits the window.
    assert {"Fe": 22, "Ti": 2} in stoichs or {"Ti": 2, "Fe": 22} in stoichs


def test_rank_stoichiometries_gives_each_ratio_one_cell_first():
    stoichs = [
        {"Fe": 1, "Mn": 2},
        {"Fe": 2, "Mn": 4},
        {"Fe": 4, "Mn": 8},
        {"Fe": 1, "Mn": 3},
        {"Fe": 3, "Mn": 7},
    ]
    ranked = rank_stoichiometries(stoichs, max_count=3, rng=np.random.default_rng(0))
    ratios = {Composition(s).reduced_formula for s in ranked}
    assert len(ratios) == 3


def test_rank_stoichiometries_large_window_reaches_complex_ratios():
    from ggen.explorer import ChemistryExplorer

    explorer = ChemistryExplorer.__new__(ChemistryExplorer)
    stoichs = explorer.enumerate_stoichiometries(
        ["Fe", "Ti", "Y"], max_atoms=32, min_atoms=21, require_all_elements=True
    )
    picked_totals = []
    for seed in range(20):
        ranked = rank_stoichiometries(
            stoichs, max_count=30, rng=np.random.default_rng(seed), min_atoms=21
        )
        picked_totals += [
            sum(Composition(s).reduced_composition.get_el_amt_dict().values())
            for s in ranked
        ]
    # Most picks are formula units that need the large cell themselves.
    assert np.mean([t >= 21 for t in picked_totals]) > 0.5
