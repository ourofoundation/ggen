"""Unit tests for symmetry-aware cell manipulation and structural classification."""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from ggen.classify import (
    classify_structure,
    lattice_occupancy,
    parent_lattice_atoms,
    volume_anomaly,
)
from ggen.manipulate import (
    enumerate_interstitials,
    enumerate_site_swaps,
    enumerate_substitutions,
    find_interstitial_voids,
    rattle_and_strain,
    supercell_variants,
)


def _bcc_fe(a: float = 2.87) -> Structure:
    return Structure(
        Lattice.cubic(a),
        ["Fe", "Fe"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )


def _fcc_fe(a: float = 3.60) -> Structure:
    return Structure(
        Lattice.cubic(a),
        ["Fe", "Fe", "Fe", "Fe"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
    )


def _rutile_tio2() -> Structure:
    return Structure(
        Lattice.tetragonal(4.59, 2.96),
        ["Ti", "Ti", "O", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.305, 0.305, 0.0],
            [0.695, 0.695, 0.0],
            [0.805, 0.195, 0.5],
            [0.195, 0.805, 0.5],
        ],
    )


def test_enumerate_substitutions_deduplicates_by_symmetry():
    bcc = _bcc_fe()
    # In a 2x2x2 supercell (16 Fe atoms), all sites are symmetrically equivalent
    # -> exactly 1 distinct single-site substitution!
    singles = enumerate_substitutions(
        bcc, "Fe", "Ti", count=1, supercell=(2, 2, 2), max_structures=16
    )
    assert len(singles) == 1
    assert singles[0].source == "substitution"
    assert len(singles[0].atoms) == 16
    assert singles[0].atoms.get_chemical_symbols().count("Ti") == 1

    # In a 2-atom conventional BCC cell, substituting 1 of 2 is also 1 distinct site;
    # in a 2x1x1 supercell (4 Fe atoms), 2-site substitution has only 2 distinct
    # configurations (out of C(4,2)=6): same-sublattice vs cross-sublattice.
    pairs = enumerate_substitutions(
        bcc, "Fe", "Co", count=2, supercell=(2, 1, 1), max_structures=16
    )
    assert len(pairs) == 2

    # Vacancy mode removes sites cleanly
    vacs = enumerate_substitutions(
        bcc, "Fe", "vacancy", count=1, supercell=(2, 1, 1), max_structures=8
    )
    assert len(vacs) == 1
    assert vacs[0].source == "vacancy"
    assert len(vacs[0].atoms) == 3


def test_find_interstitial_voids_and_insert_in_fcc():
    fcc = _fcc_fe(3.60)
    orbits = find_interstitial_voids(fcc, min_host_distance=1.2)
    # FCC has octahedral voids (r = a/2 = 1.80 A) and tetrahedral voids (r = sqrt(3)*a/4 = 1.56 A)
    assert len(orbits) >= 2
    assert orbits[0]["void_radius"] == pytest.approx(1.80, abs=0.05)
    assert orbits[1]["void_radius"] == pytest.approx(1.559, abs=0.05)

    cands = enumerate_interstitials(fcc, "N", count=1, max_structures=8)
    assert len(cands) >= 2
    assert all(c.source == "interstitial" for c in cands)
    assert all(len(c.atoms) == 5 for c in cands)
    assert all("N" in c.atoms.get_chemical_symbols() for c in cands)

    # Di-interstitial insertion
    di = enumerate_interstitials(fcc, "N", count=2, max_structures=4)
    assert len(di) >= 1
    assert all(len(c.atoms) == 6 for c in di)


def test_enumerate_site_swaps_rattle_and_supercell():
    # Ordered CsCl-type FeCo in a 2x1x1 supercell (2 Fe, 2 Co)
    feco = Structure(
        Lattice.cubic(2.86),
        ["Fe", "Co"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    feco.make_supercell([2, 1, 1])

    swaps = enumerate_site_swaps(feco, max_structures=8)
    # Only 1 symmetry-distinct Fe<->Co swap (every Fe-Co pair is equivalent)
    assert len(swaps) == 1
    assert swaps[0].source == "site_swap"

    rattled = rattle_and_strain(feco, n_variants=4, seed=42)
    assert len(rattled) == 4
    assert all(c.source == "rattle_strain" for c in rattled)

    sc_vars = supercell_variants(
        Structure(Lattice.cubic(2.86), ["Fe", "Co"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
        max_atoms=16,
        max_structures=6,
        seed=42,
    )
    assert len(sc_vars) >= 2
    assert any(len(c.atoms) > 2 for c in sc_vars)


def test_classify_structure_detects_inflated_decoration_vacancy_and_distinct():
    # 1. Inflated cell
    inflated = _bcc_fe(a=6.0)  # 108 A^3/atom vs ~12 expected
    res_inf = classify_structure(inflated)
    assert res_inf["label"] == "inflated"
    assert volume_anomaly(inflated)["volume_ratio"] > 5.0

    # 2. Decoration on a simple parent lattice (ordered FeCo on BCC)
    feco = Structure(
        Lattice.cubic(2.86),
        ["Fe", "Co"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    feco.make_supercell([2, 2, 2])
    assert parent_lattice_atoms(feco) == 1
    assert classify_structure(feco)["label"] == "decoration"

    # 3. Vacancy decoration on a simple parent lattice (15 of 16 BCC sites)
    vac_bcc = _bcc_fe()
    vac_bcc.make_supercell([2, 2, 2])
    vac_bcc.remove_sites([0])
    occ = lattice_occupancy(vac_bcc)
    assert occ == (15, 16)
    assert classify_structure(vac_bcc)["label"] == "vacancy_decoration"

    # 4. Distinct complex structure (rutile TiO2, 6 prim atoms)
    rutile = _rutile_tio2()
    res_rutile = classify_structure(rutile)
    assert res_rutile["label"] == "distinct"
    assert res_rutile["space_group_number"] == 136

    # 5. Sublattice ordering on rutile: replace 1 of 2 Ti with Sn -> TiSnO4
    tiso = rutile.copy()
    tiso.replace(0, "Sn")
    res_ord = classify_structure(tiso, reference_structures=[("rutile_TiO2", rutile)])
    assert res_ord["label"] == "ordering_site"
    assert res_ord["ordering"]["parent"] == "rutile_TiO2"
