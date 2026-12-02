"""Unit tests for the prototype proposer and catalog integration."""

from __future__ import annotations

import pytest
from pymatgen.core import Lattice, Structure

from ggen import GGen
from ggen.prototypes import (
    PrototypeCatalog,
    best_element_mappings,
    chemical_distance,
    formula_ratio_key,
    substitute_prototype,
)


def _rocksalt(a: str, b: str, lattice_a: float = 4.2) -> Structure:
    return Structure(
        Lattice.cubic(lattice_a),
        [a, a, a, a, b, b, b, b],
        [
            [0, 0, 0],
            [0, 0.5, 0.5],
            [0.5, 0, 0.5],
            [0.5, 0.5, 0],
            [0.5, 0.5, 0.5],
            [0.5, 0, 0],
            [0, 0.5, 0],
            [0, 0, 0.5],
        ],
    )


def _cscl(a: str, b: str, lattice_a: float = 3.0) -> Structure:
    return Structure(
        Lattice.cubic(lattice_a),
        [a, b],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )


def _rutile(a: str, b: str) -> Structure:
    return Structure(
        Lattice.tetragonal(4.59, 2.96),
        [a, a, b, b, b, b],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.305, 0.305, 0.0],
            [0.695, 0.695, 0.0],
            [0.805, 0.195, 0.5],
            [0.195, 0.805, 0.5],
        ],
    )


def test_formula_ratio_key():
    assert formula_ratio_key([2, 4]) == "1:2"
    assert formula_ratio_key([4, 2, 1]) == "1:2:4"
    assert formula_ratio_key([3, 3]) == "1:1"


def test_chemical_distance_ordering():
    assert chemical_distance("Fe", "Fe") == 0.0
    assert chemical_distance("Fe", "Co") < chemical_distance("Fe", "O")
    assert chemical_distance("Si", "Ge") < chemical_distance("Si", "Ba")


def test_best_element_mappings_ranks_chemically_similar_first():
    mappings = best_element_mappings(
        proto_elements=["Mg", "O"],
        proto_counts=[1, 1],
        target_elements=["Ca", "S"],
        target_counts=[1, 1],
        max_mappings=2,
    )
    assert len(mappings) == 2
    best_map, best_dist = mappings[0]
    alt_map, alt_dist = mappings[1]
    assert best_map == {"Mg": "Ca", "O": "S"}
    assert alt_map == {"Mg": "S", "O": "Ca"}
    assert best_dist < alt_dist


def test_substitute_prototype_handles_cyclic_swap_and_volume_rescaling():
    fe_co = _cscl("Fe", "Co", lattice_a=2.85)
    swapped = substitute_prototype(fe_co, {"Fe": "Co", "Co": "Fe"})
    assert [s.specie.symbol for s in swapped] == ["Co", "Fe"]

    # Substituting much larger Ba/S into MgO must expand the cell volume
    mgo = _rocksalt("Mg", "O", lattice_a=4.21)
    bas = substitute_prototype(mgo, {"Mg": "Ba", "O": "S"})
    assert bas.volume > mgo.volume * 1.5


def test_prototype_catalog_proposes_diverse_types_and_respects_filters():
    cat = PrototypeCatalog.from_structures(
        [
            _rocksalt("Mg", "O", 4.21),
            _rocksalt("Na", "Cl", 5.64),  # Same (sg=225, natoms=2) type as MgO
            _cscl("Fe", "Co", 2.85),
            _rutile("Ti", "O"),
        ],
        ids=["mgo", "nacl", "feco", "tio2"],
    )

    # AB query should deduplicate MgO & NaCl (both rocksalt SG 225, 2 atoms prim)
    # and include CsCl (SG 221, 2 atoms prim)
    cands = cat.propose(["Ca", "O"], [1, 1], max_candidates=5, max_mappings_per_prototype=1)
    sgs = [c.space_group_number for c in cands]
    assert 225 in sgs
    assert 221 in sgs
    assert sgs.count(225) == 1
    assert cands[0].metadata["prototype_id"] == "mgo"  # CaO closer to MgO than NaCl
    assert all(c.source == "prototype" for c in cands)

    # AB2 query should find rutile SnO2 (6 atoms, tetragonal SG 136)
    ab2 = cat.propose(["Sn", "O"], [1, 2], max_candidates=4, crystal_systems=["tetragonal"])
    assert len(ab2) == 1
    assert ab2[0].space_group_number == 136
    assert len(ab2[0].atoms) == 6


def test_ggen_generate_candidates_blends_prototypes_and_pyxtal():
    cat = PrototypeCatalog.from_structures([_rutile("Ti", "O")], ids=["rutile"])
    ggen = GGen(calculator=object(), random_seed=42, prototype_catalog=cat)
    batch = ggen.generate_candidates(
        formula="SnO2",
        num_trials=6,
        multi_z=True,
        max_atoms=12,
        use_prototypes=True,
    )
    sources = [cand.source for cand, _ in batch["candidates"]]
    assert "prototype" in sources
    assert "pyxtal_random" in sources
    assert batch["generation_stats"]["prototype_candidates"] == 1
    assert len(batch["candidates"]) <= 6
