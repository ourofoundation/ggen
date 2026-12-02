from __future__ import annotations

import base64
import gc
import io
import inspect
import json
import logging
import math
import os
import time
import warnings
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from collections import deque
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import requests
from ase.constraints import FixSymmetry
from tqdm import tqdm
from ase.filters import FrechetCellFilter
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.optimize import LBFGS
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Lattice, Structure
from pymatgen.core.periodic_table import Element
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.symmetry.groups import SpaceGroup
from pyxtal import pyxtal
from pyxtal.symmetry import Group
from scipy.spatial.distance import cosine

from .calculator import (
    build_orb_relax_torchsim_model,
    build_orb_torchsim_model,
    get_orb_calculator,
    rss_mb,
)
from .colors import Colors
from .operations import Operations
from .priors import check_structure_distances, select_space_groups
from .utils import compute_fmax, parse_chemical_formula

# ===================== TorchSim Integration =====================

import torch
import torch_sim as ts


# ===================== Constants & Logging =====================

# Generally 0.01–0.1 is common; this is domain-specific. Keep your original default.
SYMPREC = 0.1

logger = logging.getLogger(__name__)
if not logger.handlers:
    # Avoid "No handler found" warnings; user/app can configure logging level/handlers.
    logger.addHandler(logging.NullHandler())

# Reuse pyxtal Group objects across all compatibility checks.
# Constructing Group(1..230) repeatedly causes large retained memory growth.
_PYXTAL_GROUPS_BY_NUMBER: Optional[Dict[int, Group]] = None


# ===================== Helper utilities =====================


def _share_default_pyxtal_tolerances() -> None:
    """Make pyxtal reuse its default tolerance matrix instead of rebuilding it.

    ``pyxtal.operations.check_distance`` builds ``Tol_matrix(prototype="atomic")``
    on every call that is not handed one, which its Wyckoff-merge path never
    does. Each build loops over every element pair in Python (~3 ms) and that
    was over half of candidate generation time. The matrix is only read, so
    one shared instance per (prototype, factor) gives identical results.
    """
    import pyxtal.operations as pyxtal_operations

    original = pyxtal_operations.Tol_matrix
    if getattr(original, "_ggen_shared", False):
        return
    shared: Dict[Tuple[str, float], Any] = {}

    def shared_tol_matrix(*tuples, prototype="atomic", factor=1.0):
        if tuples:
            return original(*tuples, prototype=prototype, factor=factor)
        key = (prototype, factor)
        if key not in shared:
            shared[key] = original(prototype=prototype, factor=factor)
        return shared[key]

    shared_tol_matrix._ggen_shared = True
    pyxtal_operations.Tol_matrix = shared_tol_matrix


_share_default_pyxtal_tolerances()


@lru_cache(maxsize=1)
def _default_tolerance_matrix():
    """pyxtal's default atomic tolerance matrix, built once per process."""
    from pyxtal.tolerance import Tol_matrix

    return Tol_matrix(prototype="atomic", factor=1.0)


def _get_pyxtal_groups_by_number() -> Dict[int, Group]:
    """Return lazily initialized cache of pyxtal Group objects."""
    global _PYXTAL_GROUPS_BY_NUMBER
    if _PYXTAL_GROUPS_BY_NUMBER is None:
        _PYXTAL_GROUPS_BY_NUMBER = {
            sg_number: Group(sg_number, dim=3) for sg_number in range(1, 231)
        }
    return _PYXTAL_GROUPS_BY_NUMBER


# Lattice points in the conventional cell of each centring type
_CENTRING_MULTIPLE = {"P": 1, "A": 2, "B": 2, "C": 2, "I": 2, "F": 4, "R": 3}


def _centring_multiple(group: Group) -> int:
    """How many primitive cells the group's conventional cell holds.

    PyXtal fills the conventional cell, so a centred group must be given this
    multiple of a formula's counts for the primitive cell to hold the formula.
    Y2Co16Mn's R3m ground state has 19 atoms in its primitive cell and 57 in
    the conventional one; asked for 19, no R group can host it.
    """
    return _CENTRING_MULTIPLE.get(str(group.symbol)[0], 1)


def _scale_counts_to_compatible(
    group: Group, counts: List[int], max_total: int = 200
) -> Optional[List[int]]:
    """Return the smallest formula-unit multiple of ``counts`` that the space group
    can host, or ``None`` if none fits within ``max_total`` atoms.

    A chemical formula is a composition *ratio*, not a cell content. High-symmetry
    groups can only be filled by an integer number of formula units Z: Fm-3m (#225)
    has a minimum Wyckoff multiplicity of 4, so the 2:1:1 L2₁ Heusler is realizable
    only at Z=4, occupying 8c/4a/4b (= 8:4:4). Checking the reduced ratio alone
    wrongly rejects such compositions.
    """
    base_total = sum(counts)
    if base_total <= 0:
        return None
    # Whole primitive cells of the formula: a centred group is tried only at
    # multiples of its centring, so the primitive cell holds whole formula units
    step = _centring_multiple(group)
    for z in range(step, max(step, max_total // base_total) + 1, step):
        scaled = [c * z for c in counts]
        try:
            ok, _ = group.check_compatible(scaled)
        except Exception:
            ok = False
        if ok:
            return scaled
    return None


def _atoms_to_torchsim_state_with_charge_spin(atoms_list, device, dtype):
    """Convert ASE atoms to a torch-sim state compatible across API versions.

    Recent torch-sim versions moved optional system fields such as charge and
    spin into ``system_extras``. ORB's current TorchSim adapter still reads them
    via attribute access (``state.charge`` / ``state.spin``), which works only if
    those extras are present. Populate neutral charge and singlet spin defaults
    before conversion so batched ORB relaxation works with both older and newer
    torch-sim releases.
    """
    for atoms in atoms_list:
        atoms.info.setdefault("charge", 0.0)
        atoms.info.setdefault("spin", 1.0)

    atoms_to_state_signature = inspect.signature(ts.io.atoms_to_state)
    if "system_extras_map" in atoms_to_state_signature.parameters:
        return ts.io.atoms_to_state(
            atoms_list,
            device,
            dtype,
            system_extras_map={"charge": "charge", "spin": "spin"},
        )

    # torch-sim <=0.5 used charge/spin as canonical SimState fields and did not
    # support extras maps.
    return ts.io.atoms_to_state(atoms_list, device, dtype)


@lru_cache(maxsize=8192)
def _get_compatible_space_groups_cached(
    counts_tuple: Tuple[int, ...],
) -> Tuple[Dict[str, Any], ...]:
    """Get space groups compatible with a given stoichiometry (cached).

    The counts are those of the primitive cell: a centred group is checked,
    and later filled, at ``cell_multiple`` times the counts, which is what its
    conventional cell holds.

    Compatibility depends only on atom counts, not elements, so we cache by counts.
    This provides significant speedup when exploring multiple formulas with the
    same stoichiometry pattern.

    Args:
        counts_tuple: Tuple of stoichiometric coefficients (must be tuple for hashing).

    Returns:
        Tuple of dictionaries containing compatible space-group info.
    """
    compatible_groups = []
    counts = list(counts_tuple)

    groups_by_number = _get_pyxtal_groups_by_number()
    for sg_number, group in groups_by_number.items():  # International space groups 1–230
        try:
            cell_multiple = _centring_multiple(group)
            is_compatible, _ = group.check_compatible(
                [c * cell_multiple for c in counts]
            )
            if is_compatible:
                wyckoff_positions = group.Wyckoff_positions
                compatible_groups.append(
                    {
                        "number": sg_number,
                        "symbol": group.symbol,
                        "wyckoff_positions": len(wyckoff_positions),
                        "chiral": group.chiral,
                        "polar": group.polar,
                        "inversion": group.inversion,
                        "lattice_type": getattr(group, "lattice_type", None),
                        "cell_multiple": cell_multiple,
                    }
                )
        except Exception:
            continue

    # Return as tuple for immutability (lru_cache requirement for return value stability)
    return tuple(compatible_groups)


def get_space_group_cache_info():
    """Get cache statistics for space group compatibility checks.

    Returns:
        Named tuple with hits, misses, maxsize, currsize.
    """
    return _get_compatible_space_groups_cached.cache_info()


def clear_space_group_cache():
    """Clear the space group compatibility cache.

    Useful for testing or when memory needs to be freed.
    """
    _get_compatible_space_groups_cached.cache_clear()


def _angles_to_radians(
    alpha: float, beta: float, gamma: float
) -> Tuple[float, float, float]:
    """Auto-detect degrees vs radians and return radians."""
    angles = [float(alpha), float(beta), float(gamma)]
    if max(angles) <= math.pi + 1e-3:  # Already radians
        return angles[0], angles[1], angles[2]
    return math.radians(alpha), math.radians(beta), math.radians(gamma)


def _cell_from_abc_alpha_beta_gamma(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Construct a 3x3 cell matrix from lattice parameters (angles in degrees or radians)."""
    alpha_rad, beta_rad, gamma_rad = _angles_to_radians(alpha, beta, gamma)
    cell = np.zeros((3, 3), dtype=float)
    cell[0, 0] = a
    cell[1, 0] = b * math.cos(gamma_rad)
    cell[1, 1] = b * math.sin(gamma_rad)
    cell[2, 0] = c * math.cos(beta_rad)
    # guard sin(gamma) to avoid division by ~0
    s_g = math.sin(gamma_rad) if abs(math.sin(gamma_rad)) > 1e-12 else 1e-12
    cell[2, 1] = (
        c * (math.cos(alpha_rad) - math.cos(beta_rad) * math.cos(gamma_rad)) / s_g
    )
    term = (
        1
        - math.cos(alpha_rad) ** 2
        - math.cos(beta_rad) ** 2
        - math.cos(gamma_rad) ** 2
        + 2 * math.cos(alpha_rad) * math.cos(beta_rad) * math.cos(gamma_rad)
    )
    # numerical safety
    term = max(term, 0.0)
    cell[2, 2] = c * math.sqrt(term) / s_g
    return cell


def _structure_from_description_like(
    desc: dict,
) -> Structure:
    """Build a pymatgen Structure from a description/json (space_group, lattice, wyckoff_sites)."""
    space_group = desc["space_group"]
    lattice_params = desc["lattice"]
    wyckoff_sites = desc["wyckoff_sites"]

    a, b, c = (
        float(lattice_params["a"]),
        float(lattice_params["b"]),
        float(lattice_params["c"]),
    )
    alpha, beta, gamma = (
        lattice_params["alpha"],
        lattice_params["beta"],
        lattice_params["gamma"],
    )
    cell = _cell_from_abc_alpha_beta_gamma(a, b, c, alpha, beta, gamma)
    lattice = Lattice(cell)

    # Try to get symmetry operations from number (or fallback to symbol)
    sg_obj: Optional[SpaceGroup] = None
    try:
        sg_obj = SpaceGroup.from_int_number(int(space_group["number"]))
    except Exception:
        try:
            sg_symbol = space_group.get("symbol")
            if sg_symbol:
                sg_obj = SpaceGroup(sg_symbol)
        except Exception:
            sg_obj = None

    symbols: List[str] = []
    positions: List[List[float]] = []

    if sg_obj is not None:
        symm_ops = sg_obj.symmetry_ops
        for site in wyckoff_sites:
            rep = np.array(site["coordinates"], dtype=float)
            # de-duplicate symm-generated positions with rounding
            unique: Dict[Tuple[float, float, float], np.ndarray] = {}
            for op in symm_ops:
                pos = op.operate(rep) % 1.0
                key = tuple(np.round(pos, 6))
                unique[key] = pos
            for pos in unique.values():
                symbols.append(site["element"])
                positions.append([float(v) for v in pos.tolist()])
    else:
        # Fallback: single representative per site
        for site in wyckoff_sites:
            symbols.append(site["element"])
            positions.append([float(x) for x in site["coordinates"]])

    structure = Structure(lattice, symbols, positions)
    # Store provided space-group meta (optional)
    try:
        structure.properties = {"spacegroup": dict(space_group)}
    except Exception:
        pass
    return structure


def _atoms_from_structure(structure: Structure):
    return AseAtomsAdaptor().get_atoms(structure)


def _wrap_to_unit_cell(structure: Structure) -> Structure:
    """Wrap all fractional coordinates to [0, 1) range.

    After relaxation, atoms can drift outside the unit cell. This wraps
    them back to ensure clean visualization and proper symmetry detection.
    """
    new_coords = []
    for site in structure:
        wrapped = site.frac_coords % 1.0
        # Handle numerical precision issues near 1.0
        wrapped = np.where(np.abs(wrapped - 1.0) < 1e-10, 0.0, wrapped)
        new_coords.append(wrapped)

    return Structure(
        structure.lattice,
        [site.specie for site in structure],
        new_coords,
        site_properties=(
            structure.site_properties if structure.site_properties else None
        ),
    )


def _atoms_to_structure_wrapped(atoms) -> Structure:
    """Convert ASE atoms to pymatgen Structure with wrapped coordinates.

    This suppresses the harmless warning about unsupported constraints (like FixSymmetry)
    and ensures coordinates are wrapped to [0, 1).
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Only FixAtoms and FixCartesian is supported",
            category=UserWarning,
        )
        structure = AseAtomsAdaptor().get_structure(atoms)
    return _wrap_to_unit_cell(structure)


def _structures_to_atoms_list(structures: List[Structure]):
    adaptor = AseAtomsAdaptor()
    return [adaptor.get_atoms(s) for s in structures]


def get_structure_fingerprint(structure: Structure) -> np.ndarray:
    """Simple fingerprint based on coordination and composition.

    Args:
        structure: pymatgen Structure object

    Returns:
        numpy array with fingerprint features
    """
    # Composition fingerprint
    comp_vector = np.zeros(103)  # for all elements
    for site in structure:
        comp_vector[site.specie.Z - 1] += 1
    comp_vector /= len(structure)

    # Coordination fingerprint
    cnn = CrystalNN()
    coord_list = []
    for i in range(len(structure)):
        try:
            cn = cnn.get_cn(structure, i)
            coord_list.append(cn)
        except:
            coord_list.append(0)

    # Combine features
    features = np.concatenate(
        [
            comp_vector,
            [np.mean(coord_list), np.std(coord_list)],
            [structure.volume / len(structure)],  # Volume per atom
        ]
    )
    return features


def _primitive_cell(atoms):
    """The primitive cell of a crystal PyXtal built in a centred space group.

    PyXtal builds the conventional cell, which in an I, C, A, F or R group
    repeats the primitive cell 2, 2, 2, 4 or 3 times. Relaxing the copies
    costs about 2.5 times the GPU work for no reliable gain: on 308 paired
    trials (November 2026) the two cells often relaxed to different minima,
    the primitive one lower in 100 and higher in 84.
    The atoms are returned unchanged if no smaller cell is found.
    """
    structure = AseAtomsAdaptor().get_structure(atoms)
    # A fresh PyXtal cell is exact, so a tight tolerance finds the centring
    # without merging atoms that only happen to sit near a translation.
    primitive = structure.get_primitive_structure(tolerance=1e-3)
    if len(primitive) >= len(structure):
        return atoms
    return AseAtomsAdaptor().get_atoms(primitive)


@dataclass
class Candidate:
    """A proposed crystal awaiting relaxation.

    This is the hand-off between whatever proposes structures (random PyXtal
    sampling today; prototype substitution, mutation, ... later) and the
    relaxation/selection stages, which only need the atoms and a little
    provenance. It pickles cheaply, so proposals can come from other processes.
    """

    atoms: Any  # ase.Atoms
    space_group_number: int
    space_group_symbol: str
    num_wyckoff_sites: int
    source: str = "pyxtal_random"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_pyxtal(cls, crystal: pyxtal) -> "Candidate":
        atoms = crystal.to_ase()
        if str(crystal.group.symbol)[0] != "P":
            atoms = _primitive_cell(atoms)
        return cls(
            atoms=atoms,
            space_group_number=int(crystal.group.number),
            space_group_symbol=str(crystal.group.symbol),
            num_wyckoff_sites=len(crystal.atom_sites),
        )

    def to_ase(self):
        return self.atoms.copy()

    def to_pymatgen(self) -> Structure:
        return AseAtomsAdaptor().get_structure(self.atoms)


class _GpuBatch:
    """What a streaming relaxation holds on the GPU.

    One concatenated optimizer state and, per system in it, the structure's
    stream index and the iterations (swap intervals) it has taken so far.
    """

    def __init__(self) -> None:
        self.state: Any = None
        self.indices: List[int] = []
        self.iterations: List[int] = []

    @property
    def atoms(self) -> int:
        return 0 if self.state is None else int(self.state.n_atoms)

    def add(self, singles: List[Tuple[int, Any]]) -> None:
        """Append single-system states, tagged with their stream indices."""
        if not singles:
            return
        states = [single for _, single in singles]
        if self.state is not None:
            states.insert(0, self.state)
        self.state = ts.concatenate_states(states)
        self.indices.extend(index for index, _ in singles)
        self.iterations.extend(0 for _ in singles)

    def pop(self, mask: Any) -> List[Tuple[int, int, Any]]:
        """Take the systems ``mask`` selects out of the batch.

        Returns (stream index, iterations taken, single-system state) for each,
        in batch order.
        """
        positions = torch.where(mask)[0].tolist()
        if not positions:
            return []
        popped = self.state.pop(positions)
        taken = [
            (self.indices[position], self.iterations[position], single)
            for position, single in zip(positions, popped)
        ]
        for position in reversed(positions):
            del self.indices[position]
            del self.iterations[position]
        if not self.indices:
            self.state = None
        return taken


# Streaming relaxation stops shrinking its GPU atom budget here and gives up instead
_MIN_RELAX_BATCH_ATOMS = 250

# The only state extras the models read (ORB's adapter takes charge and spin
# from them). Every other extra is a model output torch-sim stashed on the
# state, which it files by leading dimension: in a batch of one-atom cells
# n_atoms == n_systems, so a per-system output lands under the per-atom
# extras and stays there, stale, once the batch takes on other shapes, until
# the next swap fails indexing it. Dropping them after every forward pass
# keeps the state to what the relaxation needs.
_KEPT_STATE_EXTRAS = frozenset({"charge", "spin"})


def _drop_model_extras(state) -> None:
    for extras in (state.atom_extras, state.system_extras):
        for key in [key for key in extras if key not in _KEPT_STATE_EXTRAS]:
            del extras[key]


# ===================== GGen =====================


class GGen:
    """Core crystal generation functionality using PyXtal and ORB calculator."""

    def __init__(
        self,
        calculator=None,
        random_seed: Optional[int] = None,
        enable_trajectory: bool = True,
        device: Optional[str] = None,
        prototype_catalog: Optional[Any] = None,
    ):
        """Initialize the crystal generator.

        Args:
            calculator: ASE calculator instance. If None, uses ORB calculator.
            random_seed: Optional random seed for reproducible operations.
            enable_trajectory: Whether to enable trajectory tracking for mutations and relaxations.
            device: Device to use for calculator ('cpu' or 'cuda'). If None, automatically
                detects CUDA availability and uses it if available. Only used when calculator is None.
            prototype_catalog: Optional ``PrototypeCatalog`` or path to a SQLite
                prototype catalog. When None, lazily loads the default catalog if present.
        """
        # Loaded on first use, so CPU-only users (e.g. candidate-generation
        # worker processes) never pay for the model.
        self._calculator = calculator
        self._calculator_device = device
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self._prototype_catalog = prototype_catalog
        self._prototype_catalog_loaded = prototype_catalog is not None

        self.crystal_ops = Operations(random_seed=random_seed)
        self._current_structure: Optional[Structure] = None
        self._current_pyxtal: Optional[pyxtal] = None
        self._torchsim_model = None
        self._relax_torchsim_model = None
        # Atom budget a CUDA out-of-memory error shrank relaxation to, kept
        # for the rest of this instance's life
        self._relax_batch_atoms_cap: Optional[int] = None

        # Trajectory tracking using pymatgen structures
        self.enable_trajectory = enable_trajectory
        self._trajectory_structures: List[Structure] = []
        self._trajectory_metadata: List[Dict[str, Any]] = []
        self._trajectory_info: Dict[str, Any] = {
            "created_at": datetime.now().isoformat(),
            "random_seed": random_seed,
            "total_frames": 0,
        }

    @property
    def calculator(self):
        if self._calculator is None:
            self._calculator = get_orb_calculator(device=self._calculator_device)
        return self._calculator

    @calculator.setter
    def calculator(self, value) -> None:
        self._calculator = value

    def get_prototype_catalog(self):
        """Return the active ``PrototypeCatalog`` (loading default lazily if present)."""
        if not self._prototype_catalog_loaded:
            from .prototypes import PrototypeCatalog

            self._prototype_catalog = PrototypeCatalog.load_default()
            self._prototype_catalog_loaded = True
        elif isinstance(self._prototype_catalog, (str, os.PathLike)):
            from .prototypes import PrototypeCatalog

            self._prototype_catalog = PrototypeCatalog(self._prototype_catalog)
        return self._prototype_catalog

    def cleanup(self) -> None:
        """Clean up internal state to free memory.

        Call this after processing each structure to prevent memory accumulation
        during long exploration runs. Clears trajectory data and internal structure
        references.
        """
        self._current_structure = None
        self._current_pyxtal = None
        self._trajectory_structures.clear()
        self._trajectory_metadata.clear()
        self._trajectory_info["total_frames"] = 0
        # Keep the TorchSim wrapper alive so batched relaxations can reuse the
        # same ORB/TorchSim bridge and CUDA allocator across stoichiometries.

    def _get_torchsim_model(self):
        """Return a cached TorchSim wrapper for the current calculator."""
        if self._torchsim_model is None:
            # Kept on the calculator too, so every GGen sharing one calculator
            # (e.g. a fresh explorer per scouted system) shares one wrapper.
            calculator = self.calculator
            model = getattr(calculator, "_ggen_torchsim_model", None)
            if model is None:
                model = build_orb_torchsim_model(calculator)
                try:
                    calculator._ggen_torchsim_model = model
                except AttributeError:
                    pass
            self._torchsim_model = model
        return self._torchsim_model

    def _get_relax_torchsim_model(self):
        """The TorchSim model relaxations step on.

        ``ORB_RELAX_MODEL`` when one is configured (shared through the
        calculator like the scoring wrapper), else the scoring model itself.
        """
        if self._relax_torchsim_model is None:
            self._relax_torchsim_model = (
                build_orb_relax_torchsim_model(self.calculator)
                or self._get_torchsim_model()
            )
        return self._relax_torchsim_model

    @property
    def relaxes_off_surface(self) -> bool:
        """Whether relaxations step on a model other than the one energies come from."""
        return self._get_relax_torchsim_model() is not self._get_torchsim_model()

    def _derive_rng(self, *key: Any) -> np.random.Generator:
        """Return an RNG for one sampling decision, keyed by ``key``.

        With a ``random_seed`` the stream depends only on the seed and the key
        (e.g. formula, space group, trial index), so results are reproducible
        regardless of the order or thread in which decisions are made, and
        distinct keys draw distinct structures. Without a seed it is fresh
        entropy.
        """
        if self.random_seed is None:
            return np.random.default_rng()
        words = [zlib.crc32(str(k).encode()) for k in key]
        return np.random.default_rng(
            np.random.SeedSequence([int(self.random_seed), *words])
        )

    # -------------------- Space-group utilities --------------------

    def get_compatible_space_groups(
        self, elements: List[str], counts: List[int]
    ) -> List[Dict[str, Any]]:
        """Get space groups compatible with a given stoichiometry.

        Note: Compatibility is based on the multiplicities / Wyckoff partitioning of `counts` only.
        Results are cached by counts tuple for significant speedup on repeated calls.

        Args:
            elements: List of element symbols (not used in the compatibility check).
            counts: List of stoichiometric coefficients.

        Returns:
            List of dictionaries containing compatible space-group info.
        """
        # Use cached function - convert counts to tuple for hashing
        cached_result = _get_compatible_space_groups_cached(tuple(counts))
        # Return as list (copy) to allow caller modification without affecting cache
        return list(cached_result)

    def select_random_space_group_with_symmetry_preference(
        self,
        compatible_groups: List[Dict[str, Any]],
        random_seed: Optional[int] = None,
        symmetry_bias: float = 0.0,
    ) -> int:
        """Select a random space group from compatible groups using empirical priors.

        Args:
            compatible_groups: List of compatible space group dictionaries.
            random_seed: Optional random seed for reproducibility.
            symmetry_bias: Controls preference for higher-symmetry crystal systems.
                0.0 = tempered empirical inorganic distribution (including monoclinic)
                1.0 = strong preference for high-symmetry systems
                Default: 0.0

        Returns:
            Selected space group number.
        """
        if not compatible_groups:
            raise ValueError("No compatible space groups provided")

        rng = np.random.default_rng(
            self.random_seed if random_seed is None else random_seed
        )
        return select_space_groups(
            compatible_groups, k=1, rng=rng, symmetry_bias=symmetry_bias
        )[0]

    # -------------------- Crystal quality & scoring utilities --------------------

    def _get_crystal_system_name(self, sg_number: int) -> str:
        """Get crystal system name from space group number."""
        if 1 <= sg_number <= 2:
            return "triclinic"
        elif 3 <= sg_number <= 15:
            return "monoclinic"
        elif 16 <= sg_number <= 74:
            return "orthorhombic"
        elif 75 <= sg_number <= 142:
            return "tetragonal"
        elif 143 <= sg_number <= 167:
            return "trigonal"
        elif 168 <= sg_number <= 194:
            return "hexagonal"
        elif 195 <= sg_number <= 230:
            return "cubic"
        return "unknown"

    def _is_structurally_valid(
        self,
        structure: Structure,
        min_distance: Optional[float] = None,
        min_volume_per_atom: float = 2.0,
        max_volume_per_atom: float = 100.0,
    ) -> Tuple[bool, str]:
        """Quick validity check before expensive energy evaluation.

        Args:
            structure: Structure to validate
            min_distance: Fixed minimum interatomic distance (Å), or None for
                species-aware radius bounds.
            min_volume_per_atom: Minimum volume per atom (Å³)
            max_volume_per_atom: Maximum volume per atom (Å³)

        Returns:
            Tuple of (is_valid, reason_if_invalid)
        """
        if len(structure) == 0:
            return False, "empty structure"

        # Check volume per atom
        vol_per_atom = structure.volume / len(structure)
        if vol_per_atom < min_volume_per_atom:
            return False, f"volume per atom too small: {vol_per_atom:.2f} Å³"
        if vol_per_atom > max_volume_per_atom:
            return False, f"volume per atom too large: {vol_per_atom:.2f} Å³"

        return check_structure_distances(structure, min_distance=min_distance)

    def _score_crystal(
        self,
        crystal: Candidate,
        energy: float,
        symmetry_weight: float = 0.1,
        wyckoff_weight: float = 0.01,
    ) -> Tuple[float, Dict[str, float]]:
        """Score a crystal considering both energy and symmetry.

        Lower scores are better.

        Args:
            crystal: Candidate structure
            energy: Calculated energy (eV)
            symmetry_weight: Weight for symmetry bonus (higher SG = lower score)
            wyckoff_weight: Penalty per unique Wyckoff site

        Returns:
            Tuple of (total_score, score_breakdown)
        """
        # Energy component (per atom so candidates with different Z are comparable)
        energy_score = energy
        energy_per_atom = energy / max(len(crystal.atoms), 1)

        # Symmetry bonus: higher SG number generally means higher symmetry
        sg_number = crystal.space_group_number
        symmetry_bonus = -sg_number * symmetry_weight

        # Wyckoff efficiency: fewer unique sites = more symmetric/simpler
        num_wyckoff_sites = crystal.num_wyckoff_sites
        wyckoff_penalty = num_wyckoff_sites * wyckoff_weight

        total_score = energy_per_atom + symmetry_bonus + wyckoff_penalty

        breakdown = {
            "energy": energy_score,
            "energy_per_atom": energy_per_atom,
            "symmetry_bonus": symmetry_bonus,
            "wyckoff_penalty": wyckoff_penalty,
            "total": total_score,
            "space_group": sg_number,
            "num_wyckoff_sites": num_wyckoff_sites,
        }

        return total_score, breakdown

    def _refine_to_higher_symmetry(
        self,
        structure: Structure,
        tolerance_steps: List[float] = None,
    ) -> Tuple[Structure, int, str]:
        """Attempt to find higher-symmetry description of structure.

        Tries increasingly loose tolerances to detect hidden symmetry.

        Args:
            structure: Structure to refine
            tolerance_steps: List of symprec values to try (default: [0.01, 0.05, 0.1, 0.2])

        Returns:
            Tuple of (refined_structure, detected_sg_number, detected_sg_symbol)
        """
        if tolerance_steps is None:
            tolerance_steps = [0.01, 0.05, 0.1, 0.2]

        best_structure = structure
        best_sg_number = 1
        best_sg_symbol = "P1"

        for symprec in tolerance_steps:
            try:
                spg = SpacegroupAnalyzer(structure, symprec=symprec)
                sg_number = spg.get_space_group_number()

                if sg_number > best_sg_number:
                    refined = spg.get_refined_structure()
                    best_structure = refined
                    best_sg_number = sg_number
                    best_sg_symbol = spg.get_space_group_symbol()
                    logger.debug(
                        "Found higher symmetry at symprec=%.3f: %s (#%d)",
                        symprec,
                        best_sg_symbol,
                        best_sg_number,
                    )
            except Exception as e:
                logger.debug(
                    "Symmetry refinement failed at symprec=%.3f: %s", symprec, e
                )
                continue

        return best_structure, best_sg_number, best_sg_symbol

    def _select_top_space_groups(
        self,
        compatible_groups: List[Dict[str, Any]],
        top_k: int = 5,
        symmetry_bias: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> List[int]:
        """Select up to ``top_k`` distinct compatible space groups using empirical priors.

        Args:
            compatible_groups: List of compatible space group dicts
            top_k: Number of space groups to return
            symmetry_bias: Controls selection strategy.
                0.0 = tempered empirical inorganic distribution (including monoclinic)
                1.0 = prioritize highest-symmetry space groups
                Default: 0.0
            rng: Generator used for sampling. Defaults to one seeded from
                ``random_seed``.

        Returns:
            List of space group numbers
        """
        if not compatible_groups:
            return []
        if rng is None:
            rng = np.random.default_rng(self.random_seed)
        return select_space_groups(
            compatible_groups, k=top_k, rng=rng, symmetry_bias=symmetry_bias
        )

    # -------------------- Trajectory management --------------------

    def _add_trajectory_frame(
        self,
        structure: Structure,
        frame_type: str,
        operation: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a frame to the trajectory using pymatgen structures."""
        if not self.enable_trajectory:
            return

        if len(structure) == 0:
            logger.warning("Skipping empty structure in trajectory frame.")
            return

        # Always get atoms first so we can collect cell/composition even if energy fails
        atoms = _atoms_from_structure(structure)

        # Calculate energy if possible
        energy = None
        try:
            atoms.calc = self.calculator
            energy = atoms.get_potential_energy()
        except Exception as e:
            logger.debug("Energy evaluation failed in trajectory frame: %s", e)

        # Store the structure snapshot
        self._trajectory_structures.append(structure.copy())

        # Space-group analysis
        sg_meta: Optional[Dict[str, Any]] = None
        try:
            spg_analyzer = SpacegroupAnalyzer(structure, symprec=SYMPREC)
            sg_meta = {
                "number": spg_analyzer.get_space_group_number(),
                "symbol": spg_analyzer.get_space_group_symbol(),
                "crystal_system": spg_analyzer.get_crystal_system(),
            }
        except Exception as e:
            logger.debug("Space-group analysis failed for trajectory frame: %s", e)
            sg_meta = None

        cell = atoms.cell
        frame_metadata = {
            "frame_index": len(self._trajectory_structures) - 1,
            "timestamp": datetime.now().isoformat(),
            "frame_type": frame_type,
            "operation": operation,
            "parameters": parameters or {},
            "energy": energy,
            "composition": atoms.get_chemical_formula(),
            "num_sites": len(atoms),
            "space_group": sg_meta,
            "lattice": {
                "a": float(cell.lengths()[0]),
                "b": float(cell.lengths()[1]),
                "c": float(cell.lengths()[2]),
                "alpha": float(cell.angles()[0]),
                "beta": float(cell.angles()[1]),
                "gamma": float(cell.angles()[2]),
                "volume": float(cell.volume),
            },
            "metadata": metadata or {},
        }

        self._trajectory_metadata.append(frame_metadata)
        self._trajectory_info["total_frames"] = len(self._trajectory_structures)

    def get_trajectory(self) -> List[Dict[str, Any]]:
        """Return trajectory frames as list[dict] with attached Structure objects."""
        return [
            {"structure": s, **m}
            for s, m in zip(self._trajectory_structures, self._trajectory_metadata)
        ]

    def get_trajectory_structures(self) -> List[Structure]:
        return [s.copy() for s in self._trajectory_structures]

    def get_trajectory_metadata(self) -> Dict[str, Any]:
        return dict(self._trajectory_info)

    def clear_trajectory(self) -> None:
        self._trajectory_structures.clear()
        self._trajectory_metadata.clear()
        self._trajectory_info["total_frames"] = 0

    def export_trajectory(self, filename: Optional[str] = None) -> str:
        """Export trajectory as a standard ASE .traj file for use in other tools.

        The .traj format is widely supported by ASE and other computational chemistry tools.
        Each frame includes atomic positions, cell vectors, and metadata.

        Args:
            filename: Output filename. If None, auto-generates with timestamp.

        Returns:
            The filename of the created .traj file.

        Raises:
            ValueError: If no trajectory data is available to export.
        """
        from ase.io import write

        if not self._trajectory_structures:
            raise ValueError("No trajectory data available to export")

        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"crystal_trajectory_{ts}.traj"

        # Convert structures to ASE atoms objects
        atoms_list = _structures_to_atoms_list(self._trajectory_structures)

        # Add metadata to each atoms object
        for i, (atoms, meta) in enumerate(zip(atoms_list, self._trajectory_metadata)):
            # Add frame metadata as info
            atoms.info.update(
                {
                    "frame_index": meta.get("frame_index", i),
                    "frame_type": meta.get("frame_type", "unknown"),
                    "operation": meta.get("operation", "unknown"),
                    "timestamp": meta.get("timestamp", ""),
                    "energy": meta.get("energy"),
                    "composition": meta.get("composition", ""),
                    "num_sites": meta.get("num_sites", len(atoms)),
                }
            )

            # Add space group info if available
            if meta.get("space_group"):
                atoms.info["space_group"] = meta["space_group"]

            # Add lattice parameters if available
            if meta.get("lattice"):
                atoms.info["lattice"] = meta["lattice"]

            # Add any additional metadata
            if meta.get("metadata"):
                atoms.info["metadata"] = meta["metadata"]

        # Write to .traj file using ASE's Trajectory class
        from ase.io.trajectory import Trajectory

        with Trajectory(filename, "w") as traj:
            for atoms in atoms_list:
                traj.write(atoms)

        return filename

    # -------------------- Geometry optimization --------------------

    def optimize_geometry(
        self,
        max_steps: int = 400,
        fmax: float = 0.01,
        relax_cell: bool = True,
        trajectory_interval: int = 5,
        preserve_symmetry: bool = False,
        symmetry_symprec: float = 0.01,
        show_progress: bool = False,
        progress_desc: str = "Relaxing",
    ) -> Tuple[Structure, float, int]:
        """Optimize geometry using ASE LBFGS with optional variable cell.

        When preserve_symmetry=True, uses a two-stage approach:
        1. Symmetry-constrained relaxation with FixSymmetry constraint
        2. Unconstrained fine-tuning to allow true symmetry-breaking instabilities

        Args:
            max_steps: Maximum optimization steps (used for both stages if preserve_symmetry).
            fmax: Force convergence criterion (eV/Å).
            relax_cell: Whether to allow cell shape/volume changes.
            trajectory_interval: Steps between trajectory snapshots.
            preserve_symmetry: If True, use two-stage symmetry-preserving relaxation.
                Stage 1 applies FixSymmetry constraint to keep atoms on Wyckoff positions.
                Stage 2 does unconstrained fine-tuning with conservative settings.
            symmetry_symprec: Tolerance for symmetry detection when preserve_symmetry
                is True. Smaller values are stricter. Default: 0.01 Å.
            show_progress: If True, show a tqdm progress bar during optimization.
            progress_desc: Description for the progress bar (e.g. formula name).

        Returns:
            (optimized_structure, final_energy_eV, total_steps)
        """
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )

        mem_trace = os.environ.get("GGEN_MEM_TRACE", "0") == "1"
        rss_opt_start = rss_mb() if mem_trace else None
        if mem_trace:
            logger.info(
                "[mem] optimize start: n_atoms=%d RSS=%.0f MiB",
                len(self._current_structure),
                rss_opt_start,
            )

        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=self._current_structure,
                frame_type="optimization_start",
                operation="optimize_geometry",
                parameters={
                    "max_steps": max_steps,
                    "fmax": fmax,
                    "relax_cell": relax_cell,
                    "preserve_symmetry": preserve_symmetry,
                },
                metadata={"step": 0},
            )

        atoms = _atoms_from_structure(self._current_structure)
        atoms.calc = self.calculator

        # Apply symmetry constraint if requested
        if preserve_symmetry:
            try:
                # Suppress FixSymmetry adjust_cell warning
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="FixSymmetry adjust_cell may be ill behaved",
                        category=UserWarning,
                    )
                    sym_constraint = FixSymmetry(
                        atoms,
                        symprec=symmetry_symprec,
                        adjust_positions=True,
                        adjust_cell=True,
                    )
                atoms.set_constraint(sym_constraint)
                logger.info(
                    "Symmetry constraint applied (symprec=%.4f) - forces will be projected "
                    "onto symmetry-allowed subspace",
                    symmetry_symprec,
                )
            except Exception as e:
                logger.warning(
                    "Failed to apply symmetry constraint: %s. Proceeding without.", e
                )

        dyn_target = FrechetCellFilter(atoms) if relax_cell else atoms

        # Create progress bar if requested
        pbar = None
        if show_progress:
            pbar = tqdm(
                total=max_steps,
                desc=progress_desc,
                unit="step",
                leave=False,
            )

        class ProgressLBFGS(LBFGS):
            def __init__(
                self,
                atoms,
                ggen: Optional[GGen] = None,
                trajectory_interval: int = 0,
                progress_bar: Optional[tqdm] = None,
                **kwargs,
            ):
                super().__init__(atoms, **kwargs)
                self._ggen = ggen
                self._trajectory_interval = trajectory_interval
                self._progress_bar = progress_bar
                self.step_count = 0

            def step(self, f=None):
                result = super().step(f)
                self.step_count += 1

                # Update progress bar
                if self._progress_bar is not None:
                    self._progress_bar.update(1)

                # Record trajectory frame
                if (
                    self._ggen is not None
                    and self._trajectory_interval > 0
                    and self.step_count % self._trajectory_interval == 0
                ):
                    # FrechetCellFilter has .atoms
                    a = self.atoms.atoms if hasattr(self.atoms, "atoms") else self.atoms
                    structure = _atoms_to_structure_wrapped(a)
                    self._ggen._add_trajectory_frame(
                        structure=structure,
                        frame_type="optimization_step",
                        operation="optimize_geometry",
                        metadata={"step": self.step_count},
                    )
                return result

        optimizer = ProgressLBFGS(
            dyn_target,
            ggen=self if self.enable_trajectory else None,
            trajectory_interval=trajectory_interval if self.enable_trajectory else 0,
            progress_bar=pbar,
            maxstep=0.2,
            logfile=None,
        )

        try:
            # Suppress FixSymmetry adjust_cell warning during optimization
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="FixSymmetry adjust_cell may be ill behaved",
                    category=UserWarning,
                )
                optimizer.run(fmax=fmax, steps=max_steps)
            if pbar is not None:
                pbar.close()
            final_energy = atoms.get_potential_energy()
            num_steps = optimizer.get_number_of_steps()

            if self.enable_trajectory:
                final_struct = _atoms_to_structure_wrapped(atoms)
                self._add_trajectory_frame(
                    structure=final_struct,
                    frame_type=(
                        "optimization_end" if not preserve_symmetry else "stage1_end"
                    ),
                    operation="optimize_geometry",
                    parameters={
                        "max_steps": max_steps,
                        "fmax": fmax,
                        "relax_cell": relax_cell,
                        "steps_completed": num_steps,
                    },
                    metadata={"step": num_steps, "converged": True},
                )

            optimized_structure = _atoms_to_structure_wrapped(atoms)
            self.set_structure(optimized_structure, add_to_trajectory=False)

            # Stage 2: unconstrained fine-tuning after symmetry-constrained relaxation
            if preserve_symmetry:
                logger.info(
                    "Stage 1 complete: %d steps, E=%.4f eV", num_steps, final_energy
                )

                # Get symmetry after stage 1 for comparison
                spg1 = SpacegroupAnalyzer(optimized_structure, symprec=SYMPREC)
                sg1 = spg1.get_space_group_number()
                logger.info(
                    "Stage 1 symmetry: SG=%d (%s)", sg1, spg1.get_space_group_symbol()
                )

                logger.info("Stage 2: Unconstrained fine-tuning...")

                # Fresh atoms without symmetry constraint
                atoms2 = _atoms_from_structure(optimized_structure)
                atoms2.calc = self.calculator
                dyn_target2 = FrechetCellFilter(atoms2) if relax_cell else atoms2

                # Create progress bar for stage 2 if requested
                pbar2 = None
                if show_progress:
                    pbar2 = tqdm(
                        total=max_steps,
                        desc=f"{progress_desc} (stage 2)",
                        unit="step",
                        leave=False,
                    )

                # Conservative optimizer settings to avoid escaping high-symmetry basin
                optimizer2 = ProgressLBFGS(
                    dyn_target2,
                    progress_bar=pbar2,
                    maxstep=0.05,
                    logfile=None,
                )

                try:
                    optimizer2.run(fmax=fmax, steps=max_steps)
                    if pbar2 is not None:
                        pbar2.close()
                    final_energy = atoms2.get_potential_energy()
                    steps2 = optimizer2.get_number_of_steps()
                    num_steps += steps2

                    optimized_structure = _atoms_to_structure_wrapped(atoms2)
                    self.set_structure(optimized_structure, add_to_trajectory=False)

                    # Check if symmetry was lost
                    spg2 = SpacegroupAnalyzer(optimized_structure, symprec=SYMPREC)
                    sg2 = spg2.get_space_group_number()

                    if sg2 < sg1:
                        logger.info(
                            "Stage 2: Symmetry reduced %d -> %d (true instability), "
                            "%d steps, E=%.4f eV",
                            sg1,
                            sg2,
                            steps2,
                            final_energy,
                        )
                    else:
                        logger.info(
                            "Stage 2 complete: %d steps, E=%.4f eV, symmetry preserved SG=%d",
                            steps2,
                            final_energy,
                            sg2,
                        )

                    if self.enable_trajectory:
                        self._add_trajectory_frame(
                            structure=optimized_structure,
                            frame_type="optimization_end",
                            operation="optimize_geometry",
                            parameters={
                                "stage2_steps": steps2,
                                "stage2_fmax": fmax,
                            },
                            metadata={"stage": 2, "converged": True},
                        )

                except Exception as e:
                    if pbar2 is not None:
                        pbar2.close()
                    logger.warning("Stage 2 failed: %s. Using stage 1 result.", e)

            if mem_trace and rss_opt_start is not None:
                rss_opt_end = rss_mb()
                logger.info(
                    "[mem] optimize end: RSS %.0f -> %.0f MiB (delta %+0.f)",
                    rss_opt_start,
                    rss_opt_end,
                    rss_opt_end - rss_opt_start,
                )
            return optimized_structure, float(final_energy), int(num_steps)

        except Exception as e:
            if pbar is not None:
                pbar.close()
            logger.error("Geometry optimization failed: %s", e)
            try:
                original_energy = float(atoms.get_potential_energy())
            except Exception:
                original_energy = float("nan")

            if self.enable_trajectory:
                fallback_struct = _atoms_to_structure_wrapped(atoms)
                self._add_trajectory_frame(
                    structure=fallback_struct,
                    frame_type="optimization_failed",
                    operation="optimize_geometry",
                    parameters={
                        "max_steps": max_steps,
                        "fmax": fmax,
                        "relax_cell": relax_cell,
                    },
                    metadata={"error": str(e), "converged": False},
                )
            if mem_trace and rss_opt_start is not None:
                rss_opt_end = rss_mb()
                logger.info(
                    "[mem] optimize failed end: RSS %.0f -> %.0f MiB (delta %+0.f)",
                    rss_opt_start,
                    rss_opt_end,
                    rss_opt_end - rss_opt_start,
                )
            return self._current_structure, original_energy, 0

    # -------------------- Batched relaxation (torch-sim) --------------------

    @staticmethod
    def _resolve_torchsim_optimizer(optimization_optimizer: str):
        """Resolve a torch-sim optimizer name to the enum value."""
        if not isinstance(optimization_optimizer, str):
            raise ValueError("optimization_optimizer must be a string")

        normalized = optimization_optimizer.strip().lower()
        if not normalized:
            raise ValueError("optimization_optimizer cannot be empty")

        if not hasattr(ts.Optimizer, normalized):
            available = sorted(
                name for name in dir(ts.Optimizer) if not name.startswith("_")
            )
            raise ValueError(
                f"Unsupported relaxation optimizer '{optimization_optimizer}'. "
                f"Available torch-sim optimizers: {', '.join(available)}"
            )

        return getattr(ts.Optimizer, normalized)

    def relax_stream(
        self,
        groups: Iterable[Sequence[Any]],
        max_steps: int = 400,
        fmax: float = 0.02,
        optimization_optimizer: str = "fire",
        batch_atoms: Optional[int] = None,
        on_surface: bool = False,
        stop: Callable[[], bool] = lambda: False,
    ) -> Iterator[Tuple[int, List[Tuple[Structure, float, int, float]]]]:
        """Relax groups of ASE structures through one GPU batch that never drains.

        ``groups`` is pulled lazily, one group (say, a formula's candidates) at
        a time, whenever the batch has room for more atoms. A generator may
        yield None to say nothing is ready yet: the batch carries on with what
        it has and asks again at the next swap, so the GPU starts on the first
        group and is topped up as the CPU proposes more. Converged structures
        are swapped out for waiting ones every few steps, so the batch stays
        near ``batch_atoms`` atoms until the groups run out. Each group is
        yielded as ``(group_index, results)`` as soon as all of its structures
        are done, in completion order, with one ``(structure, energy, steps,
        fmax)`` per input structure; a group counts from the first group
        pulled, None answers excluded.

        Steps run on the relaxer (``ORB_RELAX_MODEL``, typically a direct-force
        model) and the final geometries are re-scored on the calculator's
        model, so energies and ``fmax`` are always on the energy surface the
        rest of ggen and the structure database use. ``on_surface`` relaxes on
        the calculator's model itself: the polish each formula's winner gets.

        A CUDA out-of-memory error halves the atom budget, puts the in-flight
        structures back in the queue, and carries on; the smaller budget is
        kept for later streams. ``stop`` is polled between swaps: once it
        returns True no further group is pulled and whatever is on the GPU is
        reported as it stands at the next swap (``fmax`` says how far from
        converged it is).

        Raises:
            ValueError: A structure has more atoms than the budget.
            Whatever torch-sim raises otherwise; callers decide how to fall back.
        """
        from torch_sim.optimizers import OPTIM_REGISTRY

        scorer = self._get_torchsim_model()
        model = scorer if on_surface else self._get_relax_torchsim_model()
        rescore = model is not scorer
        device, dtype = model.device, model.dtype
        init_fn, step_fn = OPTIM_REGISTRY[
            self._resolve_torchsim_optimizer(optimization_optimizer)
        ]
        # The cell counts too: on atomic forces alone a relaxation stops with
        # the cell still strained (crystaldb.relaxation's RECIPE "+cell").
        converged_fn = ts.generate_force_convergence_fn(
            force_tol=fmax, include_cell_forces=True
        )
        steps_between_swaps = 5
        max_iterations = max(1, max_steps // steps_between_swaps)
        if batch_atoms is None:
            if torch.cuda.is_available():
                total_mib = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
                budget = max(_MIN_RELAX_BATCH_ATOMS, int(0.75 * total_mib / 4.0))
            else:
                budget = 1000
        else:
            budget = int(batch_atoms)
        if budget <= 0:
            raise ValueError("batch_atoms must be a positive atom budget")
        if self._relax_batch_atoms_cap:
            budget = min(budget, self._relax_batch_atoms_cap)

        # Bookkeeping by stream index: which group a structure belongs to and
        # its place in it (a structure re-queued after an out-of-memory error
        # gets a new index but keeps its place).
        owners: List[int] = []
        places: List[int] = []
        expected: Dict[int, int] = {}
        finished: Dict[int, List[Tuple[int, int, int, Any]]] = {}
        empty: List[int] = []
        queue: Deque[Tuple[int, Any]] = deque()  # initialized, waiting for room
        batch = _GpuBatch()
        source = iter(groups)
        exhausted = False

        def enqueue(group: int, atoms_list: Sequence[Any]) -> None:
            """Initialize a group's structures (one forward pass per chunk) and queue them."""
            expected[group] = len(atoms_list)
            if not atoms_list:
                empty.append(group)
                return
            largest = max(len(atoms) for atoms in atoms_list)
            if largest > budget:
                raise ValueError(
                    f"A {largest}-atom structure exceeds the {budget}-atom GPU budget"
                )
            place = 0
            chunk: List[Any] = []
            for atoms in [*atoms_list, None]:
                if chunk and (
                    atoms is None or sum(map(len, chunk)) + len(atoms) > budget
                ):
                    state = _atoms_to_torchsim_state_with_charge_spin(
                        chunk, device, dtype
                    )
                    initial = init_fn(
                        state=state, model=model, cell_filter=ts.CellFilter.frechet
                    )
                    _drop_model_extras(initial)
                    for single in initial.split():
                        queue.append((len(owners), single))
                        owners.append(group)
                        places.append(place)
                        place += 1
                    chunk = []
                if atoms is not None:
                    chunk.append(atoms)

        def refill() -> None:
            """Top the batch up to the budget from the queue, then from the source.

            The source is asked for more only while there is room. It may
            answer None, meaning nothing is ready yet: the batch then goes on
            with what it has, or, when it is empty, asks again.
            """
            nonlocal exhausted
            adding: List[Tuple[int, Any]] = []
            atoms = batch.atoms
            while True:
                if queue and atoms + queue[0][1].n_atoms <= budget:
                    item = queue.popleft()
                    atoms += item[1].n_atoms
                    adding.append(item)
                elif queue or exhausted or stop():
                    break
                else:
                    try:
                        group_atoms = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    if group_atoms is None:
                        if batch.indices or adding:
                            break
                        continue
                    enqueue(len(expected), group_atoms)
            batch.add(adding)

        # Atoms scored at once; halved when the scorer runs out of GPU memory
        score_budget = budget

        def results_for(group: int) -> List[Tuple[Structure, float, int, float]]:
            nonlocal score_budget
            done = sorted(finished.pop(group), key=lambda item: item[1])
            results: List[Tuple[Structure, float, int, float]] = []
            position = 0
            while position < len(done):
                # Score in chunks the budget allows, as the scorer may need the
                # autograd graph of a conservative model
                chunk: List[Any] = []
                start = position
                while position < len(done) and (
                    not chunk
                    or sum(single.n_atoms for single in chunk)
                    + done[position][3].n_atoms
                    <= min(budget, score_budget)
                ):
                    chunk.append(done[position][3])
                    position += 1
                scored = ts.concatenate_states(chunk)
                if rescore:
                    try:
                        output = scorer(scored)
                    except Exception as e:
                        # The scorer shares the GPU with the relaxing batch and
                        # can need several times the relaxer's memory per atom.
                        # Score fewer structures at a time rather than lose
                        # every relaxation already done.
                        out_of_memory = isinstance(
                            e, torch.cuda.OutOfMemoryError
                        ) or "out of memory" in str(e).lower()
                        if not out_of_memory or len(chunk) == 1:
                            raise
                        del scored
                        gc.collect()
                        torch.cuda.empty_cache()
                        score_budget = max(
                            1, sum(single.n_atoms for single in chunk) // 2
                        )
                        logger.warning(
                            "Scoring ran out of GPU memory; continuing with "
                            "%d atoms at a time",
                            score_budget,
                        )
                        position = start
                        continue
                    energy = output.get("energy")
                    if energy is None:
                        # ORB's conservative head reports its energy as "free_energy"
                        energy = output["free_energy"]
                    forces = output["forces"]
                else:
                    energy, forces = scored.energy, scored.forces
                per_system_fmax = torch.zeros(
                    scored.n_systems, device=scored.device, dtype=forces.dtype
                ).scatter_reduce(
                    0, scored.system_idx, forces.norm(dim=1), reduce="amax"
                )
                cell_forces = getattr(scored, "cell_forces", None)
                if cell_forces is not None:
                    # The relaxer's cell forces: whether the cell converged.
                    per_system_fmax = torch.maximum(
                        per_system_fmax,
                        cell_forces.norm(dim=2).max(dim=1).values.to(per_system_fmax.dtype),
                    )
                energies = energy.detach().cpu().numpy()
                fmaxes = per_system_fmax.detach().cpu().numpy()
                for i, atoms in enumerate(scored.to_atoms()):
                    iterations = done[len(results)][2]
                    results.append(
                        (
                            _atoms_to_structure_wrapped(atoms),
                            float(energies[i]),
                            int(iterations * steps_between_swaps),
                            float(fmaxes[i]),
                        )
                    )
            return results

        logger.debug(
            "Relaxing on %s with a %d-atom batch (%s re-scored on %s)",
            getattr(model, "orb_model_name", type(model).__name__),
            budget,
            "geometries" if rescore else "not",
            getattr(self.calculator, "orb_model_name", "the calculator"),
        )
        while True:
            refill()
            while empty:
                yield empty.pop(0), []
            if batch.state is None:
                if exhausted or stop():
                    break
                continue  # nothing ready yet; the source paces the retries
            try:
                for _ in range(steps_between_swaps):
                    batch.state = step_fn(state=batch.state, model=model)
                    _drop_model_extras(batch.state)
            except Exception as e:
                out_of_memory = isinstance(
                    e, torch.cuda.OutOfMemoryError
                ) or "out of memory" in str(e).lower()
                if not out_of_memory or budget <= _MIN_RELAX_BATCH_ATOMS:
                    raise
                gc.collect()
                torch.cuda.empty_cache()
                budget = max(_MIN_RELAX_BATCH_ATOMS, budget // 2)
                self._relax_batch_atoms_cap = budget
                logger.warning(
                    "Relaxation ran out of GPU memory; continuing with a "
                    "%d-atom batch",
                    budget,
                )
                # Back to the front of the queue, under new indices, keeping
                # each structure's place in its group
                taken = batch.pop(torch.ones(len(batch.indices), dtype=torch.bool))
                for index, _, single in reversed(taken):
                    owners.append(owners[index])
                    places.append(places[index])
                    queue.appendleft((len(owners) - 1, single))
                continue
            for position in range(len(batch.iterations)):
                batch.iterations[position] += 1
            converged = converged_fn(batch.state, None).cpu()
            converged |= torch.tensor(
                [iterations >= max_iterations for iterations in batch.iterations]
            )
            if stop():
                converged[:] = True
            for index, iterations, single in batch.pop(converged):
                finished.setdefault(owners[index], []).append(
                    (index, places[index], iterations, single)
                )
            for group in [g for g in finished if len(finished[g]) == expected[g]]:
                yield group, results_for(group)

    def relax_atoms(
        self,
        atoms_list: List[Any],
        max_steps: int = 400,
        fmax: float = 0.02,
        optimization_optimizer: str = "fire",
        batch_atoms: Optional[int] = None,
        on_surface: bool = False,
    ) -> List[Tuple[Structure, float, int, float]]:
        """Relax ASE structures on the GPU, in input order.

        One group through :meth:`relax_stream`; see there for what the
        results mean. ``batch_atoms`` is the atom budget held on the GPU at
        once (None puts the whole list in one batch).
        """
        if not atoms_list:
            return []
        for _, results in self.relax_stream(
            [atoms_list],
            max_steps=max_steps,
            fmax=fmax,
            optimization_optimizer=optimization_optimizer,
            batch_atoms=batch_atoms or sum(len(atoms) for atoms in atoms_list),
            on_surface=on_surface,
        ):
            return results
        return []

    def _relax_candidates_batched(
        self,
        candidates: List[Candidate],
        max_steps: int = 400,
        fmax: float = 0.02,
        show_progress: bool = False,
        optimization_optimizer: str = "fire",
    ) -> List[Tuple[Structure, float, int, float]]:
        """Relax one batch of candidates with torch-sim, falling back to ASE.

        Args:
            candidates: Candidates to relax.
            max_steps: Maximum optimization steps per structure.
            fmax: Force convergence criterion (eV/Å).
            show_progress: Whether to show progress bar.

        Returns:
            List of (relaxed_structure, final_energy, steps, final_fmax) tuples.
        """
        if not candidates:
            return []

        mem_trace = os.environ.get("GGEN_MEM_TRACE", "0") == "1"
        rss_start = rss_mb()
        log_mem = logger.info if mem_trace else logger.debug
        log_mem(
            "[mem] batched relax start: %d candidates RSS=%.0f MiB",
            len(candidates),
            rss_start,
        )

        try:
            results = self.relax_atoms(
                [c.to_ase() for c in candidates],
                max_steps=max_steps,
                fmax=fmax,
                optimization_optimizer=optimization_optimizer,
            )
            for i, (_, _, _, final_fmax) in enumerate(results):
                if final_fmax > fmax:
                    # In batched mode we don't know exact steps or why it stopped
                    msg = f"Trial {i + 1}/{len(results)} did not converge (batched): fmax={final_fmax:.4f}"
                    if show_progress:
                        tqdm.write(msg)
                    else:
                        logger.info(msg)
            return results

        except Exception as e:
            logger.error(
                "Batched relaxation failed: %s. Falling back to sequential.", e
            )
            if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(
                e
            ).lower():
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # Fall back to sequential relaxation
            return self._relax_candidates_sequential(
                candidates, max_steps, fmax, show_progress
            )
        finally:
            # Drop task-local Python objects, but keep compile caches and the
            # CUDA allocator warm across batches: resetting Dynamo/Inductor here
            # would force recompilation on the next batch. If OOMs persist,
            # prefer targeted recovery on error or periodic worker recycling.
            gc.collect()
            log_mem(
                "[mem] batched relax cleanup: RSS %.0f -> %.0f MiB",
                rss_start,
                rss_mb(),
            )

    def _relax_candidates_sequential(
        self,
        candidates: List[Candidate],
        max_steps: int = 400,
        fmax: float = 0.02,
        show_progress: bool = False,
        preserve_symmetry: bool = False,
        symmetry_symprec: float = 0.01,
    ) -> List[Tuple[Structure, float, int, float]]:
        """Relax candidates sequentially (fallback when torch-sim unavailable).

        When preserve_symmetry=True, uses a two-stage approach:
        1. Symmetry-constrained relaxation with FixSymmetry to keep Wyckoff positions
        2. Unconstrained fine-tuning to check if structure is truly stable in that
           symmetry (uses conservative maxstep to avoid escaping high-symmetry basin)

        Args:
            candidates: List of PyXtal crystal objects to relax.
            max_steps: Maximum optimization steps per structure (per stage if
                preserve_symmetry=True).
            fmax: Force convergence criterion (eV/Å).
            show_progress: Whether to show progress bar.
            preserve_symmetry: If True, use two-stage symmetry-preserving relaxation.
            symmetry_symprec: Tolerance for symmetry detection when
                preserve_symmetry=True. Default: 0.01 Å.

        Returns:
            List of (relaxed_structure, final_energy, steps, final_fmax) tuples.

            Note: We return final_fmax from relaxation rather than recomputing it later
            because the pymatgen<->ASE round-trip conversion can introduce numerical
            differences. In some cases we observed fmax changing from <0.01 to >0.02
            after structure format conversion, likely due to coordinate wrapping and
            floating-point precision differences affecting force calculations near
            shallow energy minima.
        """
        results = []

        desc = "Relaxing (symmetry)" if preserve_symmetry else "Relaxing candidates"
        pbar = None
        if show_progress:
            pbar = tqdm(candidates, desc=desc, unit="struct", leave=False)
            iterator = enumerate(pbar)
        else:
            iterator = enumerate(candidates)

        for trial_idx, c in iterator:
            try:
                atoms = c.to_ase()
                atoms.calc = self.calculator
                total_steps = 0

                if preserve_symmetry:
                    # Stage 1: Symmetry-constrained relaxation
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore",
                                message="FixSymmetry adjust_cell may be ill behaved",
                                category=UserWarning,
                            )
                            sym_constraint = FixSymmetry(
                                atoms,
                                symprec=symmetry_symprec,
                                adjust_positions=True,
                                adjust_cell=True,
                            )
                        atoms.set_constraint(sym_constraint)
                    except Exception as e:
                        logger.warning(
                            "Failed to apply symmetry constraint: %s. "
                            "Proceeding without.",
                            e,
                        )

                    filtered = FrechetCellFilter(atoms)
                    opt = LBFGS(filtered, logfile=None, maxstep=0.2)
                    opt.run(fmax=fmax, steps=max_steps)
                    total_steps += opt.nsteps

                    # Stage 2: Unconstrained fine-tuning to check true stability
                    # Use conservative maxstep to avoid escaping high-symmetry basin
                    stage1_structure = _atoms_to_structure_wrapped(atoms)
                    atoms2 = _atoms_from_structure(stage1_structure)
                    atoms2.calc = self.calculator

                    filtered2 = FrechetCellFilter(atoms2)
                    opt2 = LBFGS(filtered2, logfile=None, maxstep=0.05)
                    opt2.run(fmax=fmax, steps=max_steps)
                    stage2_steps = opt2.nsteps
                    total_steps += stage2_steps

                    structure = _atoms_to_structure_wrapped(atoms2)
                    energy = float(atoms2.get_potential_energy())
                    # Compute fmax on filtered system (includes cell stress) to match optimizer
                    final_fmax = compute_fmax(filtered2.get_forces())

                    # Log if didn't converge
                    if final_fmax > fmax:
                        # Determine reason: hit max steps or optimizer stalled
                        hit_max = (opt.nsteps >= max_steps) or (
                            stage2_steps >= max_steps
                        )
                        reason = "reached max steps" if hit_max else "optimizer stalled"
                        msg = f"Trial {trial_idx + 1}/{len(candidates)} did not converge ({reason}): fmax={final_fmax:.4f} after {total_steps} steps"
                        if pbar is not None:
                            tqdm.write(msg)
                        else:
                            logger.info(msg)
                else:
                    # Standard unconstrained relaxation
                    filtered = FrechetCellFilter(atoms)
                    opt = LBFGS(filtered, logfile=None, maxstep=0.2)
                    opt.run(fmax=fmax, steps=max_steps)

                    structure = _atoms_to_structure_wrapped(atoms)
                    energy = float(atoms.get_potential_energy())
                    total_steps = opt.nsteps
                    # Compute fmax on filtered system (includes cell stress) to match optimizer
                    final_fmax = compute_fmax(filtered.get_forces())

                    # Log if didn't converge
                    if final_fmax > fmax:
                        # Determine reason: hit max steps or optimizer stalled
                        reason = (
                            "reached max steps"
                            if opt.nsteps >= max_steps
                            else "optimizer stalled"
                        )
                        msg = f"Trial {trial_idx + 1}/{len(candidates)} did not converge ({reason}): fmax={final_fmax:.4f} after {total_steps} steps"
                        if pbar is not None:
                            tqdm.write(msg)
                        else:
                            logger.info(msg)

                results.append((structure, energy, total_steps, final_fmax))

            except Exception as e:
                logger.warning("Sequential relaxation failed for candidate: %s", e)
                # Return unrelaxed with high energy and high fmax
                try:
                    structure = c.to_pymatgen()
                    atoms = c.to_ase()
                    atoms.calc = self.calculator
                    energy = float(atoms.get_potential_energy())
                    # Compute fmax on unrelaxed structure
                    filtered = FrechetCellFilter(atoms)
                    final_fmax = compute_fmax(filtered.get_forces())
                    results.append((structure, energy, 0, final_fmax))
                except Exception:
                    pass

        if pbar is not None:
            pbar.close()

        return results

    def _relax_candidates(
        self,
        candidates: List[Candidate],
        max_steps: int = 200,
        fmax: float = 0.02,
        show_progress: bool = False,
        preserve_symmetry: bool = False,
        optimization_optimizer: str = "fire",
    ) -> List[Tuple[Structure, float, int, float]]:
        """Relax multiple candidates using torch-sim or sequential ASE.

        Uses torch-sim's batched GPU optimization for significant speedup.
        Falls back to sequential relaxation if batched fails or if
        preserve_symmetry=True (torch-sim doesn't support symmetry constraints).

        Args:
            candidates: List of PyXtal crystal objects to relax.
            max_steps: Maximum optimization steps per structure.
            fmax: Force convergence criterion (eV/Å).
            show_progress: Whether to show progress bar.
            preserve_symmetry: If True, use sequential ASE relaxation with
                FixSymmetry constraint to preserve Wyckoff positions. This is
                slower than batched torch-sim but maintains crystallographic
                symmetry during optimization. Default: False.
            optimization_optimizer: Optimizer for torch-sim batched relaxation.
                Ignored when preserve_symmetry=True. Default: "fire".

        Returns:
            List of (relaxed_structure, final_energy, steps, final_fmax) tuples.

            Note: Batched path takes ``final_fmax`` from torch-sim's last-step
            forces. Sequential path computes it on ASE atoms before the
            pymatgen conversion to avoid round-trip numerical drift.
        """
        if preserve_symmetry:
            # torch-sim doesn't support symmetry constraints, use sequential ASE
            return self._relax_candidates_sequential(
                candidates, max_steps, fmax, show_progress, preserve_symmetry=True
            )
        return self._relax_candidates_batched(
            candidates,
            max_steps=max_steps,
            fmax=fmax,
            show_progress=show_progress,
            optimization_optimizer=optimization_optimizer,
        )

    # -------------------- Crystal generation --------------------

    def generate_crystal(
        self,
        formula: str,
        space_group: Optional[int] = None,
        num_trials: int = 10,
        optimize_geometry: bool = False,
        # Enhanced generation parameters
        multi_spacegroup: bool = True,
        top_k_spacegroups: Optional[int] = None,
        symmetry_weight: float = 0.01,
        symmetry_bias: float = 0.0,
        crystal_systems: Optional[List[str]] = None,
        refine_symmetry: bool = True,
        min_distance_filter: Optional[float] = None,
        volume_bounds: Tuple[float, float] = (2.0, 100.0),
        preserve_symmetry: bool = False,
        multi_z: Optional[bool] = None,
        max_atoms: int = 24,
        use_prototypes: bool = False,
        max_prototype_candidates: Optional[int] = None,
        # Iterative refinement parameters
        max_iterations: int = 1,
        convergence_threshold: float = 0.01,
        # Optimization parameters
        optimization_max_steps: int = 400,
        optimization_fmax: float = 0.01,
        optimization_optimizer: str = "fire",
        trajectory_interval: int = 5,
        # Progress display
        show_progress: bool = False,
        serialize_output: bool = True,
    ) -> Dict[str, Any]:
        """Generate a crystal structure using PyXtal with enhanced stability and symmetry.

        This method implements an improved generation workflow:
        1. Multi-space-group exploration (tries multiple compatible space groups)
        2. Pre-filtering of invalid structures before expensive energy evaluation
        3. Combined scoring considering both energy and symmetry
        4. Optional post-relaxation symmetry refinement
        5. Optional iterative refinement (when max_iterations > 1)

        When max_iterations > 1, uses iterative refinement:
        - Generate and relax the best structure
        - Detect actual symmetry after relaxation
        - Regenerate in detected symmetry space group
        - Repeat until convergence or max iterations

        Args:
            formula: Chemical formula (e.g., "NaCl", "TiO2")
            space_group: Specific space group number to use. If None, auto-selects.
            num_trials: Number of random structures to generate per space group.
            optimize_geometry: Whether to relax the structure after generation.
            multi_spacegroup: If True and space_group is None, tries multiple space groups.
            top_k_spacegroups: Most space groups to spread the trials over when
                multi_spacegroup=True. Default None: one group per trial, as far
                as the compatible groups go.
            symmetry_weight: Weight for symmetry in combined scoring (higher = prefer symmetry).
            symmetry_bias: Controls preference for higher-symmetry crystal systems when
                auto-selecting space groups. 0.0 = uniform distribution across orthorhombic
                and above (reduced weight for triclinic/monoclinic). 1.0 = strong preference
                for cubic/hexagonal. Default: 0.0
            crystal_systems: Optional list of crystal systems to restrict generation to.
                Valid values: "triclinic", "monoclinic", "orthorhombic", "tetragonal",
                "trigonal", "hexagonal", "cubic". If None, all systems are considered.
                Example: ["tetragonal", "hexagonal"] to only generate in those systems.
            refine_symmetry: Whether to attempt symmetry refinement after relaxation.
            min_distance_filter: Minimum interatomic distance for pre-filtering (Å).
            volume_bounds: (min, max) volume per atom bounds for pre-filtering (Å³).
            preserve_symmetry: If True, use symmetry-constrained relaxation to keep atoms
                on Wyckoff positions during optimization. This uses a two-stage approach:
                (1) symmetry-constrained relaxation, then (2) brief unconstrained fine-tuning.
                This preserves high symmetry when energetically reasonable. Default: False.
            max_iterations: Maximum generate-relax-regenerate cycles. When > 1, enables
                iterative refinement where the structure is regenerated in the detected
                symmetry space group. Default: 1 (single-shot).
            convergence_threshold: Energy change threshold (eV) for convergence in iterative
                mode. Stops when improvement is less than this. Default: 0.01.
            optimization_max_steps: Max steps for geometry optimization. Default: 400.
            optimization_fmax: Force convergence criterion (eV/Å). Default: 0.01.
            optimization_optimizer: Optimizer used for torch-sim batched relaxation.
            Common values: "fire", "lbfgs". Default: "fire".
            trajectory_interval: Steps between trajectory frame snapshots during
                optimization. Set to 0 to disable intermediate frames. Default: 5.
            show_progress: If True, show a tqdm progress bar during relaxation.
            serialize_output: Include CIF text and base64 fields in the response.
                Exploration callers can disable this because they serialize the
                selected structure separately.

        Returns:
            Dictionary with structure metadata, CIF content, and generation statistics.
            When max_iterations > 1, also includes iteration_history and convergence info.
        """
        # Handle iterative refinement mode
        if max_iterations > 1:
            return self._generate_crystal_iterative(
                formula=formula,
                max_iterations=max_iterations,
                num_trials=num_trials,
                convergence_threshold=convergence_threshold,
                top_k_spacegroups=top_k_spacegroups,
                symmetry_weight=symmetry_weight,
                symmetry_bias=symmetry_bias,
                crystal_systems=crystal_systems,
                min_distance_filter=min_distance_filter,
                volume_bounds=volume_bounds,
                preserve_symmetry=preserve_symmetry,
                optimization_max_steps=optimization_max_steps,
                optimization_fmax=optimization_fmax,
                optimization_optimizer=optimization_optimizer,
                trajectory_interval=trajectory_interval,
                show_progress=show_progress,
                serialize_output=serialize_output,
            )
        if num_trials < 1:
            raise ValueError("num_trials must be >= 1")

        if multi_z is None:
            _, base_counts = parse_chemical_formula(formula)
            use_multi_z = (
                space_group is None
                and multi_spacegroup
                and len(base_counts) > 0
                and math.gcd(*base_counts) == 1
            )
        else:
            use_multi_z = bool(multi_z)

        batch = self.generate_candidates(
            formula=formula,
            space_group=space_group,
            num_trials=num_trials,
            multi_spacegroup=multi_spacegroup,
            top_k_spacegroups=top_k_spacegroups,
            symmetry_bias=symmetry_bias,
            crystal_systems=crystal_systems,
            min_distance_filter=min_distance_filter,
            volume_bounds=volume_bounds,
            multi_z=use_multi_z,
            max_atoms=max_atoms,
            use_prototypes=use_prototypes,
            max_prototype_candidates=max_prototype_candidates,
            show_progress=show_progress,
        )
        return self.relax_and_select(
            batch,
            optimize_geometry=optimize_geometry,
            symmetry_weight=symmetry_weight,
            refine_symmetry=refine_symmetry,
            preserve_symmetry=preserve_symmetry,
            optimization_max_steps=optimization_max_steps,
            optimization_fmax=optimization_fmax,
            optimization_optimizer=optimization_optimizer,
            trajectory_interval=trajectory_interval,
            show_progress=show_progress,
            serialize_output=serialize_output,
        )

    def generate_candidates(
        self,
        formula: str,
        space_group: Optional[int] = None,
        num_trials: int = 10,
        multi_spacegroup: bool = True,
        top_k_spacegroups: Optional[int] = None,
        symmetry_bias: float = 0.0,
        crystal_systems: Optional[List[str]] = None,
        min_distance_filter: Optional[float] = None,
        volume_bounds: Tuple[float, float] = (2.0, 100.0),
        multi_z: bool = False,
        max_atoms: int = 24,
        use_prototypes: bool = False,
        max_prototype_candidates: Optional[int] = None,
        show_progress: bool = False,
    ) -> Dict[str, Any]:
        """Generate candidate crystals for a formula (CPU-only phase).

        Runs PyXtal sampling across the target space groups plus the
        structural pre-filter, with no energy evaluation. The result is a
        batch dict for :meth:`relax_and_select`. Because this never touches
        the calculator or the GPU, callers can run it on a background thread
        to overlap the next batch's generation with the current batch's
        relaxation.

        Args:
            formula: Chemical formula (e.g., "NaCl", "TiO2").
            space_group: Specific space group number to use. If None, auto-selects.
            num_trials: Number of random structures to generate per space group.
            multi_spacegroup: If True and space_group is None, tries multiple space groups.
            top_k_spacegroups: Most space groups to spread the trials over when
                multi_spacegroup=True. Default None: one group per trial, as far
                as the compatible groups go.
            symmetry_bias: Controls preference for higher-symmetry crystal systems.
            crystal_systems: Optional list of crystal systems to restrict generation to.
            min_distance_filter: Minimum interatomic distance for pre-filtering (Å).
            volume_bounds: (min, max) volume per atom bounds for pre-filtering (Å³).
            show_progress: If True, show a tqdm progress bar during generation.

        Returns:
            Batch dict with the :class:`Candidate` list, selected space
            groups, and generation statistics.

        Raises:
            ValueError: If no compatible space groups exist for the formula,
                or no candidate survives the pre-filter.
        """
        mem_trace = os.environ.get("GGEN_MEM_TRACE", "0") == "1"
        mem_trace_trial = os.environ.get("GGEN_MEM_TRACE_TRIAL", "0") == "1"
        rss_gen_start = rss_mb() if mem_trace else None
        if mem_trace:
            logger.info("[mem] generate start %s: RSS=%.0f MiB", formula, rss_gen_start)

        if num_trials < 1:
            raise ValueError("num_trials must be >= 1")
        num_trials = int(num_trials)

        elements, counts = parse_chemical_formula(formula)
        logger.info(
            "Generating %s with %d trial%s (elements=%s, counts=%s)",
            formula,
            num_trials,
            "" if num_trials == 1 else "s",
            elements,
            counts,
        )

        # Filter helper for crystal_systems
        crystal_systems_lower: Optional[List[str]] = None
        if crystal_systems is not None:
            valid_systems = {
                "triclinic",
                "monoclinic",
                "orthorhombic",
                "tetragonal",
                "trigonal",
                "hexagonal",
                "cubic",
            }
            crystal_systems_lower = [s.lower() for s in crystal_systems]
            invalid = set(crystal_systems_lower) - valid_systems
            if invalid:
                raise ValueError(
                    f"Invalid crystal system(s): {invalid}. "
                    f"Valid options: {sorted(valid_systems)}"
                )

        def _filter_systems(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if crystal_systems_lower is None:
                return groups
            return [
                g
                for g in groups
                if self._get_crystal_system_name(g["number"]) in crystal_systems_lower
            ]

        # Get compatible space groups for the base cell
        compatible = _filter_systems(self.get_compatible_space_groups(elements, counts))

        # Determine which (space_group, pyxtal_counts, trial_idx) tasks to run.
        # When multi_z is enabled on a reduced formula, spread trials across
        # Z = 1, 2, 3, 4 (up to max_atoms) so phases requiring Z_prim > 1
        # (e.g. rutile TiO2, wurtzite GaN, spinel MgAl2O4, Fe2B) are reachable.
        target_space_groups: List[int] = []
        was_randomly_selected = False
        trial_tasks: List[Tuple[int, List[int], int]] = []

        use_multi_z = (
            multi_z
            and space_group is None
            and multi_spacegroup
            and len(counts) > 0
            and math.gcd(*counts) == 1
        )
        base_total = sum(counts)
        z_values = (
            [z for z in (1, 2, 3, 4) if base_total * z <= max(max_atoms, base_total)]
            if use_multi_z
            else [1]
        ) or [1]

        # Optional prototype substitution proposals (chemically ranked known
        # inorganic structure types). Prototype slots count against num_trials
        # so total relaxation budget stays bounded.
        proto_candidates: List[Candidate] = []
        if use_prototypes:
            catalog = self.get_prototype_catalog()
            if catalog is not None:
                proto_budget = (
                    int(max_prototype_candidates)
                    if max_prototype_candidates is not None
                    else min(max(3, num_trials // 2), num_trials)
                )
                exact_atoms = (
                    sum(counts)
                    if (not use_multi_z and len(counts) > 0 and math.gcd(*counts) > 1)
                    else None
                )
                proto_candidates = catalog.propose(
                    elements=elements,
                    counts=counts,
                    max_candidates=proto_budget,
                    max_atoms=max(max_atoms, sum(counts)),
                    exact_atoms=exact_atoms,
                    space_group=space_group,
                    crystal_systems=crystal_systems_lower,
                    min_distance_filter=min_distance_filter,
                    volume_bounds=volume_bounds,
                )
                if proto_candidates:
                    logger.debug(
                        "Prototype catalog proposed %d candidates for %s (SGs: %s)",
                        len(proto_candidates),
                        formula,
                        [c.space_group_number for c in proto_candidates],
                    )

        pyxtal_trials = max(0, num_trials - len(proto_candidates))

        if pyxtal_trials == 0:
            # All trial slots filled by prototype candidates
            target_space_groups = list(
                dict.fromkeys(c.space_group_number for c in proto_candidates)
            )
            was_randomly_selected = space_group is None
        elif len(z_values) > 1:
            # Build compatible groups for each Z tier and distribute pyxtal_trials
            tier_compat: List[Tuple[int, List[int], List[Dict[str, Any]]]] = []
            for z in z_values:
                z_counts = [c * z for c in counts]
                z_compat = _filter_systems(
                    self.get_compatible_space_groups(elements, z_counts)
                )
                if z_compat:
                    tier_compat.append((z, z_counts, z_compat))
            if not tier_compat:
                if not proto_candidates:
                    raise ValueError(
                        f"No compatible space groups found for composition {formula}"
                        + (
                            f" in crystal system(s): {crystal_systems}"
                            if crystal_systems is not None
                            else ""
                        )
                    )
            else:
                # Keep union of compatible groups for error reporting/metadata
                seen_compat: Dict[int, Dict[str, Any]] = {}
                for _, _, z_compat in tier_compat:
                    for g in z_compat:
                        seen_compat.setdefault(g["number"], g)
                compatible = list(seen_compat.values())

                n_tiers = len(tier_compat)
                seen_target: set[int] = set()
                was_randomly_selected = True
                for tier_pos, (z, z_counts, z_compat) in enumerate(tier_compat):
                    tier_trials = pyxtal_trials // n_tiers + (
                        tier_pos < pyxtal_trials % n_tiers
                    )
                    if tier_trials <= 0:
                        continue
                    tier_sgs = self._select_top_space_groups(
                        z_compat,
                        top_k=min(tier_trials, top_k_spacegroups or tier_trials),
                        symmetry_bias=symmetry_bias,
                        rng=self._derive_rng(formula, f"space_groups_z{z}"),
                    )
                    tier_multiples = {g["number"]: g["cell_multiple"] for g in z_compat}
                    n_groups = len(tier_sgs)
                    for pos, sg_num in enumerate(tier_sgs):
                        if sg_num not in seen_target:
                            seen_target.add(sg_num)
                            target_space_groups.append(sg_num)
                        pyxtal_counts = [c * tier_multiples[sg_num] for c in z_counts]
                        n_sg_trials = tier_trials // n_groups + (
                            pos < tier_trials % n_groups
                        )
                        for t_idx in range(n_sg_trials):
                            trial_tasks.append((sg_num, pyxtal_counts, t_idx))
                logger.debug(
                    "Multi-Z mode for %s (Z=%s): %d trials across %d space groups",
                    formula,
                    [z for z, _, _ in tier_compat],
                    len(trial_tasks),
                    len(target_space_groups),
                )
        else:
            if not compatible:
                if not proto_candidates:
                    raise ValueError(
                        f"No compatible space groups found for composition {formula}"
                        + (
                            f" in crystal system(s): {crystal_systems}"
                            if crystal_systems is not None
                            else ""
                        )
                    )
            else:
                logger.info("Found %d compatible space groups for %s", len(compatible), formula)

                if space_group is not None:
                    # User specified a space group - validate it. The formula is a
                    # composition ratio, so scale it to the smallest whole number of
                    # formula units the group can host (e.g. 2:1:1 -> 8:4:4 for Fm-3m).
                    sg_num = int(space_group)
                    groups_by_number = _get_pyxtal_groups_by_number()
                    if sg_num not in groups_by_number:
                        raise ValueError(
                            f"Invalid space group number: {space_group} (must be 1-230)"
                        )
                    scaled = _scale_counts_to_compatible(groups_by_number[sg_num], counts)
                    if scaled is None:
                        raise ValueError(
                            f"Composition {counts} not compatible with space group {sg_num} "
                            f"at any formula-unit multiple. "
                            f"Compatible space groups: {[x['number'] for x in compatible]}"
                        )
                    if scaled != counts:
                        z = sum(scaled) // sum(counts)
                        logger.info(
                            "Scaled composition %s -> %s (Z=%d) to fit space group %d Wyckoff positions",
                            counts,
                            scaled,
                            z,
                            sg_num,
                        )
                        counts = scaled
                    target_space_groups = [sg_num]
                    logger.info("Using user-specified space group: %d", sg_num)
                elif multi_spacegroup:
                    # Try multiple space groups with empirical inorganic priors
                    # One group per trial unless told otherwise: which group a trial
                    # starts in decides whether it can reach the ground state far more
                    # than a second trial in the same group does (see
                    # docs/search_convergence.md).
                    target_space_groups = self._select_top_space_groups(
                        compatible,
                        top_k=min(pyxtal_trials, top_k_spacegroups or pyxtal_trials),
                        symmetry_bias=symmetry_bias,
                        rng=self._derive_rng(formula, "space_groups"),
                    )
                    was_randomly_selected = True
                    logger.debug(
                        "Multi-spacegroup mode (symmetry_bias=%.2f): trying %d space groups: %s",
                        symmetry_bias,
                        len(target_space_groups),
                        target_space_groups,
                    )
                else:
                    # Single auto-selected space group
                    selected = self.select_random_space_group_with_symmetry_preference(
                        compatible, random_seed=self.random_seed, symmetry_bias=symmetry_bias
                    )
                    target_space_groups = [selected]
                    was_randomly_selected = True
                    logger.info(
                        "Auto-selected space group (symmetry_bias=%.2f): %d",
                        symmetry_bias,
                        selected,
                    )

                # What PyXtal is asked to place: the counts as given for a group the
                # caller named (already scaled to fit it), otherwise enough for the
                # group's conventional cell, so every candidate's primitive cell holds
                # the formula.
                cell_multiples = {g["number"]: g["cell_multiple"] for g in compatible}
                counts_by_group = {
                    sg_number: (
                        counts
                        if space_group is not None
                        else [c * cell_multiples[sg_number] for c in counts]
                    )
                    for sg_number in target_space_groups
                }

                num_groups = len(target_space_groups)
                trial_tasks = [
                    (sg_number, counts_by_group[sg_number], trial_idx)
                    for position, sg_number in enumerate(target_space_groups)
                    for trial_idx in range(
                        pyxtal_trials // num_groups + (position < pyxtal_trials % num_groups)
                    )
                ]

        # Generate crystals across all target space groups
        candidate_list: List[Tuple[Candidate, int]] = [
            (cand, cand.space_group_number) for cand in proto_candidates
        ]
        for cand in proto_candidates:
            if cand.space_group_number not in target_space_groups:
                target_space_groups.append(cand.space_group_number)

        generation_stats = {
            "total_attempts": len(proto_candidates),
            "valid_pyxtal": 0,
            "prototype_candidates": len(proto_candidates),
            "passed_prefilter": len(proto_candidates),
            "energy_evaluated": 0,
            "by_spacegroup": {},
        }

        # Create tqdm iterator for trials
        C = Colors
        trial_iter = trial_tasks
        if show_progress:
            sg_str = ", ".join(str(sg) for sg in target_space_groups[:3])
            if len(target_space_groups) > 3:
                sg_str += f", +{len(target_space_groups) - 3} more"
            trial_iter = tqdm(
                trial_tasks,
                desc=f"{C.DIM}Trials (SG {sg_str}){C.RESET}",
                unit="trial",
                leave=False,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            )

        trial_generation_started = time.perf_counter()
        for sg_number, pyxtal_counts, trial_idx in trial_iter:
            # Initialize sg_stats on first trial for this SG
            if sg_number not in generation_stats["by_spacegroup"]:
                generation_stats["by_spacegroup"][sg_number] = {
                    "attempts": 0,
                    "valid": 0,
                    "passed_filter": 0,
                }
            sg_stats = generation_stats["by_spacegroup"][sg_number]

            generation_stats["total_attempts"] += 1
            sg_stats["attempts"] += 1

            # Generate random crystal
            # pyxtal's atomic generator ignores ``seed``; only ``random_state``
            # reaches its RNG. Each trial gets its own stream so trials differ
            # from each other but repeat exactly under the same random_seed.
            # Sampling factor in [0.7, 1.0] avoids PyXtal's inflated 1.1 default
            # (which left >50% of small cells inflated after relaxation).
            trial_rng = self._derive_rng(
                formula, sg_number, sum(pyxtal_counts), trial_idx
            )
            volume_factor = float(trial_rng.uniform(0.7, 1.0))
            c = pyxtal()
            try:
                c.from_random(
                    dim=3,
                    # The cached Group saves rebuilding its Wyckoff tables per trial
                    group=_get_pyxtal_groups_by_number()[sg_number],
                    species=elements,
                    numIons=pyxtal_counts,
                    factor=volume_factor,
                    random_state=trial_rng,
                    tm=_default_tolerance_matrix(),
                )
            except TypeError:
                # Older pyxtal versions may not accept random_state
                c.from_random(
                    dim=3,
                    group=sg_number,
                    species=elements,
                    numIons=pyxtal_counts,
                    factor=volume_factor,
                )

            if not c.valid:
                logger.debug(
                    "SG %d trial %d: PyXtal generation failed (invalid)",
                    sg_number,
                    trial_idx + 1,
                )
                continue

            generation_stats["valid_pyxtal"] += 1
            sg_stats["valid"] += 1

            # Pre-filter: check structural validity before energy evaluation
            if mem_trace_trial:
                logger.info(
                    "[mem] trial prefilter start %s sg=%d t=%d RSS=%.0f MiB",
                    formula,
                    sg_number,
                    trial_idx + 1,
                    rss_mb(),
                )
            structure = c.to_pymatgen()
            is_valid, reason = self._is_structurally_valid(
                structure,
                min_distance=min_distance_filter,
                min_volume_per_atom=volume_bounds[0],
                max_volume_per_atom=volume_bounds[1],
            )
            if mem_trace_trial:
                logger.info(
                    "[mem] trial prefilter end %s sg=%d t=%d RSS=%.0f MiB",
                    formula,
                    sg_number,
                    trial_idx + 1,
                    rss_mb(),
                )
            # Ensure prefilter structure object is not kept alive past this iteration.
            structure = None

            if not is_valid:
                logger.debug(
                    "SG %d trial %d: Pre-filter rejected (%s)",
                    sg_number,
                    trial_idx + 1,
                    reason,
                )
                continue

            generation_stats["passed_prefilter"] += 1
            sg_stats["passed_filter"] += 1

            # Energy evaluation is deferred to relax_and_select, which scores
            # all candidates in a single batched GPU forward pass.
            candidate_list.append((Candidate.from_pyxtal(c), sg_number))

        generation_stats["trial_generation_seconds"] = (
            time.perf_counter() - trial_generation_started
        )

        if mem_trace:
            logger.info(
                "[mem] after trial generation %s: %d candidates RSS=%.0f MiB",
                formula,
                len(candidate_list),
                rss_mb(),
            )

        if not candidate_list:
            raise ValueError(
                "Failed to generate valid crystal structure. "
                f"Stats: {generation_stats}. "
                f"Compatible space groups: {[x['number'] for x in compatible]}"
            )

        return {
            "formula": formula,
            "requested_space_group": space_group,
            "multi_spacegroup": multi_spacegroup,
            "num_trials": num_trials,
            "compatible": compatible,
            "target_space_groups": target_space_groups,
            "was_randomly_selected": was_randomly_selected,
            "candidates": candidate_list,
            "generation_stats": generation_stats,
        }

    def _evaluate_candidates_batched(
        self, candidates: List[Candidate]
    ) -> List[Optional[float]]:
        """Evaluate candidate energies in a single batched ORB forward pass.

        Returns one energy per candidate, with None for candidates whose
        evaluation produced a non-finite result. Falls back to per-candidate
        ASE evaluation if the batched call itself fails.
        """
        atoms_list = [c.to_ase() for c in candidates]
        try:
            ts_model = self._get_torchsim_model()
            ts_device = getattr(
                ts_model,
                "device",
                torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )
            ts_dtype = getattr(ts_model, "dtype", torch.get_default_dtype())
            ts_state = _atoms_to_torchsim_state_with_charge_spin(
                atoms_list, ts_device, ts_dtype
            )
            output = ts_model(ts_state)
            energy_tensor = output.get("energy")
            if energy_tensor is None:
                # ORB's conservative head reports its energy as "free_energy"
                energy_tensor = output["free_energy"]
            energies = energy_tensor.detach().cpu().numpy()
            return [float(e) if np.isfinite(e) else None for e in energies]
        except Exception as e:
            logger.warning(
                "Batched energy evaluation failed (%s); "
                "falling back to per-candidate evaluation",
                e,
            )
            energies: List[Optional[float]] = []
            for atoms in atoms_list:
                try:
                    atoms.calc = self.calculator
                    energies.append(float(atoms.get_potential_energy()))
                except Exception:
                    energies.append(None)
            return energies

    def relax_and_select(
        self,
        batch: Dict[str, Any],
        optimize_geometry: bool = False,
        symmetry_weight: float = 0.01,
        refine_symmetry: bool = True,
        preserve_symmetry: bool = False,
        optimization_max_steps: int = 400,
        optimization_fmax: float = 0.01,
        optimization_optimizer: str = "fire",
        trajectory_interval: int = 5,
        show_progress: bool = False,
        serialize_output: bool = True,
        relaxed_results: Optional[
            List[Optional[Tuple[Structure, float, int, float]]]
        ] = None,
        defer_symmetry_rerelax: bool = False,
    ) -> Dict[str, Any]:
        """Score, relax, and select the best structure of a generated batch.

        GPU phase of :meth:`generate_crystal`: evaluates all candidates in
        one batched forward pass, relaxes them with torch-sim, and keeps the
        lowest-energy result, with optional post-relaxation symmetry
        refinement.

        Args:
            batch: Batch dict returned by :meth:`generate_candidates`.
            optimize_geometry: Whether to relax the candidates.
            symmetry_weight: Weight for symmetry in combined scoring.
            refine_symmetry: Whether to attempt symmetry refinement after relaxation.
            preserve_symmetry: If True, use symmetry-constrained relaxation.
            optimization_max_steps: Max steps for geometry optimization.
            optimization_fmax: Force convergence criterion (eV/Å).
            optimization_optimizer: Optimizer used for torch-sim batched relaxation.
            trajectory_interval: Steps between trajectory frame snapshots.
            show_progress: If True, show a tqdm progress bar during relaxation.
            serialize_output: Include CIF text and base64 fields in the response.
            relaxed_results: Relaxations already computed for ``batch["candidates"]``
                (one per candidate, in order, None where relaxation failed), e.g.
                from a pooled :meth:`relax_atoms` call spanning many formulas.
                When given, no energy evaluation or relaxation runs here.
            defer_symmetry_rerelax: If True, the winner is not polished here.
                The structure to polish (symmetry-refined when a higher symmetry
                was found) is returned under ``pending_rerelax`` so the caller
                can relax many winners together on the energy surface and then
                call :meth:`apply_rerelaxed`; until then the response describes
                the unpolished winner.

        Returns:
            Dictionary with structure metadata, CIF content, and generation statistics.
        """
        mem_trace = os.environ.get("GGEN_MEM_TRACE", "0") == "1"
        rss_gen_start = rss_mb() if mem_trace else None
        precomputed = relaxed_results is not None
        if precomputed and not optimize_geometry:
            raise ValueError("relaxed_results requires optimize_geometry=True")

        formula = batch["formula"]
        space_group = batch["requested_space_group"]
        multi_spacegroup = batch["multi_spacegroup"]
        num_trials = batch["num_trials"]
        compatible = batch["compatible"]
        target_space_groups = batch["target_space_groups"]
        was_randomly_selected = batch["was_randomly_selected"]
        generation_stats = batch["generation_stats"]
        generated = batch["candidates"]

        # Score all candidates with one batched forward pass instead of a
        # per-trial GPU round-trip during generation.
        if precomputed:
            # The unrelaxed energy does not inform selection (see
            # docs/candidate_selection_analysis.md), so pooled callers skip it.
            # Keep only the candidates whose relaxation produced a finite energy.
            kept = [
                (pair, relaxed)
                for pair, relaxed in zip(generated, relaxed_results)
                if relaxed is not None and np.isfinite(relaxed[1])
            ]
            generated = [pair for pair, _ in kept]
            relaxed_results = [relaxed for _, relaxed in kept]
            energies: List[Optional[float]] = [float("nan")] * len(generated)
        else:
            eval_started = time.perf_counter()
            energies = self._evaluate_candidates_batched([c for c, _ in generated])
            generation_stats["energy_eval_seconds"] = (
                time.perf_counter() - eval_started
            )

        all_candidates: List[Tuple[Candidate, float, Dict[str, float], int]] = []
        for (c, sg_number), energy in zip(generated, energies):
            if energy is None:
                logger.warning(
                    "SG %d: energy evaluation failed, dropping candidate", sg_number
                )
                continue
            generation_stats["energy_evaluated"] += 1
            score, breakdown = self._score_crystal(
                c, energy, symmetry_weight=symmetry_weight
            )
            all_candidates.append((c, score, breakdown, sg_number))
            logger.debug(
                "SG %d: energy=%.4f eV, score=%.4f (SG bonus=%.4f)",
                sg_number,
                energy,
                score,
                breakdown["symmetry_bonus"],
            )

        # Select best candidate
        if not all_candidates:
            raise ValueError(
                "Failed to generate valid crystal structure. "
                f"Stats: {generation_stats}. "
                f"Compatible space groups: {[x['number'] for x in compatible]}"
            )

        # Summary log with colors (only if show_progress enabled for cleaner output)
        if show_progress:
            C = Colors
            stats = generation_stats
            sg_summary = ", ".join(
                f"SG{sg}:{d['passed_filter']}/{d['attempts']}"
                for sg, d in stats["by_spacegroup"].items()
            )
            print(
                f"  {C.DIM}Generated:{C.RESET} {C.WHITE}{stats['energy_evaluated']}{C.RESET} candidates "
                f"from {C.WHITE}{stats['total_attempts']}{C.RESET} trials "
                f"{C.DIM}({sg_summary}){C.RESET}",
                flush=True,
            )
        else:
            logger.debug(
                "Generation: %d attempts → %d valid → %d passed filter → %d evaluated",
                generation_stats["total_attempts"],
                generation_stats["valid_pyxtal"],
                generation_stats["passed_prefilter"],
                generation_stats["energy_evaluated"],
            )

        # Track additional relaxed trials (polymorphs) for database storage
        all_relaxed_trials: List[Dict[str, Any]] = []

        # Extract candidate info
        candidate_crystals = [c[0] for c in all_candidates]
        candidate_sgs = [c[3] for c in all_candidates]

        if optimize_geometry:
            logger.debug(
                "Relaxing %d candidate%s with torch-sim (%s, max_steps=%d)",
                len(candidate_crystals),
                "" if len(candidate_crystals) == 1 else "s",
                optimization_optimizer,
                optimization_max_steps,
            )
            if not precomputed:
                relaxation_started = time.perf_counter()
                relaxed_results = self._relax_candidates(
                    candidate_crystals,
                    max_steps=optimization_max_steps,
                    fmax=optimization_fmax,
                    show_progress=show_progress,
                    preserve_symmetry=preserve_symmetry,
                    optimization_optimizer=optimization_optimizer,
                )
                generation_stats["relaxation_seconds"] = (
                    time.perf_counter() - relaxation_started
                )
            if mem_trace:
                logger.info(
                    "[mem] after _relax_candidates %s: RSS=%.0f MiB",
                    formula,
                    rss_mb(),
                )

            # Find the best by final relaxed energy per atom (handles batches
            # mixing different formula-unit multiples Z).
            if not relaxed_results:
                raise ValueError("All candidates failed relaxation")

            best_idx = min(
                range(len(relaxed_results)),
                key=lambda i: relaxed_results[i][1] / max(len(relaxed_results[i][0]), 1),
            )
            structure, final_energy, optimization_steps, best_fmax = relaxed_results[
                best_idx
            ]
            best_sg = candidate_sgs[best_idx]
            best_crystal = candidate_crystals[best_idx]
            best_score = final_energy / max(len(structure), 1)
            best_breakdown = {
                "energy": final_energy,
                "energy_per_atom": best_score,
                "symmetry_bonus": 0.0,
                "wyckoff_penalty": 0.0,
                "total": best_score,
                "space_group": best_sg,
                "num_wyckoff_sites": best_crystal.num_wyckoff_sites,
                "selection_method": "batch_relax_all",
            }

            # Log comparison of initial vs final ranking (per atom)
            initial_energies_pa = [
                c[2]["energy"] / max(len(c[0].atoms), 1) for c in all_candidates
            ]
            final_energies_pa = [
                r[1] / max(len(r[0]), 1) for r in relaxed_results
            ]

            initial_best_idx = min(
                range(len(initial_energies_pa)), key=lambda i: initial_energies_pa[i]
            )

            logger.debug(
                "Best relaxed candidate: SG %d, energy=%.4f eV (%.4f eV/atom)",
                best_sg,
                final_energy,
                best_score,
            )

            if not precomputed and initial_best_idx != best_idx:
                logger.debug(
                    "Initial energy heuristic would have picked SG %d (final=%.4f eV/atom, rank %d)",
                    candidate_sgs[initial_best_idx],
                    final_energies_pa[initial_best_idx],
                    sorted(
                        range(len(final_energies_pa)),
                        key=lambda i: final_energies_pa[i],
                    ).index(initial_best_idx)
                    + 1,
                )

            # Update internal state
            self.set_structure(structure, add_to_trajectory=True)

            # Store relaxation stats
            generation_stats["num_relaxed"] = len(relaxed_results)
            generation_stats["final_best_idx"] = best_idx
            if not precomputed:
                generation_stats["initial_best_idx"] = initial_best_idx
                generation_stats["initial_picked_correct"] = (
                    initial_best_idx == best_idx
                )

            # Collect all relaxed trials (excluding the best, which is returned separately)
            # These are valuable polymorphs that can be saved to the database
            for idx, (trial_struct, trial_energy, trial_steps, trial_fmax) in enumerate(
                relaxed_results
            ):
                if idx == best_idx:
                    continue  # Skip the best - it's the main return value

                # Get final symmetry after relaxation
                try:
                    trial_spg = SpacegroupAnalyzer(trial_struct, symprec=SYMPREC)
                    trial_sg_num = trial_spg.get_space_group_number()
                    trial_sg_sym = trial_spg.get_space_group_symbol()
                except Exception:
                    trial_sg_num = candidate_sgs[idx]
                    trial_sg_sym = "?"

                all_relaxed_trials.append(
                    {
                        "structure": trial_struct,
                        "energy": trial_energy,
                        "energy_per_atom": trial_energy / len(trial_struct),
                        "num_atoms": len(trial_struct),
                        "space_group_number": trial_sg_num,
                        "space_group_symbol": trial_sg_sym,
                        "original_space_group": candidate_sgs[idx],
                        "source": candidate_crystals[idx].source,
                        "optimization_steps": trial_steps,
                        "final_fmax": trial_fmax,
                    }
                )

            # Clear relaxed_results to free memory (structures are now in all_relaxed_trials)
            del relaxed_results
            del candidate_crystals

        else:
            # No geometry optimization - just pick best by initial energy score
            all_candidates.sort(key=lambda x: x[1])
            best_crystal, best_score, best_breakdown, best_sg = all_candidates[0]
            structure = best_crystal.to_pymatgen()
            final_energy = best_breakdown["energy"]
            optimization_steps = 0
            best_fmax = None  # No optimization = no fmax

            logger.info(
                "Selected best candidate by initial score: SG %d, energy=%.4f eV, score=%.4f",
                best_sg,
                final_energy,
                best_score,
            )

        # Clear all_candidates to free memory (we've selected the best)
        del all_candidates
        del candidate_sgs

        symmetry_refinement_started = time.perf_counter()
        pending_rerelax: Optional[Structure] = None
        pending_rerelax_was_snapped = False

        # Post-relaxation symmetry refinement, then a polish of the winner on
        # the energy surface: refinement moves atoms to ideal positions, and a
        # relaxation on the relaxer model ends near, not at, the surface's
        # minimum. Only the winner is polished; the other trials keep their
        # surface single-point energies.
        if optimize_geometry and refine_symmetry and not preserve_symmetry:
            if mem_trace:
                logger.info(
                    "[mem] before symmetry refinement %s: RSS=%.0f MiB",
                    formula,
                    rss_mb(),
                )
            refined_struct, refined_sg, refined_symbol = (
                self._refine_to_higher_symmetry(structure)
            )
            was_symmetry_snapped = refined_sg > 1
            if was_symmetry_snapped:
                logger.debug(
                    "Symmetry refinement: %s (#%d), %d -> %d atoms",
                    refined_symbol,
                    refined_sg,
                    len(structure),
                    len(refined_struct),
                )
            else:
                logger.debug("No higher symmetry detected after relaxation")
            to_polish = (
                refined_struct
                if was_symmetry_snapped
                else structure if self.relaxes_off_surface else None
            )
            if to_polish is not None and defer_symmetry_rerelax:
                pending_rerelax = to_polish
                pending_rerelax_was_snapped = was_symmetry_snapped
            elif to_polish is not None:
                polished = self.relax_atoms(
                    [_atoms_from_structure(to_polish)],
                    max_steps=min(100, optimization_max_steps),
                    fmax=optimization_fmax,
                    optimization_optimizer=optimization_optimizer,
                    on_surface=True,
                )
                if polished and np.isfinite(polished[0][1]):
                    p_struct, p_energy, polish_steps, p_fmax = polished[0]
                    unpolished_epa = final_energy / max(len(structure), 1)
                    polished_epa = p_energy / max(len(p_struct), 1)
                    if not was_symmetry_snapped or polished_epa <= unpolished_epa + 0.002:
                        structure, final_energy, best_fmax = (
                            p_struct,
                            p_energy,
                            p_fmax,
                        )
                        optimization_steps += polish_steps
                        logger.debug(
                            "Polished on the energy surface: %d steps, energy=%.4f eV (%.4f eV/atom)",
                            polish_steps,
                            final_energy,
                            polished_epa,
                        )
                    else:
                        logger.debug(
                            "Rejected symmetry-snapped polish (%.4f > %.4f eV/atom); keeping relaxed winner",
                            polished_epa,
                            unpolished_epa,
                        )
            if mem_trace:
                logger.info(
                    "[mem] after symmetry refinement %s: RSS=%.0f MiB",
                    formula,
                    rss_mb(),
                )
        generation_stats["symmetry_refinement_seconds"] = (
            time.perf_counter() - symmetry_refinement_started
        )

        # Final structure and analysis
        self.set_structure(structure, add_to_trajectory=not optimize_geometry)
        spg = SpacegroupAnalyzer(structure, symprec=SYMPREC)
        final_sg_num = spg.get_space_group_number()
        final_sg_sym = spg.get_space_group_symbol()

        requested_space_group_symbol = best_crystal.space_group_symbol
        filename = f"{formula}_{final_sg_sym.replace('/', '-')}.cif"
        name = f"{formula} ({final_sg_sym})"

        optimization_text = ""
        if optimize_geometry:
            optimization_text = f", optimized: {optimization_steps} steps, cell relaxed"
            if preserve_symmetry:
                optimization_text += ", symmetry-constrained"
            elif refine_symmetry:
                optimization_text += ", symmetry refined"

        # Build description
        if multi_spacegroup and was_randomly_selected:
            description = (
                f"{formula} (best of {len(target_space_groups)} space groups, "
                f"final: {final_sg_sym} #{final_sg_num}{optimization_text})"
            )
        elif was_randomly_selected:
            description = (
                f"{formula} (auto-selected SG: {requested_space_group_symbol} #{best_sg}, "
                f"calculated: {final_sg_sym} #{final_sg_num}{optimization_text})"
            )
        else:
            description = (
                f"{formula} (requested SG: {requested_space_group_symbol} #{space_group}, "
                f"calculated: {final_sg_sym} #{final_sg_num}{optimization_text})"
            )

        serialization_started = time.perf_counter()
        cif_text = None
        cif64 = None
        if serialize_output:
            cif_text = str(CifWriter(structure, symprec=SYMPREC))
            cif64 = base64.b64encode(cif_text.encode("utf-8")).decode("utf-8")
        generation_stats["serialization_seconds"] = (
            time.perf_counter() - serialization_started
        )
        if mem_trace:
            logger.info(
                "[mem] after cif encode %s: RSS=%.0f MiB",
                formula,
                rss_mb(),
            )

        # Final summary
        num_atoms = len(structure)
        energy_per_atom = final_energy / num_atoms
        if show_progress:
            C = Colors
            # Use fmax from relaxation (not recomputed) to avoid numerical drift from
            # pymatgen<->ASE structure conversion. See _relax_candidates docstring.
            converged_str = ""
            if optimize_geometry and best_fmax is not None:
                is_converged = best_fmax < optimization_fmax
                if is_converged:
                    converged_str = f" {C.GREEN}converged{C.RESET}"
                else:
                    converged_str = f" {C.YELLOW}fmax={best_fmax:.3f}{C.RESET}"
            print(
                f"  {C.DIM}Result:{C.RESET} {C.GREEN}{formula}{C.RESET} "
                f"SG={C.CYAN}{final_sg_sym}{C.RESET} ({final_sg_num}) "
                f"E={C.WHITE}{final_energy:.4f}{C.RESET} eV "
                f"E/atom={C.WHITE}{energy_per_atom:.4f}{C.RESET} eV/atom{converged_str}",
                flush=True,
            )
        else:
            logger.info(
                "Crystal generation complete: %s, SG=%s (#%d), energy=%.4f eV, E/atom=%.4f eV/atom",
                formula,
                final_sg_sym,
                final_sg_num,
                final_energy,
                energy_per_atom,
            )

        resp: Dict[str, Any] = {
            "formula": formula,
            "structure": structure,
            "requested_space_group": space_group,
            "selected_space_group": best_sg,
            "space_group_randomly_selected": was_randomly_selected,
            "requested_space_group_symbol": requested_space_group_symbol,
            "final_space_group": final_sg_num,
            "final_space_group_symbol": final_sg_sym,
            "space_group_changed": final_sg_num != best_sg,
            "num_trials": num_trials,
            "best_crystal_energy": final_energy,
            "best_crystal_score": best_score,
            "score_breakdown": best_breakdown,
            "candidate_source": best_crystal.source,
            "candidate_metadata": dict(best_crystal.metadata),
            "geometry_optimized": optimize_geometry,
            "symmetry_refined": refine_symmetry and optimize_geometry,
            "generation_stats": generation_stats,
            "filename": filename,
            "name": name,
            "description": description,
            # Additional relaxed trials (polymorphs) - populated when optimize_geometry=True
            "all_relaxed_trials": all_relaxed_trials,
        }
        if pending_rerelax is not None:
            resp["pending_rerelax"] = pending_rerelax
            resp["_pending_rerelax_was_snapped"] = pending_rerelax_was_snapped
        if serialize_output:
            resp["cif_content"] = cif_text
            resp["cif_base64"] = cif64
        if optimize_geometry:
            resp["optimization_steps"] = optimization_steps
            resp["final_fmax"] = best_fmax
        if mem_trace and rss_gen_start is not None:
            rss_gen_end = rss_mb()
            logger.info(
                "[mem] generate end %s: RSS %.0f -> %.0f MiB (delta %+0.f)",
                formula,
                rss_gen_start,
                rss_gen_end,
                rss_gen_end - rss_gen_start,
            )
        return resp

    def apply_rerelaxed(
        self,
        resp: Dict[str, Any],
        relaxed: Optional[Tuple[Structure, float, int, float]],
    ) -> Dict[str, Any]:
        """Fold a deferred symmetry re-relaxation into a selection response.

        Counterpart of ``relax_and_select(..., defer_symmetry_rerelax=True)``:
        ``relaxed`` is the relaxation of ``resp["pending_rerelax"]``. If it
        failed, or if symmetry snapping pushed the energy per atom above the
        unpolished winner by more than 2 meV/atom, keep the unrefined winner.
        """
        resp.pop("pending_rerelax", None)
        was_snapped = bool(resp.pop("_pending_rerelax_was_snapped", False))
        if relaxed is None or not np.isfinite(relaxed[1]):
            return resp

        structure, energy, steps, final_fmax = relaxed
        if was_snapped and "structure" in resp and "best_crystal_energy" in resp:
            prev_epa = resp["best_crystal_energy"] / max(len(resp["structure"]), 1)
            new_epa = energy / max(len(structure), 1)
            if new_epa > prev_epa + 0.002:
                logger.debug(
                    "Rejected deferred symmetry-snapped polish for %s (%.4f > %.4f eV/atom)",
                    resp.get("formula", "?"),
                    new_epa,
                    prev_epa,
                )
                return resp

        spg = SpacegroupAnalyzer(structure, symprec=SYMPREC)
        resp["structure"] = structure
        resp["best_crystal_energy"] = energy
        resp["final_space_group"] = spg.get_space_group_number()
        resp["final_space_group_symbol"] = spg.get_space_group_symbol()
        resp["space_group_changed"] = (
            resp["final_space_group"] != resp["selected_space_group"]
        )
        resp["optimization_steps"] = resp.get("optimization_steps", 0) + steps
        resp["final_fmax"] = final_fmax
        return resp

    def _generate_crystal_iterative(
        self,
        formula: str,
        max_iterations: int,
        num_trials: int,
        convergence_threshold: float,
        top_k_spacegroups: Optional[int],
        symmetry_weight: float,
        symmetry_bias: float,
        crystal_systems: Optional[List[str]],
        min_distance_filter: Optional[float],
        volume_bounds: Tuple[float, float],
        preserve_symmetry: bool,
        optimization_max_steps: int,
        optimization_fmax: float,
        trajectory_interval: int,
        optimization_optimizer: str = "fire",
        show_progress: bool = False,
        serialize_output: bool = True,
    ) -> Dict[str, Any]:
        """Internal iterative crystal generation (called when max_iterations > 1)."""
        logger.info(
            "Starting iterative generation for %s (max_iterations=%d)",
            formula,
            max_iterations,
        )

        elements, counts = parse_chemical_formula(formula)
        compatible = self.get_compatible_space_groups(elements, counts)
        if not compatible:
            raise ValueError(
                f"No compatible space groups found for composition {formula}"
            )

        iteration_history: List[Dict[str, Any]] = []
        best_structure: Optional[Structure] = None
        best_energy = float("inf")
        best_epa = float("inf")
        best_sg = None
        detected_sg = None
        converged = False

        for iteration in range(max_iterations):
            logger.info(
                "=== Iteration %d/%d ===",
                iteration + 1,
                max_iterations,
            )

            # Determine space groups to try
            if iteration == 0:
                # First iteration: try top K space groups
                target_sg = None  # Will use multi_spacegroup mode
                logger.info(
                    "First iteration: exploring up to %d space groups",
                    top_k_spacegroups or num_trials,
                )
            else:
                # Later iterations: use detected space group from previous iteration
                target_sg = detected_sg
                logger.info(
                    "Iteration %d: regenerating in detected space group %d",
                    iteration + 1,
                    target_sg,
                )

            # Generate and optimize (single-shot, max_iterations=1)
            try:
                result = self.generate_crystal(
                    formula=formula,
                    space_group=target_sg,
                    num_trials=num_trials,
                    optimize_geometry=True,
                    multi_spacegroup=(iteration == 0),
                    top_k_spacegroups=top_k_spacegroups,
                    symmetry_weight=symmetry_weight,
                    symmetry_bias=symmetry_bias,
                    crystal_systems=crystal_systems if iteration == 0 else None,
                    refine_symmetry=not preserve_symmetry,
                    min_distance_filter=min_distance_filter,
                    volume_bounds=volume_bounds,
                    preserve_symmetry=preserve_symmetry,
                    max_iterations=1,  # Single-shot for each iteration
                    optimization_max_steps=optimization_max_steps,
                    optimization_fmax=optimization_fmax,
                    optimization_optimizer=optimization_optimizer,
                    trajectory_interval=trajectory_interval,
                    show_progress=show_progress,
                    serialize_output=False,
                )
            except Exception as e:
                logger.warning("Iteration %d failed: %s", iteration + 1, e)
                if iteration == 0:
                    raise  # First iteration must succeed
                break

            current_energy = result["best_crystal_energy"]
            current_sg = result["final_space_group"]
            current_structure = self.get_structure()
            current_epa = current_energy / max(len(current_structure), 1)

            # Log iteration results (per atom so different Z are comparable)
            energy_delta = best_epa - current_epa if best_epa != float("inf") else 0
            logger.info(
                "Iteration %d result: SG=%d (%s), energy=%.4f eV (%.4f eV/atom, Δ=%.4f eV/atom)",
                iteration + 1,
                current_sg,
                result["final_space_group_symbol"],
                current_energy,
                current_epa,
                energy_delta,
            )

            # Record iteration
            iteration_history.append(
                {
                    "iteration": iteration + 1,
                    "target_space_group": target_sg,
                    "final_space_group": current_sg,
                    "final_space_group_symbol": result["final_space_group_symbol"],
                    "energy": current_energy,
                    "energy_per_atom": current_epa,
                    "energy_delta": energy_delta,
                    "optimization_steps": result.get("optimization_steps", 0),
                    "generation_stats": result.get("generation_stats", {}),
                }
            )

            # Check for improvement (per atom)
            if current_epa < best_epa:
                improvement = best_epa - current_epa
                logger.info(
                    "New best structure found! Energy improved by %.4f eV/atom",
                    improvement,
                )
                best_structure = current_structure
                best_energy = current_energy
                best_epa = current_epa
                best_sg = current_sg

                # Check convergence
                if improvement < convergence_threshold and iteration > 0:
                    logger.info(
                        "Converged: energy improvement %.4f eV/atom < threshold %.4f eV/atom",
                        improvement,
                        convergence_threshold,
                    )
                    converged = True
                    break
            else:
                logger.info(
                    "No improvement in iteration %d (energy %.4f vs best %.4f)",
                    iteration + 1,
                    current_energy,
                    best_energy,
                )
                # No improvement - maybe we found a local minimum
                if iteration > 0:
                    logger.info("Stopping: no improvement after refinement")
                    break

            # Detect symmetry for next iteration
            try:
                spg = SpacegroupAnalyzer(current_structure, symprec=SYMPREC)
                detected_sg = spg.get_space_group_number()
                logger.info(
                    "Detected symmetry for next iteration: SG %d (%s)",
                    detected_sg,
                    spg.get_space_group_symbol(),
                )
            except Exception as e:
                logger.warning("Symmetry detection failed: %s", e)
                detected_sg = best_sg

        # Set final structure
        if best_structure is not None:
            self.set_structure(best_structure, add_to_trajectory=True)

        # Final analysis
        final_spg = SpacegroupAnalyzer(best_structure, symprec=SYMPREC)
        final_sg_num = final_spg.get_space_group_number()
        final_sg_sym = final_spg.get_space_group_symbol()

        cif_text = None
        cif64 = None
        if serialize_output:
            cif_text = str(CifWriter(best_structure, symprec=SYMPREC))
            cif64 = base64.b64encode(cif_text.encode("utf-8")).decode("utf-8")

        filename = f"{formula}_{final_sg_sym.replace('/', '-')}.cif"
        name = f"{formula} ({final_sg_sym})"
        description = (
            f"{formula} (iterative: {len(iteration_history)} iterations, "
            f"{'converged' if converged else 'max iterations'}, "
            f"final SG: {final_sg_sym} #{final_sg_num})"
        )

        logger.info(
            "Iterative generation complete: %d iterations, %s, final SG=%s (#%d), energy=%.4f eV",
            len(iteration_history),
            "converged" if converged else "max iterations reached",
            final_sg_sym,
            final_sg_num,
            best_energy,
        )

        response = {
            "formula": formula,
            "final_space_group": final_sg_num,
            "final_space_group_symbol": final_sg_sym,
            "best_crystal_energy": best_energy,
            "converged": converged,
            "num_iterations": len(iteration_history),
            "iteration_history": iteration_history,
            "filename": filename,
            "name": name,
            "description": description,
        }
        if serialize_output:
            response["cif_content"] = cif_text
            response["cif_base64"] = cif64
        return response

    # -------------------- Structure description / IO --------------------

    def _describe_structure(self, structure: Structure) -> Dict[str, Any]:
        """Get detailed description (composition, space group, lattice, Wyckoff sites)."""
        # Refine via CIF roundtrip to stabilize symmetry
        writer = CifWriter(
            structure,
            symprec=SYMPREC,
            write_magmoms=False,
            significant_figures=8,
            write_site_properties=False,
            refine_struct=True,
        )
        refined_structure = Structure.from_str(str(writer), fmt="cif")

        # Build PyXtal object for Wyckoff info
        atoms = _atoms_from_structure(refined_structure)
        crystal = pyxtal()
        crystal.from_seed(atoms)
        if not crystal.valid:
            raise ValueError(
                "Failed to create valid pyxtal structure from input structure"
            )

        space_group_number = crystal.group.number
        group = Group(space_group_number, dim=3)

        a, b, c, alpha, beta, gamma = crystal.lattice.get_para()
        composition = refined_structure.composition.reduced_formula

        wyckoff_sites = []
        for site in crystal.atom_sites:
            element = str(site.specie)
            coords = site.position if hasattr(site, "position") else [0.0, 0.0, 0.0]
            wp = site.wp
            label = f"{wp.multiplicity}{wp.letter}" if wp else "unknown"
            # Ensure site symmetry is computed (pyxtal populates wp.site_symm)
            try:
                wp.get_site_symmetry()
                site_symm = wp.site_symm
            except Exception:
                site_symm = "?"
            wyckoff_sites.append(
                {
                    "element": element,
                    "coordinates": [float(x) for x in coords],
                    "wyckoff_position": label,
                    "site_symmetry": site_symm,
                }
            )

        return {
            "composition": composition,
            "space_group": {
                "number": space_group_number,
                "symbol": group.symbol,
                "name": group.symbol,
            },
            "lattice": {
                "a": float(a),
                "b": float(b),
                "c": float(c),
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "crystal_system": getattr(group, "lattice_type", None),
            },
            "wyckoff_sites": wyckoff_sites,
        }

    def describe_crystal_from_file(
        self, file_url: str, filename: str
    ) -> Dict[str, Any]:
        """Get detailed description of a crystal structure from a file URL."""
        resp = requests.get(file_url, timeout=30)
        resp.raise_for_status()

        ext = Path(filename).suffix.lstrip(".").lower()
        atoms = ase_read(io.BytesIO(resp.content), format=ext or None)
        if isinstance(atoms, list):
            atoms = atoms[0]
        atoms.pbc = True

        structure = _atoms_to_structure_wrapped(atoms)
        return self._describe_structure(structure)

    def create_cif_from_description(
        self, crystal_description: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create a CIF file from a crystal description object."""
        # Canonical structure build
        try:
            structure = _structure_from_description_like(crystal_description)
        except Exception as e:
            raise ValueError(f"Failed to reconstruct crystal structure: {e}")

        # CIF text (symmetry-bearing)
        cif_text = str(CifWriter(structure, symprec=SYMPREC))

        # Symmetry enrichment
        symmetry_info: Optional[Dict[str, Any]] = None
        actual_comp = None
        sg_symbol = None
        sg_number = None

        try:
            structure = Structure.from_str(cif_text, fmt="cif")
            spg = SpacegroupAnalyzer(structure, symprec=SYMPREC)
            symmetry_info = {
                "space_group_number": spg.get_space_group_number(),
                "space_group_symbol": spg.get_space_group_symbol(),
                "crystal_system": spg.get_crystal_system(),
                "point_group": spg.get_point_group_symbol(),
                "is_centrosymmetric": spg.is_laue(),
                "composition": structure.composition.reduced_formula,
            }
            actual_comp = symmetry_info["composition"]
            sg_symbol = symmetry_info["space_group_symbol"]
            sg_number = symmetry_info["space_group_number"]
        except Exception:
            actual_comp = crystal_description.get("composition", "unknown")
            sg_symbol = crystal_description["space_group"].get("symbol", "?")
            sg_number = crystal_description["space_group"].get("number", "?")

        cif64 = base64.b64encode(cif_text.encode("utf-8")).decode("utf-8")
        filename = f"{actual_comp}_{str(sg_symbol).replace('/', '-')}.cif"
        name = f"{actual_comp} ({sg_symbol})"
        description = (
            f"Crystal from description (space group: {sg_symbol} #{sg_number}, "
            f"crystal system: {symmetry_info['crystal_system'] if symmetry_info else crystal_description['lattice'].get('crystal_system', 'unknown')}, "
            f"point group: {symmetry_info['point_group'] if symmetry_info else 'unknown'})"
        )

        result: Dict[str, Any] = {
            "name": name,
            "description": description,
            "composition": actual_comp,
            "space_group": crystal_description["space_group"],
            "cif_content": cif_text,
            "cif_base64": cif64,
            "filename": filename,
        }
        if symmetry_info:
            result["symmetry_info"] = symmetry_info
        return result

    # -------------------- Crystal mutation methods --------------------

    def mutate_crystal(
        self,
        operations: List[Dict[str, Any]],
        repair: bool = True,
        min_distance: float = 0.8,
    ) -> None:
        """Apply a sequence of mutation operations to the internal crystal structure.

        Each operation is tracked individually as a separate trajectory frame.
        """
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )

        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=self._current_structure,
                frame_type="mutation_sequence_start",
                operation="mutate_crystal",
                parameters={
                    "operations": operations,
                    "repair": repair,
                    "min_distance": min_distance,
                },
                metadata={
                    "step": "sequence_start",
                    "total_operations": len(operations),
                },
            )

        current = self._current_structure.copy()

        # Apply each operation individually and track as separate frame
        for i, op_dict in enumerate(operations):
            if "op" not in op_dict:
                raise ValueError(f"Operation dict missing 'op': {op_dict}")

            op_name = op_dict["op"]
            params = {k: v for k, v in op_dict.items() if k != "op"}

            if not hasattr(self.crystal_ops, op_name):
                raise ValueError(f"Unknown operation: {op_name}")

            method = getattr(self.crystal_ops, op_name)

            try:
                # Track before applying operation
                if self.enable_trajectory:
                    self._add_trajectory_frame(
                        structure=current,
                        frame_type="mutation_operation_start",
                        operation=op_name,
                        parameters=params,
                        metadata={
                            "step": f"op_{i+1}_start",
                            "operation_index": i,
                            "operation_name": op_name,
                            "total_operations": len(operations),
                        },
                    )

                # Apply the operation
                current = method(current, **params)

                # Track after applying operation
                if self.enable_trajectory:
                    self._add_trajectory_frame(
                        structure=current,
                        frame_type="mutation_operation_applied",
                        operation=op_name,
                        parameters=params,
                        metadata={
                            "step": f"op_{i+1}_applied",
                            "operation_index": i,
                            "operation_name": op_name,
                            "total_operations": len(operations),
                        },
                    )

            except Exception as e:
                logger.error("Error during operation %s (index %d): %s", op_name, i, e)
                logger.debug("Operation parameters: %s", params)
                logger.debug("Current structure sites: %d", len(current))
                raise

        # Track end of sequence
        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=current,
                frame_type="mutation_sequence_applied",
                operation="mutate_crystal",
                parameters={
                    "operations": operations,
                    "repair": repair,
                    "min_distance": min_distance,
                },
                metadata={"step": "sequence_applied", "repair_applied": False},
            )

        # Apply repair if requested
        if repair:
            repaired = self.crystal_ops.repair_structure(current, min_distance)
            if self.enable_trajectory:
                self._add_trajectory_frame(
                    structure=repaired,
                    frame_type="mutation_sequence_repaired",
                    operation="mutate_crystal",
                    parameters={
                        "operations": operations,
                        "repair": repair,
                        "min_distance": min_distance,
                    },
                    metadata={"step": "sequence_repaired", "repair_applied": True},
                )
            current = repaired

        self.set_structure(current, add_to_trajectory=False)

    def scale_lattice(
        self,
        scale_factor: Union[float, Tuple[float, float, float]],
        isotropic: bool = True,
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )

        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=self._current_structure,
                frame_type="mutation_start",
                operation="scale_lattice",
                parameters={"scale_factor": scale_factor, "isotropic": isotropic},
                metadata={"step": "pre_scale"},
            )

        mutated = self.crystal_ops.scale_lattice(
            self._current_structure, scale_factor, isotropic
        )

        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=mutated,
                frame_type="mutation_applied",
                operation="scale_lattice",
                parameters={"scale_factor": scale_factor, "isotropic": isotropic},
                metadata={"step": "post_scale"},
            )

        self.set_structure(mutated, add_to_trajectory=False)

    def shear_lattice(self, angle_deltas: Tuple[float, float, float]) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=self._current_structure,
                frame_type="mutation_start",
                operation="shear_lattice",
                parameters={"angle_deltas": angle_deltas},
                metadata={"step": "pre_shear"},
            )
        mutated = self.crystal_ops.shear_lattice(self._current_structure, angle_deltas)
        if self.enable_trajectory:
            self._add_trajectory_frame(
                structure=mutated,
                frame_type="mutation_applied",
                operation="shear_lattice",
                parameters={"angle_deltas": angle_deltas},
                metadata={"step": "post_shear"},
            )
        self.set_structure(mutated, add_to_trajectory=False)

    def change_space_group(
        self, target_space_group: int, symprec: float = SYMPREC
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.change_space_group(
            self._current_structure, target_space_group, symprec
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def symmetry_break(
        self,
        displacement_scale: float = 0.01,
        angle_perturbation: float = 0.1,
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.symmetry_break(
            self._current_structure, displacement_scale, angle_perturbation
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def substitute(
        self,
        element_from: str,
        element_to: str,
        fraction: float = 1.0,
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.substitute(
            self._current_structure, element_from, element_to, fraction
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def add_site(
        self,
        element: str,
        coordinates: Tuple[float, float, float],
        coords_are_cartesian: bool = False,
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.add_site(
            self._current_structure, element, coordinates, coords_are_cartesian
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def remove_site(
        self,
        site_indices: Optional[List[int]] = None,
        element: Optional[str] = None,
        max_remove: Optional[int] = None,
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.remove_site(
            self._current_structure, site_indices, element, max_remove
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def move_site(
        self,
        site_index: int,
        displacement: Optional[Tuple[float, float, float]] = None,
        new_coordinates: Optional[Tuple[float, float, float]] = None,
        coords_are_cartesian: bool = False,
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.move_site(
            self._current_structure,
            site_index,
            displacement,
            new_coordinates,
            coords_are_cartesian,
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def jitter_sites(self, sigma: float = 0.01, element: Optional[str] = None) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.jitter_sites(self._current_structure, sigma, element)
        self.set_structure(mutated, add_to_trajectory=True)

    def prune_overlaps(self, min_distance: float = 1.0) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.prune_overlaps(self._current_structure, min_distance)
        self.set_structure(mutated, add_to_trajectory=True)

    def supercell(
        self,
        scaling_matrix: Union[int, Tuple[int, int, int], List[List[int]]],
    ) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.supercell(self._current_structure, scaling_matrix)
        self.set_structure(mutated, add_to_trajectory=True)

    def shrink_to_primitive(self) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.shrink_to_primitive(self._current_structure)
        self.set_structure(mutated, add_to_trajectory=True)

    def repair_structure(self, min_distance: float = 0.8) -> None:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        mutated = self.crystal_ops.repair_structure(
            self._current_structure, min_distance
        )
        self.set_structure(mutated, add_to_trajectory=True)

    def validate_structure(self) -> bool:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        return self.crystal_ops.validate_structure(self._current_structure)

    # -------------------- Structure management --------------------

    def set_structure(
        self, structure: Structure, add_to_trajectory: bool = True
    ) -> None:
        """Set the internal structure and update PyXtal object."""
        self._current_structure = structure.copy()

        try:
            atoms = _atoms_from_structure(structure)
            self._current_pyxtal = pyxtal()
            self._current_pyxtal.from_seed(atoms)
        except Exception as e:
            logger.warning("Could not create pyxtal object from structure: %s", e)
            self._current_pyxtal = None

        if add_to_trajectory and self.enable_trajectory:
            frame_type = (
                "initial"
                if len(self._trajectory_structures) == 0
                else "structure_update"
            )
            self._add_trajectory_frame(
                structure=structure,
                frame_type=frame_type,
                metadata={"source": "set_structure"},
            )

    def get_structure(self) -> Optional[Structure]:
        return (
            self._current_structure.copy()
            if self._current_structure is not None
            else None
        )

    def calculate_energy(self) -> float:
        """Calculate the potential energy of the current structure.

        Returns:
            Energy in eV.

        Raises:
            ValueError: If no structure is set.
        """
        if self._current_structure is None:
            raise ValueError(
                "No structure set. Call generate_crystal() or set_structure() first."
            )

        atoms = _atoms_from_structure(self._current_structure)
        atoms.calc = self.calculator
        return atoms.get_potential_energy()

    def load_structure_from_file(self, file_url: str, filename: str) -> None:
        resp = requests.get(file_url, timeout=30)
        resp.raise_for_status()

        ext = Path(filename).suffix.lstrip(".").lower()
        atoms = ase_read(io.BytesIO(resp.content), format=ext or None)
        if isinstance(atoms, list):
            atoms = atoms[0]
        atoms.pbc = True
        structure = _atoms_to_structure_wrapped(atoms)
        self.set_structure(structure)

    def from_json(self, crystal_data: Dict[str, Any]) -> None:
        """Load crystal structure from JSON representation and set as internal structure."""
        try:
            structure = _structure_from_description_like(crystal_data)
        except Exception as e:
            raise ValueError(f"Failed to reconstruct crystal structure from JSON: {e}")
        self.set_structure(structure)

    def to_json(self) -> Dict[str, Any]:
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )
        return self._describe_structure(self._current_structure)

    def has_structure(self) -> bool:
        return self._current_structure is not None

    def summary(self) -> Dict[str, Any]:
        """Get a comprehensive summary of the current structure.

        Returns:
            Dictionary containing structure composition, space group analysis,
            lattice parameters, and other structural properties.
        """
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )

        structure = self._current_structure

        # Basic composition and structure info
        composition = structure.composition
        formula = composition.reduced_formula
        num_sites = len(structure)
        volume = structure.volume
        density = structure.density

        # Lattice parameters
        lattice = structure.lattice
        a, b, c = lattice.lengths
        alpha, beta, gamma = lattice.angles

        # Space group analysis
        spg_info = None
        try:
            spg_analyzer = SpacegroupAnalyzer(structure, symprec=SYMPREC)
            spg_info = {
                "number": spg_analyzer.get_space_group_number(),
                "symbol": spg_analyzer.get_space_group_symbol(),
                "crystal_system": spg_analyzer.get_crystal_system(),
                "point_group": spg_analyzer.get_point_group_symbol(),
                "is_centrosymmetric": spg_analyzer.is_laue(),
                "symmetry_operations": len(spg_analyzer.get_symmetry_operations()),
            }
        except Exception as e:
            logger.warning("Space group analysis failed: %s", e)
            spg_info = {"error": str(e)}

        # Energy calculation if possible
        energy = None
        try:
            atoms = _atoms_from_structure(structure)
            atoms.calc = self.calculator
            energy = float(atoms.get_potential_energy())
        except Exception as e:
            logger.debug("Energy calculation failed: %s", e)

        # Element analysis
        element_counts = {}
        for site in structure:
            element = str(site.specie)
            element_counts[element] = element_counts.get(element, 0) + 1

        # Coordination analysis
        coord_info = None
        try:
            cnn = CrystalNN()
            coord_list = []
            for i in range(len(structure)):
                try:
                    cn = cnn.get_cn(structure, i)
                    coord_list.append(cn)
                except:
                    coord_list.append(0)

            coord_info = {
                "mean_coordination": float(np.mean(coord_list)),
                "std_coordination": float(np.std(coord_list)),
                "min_coordination": int(np.min(coord_list)),
                "max_coordination": int(np.max(coord_list)),
            }
        except Exception as e:
            logger.debug("Coordination analysis failed: %s", e)
            coord_info = {"error": str(e)}

        # Structure quality metrics
        try:
            # Check for overlapping atoms
            min_distances = []
            for i in range(len(structure)):
                for j in range(i + 1, len(structure)):
                    dist = structure.get_distance(i, j)
                    min_distances.append(dist)

            min_distance = min(min_distances) if min_distances else 0.0
            has_overlaps = min_distance < 0.5  # Arbitrary threshold

            quality_metrics = {
                "min_interatomic_distance": float(min_distance),
                "has_potential_overlaps": has_overlaps,
                "volume_per_atom": float(volume / num_sites),
            }
        except Exception as e:
            logger.debug("Quality metrics calculation failed: %s", e)
            quality_metrics = {"error": str(e)}

        # Trajectory info if available
        trajectory_info = None
        if self.enable_trajectory and self._trajectory_structures:
            trajectory_info = {
                "total_frames": len(self._trajectory_structures),
                "created_at": self._trajectory_info.get("created_at"),
                "random_seed": self._trajectory_info.get("random_seed"),
            }

        summary = {
            "formula": formula,
            "composition": {
                "reduced_formula": formula,
                "element_counts": element_counts,
                "total_sites": num_sites,
            },
            "lattice": {
                "a": float(a),
                "b": float(b),
                "c": float(c),
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "volume": float(volume),
                "density": float(density),
            },
            "space_group": spg_info,
            "coordination": coord_info,
            "quality_metrics": quality_metrics,
            "energy": energy,
            "trajectory": trajectory_info,
        }

        return summary

    # -------------------- Branching / comparison --------------------

    def copy(self) -> "GGen":
        """Create a deep copy of the GGen instance (without copying trajectory)."""
        new_ggen = GGen(
            calculator=self.calculator,
            random_seed=self.random_seed,
            enable_trajectory=self.enable_trajectory,
        )
        if self._current_structure is not None:
            new_ggen._current_structure = self._current_structure.copy()
        if self._current_pyxtal is not None:
            try:
                atoms = _atoms_from_structure(self._current_structure)
                new_ggen._current_pyxtal = pyxtal()
                new_ggen._current_pyxtal.from_seed(atoms)
            except Exception as e:
                logger.warning("Could not recreate pyxtal object in copy: %s", e)
                new_ggen._current_pyxtal = None
        new_ggen.crystal_ops = Operations(random_seed=self.random_seed)
        return new_ggen

    def branch(self, name: Optional[str] = None) -> "GGen":
        branched = self.copy()
        branched._branch_name = name or f"branch_{id(branched)}"
        return branched

    def get_branch_name(self) -> Optional[str]:
        return getattr(self, "_branch_name", None)

    def compare_branches(
        self, other_ggen: "GGen", method: str = "combined"
    ) -> Dict[str, Any]:
        if self._current_structure is None:
            raise ValueError("This GGen instance has no structure loaded")
        if other_ggen._current_structure is None:
            raise ValueError("The other GGen instance has no structure loaded")
        return self.calculate_similarity(other_ggen._current_structure, method=method)

    def calculate_similarity(
        self,
        other_structure: Union[Structure, str, dict],
        method: str = "fingerprint",
        tolerance: float = 0.1,
    ) -> Dict[str, Any]:
        """Calculate similarity between current structure and another structure.

        Args:
            other_structure: Structure to compare with (Structure, CIF string, or JSON dict)
            method: Similarity method - 'structural', 'compositional', 'symmetry', 'combined', or 'fingerprint'
            tolerance: Tolerance for structural comparisons (Å for lengths, ×10 for angles)

        Note: `tolerance` here is interpreted in Å for lattice lengths
        and scaled (×10) for angles, consistent with prior behavior.
        """
        if self._current_structure is None:
            raise ValueError(
                "No structure loaded. Use set_structure() or from_json() first."
            )

        # Parse other structure
        if isinstance(other_structure, str):
            try:
                other_struct = Structure.from_str(other_structure, fmt="cif")
            except Exception as e:
                raise ValueError(f"Failed to parse CIF string: {e}")
        elif isinstance(other_structure, dict):
            tmp = GGen()
            tmp.from_json(other_structure)
            other_struct = tmp.get_structure()
            if other_struct is None:
                raise ValueError("Failed to create structure from JSON")
        elif isinstance(other_structure, Structure):
            other_struct = other_structure
        else:
            raise ValueError(
                "other_structure must be a Structure, CIF string, or JSON dict"
            )

        current_struct = self._current_structure

        try:
            fp1 = get_structure_fingerprint(current_struct)
            fp2 = get_structure_fingerprint(other_struct)
            similarity = (1 - cosine(fp1, fp2)) * 100
            score = max(0.0, similarity)  # Ensure non-negative
        except Exception as e:
            logger.warning("Fingerprint calculation failed: %s", e)
            score = 0.0

        return {
            "similarity": float(round(score, 2)),
            "score": float(round(score, 2) / 100),
        }
