"""Configuration schema (YAML -> validated settings).

Principles (docs/configuration.md lists every key with the basis of its default):

* every setting can be changed in the YAML;
* every setting has a default, and the default is the recommended value;
* ``auto`` is used only where the value has to be computed from the input (restraint
  atoms, GPUs, box shape, membrane orientation); everything else is a plain value.

Only ``system.protein`` and ``system.ligand`` are required. Keys set to ``auto`` are
resolved by :mod:`cufep.config.auto`; the resolved configuration is written next to the
results.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Auto = Literal["auto"]

#: Recommended lambda values of the vanish stage (0 = Lennard-Jones on, 1 = off). These and the
#: evenly spaced restrain and discharge stages are the defaults of OpenFE's ABFE protocol, which
#: uses the same soft-core form and replica exchange: 30 windows for the complex leg and 14 for
#: the solvent leg (windows at stage boundaries are shared).
RECOMMENDED_VANISH_COMPLEX = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
RECOMMENDED_VANISH_SOLVENT = [0.0, 0.12, 0.24, 0.36, 0.48, 0.6, 0.7, 0.77, 0.85, 1.0]

#: the start of the complex leg of adaptive lambda scheduling: the rows of the bound leg of Table
#: S1 of Wu, König, Boresch and Cossins 2025, the table the path `staged` is read from. Coul (the
#: discharge stage) rises from 0 to 1 in its rows 0 to 20, in steps of 0.05: 21 evenly spaced
#: windows. vdW (the vanish stage) rises from 0 to 1 in its rows 20 to 63: these 44 values,
#: rounded to the candidates. Run on both benchmark sets (2026-12-16)
START_VANISH_COMPLEX = [0.0, 0.04, 0.08, 0.1, 0.13, 0.15, 0.18, 0.2, 0.22, 0.25, 0.27, 0.29, 0.32,
                        0.34, 0.37, 0.39, 0.42, 0.44, 0.47, 0.5, 0.52, 0.55, 0.57, 0.59, 0.62,
                        0.64, 0.66, 0.67, 0.69, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.79,
                        0.8, 0.81, 0.83, 0.86, 0.89, 0.93, 1.0]

#: A stage is given either as a number of lambda windows or as the lambda values themselves.
StageWindows = int | list[float]


def _check_stage(value):
    if isinstance(value, bool):
        raise ValueError("give a number of lambda windows or a list of lambda values")
    if isinstance(value, int):
        if value < 2:
            raise ValueError("a stage needs at least two lambda windows (its start and its end)")
        return value
    values = [float(x) for x in value]
    if len(values) < 2 or abs(values[0]) > 1e-9 or abs(values[-1] - 1.0) > 1e-9 \
            or any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("the lambda values of a stage must increase from 0.0 (start of the stage) to 1.0 (its end)")
    return values


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SystemConfig(_Section):
    protein: Path
    ligand: Path
    experiment: Path | None = Field(default=None, exclude_if=lambda value: value is None)
    use_sdf_experiment: bool = Field(default=True, exclude_if=lambda value: value)
    #: optional cofactors as SDF files (kept in both end states of the complex leg)
    cofactors: list[Path] = Field(default_factory=list)
    #: entire noncovalent PDB chains with explicit bonds, orders and hydrogens, parameterized as molecules
    cofactor_chains: list[str] = Field(default_factory=list)
    #: restrict a multi-record SDF to these ligand names (default: all records)
    ligand_names: list[str] | None = None


class MembraneConfig(_Section):
    #: build a lipid bilayer around the protein? The user decides; cuFEP does not guess.
    enabled: bool = False
    #: how the membrane plane is found when enabled: auto = at least two of the built-in
    #: methods must agree; input = the PDB is already oriented (membrane normal along z,
    #: membrane centre at z = 0); or one method by name
    orientation: Literal["auto", "input", "transfer", "slab", "memembed"] = "auto"
    lipid: str = "POPC"
    padding_nm: float = 1.5
    #: unrestrained MD of the bilayer before the alchemical run (replaces pre_equilibration md_ns)
    equilibration_ns: float = 10.0
    #: what the alchemical run of the complex leg is made in when a bilayer is built: bilayer = the
    #: complex in the bilayer; water = the complex in water, prepared from the same pose as a soluble
    #: complex is, while the MD from which the restraint is chosen (restraints.selection:
    #: interactions) still runs in the bilayer. cuFEP's own, to see what the bilayer does to a result
    complex_leg: Literal["bilayer", "water"] = "bilayer"
    #: water model of the system with the bilayer; null = forcefield.water. Another model than
    #: forcefield.water only with complex_leg: water, where the bilayer is the system of the MD from
    #: which the restraint is chosen and no free energy is computed in it. cuFEP's own
    water: str | None = None

    @property
    def in_complex_leg(self) -> bool:
        """Whether the alchemical run of the complex leg is made in a bilayer."""
        return bool(self.enabled) and self.complex_leg == "bilayer"

    @property
    def for_restraint_only(self) -> bool:
        """Whether a bilayer is built for the MD of the restraint alone (``complex_leg: water``)."""
        return bool(self.enabled) and self.complex_leg == "water"


class ForceFieldConfig(_Section):
    protein: str = "amber14/protein.ff14SB.xml"
    water: str = "amber14/tip3p.xml"
    lipid: str = "amber19/lipid21.xml"
    ligand: str = "openff-2.2.1"
    ligand_charges: Literal["am1bcc", "am1bcc-nagl"] = "am1bcc"
    cofactor_charges: Literal["am1bcc", "am1bcc-nagl"] | None = None  # None follows ligand_charges
    #: ff14SB with the Amber phosaa14SB extension, from openmmforcefields
    phosphorylated: bool = False
    #: self-contained OpenMM residue and parameter files (ffxml)
    residue_templates: list[Path] = Field(default_factory=list)
    #: Explicit inter-residue (metal, donor) atom pairs in the input PDB, each chain:residue:atom
    coordination_bonds: list[tuple[str, str]] = Field(default_factory=list)


class BackendConfig(_Section):
    name: Literal["cupotential", "openmm"] = "cupotential"
    #: backend used when the default one is unavailable or cannot run a System (found before the run, as
    #: constraints the integrator of the plugin cannot solve); a failure during a run is not repeated on it
    fallback: Literal["openmm", "none"] = "openmm"
    precision: Literal["mixed", "single", "double"] = "mixed"
    platform: Literal["CUDA", "CPU", "Reference", "OpenCL"] = "CUDA"


class ThermodynamicsConfig(_Section):
    temperature_K: float = 298.15
    pressure_bar: float = 1.0
    ionic_strength_M: float = 0.15
    ph: float = 7.4


class DynamicsConfig(_Section):
    #: used together with hydrogen mass repartitioning; if the plain MD before the alchemical
    #: run is unstable it is repeated at 2 fs and the fact is recorded
    timestep_fs: float = 4.0
    constraints: Literal["hbonds", "none"] = "hbonds"
    hmr_mass_amu: float = 3.0
    friction_per_ps: float = 1.0
    cutoff_nm: float = 0.9
    #: MD steps between the moves of the Monte Carlo barostat (OpenMM's and OpenFE's default). The
    #: replicas that share a GPU take turns in one OpenMM Context whose barostat counts the steps
    #: of the Context, so every stretch of MD that one configuration gets in one go (an iteration
    #: of a replica, a window of the precalculation) must have at least this many steps
    barostat_frequency: int = Field(default=25, ge=1)


class SolvationConfig(_Section):
    box_shape: Literal["auto", "cube", "dodecahedron"] = "auto"
    padding_complex_nm: float = 1.0
    padding_solvent_nm: float = 1.5


class InteractionsConfig(_Section):
    """``restraints.selection: interactions``: the MD from which the anchors are chosen and the
    thresholds of the rule, with the numbers of Ding et al. (arXiv:2603.22274 v3, sec. 2.1 and
    2.4; ``docs/configuration.md`` quotes them)."""

    #: unrestrained NPT trajectories of the complex, each from the end of the pre-equilibration
    trajectories: int = Field(default=4, ge=1)
    length_ns: float = Field(default=3.0, gt=0)
    #: the first part of every trajectory that is not analysed
    discard_ns: float = Field(default=1.0, ge=0)
    frame_interval_ps: float = Field(default=10.0, gt=0)
    #: an interaction is kept if it is there in this fraction of the analysed frames; the angles
    #: of a set of anchors must be in range in as many
    min_frame_fraction: float = Field(default=0.40, gt=0, le=1)
    #: the range of the angles L1-L2-L3 and P1-L1-L2 (and of the frames that give reference values)
    angle_range_deg: tuple[float, float] = (45.0, 135.0)
    #: a residue counts as of stable secondary structure if it is in more than this fraction of the frames
    stable_structure_fraction: float = Field(default=0.5, ge=0, le=1)
    #: a residue with two interactions: the second in more than this fraction of the frames of the first
    second_interaction_ratio: float = Field(default=0.6, ge=0, le=1)
    #: without anchors from interactions: the backbone nearest to the ligand, within this distance
    #: in this fraction of the frames
    fallback_frame_fraction: float = Field(default=0.15, gt=0, le=1)
    fallback_cutoff_nm: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _something_is_analysed(self):
        if not self.discard_ns < self.length_ns:
            raise ValueError(f"restraints.interactions.discard_ns = {self.discard_ns:g} ns leaves nothing of a "
                             f"trajectory of length_ns = {self.length_ns:g} ns to analyse")
        low, high = self.angle_range_deg
        if not 0.0 <= low < high <= 180.0:
            raise ValueError(f"restraints.interactions.angle_range_deg must be two angles between 0 and 180 degrees, "
                             f"the lower first, not {list(self.angle_range_deg)}")
        return self


class RestraintConfig(_Section):
    #: boresch: six harmonic terms between three atoms of the protein and three atoms of the ligand. lddm: the
    #: same six coordinates between the centres of three groups of receptor atoms and three groups of ligand
    #: atoms, their centres (and with ``force_constants: fitted`` their springs) fitted to the unrestrained MD of
    #: the complex that ``selection: interactions`` runs (:mod:`cufep.alchemy.lddm`)
    type: Literal["boresch", "lddm"] = "boresch"
    #: the six coordinates of ``type: lddm``. group_centres: Boresch's six between the centres of groups of
    #: atoms (cuFEP's own). spherical_euler: those of the paper and its reference program, the spherical
    #: coordinates of the vector between the centres of mass of receptor and ligand in the frame of the receptor
    #: and the three Euler angles of the least-squares rotation of the ligand in that frame
    #: (:class:`cufep.alchemy.lddm.SphericalEulerRestraint`)
    coordinates: Literal["group_centres", "spherical_euler"] = "group_centres"
    #: interactions: anchors from the protein-ligand interactions of unrestrained MD of the complex
    #: (the section ``interactions``); auto: anchors with the smallest fluctuations in the
    #: pre-equilibration (the search of OpenFE); manual: host_atoms and guest_atoms
    selection: Literal["interactions", "auto", "manual"] = "interactions"
    #: openfe or custom: the two values below; auto: kT / sigma^2 of each restrained coordinate over
    #: the frames the restraint is made from (the pre-equilibration; with selection interactions the
    #: analysed frames of the MD for the restraint), kept within 0.25-4 times the two values' defaults;
    #: fitted (``type: lddm``): each spring from a parabola fitted to the free energy of its coordinate in the
    #: unrestrained MD of the complex
    force_constants: Literal["openfe", "auto", "custom", "fitted"] = "openfe"
    k_r_kcal_per_A2: float = 10.0
    k_angle_kcal_per_rad2: float = 80.0
    #: manual selection: atom indices in the prepared complex (H0,H1,H2 / G0,G1,G2)
    host_atoms: list[int] | None = None
    guest_atoms: list[int] | None = None
    #: the four settings of the search of selection auto
    rmsf_cutoff_nm: float = 0.1
    host_min_distance_nm: float = 0.5
    #: also, for every selection: the backbone atoms within this distance + 0.5 nm of the ligand are
    #: the binding site in which ``ligand_rmsd_from_input_A`` is measured
    host_max_distance_nm: float = 1.5
    dssp_filter: bool = True
    #: selection interactions only
    interactions: InteractionsConfig = Field(default_factory=InteractionsConfig)

    @model_validator(mode="after")
    def _manual_anchors(self):
        if self.selection == "manual":
            for key in ("host_atoms", "guest_atoms"):
                atoms = getattr(self, key)
                if not atoms or len(atoms) != 3 or len(set(atoms)) != 3 or min(atoms) < 0:
                    raise ValueError(f"restraints.selection is 'manual': restraints.{key} must be three distinct atom "
                                     f"indices of the prepared complex (from 0), not {atoms}")
            if set(self.host_atoms) & set(self.guest_atoms):
                raise ValueError(f"restraints.host_atoms {self.host_atoms} and guest_atoms {self.guest_atoms} share "
                                 "atoms; the host atoms belong to the protein and the guest atoms to the ligand")
        return self


class AlchemyConfig(_Section):
    #: the soft-core of the Lennard-Jones interactions of the ligand with its environment, in the
    #: names of openmmtools (Pham and Shirts 2011, eq. 13, with a = 1 and c = 6):
    #: U = lambda 4 eps x (x - 1), x = 1 / (alpha (1 - lambda)^b + (r / sigma)^6)
    softcore_alpha: float = 0.5
    #: b of that form. 1: as OpenFE's protocols run it. 2: the radius of Ding et al.
    #: (arXiv:2603.22274 v3), r_eff^6 = r^6 + alpha (1 - lambda)^2 sigma^6, who use alpha = 1
    softcore_b: Literal[1, 2] = 1
    #: whether the electrostatics inside the ligand are switched off with the charges of the
    #: ligand (annihilated), as openmmtools does with exact PME and OpenFE's ABFE protocol runs,
    #: or kept at every lambda (decoupled), as cuFEP always did. The Lennard-Jones interactions
    #: inside the ligand are kept either way. Both legs of a ligand must use the same
    annihilate_electrostatics: bool = False
    #: how the Boresch restraint comes on along the complex leg (:mod:`cufep.alchemy.paths`). sequential: first,
    #: in a stage of its own (restrain), as cuFEP always did. staged: in parts while the ligand goes, by the
    #: bound leg of Table S1 of Wu et al. 2025: the three dihedral terms with the charges and the first part of
    #: the Lennard-Jones interactions, the distance with the rest of them; the two angles with the dihedral terms
    #: (cuFEP's own, the owner's decision of 2026-12-17, issue #37: the force of a dihedral without its angles
    #: grows without bound as an angle comes near a straight line; that this caused the fatal GPU errors of the
    #: plugin is the leading hypothesis). synchronous: the
    #: whole restraint linearly with the progress of the leg. staged is the default by the owner's decision of
    #: 2026-12-17, the path both benchmark sets were run with (benchmarks/results/)
    restraint_schedule: Literal["sequential", "staged", "synchronous"] = "staged"
    #: the proper torsions about the rotatable bonds of the ligand (:mod:`cufep.alchemy.torsions`). off: the
    #: force field's in every lambda window. rotatable: scaled to zero linearly with the progress of the leg, in
    #: both legs (the same decoupled ligand at the end of both). rotatable is the default by the owner's decision
    #: of 2026-12-17, as above
    torsion_softening: Literal["off", "rotatable"] = "rotatable"
    #: A charged ligand requires a matching discharge of mobile counterions in both legs (docs/charged-abfe.md).
    charge_change: Literal["reject", "counterion"] = "reject"

    @field_validator("torsion_softening", mode="before")
    @classmethod
    def _off_as_yaml_reads_it(cls, value):
        # YAML reads a bare `off` as false
        return "off" if value is False else value


class ReceptorReorganizationConfig(_Section):
    """Confine and release (Mobley, Chodera and Dill 2007; :mod:`cufep.alchemy.receptor_restraint`)."""

    #: off: the binding free energy of the complex and the solvent leg. confine_release: the complex leg is run
    #: with the receptor confined to the region of its conformations about the binding site that the unrestrained
    #: MD of the complex visits (a flat-bottomed restraint W in every lambda window), and two more legs give the
    #: free energy of switching W on without the ligand (C_apo) and with it (C_holo):
    #: dG_bind = dG_bind(confined) + C_apo - C_holo
    mode: Literal["off", "confine_release"] = "off"
    #: the region: the residues with a heavy atom within this distance of a heavy atom of the ligand
    region_cutoff_nm: float = Field(default=0.6, gt=0.0)
    #: the length a difference of a distance between C-alpha atoms is measured in
    distance_scale_nm: float = Field(default=0.1, gt=0.0)
    #: the boundary R of the flat bottom: this percentile of the distance Q from the reference over the frames
    boundary_percentile: float = Field(default=90.0, gt=0.0, le=100.0)
    #: the spring: k = RT / max(Var(Q), this)
    variance_floor: float = Field(default=0.01, gt=0.0)
    #: the lambda windows of the two legs that switch W on: its coefficient evenly from 0 to 1
    windows: int = Field(default=8, ge=2)

    @field_validator("mode", mode="before")
    @classmethod
    def _off_as_yaml_reads_it(cls, value):
        # YAML reads a bare `off` as false
        return "off" if value is False else value


class ComplexWindows(_Section):
    restrain: StageWindows = 6
    discharge: StageWindows = 11
    vanish: StageWindows = Field(default_factory=lambda: list(RECOMMENDED_VANISH_COMPLEX))

    _check = field_validator("restrain", "discharge", "vanish")(_check_stage)


class SolventWindows(_Section):
    discharge: StageWindows = 5
    vanish: StageWindows = Field(default_factory=lambda: list(RECOMMENDED_VANISH_SOLVENT))

    _check = field_validator("discharge", "vanish")(_check_stage)


class WindowsConfig(_Section):
    """Lambda windows per leg and stage: a number of windows or the lambda values.

    Lambda runs from 0 at the start of a stage to 1 at its end (restrain: restraint off to
    on; discharge: charges on to off; vanish: Lennard-Jones on to off), as OpenFE's
    ``lambda_restraints``, ``lambda_elec`` and ``lambda_vdw``.
    """

    complex: ComplexWindows = Field(default_factory=ComplexWindows)
    solvent: SolventWindows = Field(default_factory=SolventWindows)

    def for_leg(self, leg: str) -> dict[str, StageWindows]:
        section = self.complex if leg == "complex" else self.solvent
        return {name: getattr(section, name) for name in type(section).model_fields}


class ComplexInitialWindows(_Section):
    """The start of the complex leg: the rows of the bound leg of Table S1 of Wu, König, Boresch
    and Cossins 2025 (:data:`START_VANISH_COMPLEX`), the table the default path ``staged`` is read
    from: 21 windows for discharge and 44 values for vanish, after the 6 of restrain. The owner's
    decision of 2026-12-17, with which both benchmark sets were run (``benchmarks/results/``);
    the recommended windows of mode fixed (6, 11 and 15 values, 30 in all) were the start until
    then, the owner's choice of 2026-11-22 (docs/configuration.md)."""

    restrain: StageWindows = 6
    discharge: StageWindows = 21
    vanish: StageWindows = Field(default_factory=lambda: list(START_VANISH_COMPLEX))

    _check = field_validator("restrain", "discharge", "vanish")(_check_stage)


class SolventInitialWindows(_Section):
    """The start of the solvent leg: 9 evenly spaced windows are the paper's number for one lambda
    coordinate; the discharge stage starts with fewer (cuFEP's own)."""

    discharge: StageWindows = 5
    vanish: StageWindows = 9

    _check = field_validator("discharge", "vanish")(_check_stage)


class InitialWindows(_Section):
    """Windows per leg and stage with which adaptive lambda scheduling starts: a number of evenly
    spaced windows (the start of the paper), or the lambda values, which need not be evenly
    spaced and must be candidates (cuFEP's own)."""

    complex: ComplexInitialWindows = Field(default_factory=ComplexInitialWindows)
    solvent: SolventInitialWindows = Field(default_factory=SolventInitialWindows)

    def for_leg(self, leg: str) -> dict[str, StageWindows]:
        section = self.complex if leg == "complex" else self.solvent
        return {name: getattr(section, name) for name in type(section).model_fields}


class WindowLimits(_Section):
    """Largest number of lambda windows of a leg in adaptive lambda scheduling.

    100 in both legs is the owner's choice of 2026-11-21 (48 and 32 until then; the paper gives
    no limit).
    """

    complex: int = 100
    solvent: int = 100


class PrecalculationLengths(_Section):
    """A length of the precalculation of adaptive lambda scheduling for each leg, in ps."""

    complex: float = Field(ge=0.0)
    solvent: float = Field(ge=0.0)


class LegThresholds(_Section):
    """An overlap threshold of adaptive lambda scheduling for each leg."""

    complex: float = Field(gt=0.0, lt=0.5)
    solvent: float = Field(gt=0.0, lt=0.5)


class LegOverlapMatrices(_Section):
    """The overlap matrix that adaptive lambda scheduling reads, for each leg."""

    complex: Literal["stage", "pair"]
    solvent: Literal["stage", "pair"]


class LegCandidates(_Section):
    """A number of candidate lambda values per stage for each leg."""

    complex: int = Field(ge=3)
    solvent: int = Field(ge=3)


class LegModes(_Section):
    """How the lambda windows are chosen, for each leg."""

    complex: Literal["adaptive", "fixed", "thermodynamic_length", "reference_table"]
    solvent: Literal["adaptive", "fixed", "thermodynamic_length", "reference_table"]


def _of_leg(value, leg: str):
    """The value of a setting that is given once for both legs or once per leg."""
    return getattr(value, leg) if isinstance(value, _Section) else value


#: The threshold of a leg whose ``overlap_threshold`` is not given, by the overlap matrix that the
#: leg reads. A threshold means another spacing of the windows under each matrix, so the default
#: belongs to the matrix. stage: 0.18, the owner's choice of 2026-11-20 from the examples at 5 ns
#: (the paper: 0.04; at 0.20 the precalculation of the TYK2 solvent leg did not converge before
#: max_windows, 32 then). pair: 0.30, the owner's choice of 2026-11-22 for the complex leg with
#: its start. In the matrix of a stage nearly every pair of that start reads at or below 0.30 (26
#: or 27 of 29 in the three runs of the TYK2 example, 6 by the pair alone), so with
#: ``overlap_matrix: stage`` alone the rule kept adding windows (harmonic windows: to max_windows)
DEFAULT_OVERLAP_THRESHOLD = {"stage": 0.18, "pair": 0.30}


class BarOptions(_Section):
    """Limits on a single redistribution, in units of a stage and its adjacent intervals."""

    ratio_threshold: float = Field(default=1.4, ge=1.0, strict=True, allow_inf_nan=False)
    damping: float = Field(default=0.8, gt=0, le=1, strict=True)
    max_shift: float = Field(default=0.08, gt=0, lt=1, strict=True)
    max_relative_shift: float = Field(default=0.8, gt=0, lt=1, strict=True)


class AdaptivePlacement(_Section):
    """One placement choice shared by absolute and relative precalculations."""

    method: Literal["auto", "overlap", "bar", "bar_then_overlap"] = Field(
        default="auto", exclude_if=lambda m: m == "auto")
    bar_iterations: int = Field(default=0, ge=0, strict=True, exclude_if=lambda n: not n)
    bar_options: BarOptions = Field(default_factory=BarOptions, exclude_if=lambda o: not o.model_fields_set)

    @property
    def placement_method(self) -> str:
        if self.method == "auto":
            return "bar_then_overlap" if self.bar_iterations else "overlap"
        return self.method

    @property
    def bar_rounds(self) -> int:
        return self.bar_iterations or int(self.placement_method != "overlap")

    def placement_settings(self) -> dict:
        return {"method": self.placement_method, "bar_iterations": self.bar_rounds,
                "bar_options": self.bar_options.model_dump() if self.bar_options.model_fields_set else None}


class AdaptiveConfig(AdaptivePlacement):
    """Adaptive lambda scheduling (Midgley et al., J. Chem. Inf. Model. 2025, 65, 512).

    ``overlap_threshold``, ``overlap_matrix`` and ``candidates`` are one value for both legs or
    one per leg (``{complex: ..., solvent: ...}``), as the lengths of the precalculation are;
    ``initial_windows`` and ``max_windows`` are always given per leg.
    """

    #: a pair of neighbouring windows is deficient if its overlap is at or below this value. Not
    #: given, it is for each leg the threshold of the matrix that the leg reads
    #: (DEFAULT_OVERLAP_THRESHOLD): with the default matrices 0.30 in the complex leg and 0.18 in
    #: the solvent leg
    overlap_threshold: float | LegThresholds = Field(
        default_factory=lambda: LegThresholds(complex=DEFAULT_OVERLAP_THRESHOLD["pair"],
                                              solvent=DEFAULT_OVERLAP_THRESHOLD["stage"]))
    #: the overlap matrix whose element is that overlap. stage: the matrix of all windows of the
    #: stage (the paper; the solvent leg). pair: the matrix of the two neighbouring windows alone
    #: (cuFEP's own, the owner's decision of 2026-11-21; the complex leg since 2026-11-22). An
    #: element of the stage matrix is shared among all windows that overlap, so it falls when
    #: windows get closer and windows that are close enough read as deficient; the overlap of a
    #: pair alone rises to 0.5 as its windows meet
    overlap_matrix: Literal["stage", "pair"] | LegOverlapMatrices = Field(
        default_factory=lambda: LegOverlapMatrices(complex="pair", solvent="stage"))
    #: number of equally spaced candidate lambda values per stage
    candidates: int | LegCandidates = 101
    #: windows per leg and stage in the first iteration (the schedule never gets smaller than this):
    #: a number of evenly spaced windows, or the lambda values
    initial_windows: InitialWindows = Field(default_factory=InitialWindows)
    #: MD per new window in the precalculation during which energies are recorded: one number
    #: for both legs, or one per leg. The solvent leg has the paper's 50 ps. A complex leg needs
    #: longer: the pocket adapts to a partly decoupled ligand over hundreds of picoseconds, and
    #: 50 ps read the overlap there several times too high
    window_ps: float | PrecalculationLengths = Field(
        default_factory=lambda: PrecalculationLengths(complex=500.0, solvent=50.0))
    #: MD in a new window before that, not recorded; one number or one per leg
    equilibration_ps: float | PrecalculationLengths = Field(
        default_factory=lambda: PrecalculationLengths(complex=500.0, solvent=0.0))
    #: interval at which energies are recorded during that MD
    sample_interval_ps: float = Field(default=0.5, gt=0.0)
    #: how the windows of the first iteration get their start configurations. walk: a walk through
    #: them in order from the end of the pre-equilibration, ``walk_ps`` of MD in each, after which
    #: every window runs from its own. sequential: each window starts from the last configuration
    #: of the window before it. The windows of an iteration run at the same time on the available
    #: GPUs where they can; what a window starts from does not depend on that
    start_configurations: Literal["walk", "sequential"] = "walk"
    #: MD in each window of that walk
    walk_ps: float = Field(default=5.0, gt=0.0)
    #: largest number of windows per leg; reaching it ends the precalculation with a warning
    max_windows: WindowLimits = Field(default_factory=WindowLimits)

    @field_validator("overlap_threshold")
    @classmethod
    def _threshold_is_an_overlap(cls, v):
        # the overlap of two windows lies between 0 and 0.5 (the limits of a leg are in LegThresholds)
        if not isinstance(v, LegThresholds) and not 0.0 < v < 0.5:
            raise ValueError("overlap_threshold must be above 0 and below 0.5")
        return v

    @field_validator("candidates")
    @classmethod
    def _a_stage_has_candidates_between_its_ends(cls, v):
        if not isinstance(v, LegCandidates) and v < 3:
            raise ValueError("candidates must be at least 3")
        return v

    @model_validator(mode="after")
    def _a_threshold_that_is_not_given_is_that_of_the_matrix(self):
        if "overlap_threshold" not in self.model_fields_set:
            # written past __setattr__: the setting stays one that was not given
            self.__dict__["overlap_threshold"] = LegThresholds(**{
                leg: DEFAULT_OVERLAP_THRESHOLD[self.matrix(leg)] for leg in ("complex", "solvent")})
        return self

    def threshold(self, leg: str) -> float:
        """The overlap at or below which a pair of neighbouring windows of this leg is deficient."""
        return float(_of_leg(self.overlap_threshold, leg))

    def matrix(self, leg: str) -> str:
        """The overlap matrix read in this leg: ``stage`` or ``pair``."""
        return str(_of_leg(self.overlap_matrix, leg))

    def candidates_of(self, leg: str) -> int:
        """The number of candidate lambda values per stage of this leg."""
        return int(_of_leg(self.candidates, leg))

    @field_validator("window_ps")
    @classmethod
    def _recorded_md_is_not_empty(cls, v):
        values = (v.complex, v.solvent) if isinstance(v, PrecalculationLengths) else (v,)
        if min(values) <= 0.0:
            raise ValueError("window_ps must be above 0 in both legs")
        return v

    @field_validator("equilibration_ps")
    @classmethod
    def _equilibration_is_not_negative(cls, v):
        if not isinstance(v, PrecalculationLengths) and v < 0.0:
            raise ValueError("equilibration_ps must not be negative")
        return v

    def window(self, leg: str) -> float:
        """Recorded MD per new window of the precalculation in this leg, ps."""
        v = self.window_ps
        return float(getattr(v, leg)) if isinstance(v, PrecalculationLengths) else float(v)

    def equilibration(self, leg: str) -> float:
        """MD before that in this leg, ps."""
        v = self.equilibration_ps
        return float(getattr(v, leg)) if isinstance(v, PrecalculationLengths) else float(v)


class DecoupledEndStart(_Section):
    """The decoupled-side windows of the complex leg started from MD at its decoupled end
    (``lambda_schedule.decoupled_end_start``): those of the windows a precalculation of adaptive lambda scheduling
    starts with, or of given windows that start as a precalculation starts them
    (``lambda_schedule.start_configurations: precalculation``). By default every window of a leg starts from a walk
    that begins at the coupled end, so the environment of the windows in which the ligand has vanished is the one
    of the bound ligand. With this the last window runs MD first, and the decoupled-side windows start from a
    walk back from its end; the windows before them start as always."""

    enabled: bool = False
    #: the decoupled-side windows: those whose electrostatics are off and whose ``lambda_sterics`` is at most this
    sterics_at_most: float = Field(default=0.25, ge=0.0, lt=1.0)
    #: the MD in the last window before the walk back. pooled: the decoupled-side windows give up
    #: ``adaptive.equilibration_ps`` and their sum is that MD, so the leg integrates what it does without the setting
    #: but for the walk back; a number (ps): that much, and those windows keep their equilibration
    end_md_ps: Literal["pooled"] | float = "pooled"

    @field_validator("end_md_ps")
    @classmethod
    def _positive(cls, value):
        if value != "pooled" and float(value) <= 0.0:
            raise ValueError("end_md_ps is 'pooled' or a positive number of ps")
        return value


class StartWell(_Section):
    """One well of the torsion about a rotatable bond of the ligand (``lambda_schedule.start_well``): with
    ``lambda_schedule.start_from: representative_frame`` the windows of the complex leg start from the
    representative frame of that well, among the frames of all trajectories of the MD for its restraint, and not
    from that of MD 0 as a whole. For a ligand whose MD shows two wells of one torsion it is the start from the
    other bound conformation (issue #34)."""

    #: the rotatable bond: its two atoms, by their number in the prepared ligand (from 0, hydrogens counted, as
    #: ``site_record.json`` and ``spikes/m65_wells_of_the_restraint_md.py`` name them)
    axis: tuple[int, int]
    #: an angle (degrees) of the torsion about that bond that lies in the well, for instance its centre
    angle_deg: float = Field(allow_inf_nan=False)

    @field_validator("axis")
    @classmethod
    def _two_atoms(cls, value):
        if min(value) < 0 or value[0] == value[1]:
            raise ValueError("axis is the two atoms of a bond: two different numbers, counted from 0")
        return value


class LambdaScheduleConfig(_Section):
    #: adaptive: the precalculation decides the number and the values of the lambda windows;
    #: fixed: the windows below are used as they are; thermodynamic_length: as many windows per stage as below,
    #: placed at equal steps of the thermodynamic length that a first placement at the values below measures
    #: (:mod:`cufep.alchemy.thermodynamic_length`). One value for both legs, or one per leg
    #: (``{complex: adaptive, solvent: fixed}``)
    mode: Literal["adaptive", "fixed", "thermodynamic_length", "reference_table"] | LegModes = "adaptive"
    windows: WindowsConfig = Field(default_factory=WindowsConfig)
    adaptive: AdaptiveConfig = Field(default_factory=AdaptiveConfig)
    #: what the replicas of windows start from that the precalculation of a run does not choose: the windows of
    #: fixed mode, those of ``file``, and windows a leg keeps whose start configurations are made again. walk: a
    #: walk through the windows with ``fixed_walk_ps`` of MD in each. precalculation: what the windows of the
    #: first iteration of adaptive lambda scheduling start from (a walk through the windows with
    #: ``adaptive.walk_ps`` in each, then in each window the MD of a window of the precalculation,
    #: ``adaptive.equilibration_ps`` and ``adaptive.window_ps``), so that given windows and windows that a
    #: precalculation chose differ in their lambda values alone (with ``adaptive.start_configurations: walk``, the
    #: start this is made as)
    start_configurations: Literal["walk", "precalculation"] = "walk"
    #: the configuration the lambda windows of the complex leg are started from (the walk through them, of a
    #: precalculation or of given windows, begins there). pre_equilibration: the end of the pre-equilibration,
    #: which with ``restraints.selection: interactions`` holds protein and ligand where they were given.
    #: restraint_md: the last configuration of the first of the trajectories from which the restraint is chosen
    #: (trajectory 0; the whole system with its velocities and its cell), which has had
    #: ``restraints.interactions.length_ns`` of MD without restraints from there. The solvent leg has no such
    #: MD and starts from its pre-equilibration
    #: representative_frame: the frame of MD 0 for the restraint whose ligand torsions are nearest their means over
    #: the frames that are analysed (Chen et al., J. Chem. Inf. Model. 2023, 63, 3171), the whole system with its
    #: velocities and its cell; the solvent leg then starts with the ligand of that frame
    #: (:mod:`cufep.alchemy.representative`; it needs ``sampling.record_whole_system_frames``)
    start_from: Literal["pre_equilibration", "restraint_md", "representative_frame"] = "pre_equilibration"
    #: start_from representative_frame: the representative frame of one well of the torsion about a rotatable bond
    #: of the ligand (``{axis: [j, k], angle_deg: a}``), among the frames of all trajectories of the MD for the
    #: restraint, in place of that of MD 0 as a whole; the complex leg alone, the solvent leg then starts from its
    #: pre-equilibration. None: no well is named
    start_well: StartWell | None = None
    #: the decoupled-side windows of the complex leg started from MD at its decoupled end (off by default)
    decoupled_end_start: DecoupledEndStart = Field(default_factory=DecoupledEndStart)
    #: start_configurations walk: MD in each window, one window after the other, that gives the replicas their
    #: start configurations
    fixed_walk_ps: float = Field(default=50.0, gt=0.0)
    #: a schedule.yaml written by an earlier run (or a directory of them, as written by
    #: `cufep benchmark freeze`); if given it is used as it is, whatever the mode
    file: Path | None = None

    def mode_of(self, leg: str) -> str:
        """How the windows of this leg are chosen: ``adaptive``, ``fixed`` or ``thermodynamic_length``."""
        return str(_of_leg(self.mode, leg))

    def placed_legs(self) -> list[str]:
        """The legs whose windows are placed by thermodynamic length with their number fixed
        (``mode: thermodynamic_length``); none where a schedule is given (``file``)."""
        if self.file is not None:
            return []
        return [leg for leg in ("complex", "solvent") if self.mode_of(leg) == "thermodynamic_length"]

    def precalculated_legs(self) -> list[str]:
        """The legs whose windows a precalculation of adaptive lambda scheduling decides."""
        if self.file is not None:
            return []
        return [leg for leg in ("complex", "solvent") if self.mode_of(leg) == "adaptive"]

    def window_md_legs(self) -> list[str]:
        """The legs whose windows get the MD of a window of the precalculation (``adaptive.equilibration_ps`` and
        ``adaptive.window_ps``): those that run one, and with ``start_configurations: precalculation`` every leg,
        whose given windows (fixed mode, a schedule of ``file``, windows a leg keeps) start with that MD."""
        if self.start_configurations == "precalculation":
            return ["complex", "solvent"]
        return self.precalculated_legs()


class PreEquilibrationLeg(_Section):
    nvt_ns: float = Field(default=0.25, ge=0.0)
    npt_ns: float = Field(default=0.5, ge=0.0)
    md_ns: float = Field(default=5.0, gt=0.0)


class SolventPreEquilibration(PreEquilibrationLeg):
    nvt_ns: float = Field(default=0.1, ge=0.0)
    npt_ns: float = Field(default=0.2, ge=0.0)
    md_ns: float = Field(default=0.5, gt=0.0)


class PreEquilibrationConfig(_Section):
    """Plain MD of the fully interacting system before the alchemical run (OpenFE's defaults)."""

    complex: PreEquilibrationLeg = Field(default_factory=PreEquilibrationLeg)
    solvent: SolventPreEquilibration = Field(default_factory=SolventPreEquilibration)


class LegLengths(_Section):
    complex: float = Field(gt=0.0)
    solvent: float = Field(gt=0.0)


class Rest2Config(_Section):
    """REST2, replica exchange with solute scaling (Wang, Friesner, Berne 2011), as SOMD2 uses it.

    The energy inside a hot region is scaled so that the region behaves as if it were at a
    higher temperature in the lambda windows in the middle of a leg; the first and the last
    window are unscaled. The ligand is always in the hot region.
    """

    #: temperature of the hot region relative to that of the run in the middle of a leg (the
    #: meaning of SOMD2's rest2_scale); 1 switches REST2 off. Kept low enough that amide bonds
    #: do not isomerise (docs/configuration.md)
    scale: float = Field(default=1.5, ge=1.0)
    #: complex leg: ligand = the ligand only; pocket = also the protein residues that have a
    #: heavy atom within pocket_cutoff_nm of a heavy atom of the ligand in the prepared structure.
    #: pocket is the owner's choice of 2026-11-20 (the default of SOMD2 is the ligand)
    region: Literal["ligand", "pocket", "protein", "sidechains"] = "pocket"
    atoms: list[str] = Field(default_factory=list, exclude_if=lambda atoms: not atoms)
    pocket_cutoff_nm: float = Field(default=0.4, gt=0.0)
    #: protein residues added to the hot region, named as in the input PDB: "960", with the chain
    #: of the input "B:960", with an insertion code "B:898A"
    residues: list[str] = Field(default_factory=list)


class GamdConfig(_Section):
    """Selective dihedral GaMD of the intermediate windows (docs/protocol.md).

    Each region in each window gets its own fixed boost from ordinary MD at that lambda.
    The first 100 ps of that MD are discarded. The remaining complete 0.5 ps intervals
    each give one torsion energy.
    """

    enabled: bool = False
    sigma0_kcal_per_mol: float = Field(default=6.0, gt=0.0, allow_inf_nan=False)
    calibration_ns: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    #: The protein region of the ABFE complex leg only. RBFE boosts the hybrid ligand alone.
    pocket_cutoff_nm: float = Field(default=0.4, gt=0.0, allow_inf_nan=False)

    def window_problems(self, leg: str, stages) -> list[str]:
        """Only fully specified fixed windows need checking here."""
        if self.enabled and any(isinstance(v, list) and (v[0] != 0 or v[-1] != 1 or not all(0 <= x <= 1 for x in v))
                                for v in stages):
            return [f"GaMD requires finite lambda values with exact endpoints 0 and 1 in the {leg} leg"]
        return []

    def calibration_steps(self, timestep_fs: float) -> tuple[int, int, int]:
        """Steps to discard, number of samples and steps per sample, at the time step of the leg."""
        from cufep.steps import md_steps

        discard = md_steps(100.0, timestep_fs)
        interval = md_steps(0.5, timestep_fs)
        steps = md_steps(1000.0 * self.calibration_ns, timestep_fs)
        samples = (steps - discard) // interval
        if samples < 2:
            raise ValueError(f"sampling.gamd.calibration_ns = {self.calibration_ns:g} at {timestep_fs:g} fs "
                             "leaves fewer than two samples after discarding 100 ps and sampling every 0.5 ps. "
                             "GaMD needs at least two to estimate the variance")
        return discard, samples, interval


class RelocationMcConfig(_Section):
    """Water relocation moves between a sphere around the ligand and the rest of the cell, in the
    complex leg: RelocationMC of Ding et al. (arXiv:2603.22274 v3). A whole water molecule is
    moved into the sphere or out of it; the number of particles and the cell do not change.
    """

    enabled: bool = False
    #: one move is attempted for every interval of MD of a replica (the paper: every 1000 steps
    #: of 4 fs)
    interval_ps: float = Field(default=4.0, gt=0.0)
    #: K, the number of trial poses of a move (the paper: 16384)
    trial_poses: int = Field(default=16384, ge=1)
    #: the share of the trial poses whose anchor is drawn in the sphere, the rest outside it;
    #: uniform = all anchors uniform in the whole cell, as the paper draws them
    inner_fraction: Literal["uniform"] | Annotated[float, Field(gt=0.0, lt=1.0)] = "uniform"
    #: the radius of the sphere is half the largest distance between two heavy atoms of the
    #: ligand in the prepared pose, plus this (the paper: 0.3 nm)
    radius_margin_nm: float = Field(default=0.3, ge=0.0)


class GcncmcConfig(_Section):
    """Reversible switching of one rigid water in a separate fixed-volume Context."""

    stages: int = Field(default=80, ge=2, multiple_of=2, strict=True)
    steps_per_stage: int = Field(default=40, ge=2, multiple_of=2, strict=True)


class GcmcConfig(_Section):
    """Grand canonical Monte Carlo of water in a sphere around the ligand, in the complex leg: water
    molecules are inserted into the sphere and deleted from it, in equilibrium with bulk water
    (:mod:`cufep.sampling.gcmc`). The leg then has no barostat: after its pre-equilibration at
    constant pressure its cell is fixed.
    """

    enabled: bool = False
    #: one move for every interval of MD of a replica (Melling et al. 2023: batches "separated by 4 ps
    #: of MD sampling")
    interval_ps: float = Field(default=4.0, gt=0.0)
    #: the trials (insertions and deletions) of one move, and how many are evaluated at once (the white
    #: paper of loch: "10000 attempted random insertions and deletions, with a batch size of 1000 trials", for
    #: bulk-like acceptance; a quarter of that here, where a decoupled ligand leaves room: docs/configuration.md)
    attempts: int = Field(default=2500, ge=1)
    batch_size: int = Field(default=1000, ge=1)
    #: the radius of the sphere is half the largest distance between two heavy atoms of the ligand in the
    #: prepared pose, plus this (the sphere of the water relocation moves)
    radius_margin_nm: float = Field(default=0.3, ge=0.0)
    #: the waters that are switched off at the start, to be inserted; auto = as many as the sphere would
    #: hold if it were all bulk water (its volume by the standard volume, rounded up)
    ghost_waters: Literal["auto"] | Annotated[int, Field(ge=1)] = "auto"
    #: the excess chemical potential of water in bulk water and the standard volume of a water molecule;
    #: auto = the values of the water model (``cufep.prep.water``)
    excess_chemical_potential_kcal_per_mol: Literal["auto"] | float = "auto"
    standard_volume_nm3: Literal["auto"] | Annotated[float, Field(gt=0.0)] = "auto"
    ncmc: GcncmcConfig | None = Field(default=None, exclude_if=lambda x: x is None)

    @model_validator(mode="before")
    @classmethod
    def _individual_trials(cls, data):
        if isinstance(data, dict) and data.get("ncmc") is not None:
            return {"attempts": 1, "batch_size": 1, **data}
        return data


class WaterSwapConfig(_Section):
    """An NCMC exchange between a spherical site and bulk water during the complex leg."""

    enabled: bool = False
    center_atom: str = Field(default="auto", min_length=1)
    radius_nm: float = Field(default=0.85, gt=0.0, allow_inf_nan=False)
    interval_ps: float = Field(default=25.6, gt=0.0, allow_inf_nan=False)
    stages: int = Field(default=80, ge=2, multiple_of=2, strict=True, exclude_if=lambda n: n == 80)
    steps_per_stage: int | None = Field(default=None, ge=2, multiple_of=2, strict=True,
                                        exclude_if=lambda n: n is None)


class SamplingConfig(_Section):
    pre_equilibration: PreEquilibrationConfig = Field(default_factory=PreEquilibrationConfig)
    rest2: Rest2Config = Field(default_factory=Rest2Config)
    gamd: GamdConfig = Field(default_factory=GamdConfig)
    relocation_mc: RelocationMcConfig = Field(default_factory=RelocationMcConfig)
    water_swap: WaterSwapConfig = Field(default_factory=WaterSwapConfig)
    gcmc: GcmcConfig = Field(default_factory=GcmcConfig)
    #: hrex = Hamiltonian replica exchange between the lambda windows; none = independent windows
    exchange: Literal["hrex", "none"] = "hrex"
    time_per_iteration_ps: float = Field(default=2.5, gt=0.0)
    #: per lambda window, discarded; one number or {complex: ..., solvent: ...}
    equilibration_ns: float | LegLengths = 1.0
    #: per lambda window, used for the estimate; one number or {complex: ..., solvent: ...}.
    #: 10 ns is the default of OpenFE's ABFE protocol: with 5 ns the lambda
    #: window with the fewest independent samples of a TYK2 complex leg held about 29, where
    #: 50 are recommended for MBAR (docs/protocol.md, "Checks of the analysis")
    production_ns: float | LegLengths = 10.0
    #: number of completely independent repeats of the whole calculation (as OpenFE's protocol_repeats, whose default
    #: is 3); three by the owner's decision of 2026-12-05 (docs/configuration.md): the result is their mean
    repeats: int = Field(default=3, ge=1)
    seed: int = 20261118
    checkpoint_interval_ps: float = 250.0
    #: a record of the binding site in every lambda window of the complex leg, as numbers without a verdict
    #: (:mod:`cufep.sampling.site`): in every iteration and for the configuration of every window, the waters and
    #: the heavy atoms of the pocket at the ligand's place, and the C-alpha distances and chi1 angles of the
    #: pocket. By default the production stores the solute of the coupled window alone. It changes nothing of the
    #: sampling and is not a condition of the samples
    record_every_window: bool = False
    #: a record of the ligand in every lambda window of both legs, as numbers without a verdict: in every
    #: iteration and for the configuration of every window, the torsion angle about each rotatable bond of the
    #: ligand (:func:`cufep.sampling.site.torsion_spec`; the bonds of :mod:`cufep.alchemy.torsions`). With the
    #: state every replica was in, which the samples hold, it tells where each replica's ligand turned and whether
    #: a turn reached the coupled window (:mod:`cufep.analysis.exchange_tracking`). It changes nothing of the
    #: sampling and is not a condition of the samples
    record_torsions: bool = False
    #: boosted replicas at the end states of the complex leg (reduced FEP/(lambda,H)-REMD of Jiang, Thirman, Jo and
    #: Roux, J. Phys. Chem. B 2018, 122, 9435; the paper: 4): this many replicas at the lambda of the coupled end and
    #: as many at that of the decoupled end, with the REST2 hot region scaled more the farther they are from the end,
    #: up to ``rest2.scale``. They exchange with the lambda windows; the free energy is that of the windows alone.
    #: 0 = none
    boosted_end_replicas: int = Field(default=0, ge=0)
    #: MD 0 for the restraint of the complex leg also stores the whole system (positions, velocities, cell, float32)
    #: at its frames after ``restraints.interactions.discard_ns``: what ``lambda_schedule.start_from:
    #: representative_frame`` starts from. A record: the MD is the same, and it is not part of what the trajectory is
    #: made with. With ``lambda_schedule.start_well`` every trajectory stores them, and a trajectory a leg has
    #: without them is run again with them, to a file beside it
    record_whole_system_frames: bool = False

    @field_validator("equilibration_ns", "production_ns")
    @classmethod
    def _positive(cls, v):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v <= 0:
            raise ValueError("the length must be positive")
        return v

    def equilibration(self, leg: str) -> float:
        v = self.equilibration_ns
        return float(getattr(v, leg)) if isinstance(v, LegLengths) else float(v)

    def production(self, leg: str) -> float:
        v = self.production_ns
        return float(getattr(v, leg)) if isinstance(v, LegLengths) else float(v)


StateName = Annotated[str, Field(min_length=1, pattern=r"\S")]


class FixedPopulations(_Section):
    compound: StateName
    fractions: dict[StateName, Annotated[float, Field(strict=True, gt=0, le=1)]]

    @field_validator("fractions")
    @classmethod
    def _normalised(cls, fractions):
        if not math.isclose(math.fsum(fractions.values()), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError("solution fractions must sum to one per compound")
        return fractions

    def states(self):
        return list(self.fractions)


class ProtonationPair(_Section):
    compound: StateName
    deprotonated: StateName
    protonated: StateName
    pka: float = Field(strict=True, allow_inf_nan=False)

    def states(self):
        return [self.deprotonated, self.protonated]


class AnalysisConfig(_Section):
    compound_experiment: Path | None = Field(default=None, exclude_if=lambda value: value is None)
    state_populations: list[FixedPopulations | ProtonationPair] = Field(default_factory=list,
                                                                      exclude_if=lambda value: not value)

    @field_validator("state_populations")
    @classmethod
    def _disjoint_groups(cls, rows):
        states = [s for row in rows for s in row.states()]
        if len(set(states)) != len(states) or len({row.compound for row in rows}) != len(rows):
            raise ValueError("state_populations must not repeat a state or compound")
        return rows

    estimator: Literal["mbar"] = "mbar"
    #: long-range dispersion correction for the ligand-environment LJ at the coupled end state
    #: reweight = explicit tail by reweighting (default); isotropic = homogeneous tail, as in
    #: OpenMM's long-range correction and OpenFE; none = truncated interaction
    lrc: Literal["reweight", "isotropic", "none"] = "reweight"
    lrc_cutoff_nm: float = 2.0
    #: a result is NOT RELIABLE if the overlap between two neighbouring lambda windows in the
    #: production is below this
    min_overlap: float = 0.03
    #: number of points of the forward and reverse series (free energy from growing parts of the
    #: production, counted from its start and from its end)
    convergence_points: int = Field(default=10, ge=2)
    #: number of consecutive blocks of the production that get a free energy estimate of their
    #: own, to show a free energy that keeps moving in one direction
    convergence_blocks: int = Field(default=5, ge=2)
    #: the result carries a warning if the lambda window with the fewest uncorrelated samples has
    #: fewer than this (recommended for MBAR by Mey et al. 2020). With min_overlap the only levels
    #: of a verdict on the analysis: cuFEP has no criteria of its own (owner, 2026-11-20)
    min_effective_samples: float = Field(default=50.0, gt=0.0)
    #: numbers of time blocks, common to all lambda windows, with which the standard error of a
    #: leg is computed (delete-one-block jackknife); the largest of the errors they give is the
    #: one reported, unless the analytical one is larger
    error_blocks: list[Annotated[int, Field(ge=2)]] = Field(default=[40, 20, 10, 5], min_length=1)
    #: number of time blocks for the standard error of every part of the production: each half,
    #: each point of the forward and reverse series, each consecutive block
    part_error_blocks: int = Field(default=5, ge=2)
    #: automatic equilibration detection (Chodera 2016, as openmmtools applies it to replica
    #: exchange and OpenFE's protocols run it): after the equilibration of
    #: sampling.equilibration_ns, the iterations before the time origin that leaves the most
    #: uncorrelated samples of the effective energy are left out of the analysis as well
    detect_equilibration: bool = False


class ResourcesConfig(_Section):
    #: "auto" = every visible GPU that is not busy; or an explicit list of device indices
    gpus: Auto | list[int] = "auto"
    #: worker processes that share one GPU at the same time (needs NVIDIA MPS, which cuFEP starts
    #: itself); "auto" = from the size of the system, 1 if MPS is not available
    oversubscription_factor: Auto | int = "auto"
    cpu_threads_per_worker: int = 2

    @field_validator("oversubscription_factor")
    @classmethod
    def _factor(cls, v):
        if v != "auto" and int(v) < 1:
            raise ValueError("oversubscription_factor must be 'auto' or at least 1")
        return v


class OutputConfig(_Section):
    dir: Path = Path("runs/cufep")
    reuse_solvent_from: Path | None = Field(default=None, exclude_if=lambda p: p is None)


def input_auto_settings(data, *, relative: bool):
    """Accept explicit auto exactly where the input reader can infer an omitted choice.

    Preserve fields_set for explicit reject/false and for nested, programmatically supplied models.
    Never change a caller's dictionary or treat a recorded concrete choice as an omission.
    """
    if not isinstance(data, dict):
        return data
    data = dict(data)
    fields = [("alchemy", "charge_change"), ("forcefield", "phosphorylated")]
    if relative:
        fields.append(("alchemy", "topology"))
    for section, field in fields:
        part = data.get(section)
        if isinstance(part, dict) and part.get(field) == "auto":
            data[section] = {k: v for k, v in part.items() if k != field}
    sampling = data.get("sampling")
    if isinstance(sampling, dict):
        for section, field in (("rest2", "region"), ("gcmc", "enabled")):
            part = sampling.get(section)
            if isinstance(part, dict) and part.get(field) == "auto":
                if section == "gcmc" and not relative:
                    import warnings

                    warnings.warn("ABFE sampling.gcmc.enabled: auto uses false. Set true to request GCMC.",
                                  UserWarning, stacklevel=2)
                sampling = {**sampling, section: {k: v for k, v in part.items() if k != field}}
        data["sampling"] = sampling
    return data


class CommonConfig(_Section):
    """The sections that mean the same in the configuration of an absolute (``cufep run``, :class:`Config`) and of
    a relative calculation (``cufep rbfe``, :class:`cufep.rbfe.config.RbfeConfig`): all that the preparation of a
    system and the engine of a leg (:mod:`cufep.engine`) read. Each configuration adds its own sections, among them
    a ``lambda_schedule`` with ``precalculated_legs()``, ``window_md_legs()`` and ``adaptive.window(leg)``,
    ``adaptive.equilibration(leg)``
    and ``adaptive.sample_interval_ps``, and says what the pre-equilibration of its legs holds
    (:meth:`holds_solute`)."""

    version: Literal[1] = 1
    membrane: MembraneConfig = Field(default_factory=MembraneConfig)
    forcefield: ForceFieldConfig = Field(default_factory=ForceFieldConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    thermodynamics: ThermodynamicsConfig = Field(default_factory=ThermodynamicsConfig)
    dynamics: DynamicsConfig = Field(default_factory=DynamicsConfig)
    solvation: SolvationConfig = Field(default_factory=SolvationConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    resources: ResourcesConfig = Field(default_factory=ResourcesConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="before")
    @classmethod
    def _input_choices(cls, data):
        return input_auto_settings(data, relative="network" in cls.model_fields)

    def holds_solute(self, leg: str) -> bool:
        """Whether the pre-equilibration of ``leg`` holds the heavy atoms of the solute in the pose that was given
        through NVT and NPT (and through the equilibration of a new bilayer) and has no free MD
        (:func:`cufep.workflow.pre_equilibration_parts`)."""
        raise NotImplementedError

    @property
    def bilayer_water(self) -> str:
        """The water model of the system with the bilayer: ``membrane.water``, or ``forcefield.water``."""
        return self.forcefield.water if self.membrane.water is None else self.membrane.water


class Config(CommonConfig):
    system: SystemConfig
    restraints: RestraintConfig = Field(default_factory=RestraintConfig)
    alchemy: AlchemyConfig = Field(default_factory=AlchemyConfig)
    lambda_schedule: LambdaScheduleConfig = Field(default_factory=LambdaScheduleConfig)
    receptor_reorganization: ReceptorReorganizationConfig = Field(default_factory=ReceptorReorganizationConfig)

    @model_validator(mode="after")
    def _settings_agree(self):
        problems = configuration_problems(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def holds_solute(self, leg: str) -> bool:
        """A complex leg whose restraint is chosen from interactions (``restraints.selection: interactions``):
        its trajectories start from the pose that was given, as in the method of Ding et al., which starts them
        from the minimised input (:func:`cufep.workflow.pre_equilibration_parts`)."""
        return leg == "complex" and self.restraints.selection == "interactions"


def makes_water_moves(cfg: "CommonConfig", leg: str | None) -> bool:
    """Whether ``leg`` makes grand canonical moves of water (``sampling.gcmc``): the complex leg, if they are
    enabled. Such a leg has ghost waters from its pre-equilibration on and no barostat in its alchemical run: its
    lambda windows and its replica exchange keep the cell of its pre-equilibration."""
    return leg == "complex" and bool(cfg.sampling.gcmc.enabled)


def md_segments(cfg: "CommonConfig") -> list[tuple[str, int]]:
    """Every stretch of MD that one configuration gets in one go in an OpenMM Context it shares
    with other configurations and that has a barostat, as (what it is in the words of the
    configuration, MD steps), at the configured time step. A run whose pre-equilibration falls
    back to a shorter time step makes each of them longer. Only the stretches the configured
    lambda schedule uses, in the legs whose alchemical run has a barostat (every leg but one
    with grand canonical moves of water, :func:`makes_water_moves`; the solvent leg always has
    one, so the MD of an iteration is always held to it)."""
    from cufep.steps import md_steps, precalculation_steps

    dt = float(cfg.dynamics.timestep_fs)
    ls = cfg.lambda_schedule
    out = [("sampling.time_per_iteration_ps (the MD of one replica in one iteration)",
            md_steps(cfg.sampling.time_per_iteration_ps, dt))]
    # the walks through the windows (fixed_walk_ps, adaptive.walk_ps) are one trajectory that goes from
    # window to window: no other configuration shares its Context, so it is not listed here
    a = ls.adaptive
    # every leg whose windows get this MD: those of a precalculation, and windows that are given to a leg and
    # started as those of one (review of f3559f6: only the legs that run a precalculation were looked at). A leg
    # with grand canonical moves of water has no barostat in its alchemical run, and a stretch of any length is
    # one it can run (second review: its short windows had the whole configuration refused)
    for leg in ls.window_md_legs():
        if makes_water_moves(cfg, leg):
            continue
        eq_steps, n_samples, per_sample = precalculation_steps(a.window(leg), a.equilibration(leg),
                                                               a.sample_interval_ps, dt)
        out.append(
            (
                f"lambda_schedule.adaptive.window_ps + equilibration_ps of the {leg} leg (one window of "
                "the precalculation, which starts from a configuration of its own)",
                eq_steps + n_samples * per_sample,
            )
        )
    for leg in getattr(ls, "placed_legs", list)():
        if makes_water_moves(cfg, leg):
            continue
        # windows placed by thermodynamic length: each of the two placements is half the MD of a window of a
        # precalculation, from a configuration of its own
        eq_steps, n_samples, per_sample = precalculation_steps(a.window(leg) / 2.0, a.equilibration(leg) / 2.0,
                                                               a.sample_interval_ps, dt)
        out.append((f"half of lambda_schedule.adaptive.window_ps + equilibration_ps of the {leg} leg (one of the "
                    "two placements of lambda_schedule.mode: thermodynamic_length)",
                    eq_steps + n_samples * per_sample))
    end = getattr(ls, "decoupled_end_start", None)
    if end is not None and end.enabled and not makes_water_moves(cfg, "complex"):
        # the decoupled-side windows of the complex leg and the MD at its decoupled end, each a stretch that starts
        # from a configuration of its own; with two such windows, the fewest there can be
        eq_steps, n_samples, per_sample = precalculation_steps(a.window("complex"), a.equilibration("complex"),
                                                               a.sample_interval_ps, dt)
        pooled = end.end_md_ps == "pooled"
        out.append(("lambda_schedule.adaptive.window_ps of the complex leg (a decoupled-side window of "
                    "lambda_schedule.decoupled_end_start)", n_samples * per_sample + (0 if pooled else eq_steps)))
        out.append(("lambda_schedule.decoupled_end_start.end_md_ps (the MD at the decoupled end)",
                    2 * eq_steps if pooled else md_steps(float(end.end_md_ps), dt)))
    return out


class ConfigurationError(ValueError):
    """Settings that contradict each other."""


def check_configuration(cfg: "Config") -> None:
    """Raise :class:`ConfigurationError` with every problem of :func:`configuration_problems`.
    The commands call it before they write anything, also after options of the command line have
    changed settings of a configuration that was valid when it was read."""
    problems = configuration_problems(cfg)
    if problems:
        raise ConfigurationError("; ".join(problems))


def common_problems(cfg: "CommonConfig") -> list[str]:
    """The problems of :func:`configuration_problems` in the sections that the two configurations share
    (:class:`CommonConfig`), and of the stretches of MD of their lambda schedules (:func:`md_segments`)."""
    from cufep.prep.water import water_problem
    from cufep.steps import barostat_segment_problem

    problems = []
    if cfg.analysis.compound_experiment is not None and not cfg.analysis.state_populations:
        problems.append("analysis.compound_experiment requires analysis.state_populations")
    if cfg.analysis.state_populations and cfg.system.experiment is not None:
        problems.append("system.experiment is for individual states, incompatible with state_populations. "
                        "Use analysis.compound_experiment")
    if cfg.forcefield.phosphorylated and cfg.forcefield.protein != ForceFieldConfig.model_fields["protein"].default:
        problems.append("forcefield.phosphorylated requires amber14/protein.ff14SB.xml")
    links = cfg.forcefield.coordination_bonds
    if links:
        if not cfg.forcefield.residue_templates:
            problems.append("forcefield.coordination_bonds requires dedicated forcefield.residue_templates")
        if any(len(name.split(":")) != 3 or not all(name.split(":")[1:]) for pair in links for name in pair):
            problems.append("forcefield.coordination_bonds entries must be pairs of chain:residue:atom names")
        if len({frozenset(pair) for pair in links}) != len(links) or any(a == b for a, b in links):
            problems.append("forcefield.coordination_bonds needs distinct bonds between different atoms")
    chains = cfg.system.cofactor_chains
    if cfg.forcefield.cofactor_charges and not (chains or cfg.system.cofactors):
        problems.append("forcefield.cofactor_charges requires system.cofactors or system.cofactor_chains")
    if len(chains) != len(set(chains)) or any(len(chain) != 1 or not chain.strip() for chain in chains):
        problems.append("system.cofactor_chains requires distinct single nonblank PDB chain IDs")
    adaptive = cfg.lambda_schedule.adaptive
    if adaptive.placement_method == "overlap" and (adaptive.bar_iterations or adaptive.bar_options.model_fields_set):
        problems.append("lambda_schedule.adaptive.bar_iterations and bar_options require BAR placement")
    if (adaptive.bar_rounds or adaptive.method != "auto") and not cfg.lambda_schedule.precalculated_legs():
        problems.append("lambda_schedule.adaptive.method and bar_iterations require an adaptive precalculation")
    hot = cfg.sampling.rest2
    if hot.atoms and (hot.scale == 1 or hot.region == "perturbed"):
        problems.append("sampling.rest2.atoms requires scale > 1 and a region that includes the full ligand")
    if hot.region in ("protein", "sidechains") and hot.scale == 1:
        problems.append("sampling.rest2.region protein or sidechains requires scale > 1")
    if any(len(s.split(":")) != 3 or not all(s.split(":")[1:]) for s in hot.atoms):
        problems.append("sampling.rest2.atoms entries must be chain:residue:atom")
    swap = cfg.sampling.water_swap
    if not swap.enabled and (swap.stages != 80 or swap.steps_per_stage is not None):
        problems.append("water_swap stages and steps_per_stage require sampling.water_swap.enabled")
    if swap.enabled:
        if cfg.sampling.gcmc.enabled or cfg.sampling.relocation_mc.enabled:
            problems.append("sampling.water_swap requires sampling.gcmc.enabled and sampling.relocation_mc.enabled "
                            "both false")
        if cfg.forcefield.water != "amber14/tip3p.xml":
            problems.append("sampling.water_swap requires forcefield.water: amber14/tip3p.xml")
        if cfg.membrane.enabled or cfg.sampling.gamd.enabled:
            problems.append("sampling.water_swap requires a soluble system without GaMD")
        if cfg.dynamics.timestep_fs not in (2, 4):
            problems.append("sampling.water_swap requires dynamics.timestep_fs of 2 or 4")
        if getattr(cfg.alchemy, "charge_change", "reject") != "reject":
            problems.append("sampling.water_swap cannot be combined with alchemy.charge_change: "
                            f"{cfg.alchemy.charge_change}")
        if isinstance(cfg, Config) and (cfg.restraints.type != "boresch" or cfg.receptor_reorganization.mode != "off"):
            problems.append("sampling.water_swap requires Boresch restraints and receptor_reorganization.mode: 'off'")
        fields = swap.center_atom.split(":")
        if swap.center_atom != "auto" and (len(fields) != 3 or not all(f.strip() for f in fields[1:])):
            problems.append("sampling.water_swap.center_atom must be auto or chain:residue:atom")
    if cfg.sampling.gamd.enabled:
        if cfg.sampling.rest2.scale != 1.0:
            problems.append("sampling.gamd.enabled requires sampling.rest2.scale: 1 to switch REST2 off")
        try:
            discard, samples, interval = cfg.sampling.gamd.calibration_steps(cfg.dynamics.timestep_fs)
        except ValueError as exc:
            problems.append(str(exc))
        else:
            problem = barostat_segment_problem(discard + samples * interval, cfg.dynamics.barostat_frequency,
                                               "sampling.gamd.calibration_ns (one window in a shared Context)")
            if problem:
                problems.append(problem)
    # every configuration that shares a Context must get moves of the barostat
    for what, steps in md_segments(cfg):
        problem = barostat_segment_problem(steps, cfg.dynamics.barostat_frequency, what)
        if problem:
            problems.append(problem)
    # the explicit tail of the dispersion starts where the real-space cutoff ends: an outer radius
    # inside the cutoff would count the interactions between them, which the MD has, a second time
    if cfg.analysis.lrc != "none" and not cfg.analysis.lrc_cutoff_nm > cfg.dynamics.cutoff_nm:
        problems.append(f"analysis.lrc_cutoff_nm = {cfg.analysis.lrc_cutoff_nm:g} nm must be larger than "
                        f"dynamics.cutoff_nm = {cfg.dynamics.cutoff_nm:g} nm: the tail correction (analysis.lrc = "
                        f"{cfg.analysis.lrc}) adds the dispersion beyond the cutoff, from the cutoff outwards")
    water = water_problem(cfg.forcefield.water)
    if water:
        problems.append(water)
    if cfg.membrane.water is not None:
        water = water_problem(cfg.membrane.water, "membrane.water")
        if water:
            problems.append(water)
        elif cfg.membrane.water != cfg.forcefield.water and cfg.membrane.in_complex_leg:
            # a complex leg in the bilayer and a solvent leg in another water are not the two legs of one
            # binding free energy
            problems.append(
                f"membrane.water = {cfg.membrane.water!r} is another water model than forcefield.water = "
                f"{cfg.forcefield.water!r}: the complex leg would be sampled in another water than the solvent "
                "leg. Another water model for the bilayer is only for membrane.complex_leg: "
                "water, where the bilayer is the system of the MD from which the restraint is chosen")
    return problems


def gcmc_problems(cfg) -> list[str]:
    """The problems of ``sampling.gcmc`` with the other settings, in the absolute and the relative calculation
    alike."""
    gcmc = cfg.sampling.gcmc
    if not gcmc.enabled:
        return ["sampling.gcmc.ncmc requires sampling.gcmc.enabled"] if gcmc.ncmc else []
    from cufep.prep.water import BULK_WATER_CONDITIONS, bulk_water_values

    problems = []
    if gcmc.ncmc:
        if gcmc.batch_size != 1 or cfg.forcefield.water != "amber14/tip3p.xml":
            problems.append("sampling.gcmc.ncmc requires batch_size: 1 and amber14/tip3p.xml")
        if cfg.dynamics.timestep_fs not in (2, 4) or cfg.sampling.gamd.enabled:
            problems.append("sampling.gcmc.ncmc requires a 2 or 4 fs time step without GaMD")
        if isinstance(cfg, Config) and (cfg.restraints.type != "boresch" or cfg.receptor_reorganization.mode != "off"):
            problems.append("sampling.gcmc.ncmc requires Boresch restraints and receptor_reorganization.mode: 'off'")
    if cfg.sampling.relocation_mc.enabled:
        problems.append("sampling.gcmc and sampling.relocation_mc are both enabled: a complex leg makes one "
                        "kind of water moves")
    if cfg.analysis.lrc == "isotropic":
        problems.append("sampling.gcmc with analysis.lrc: isotropic: that tail correction takes the atoms "
                        "around the ligand as a fixed set, and the moves change which waters interact; use "
                        "analysis.lrc: reweight")
    if cfg.membrane.for_restraint_only:
        problems.append("sampling.gcmc with membrane.complex_leg: water is not supported: the moves are made "
                        "in the system whose pre-equilibration fixes the cell")
    if gcmc.batch_size > gcmc.attempts:
        problems.append(f"sampling.gcmc.batch_size = {gcmc.batch_size} is more than sampling.gcmc.attempts = "
                        f"{gcmc.attempts}, the trials of one move")
    known = bulk_water_values(cfg.forcefield.water)
    auto = [name for name, value in (
        ("excess_chemical_potential_kcal_per_mol", gcmc.excess_chemical_potential_kcal_per_mol),
        ("standard_volume_nm3", gcmc.standard_volume_nm3)) if value == "auto"]
    for name in auto if known is None else ():
        problems.append(
            f"sampling.gcmc.{name} is auto and cuFEP has no value for forcefield.water = "
            f"{cfg.forcefield.water!r}: give the number (docs/configuration.md says how it is determined), or "
            "switch the moves off (sampling.gcmc.enabled: false)")
    if auto and known is not None:
        # the values cuFEP has are those of the conditions they were determined at
        here = {"temperature_K": ("thermodynamics.temperature_K", cfg.thermodynamics.temperature_K),
                "pressure_bar": ("thermodynamics.pressure_bar", cfg.thermodynamics.pressure_bar),
                "cutoff_nm": ("dynamics.cutoff_nm", cfg.dynamics.cutoff_nm)}
        other = [f"{setting} = {value:g}" for key, (setting, value) in here.items()
                 if abs(float(value) - BULK_WATER_CONDITIONS[key]) > 1e-9]
        if other:
            at = BULK_WATER_CONDITIONS
            problems.append(
                f"sampling.gcmc.{' and sampling.gcmc.'.join(auto)} {'is' if len(auto) == 1 else 'are'} auto, and the "
                f"values cuFEP has for forcefield.water = {cfg.forcefield.water!r} were determined at "
                f"{at['temperature_K']:g} K, {at['pressure_bar']:g} bar and a cutoff of {at['cutoff_nm']:g} nm; this "
                f"run has {', '.join(other)}: give the numbers of these conditions (docs/configuration.md says how "
                "they are determined), or switch the moves off (sampling.gcmc.enabled: false)")
    return problems


def configuration_problems(cfg: "Config") -> list[str]:
    """Settings that contradict each other, found without any input file: every problem in the
    words of the configuration. :class:`Config` refuses to exist with one of them, so no command
    gets as far as writing anything."""
    problems = common_problems(cfg)
    if cfg.membrane.for_restraint_only and cfg.restraints.selection != "interactions":
        # the bilayer of this setting is the system of the MD from which the restraint is chosen: with another
        # selection there is no such MD, and a bilayer would be built that nothing uses
        problems.append(
            f"membrane.complex_leg is 'water': the bilayer is then built for the MD from which the restraint is "
            f"chosen, which only restraints.selection: interactions has (it is '{cfg.restraints.selection}'). Use "
            "restraints.selection: interactions, or membrane.complex_leg: bilayer")
    problems += gcmc_problems(cfg)
    problems += initial_window_problems(cfg)
    if cfg.sampling.gamd.enabled:
        for leg in ("complex", "solvent"):
            if cfg.lambda_schedule.file is None and cfg.lambda_schedule.mode_of(leg) == "fixed":
                stages = cfg.lambda_schedule.windows.for_leg(leg)
                problems += cfg.sampling.gamd.window_problems(leg, stages.values())
        if cfg.receptor_reorganization.mode != "off":
            problems.append("sampling.gamd.enabled requires receptor_reorganization.mode: 'off'. "
                            "GaMD is unavailable on the legs that confine the receptor")
        if cfg.lambda_schedule.placed_legs():
            problems.append("sampling.gamd.enabled cannot use lambda_schedule.mode: thermodynamic_length. "
                            "Choose adaptive, fixed or reference_table for both legs")
    if cfg.sampling.boosted_end_replicas and cfg.sampling.exchange == "none":
        # independent windows: the boosted replicas would run and give nothing to any window (review of 110b246)
        problems.append(f"sampling.boosted_end_replicas: {cfg.sampling.boosted_end_replicas} replicas at each end "
                        "state reach the windows by replica exchange, which sampling.exchange: none switches off. "
                        "Use sampling.exchange: hrex, or boosted_end_replicas 0")
    if cfg.sampling.boosted_end_replicas and cfg.sampling.gamd.enabled:
        problems.append("sampling.gamd.enabled requires sampling.boosted_end_replicas: 0. "
                        "The extra replicas at the ends use REST2")
    elif cfg.sampling.boosted_end_replicas and cfg.sampling.rest2.scale <= 1.0:
        # the replicas are boosted by the REST2 scaling of the hot region: without it they are the end states again
        problems.append(f"sampling.boosted_end_replicas: {cfg.sampling.boosted_end_replicas} replicas at each end "
                        "state boosted by REST2, which sampling.rest2.scale 1 switches off: they would be copies of "
                        "the end states. Give sampling.rest2.scale above 1, or boosted_end_replicas 0")
    schedule = cfg.lambda_schedule
    if schedule.start_configurations == "precalculation" and schedule.adaptive.start_configurations != "walk":
        # the rule of a relative calculation (cufep.rbfe.config): such windows are started by the walk of a
        # precalculation, whatever the precalculation is set to
        problems.append("lambda_schedule.start_configurations: precalculation starts the windows as a "
                        "precalculation with lambda_schedule.adaptive.start_configurations: walk starts "
                        f"its first windows; with {schedule.adaptive.start_configurations} there is no such "
                        "start for given windows")
    if schedule.start_from == "representative_frame" and not cfg.sampling.record_whole_system_frames:
        problems.append("lambda_schedule.start_from: representative_frame starts the legs from a frame of MD 0 for "
                        "the restraint, of which only sampling.record_whole_system_frames: true stores the whole "
                        "system")
    if schedule.start_well is not None and schedule.start_from != "representative_frame":
        # the well of the representative frame: with another start it would be named and nothing would read it
        problems.append("lambda_schedule.start_well names the well whose representative frame the complex leg starts "
                        f"from with lambda_schedule.start_from: representative_frame (it is '{schedule.start_from}')")
    if schedule.start_from in ("restraint_md", "representative_frame"):
        # the configuration is one of the system of the complex leg, with its cell, in an MD that only this
        # selection of the restraint makes
        where = f"lambda_schedule.start_from: {schedule.start_from} starts the complex leg from a configuration of " \
                "an MD for the restraint"
        if cfg.restraints.selection != "interactions":
            problems.append(f"{where}, which only restraints.selection: interactions makes (it is "
                            f"'{cfg.restraints.selection}')")
        if cfg.membrane.for_restraint_only:
            problems.append(f"{where}; with membrane.complex_leg: water that MD is of the complex in the bilayer, "
                            "another system than the one of the leg")
        if cfg.sampling.gcmc.enabled:
            problems.append(f"{where}; with sampling.gcmc the leg keeps the cell of its pre-equilibration, which "
                            "is not the cell of that configuration")
    problems += placement_problems(cfg)
    problems += path_problems(cfg)
    end = schedule.decoupled_end_start
    if end.enabled:
        # the start is one beside the walk of a precalculation: of the windows a precalculation of this run starts
        # with, or of given windows that start as a precalculation starts them. Anywhere else the setting would be
        # on and do nothing
        what = "lambda_schedule.decoupled_end_start starts the decoupled-side windows of the complex leg from its " \
               "decoupled end"
        if "complex" in schedule.placed_legs():
            problems.append(f"{what}, which windows placed by thermodynamic length are not started from: use "
                            "lambda_schedule.mode adaptive or fixed for the complex leg")
        elif "complex" in schedule.precalculated_legs():
            problems += decoupled_side_of_a_precalculation_problems(cfg, what)
        elif schedule.start_configurations != "precalculation":
            problems.append(f"{what} where given windows (lambda_schedule.file, mode fixed) start as a "
                            "precalculation starts them: it needs lambda_schedule.start_configurations: "
                            "precalculation")
        if end.end_md_ps == "pooled" and schedule.adaptive.equilibration("complex") <= 0.0:
            problems.append(f"{what} after MD there that those windows give up of their own "
                            "(end_md_ps: pooled), and lambda_schedule.adaptive.equilibration_ps of the complex leg "
                            "is 0: give end_md_ps as a number of ps")
    if cfg.restraints.selection == "interactions":
        problems += interaction_frame_problems(cfg.restraints.interactions, cfg.dynamics.timestep_fs,
                                               "restraints.interactions")
    return problems


def interaction_frame_problems(ri: InteractionsConfig, timestep_fs: float, field: str) -> list[str]:
    """The interaction thresholds must represent at least one frame after rounding down."""
    problems = []
    n = _interaction_frames(ri, timestep_fs)
    for name in ("min_frame_fraction", "fallback_frame_fraction"):
        fraction = getattr(ri, name)
        if frames_needed(n, fraction) < 1:
            problems.append(
                f"{field}: {n} frame(s) are analysed ({ri.trajectories} trajectories of "
                f"{ri.length_ns:g} ns, the first {ri.discard_ns:g} ns left out, a frame every "
                f"{ri.frame_interval_ps:g} ps) and {name} = {fraction:g} of them is less than one frame: an "
                "interaction in no frame would be kept. Run longer trajectories or keep frames more often")
    return problems


def decoupled_side_of_a_precalculation_problems(cfg: "Config", what: str) -> list[str]:
    """Why the windows with which the precalculation of the complex leg starts could not be started from its
    decoupled end (``lambda_schedule.decoupled_end_start`` with adaptive lambda scheduling): the precalculation
    gives its first windows a walk (``adaptive.start_configurations: walk``), beside which that start is made, and
    at least two of those windows are on the decoupled side (the last one and one that starts from the walk back),
    by the count the precalculation makes (:func:`cufep.alchemy.schedule.decoupled_side`)."""
    from cufep.alchemy.schedule import decoupled_side, first_iteration_states

    a, end = cfg.lambda_schedule.adaptive, cfg.lambda_schedule.decoupled_end_start
    if a.start_configurations != "walk":
        return [f"{what} beside the walk that gives the first windows of the precalculation their start "
                f"(lambda_schedule.adaptive.start_configurations: walk); with {a.start_configurations} there is no "
                "such walk"]
    from cufep.alchemy.paths import LegPath

    path = LegPath("complex", cfg.alchemy.restraint_schedule, cfg.alchemy.torsion_softening)
    try:
        # the windows of the path of the leg (a leg whose restraint is not sequential has no restrain stage)
        states = first_iteration_states(list(path.stages), a.initial_windows.for_leg("complex"),
                                        a.candidates_of("complex"),
                                        path=None if path.is_first_path else path.to_dict())
    except ValueError:
        return []                                # a start that initial_window_problems refuses
    n = decoupled_side(states, end.sterics_at_most)
    if n >= 2:
        return []
    return [f"{what}: {n} of the windows the precalculation starts with "
            "(lambda_schedule.adaptive.initial_windows.complex) have the electrostatics off and lambda_sterics at "
            f"most {end.sterics_at_most:g}; at least two are needed (the last window and one that starts from the "
            "walk back). Give a larger sterics_at_most, or a start with more windows there"]


def path_problems(cfg: "Config") -> list[str]:
    """What a leg on another path than that of the first versions (``alchemy.restraint_schedule``,
    ``alchemy.torsion_softening``; :mod:`cufep.alchemy.paths`) cannot be run with."""
    a, rc, problems = cfg.alchemy, cfg.restraints, []
    if rc.type == "lddm":
        # the groups and the springs come from the unrestrained MD of the complex, which only this selection runs
        if rc.selection != "interactions":
            problems.append("restraints.type: lddm fits its restraint to the unrestrained MD of the complex, which "
                            f"only restraints.selection: interactions runs (it is '{rc.selection}')")
        if rc.force_constants == "auto":
            problems.append("restraints.force_constants: auto is the rule of the Boresch restraint between atoms; "
                            "with restraints.type: lddm use fitted (springs fitted to the MD) or openfe / custom "
                            "(the two given force constants)")
        if cfg.membrane.for_restraint_only:
            problems.append("restraints.type: lddm with membrane.complex_leg: water: the restraint would be fitted "
                            "in another system than the one of the leg; not available")
        if rc.coordinates == "spherical_euler" and a.restraint_schedule == "staged":
            problems.append("restraints.coordinates: spherical_euler with alchemy.restraint_schedule: staged: the "
                            "parts of the staged schedule are those of Boresch's six coordinates (the distance, "
                            "the two angles and the three dihedral angles); use sequential or synchronous")
    else:
        if rc.force_constants == "fitted":
            problems.append("restraints.force_constants: fitted is the fit of restraints.type: lddm; a Boresch "
                            "restraint between atoms takes openfe, custom or auto")
        if rc.coordinates != "group_centres":
            problems.append(f"restraints.coordinates: {rc.coordinates} names coordinates of restraints.type: lddm; "
                            "a Boresch restraint is between six atoms")
    if cfg.receptor_reorganization.mode != "off":
        # the region of the receptor is made from the unrestrained MD of the complex, which only this selection
        # runs, in the system of the leg, with the waters that are there
        mode = f"receptor_reorganization.mode: {cfg.receptor_reorganization.mode}"
        if rc.selection != "interactions":
            problems.append(f"{mode} takes the region of the receptor from the unrestrained MD of the complex, which "
                            f"only restraints.selection: interactions runs (it is '{rc.selection}')")
        if cfg.membrane.for_restraint_only:
            problems.append(f"{mode} with membrane.complex_leg: water: the region would be taken in another system "
                            "than the one of the leg; not available")
        if cfg.sampling.gcmc.enabled:
            problems.append(f"{mode} with sampling.gcmc: the legs that confine the receptor make no grand canonical "
                            "moves of water; not available")
    if a.restraint_schedule != "sequential" and cfg.sampling.boosted_end_replicas:
        # the boosted replicas of the coupled end are attached to the first window with the whole restraint on, the
        # end of the restrain stage; on these paths the restraint is whole only at the decoupled end
        problems.append(f"sampling.boosted_end_replicas: {cfg.sampling.boosted_end_replicas} replicas are attached "
                        "to the restrained coupled state of the complex leg, which a leg with "
                        f"alchemy.restraint_schedule: {a.restraint_schedule} does not pass through. Use "
                        "restraint_schedule: sequential, or boosted_end_replicas 0")
    return problems


def placement_problems(cfg: "Config") -> list[str]:
    """Why the windows of a leg could not be placed by thermodynamic length (``lambda_schedule.mode:
    thermodynamic_length``): a schedule that is given (``file``) is used as it is, so the mode would be on and do
    nothing; and the lambda values a stage starts with must be candidates, where the energies of the first
    placement are computed."""
    from cufep.alchemy.candidates import candidate_indices
    from cufep.alchemy.schedule import stage_values

    ls = cfg.lambda_schedule
    legs = [leg for leg in ("complex", "solvent") if ls.mode_of(leg) == "thermodynamic_length"]
    problems = []
    if legs and ls.file is not None:
        problems.append("lambda_schedule.mode: thermodynamic_length places the windows of lambda_schedule.windows; "
                        "with lambda_schedule.file the windows of the file are used as they are. Give the windows "
                        "in lambda_schedule.windows, or use mode fixed")
    from cufep.alchemy.paths import LegPath

    a, recommended = ls.adaptive, WindowsConfig()
    for leg in legs:
        # only the stages the leg runs (the owner's review of 063b8b5)
        runs = LegPath(leg, cfg.alchemy.restraint_schedule, cfg.alchemy.torsion_softening).stages
        for stage, spec in ls.windows.for_leg(leg).items():
            if stage not in runs:
                continue
            try:
                candidate_indices(stage_values(spec, recommended.for_leg(leg)[stage]), a.candidates_of(leg))
            except ValueError as exc:
                problems.append(f"lambda_schedule.windows.{leg}.{stage}, the windows mode thermodynamic_length "
                                f"starts with: {exc} (lambda_schedule.adaptive.candidates = "
                                f"{a.candidates_of(leg)})")
    return problems


def initial_window_problems(cfg: "Config") -> list[str]:
    """Why adaptive lambda scheduling could not start from ``initial_windows``: the windows of a
    stage are candidates (a number of them must fit on the candidates, given values must be
    candidates), and a leg does not start with more windows than ``max_windows``. Asked of the
    rule the precalculation starts with, and only of the legs that run a precalculation."""
    from cufep.alchemy.candidates import initial_window_indices
    from cufep.alchemy.paths import LegPath

    ls = cfg.lambda_schedule
    a, problems = ls.adaptive, []
    for leg in ls.precalculated_legs():
        # only the stages the leg runs: a complex leg on a path other than `sequential` has no restrain stage,
        # and its windows are those of the two stages it does run (the owner's review of 063b8b5)
        runs = LegPath(leg, cfg.alchemy.restraint_schedule, cfg.alchemy.torsion_softening).stages
        total, stages = 0, {name: spec for name, spec in a.initial_windows.for_leg(leg).items() if name in runs}
        # a start that the file did not give is refused for a setting it did give: say so
        default = ("" if stages != {name: spec for name, spec in InitialWindows().for_leg(leg).items()
                                    if name in runs} else
                   f"; this is the default start of the {leg} leg: give "
                   f"lambda_schedule.adaptive.initial_windows.{leg} for these settings as well")
        for stage, spec in stages.items():
            try:
                total += len(initial_window_indices(spec, a.candidates_of(leg)))
            except ValueError as exc:
                problems.append(f"lambda_schedule.adaptive.initial_windows.{leg}.{stage}: {exc} "
                                f"(lambda_schedule.adaptive.candidates = {a.candidates_of(leg)}){default}")
                total = None
                break
        limit = getattr(a.max_windows, leg)
        if total is not None and total - (len(stages) - 1) > limit:
            problems.append(f"lambda_schedule.adaptive.initial_windows.{leg} gives the {leg} leg "
                            f"{total - (len(stages) - 1)} lambda windows to start with (windows at stage boundaries "
                            f"are shared), more than lambda_schedule.adaptive.max_windows.{leg} = {limit}{default}")
    return problems


def unpaired_threshold_notices(data: dict, cfg: "Config") -> list[str]:
    """A notice for a file that gives ``lambda_schedule.adaptive.overlap_threshold`` and not the
    overlap matrix it is compared with, where a leg then reads the overlap of a pair alone: files
    written before ``overlap_matrix`` existed meant the matrix of the stage in both legs (review of
    the defaults of 2026-11-22)."""
    block = data.get("lambda_schedule")
    adaptive = block.get("adaptive") if isinstance(block, dict) else None
    if not isinstance(adaptive, dict) or "overlap_threshold" not in adaptive or "overlap_matrix" in adaptive:
        return []
    a = cfg.lambda_schedule.adaptive
    return [f"lambda_schedule.adaptive.overlap_threshold is given without overlap_matrix: in the {leg} leg the "
            f"threshold ({a.threshold(leg):g}) is compared with the overlap of the two windows of a pair alone, the "
            "default of that leg. Earlier versions compared it with the overlap matrix of the stage; "
            "overlap_matrix: stage beside the threshold does that."
            for leg in cfg.lambda_schedule.precalculated_legs() if a.matrix(leg) == "pair"]


def frames_needed(n_frames: int, fraction: float) -> int:
    """The number of frames that ``fraction`` of ``n_frames`` is, rounded down ("frame-count
    thresholds are rounded down to integers in both selection methods"): of the fraction as it is
    written. 0.29 of 800 frames is 232; the product of the two binary numbers is
    231.99999999999997, and its integer part kept an interaction of 231 frames (review of
    eb6f89f). One rounding for the rule, the check of the configuration and ``cufep plan``."""
    from fractions import Fraction

    return int(Fraction(repr(float(fraction))) * int(n_frames))


def analysed_frames(cfg: "Config") -> int:
    """The frames that ``restraints.selection: interactions`` analyses at the time step of the
    configuration: those of every trajectory that are later than ``discard_ns`` (a frame after
    every interval and one at the end, in whole MD steps)."""
    return _interaction_frames(cfg.restraints.interactions, cfg.dynamics.timestep_fs)


def _interaction_frames(ri: InteractionsConfig, timestep_fs: float) -> int:
    from cufep.steps import md_steps

    dt = float(timestep_fs)
    steps, per_frame = md_steps(ri.length_ns * 1000.0, dt), md_steps(ri.frame_interval_ps, dt)
    times = [min((i + 1) * per_frame, steps) * dt / 1000.0 for i in range(-(-steps // per_frame))]
    return int(ri.trajectories) * sum(1 for t in times if t > ri.discard_ns * 1000.0 + 1e-9)


#: Settings that earlier versions wrote (``cufep init --full``, ``resolved_config.yaml``) and
#: this one does not have: the value a file holds if the user never touched the setting, and
#: what replaced it. A file with that value is read and the line is ignored, with a notice. Any
#: other value was a choice of the user that cannot be carried over, so reading stops there.
REMOVED_SETTINGS = {
    ("analysis", "convergence_tolerance_sigma"): (
        2.0,
        "The checks of the analysis no longer use a multiple of the standard error. Their levels are the "
        "literature's: analysis.min_overlap (0.03) and analysis.min_effective_samples (50 uncorrelated samples "
        "in the lambda window with the fewest)",
        "A multiple of the standard error is no level of the literature: remove the line"),
    ("membrane", "area_tolerance"): (
        0.01,
        "Whether the bilayer has settled is no longer judged (a level of cuFEP's own): how its area and the "
        "water near the ligand changed at the end of its equilibration are numbers of the result (bilayer)",
        "Remove the line"),
    ("membrane", "pocket_water_tolerance"): (
        1.5,
        "Whether the bilayer has settled is no longer judged (a level of cuFEP's own): how its area and the "
        "water near the ligand changed at the end of its equilibration are numbers of the result (bilayer)",
        "Remove the line"),
    ("restraints", "pose_rmsd_warning_nm"): (
        0.3,
        "The distance of the ligand from its input pose is no longer judged (a level of cuFEP's own): it is a "
        "number of the result (ligand_rmsd_from_input_A), as OpenFE reports it without a limit",
        "Remove the line"),
    ("analysis", "halves_tolerance_kT"): (
        1.0,
        "The two halves of the production are no longer a check: their difference is shown with the analysis, "
        "without a verdict. The only checks are analysis.min_overlap and analysis.min_effective_samples, the "
        "levels of the literature",
        "Remove the line"),
    ("analysis", "estimators_tolerance_kcal_mol"): (
        1.0,
        "BAR against MBAR is no longer a check: both values are shown with the analysis, without a verdict. "
        "The only checks are analysis.min_overlap and analysis.min_effective_samples, the levels of the literature",
        "Remove the line"),
    ("lambda_schedule", "adaptive", "equilibration_check_ps"): (
        250.0,
        "Adaptive lambda scheduling chooses the lambda windows in its precalculation only and no longer adds "
        "windows during the equilibration",
        "Remove the line; lambda_schedule.adaptive.window_ps and equilibration_ps set the lengths of the "
        "precalculation"),
}


#: settings of earlier versions that have another name now: (old path) -> (new path, what changed).
#: Applied to configuration files and to the records of the settings stored with results and
#: samples alike (:func:`renamed_settings`)
RENAMED_SETTINGS = {
    ("analysis", "halves_error_blocks"): (
        ("analysis", "part_error_blocks"),
        "the number of time blocks for the standard error of a half of the production is now that of every "
        "part of the production (the halves, the forward and reverse series, the consecutive blocks)"),
}


def renamed_settings(section: str, record: dict) -> tuple[dict, list[str]]:
    """A flat record of the settings of one section (``record``, as results store it) with the
    names of this version, and what was renamed."""
    record, notices = dict(record), []
    for (old_section, old), ((_new_section, new), what) in RENAMED_SETTINGS.items():
        if old_section == section and old in record:
            value = record.pop(old)
            if new not in record:
                record[new] = value
            notices.append(f"{section}.{old}: {value} is {section}.{new} in this version ({what})")
    return record, notices


def migrate_settings(data: dict) -> tuple[dict, list[str]]:
    """``data`` of a configuration file as this version reads it, and notices about what was changed.

    Raises ValueError for a setting of an earlier version that the user had changed and that has
    no equivalent now.
    """
    data = copy.deepcopy(data)
    notices: list[str] = []
    for section in {path[0] for path in RENAMED_SETTINGS}:
        if isinstance(data.get(section), dict):
            data[section], renamed = renamed_settings(section, data[section])
            notices += renamed
    for path, (default, now, to_do) in REMOVED_SETTINGS.items():
        block = data
        for name in path[:-1]:
            block = block.get(name) if isinstance(block, dict) else None
        if not isinstance(block, dict) or path[-1] not in block:
            continue
        key, value = ".".join(path), block.pop(path[-1])
        untouched = isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) == default
        if not untouched:
            raise ValueError(f"{key}: {value} is a setting of an earlier version of cuFEP that this version does "
                             f"not have. {now}. {to_do}.")
        notices.append(f"{key}: {value} is a setting of an earlier version and is not used; it holds the default "
                       f"of that version and is ignored. {now}.")
    return data, notices


def read_settings(path: str | Path) -> dict | None:
    """The mapping in a YAML file as it is written, without validation; None if it cannot be read.

    For records of earlier runs (``resolved_config.yaml``), which may come from another version.
    """
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


#: the settings of an absolute configuration that name input files or directories: a relative one is relative to the
#: file it is written in (:func:`absolute_input_paths`)
INPUT_PATHS = (("system", "protein"), ("system", "ligand"), ("system", "cofactors"),
               ("system", "experiment"), ("analysis", "compound_experiment"),
               ("forcefield", "residue_templates"), ("lambda_schedule", "file"), ("output", "reuse_solvent_from"))


def absolute_input_paths(data: dict, fields, base: str | Path) -> dict:
    """``data`` (the mapping of a configuration, or settings) with every relative path of ``fields`` (each the path of
    keys to a setting; its value a path or a list of paths) made absolute against ``base``: the one rule by which
    the loaders and the files of a benchmark read a relative path (review of cd337cf: a settings file's relative
    schedule directory was read against the directory of the files written from it)."""
    import copy

    data, base = copy.deepcopy(data), Path(base).resolve()

    def absolute(value):
        return value if value is None or Path(value).is_absolute() else str((base / value).resolve())

    for keys in fields:
        block = data
        for key in keys[:-1]:
            block = block.get(key) if isinstance(block, dict) else None
        if not isinstance(block, dict) or block.get(keys[-1]) is None:
            continue
        value = block[keys[-1]]
        block[keys[-1]] = [absolute(v) for v in value] if isinstance(value, list) else absolute(value)
    return data


class _ConfigLoader(yaml.SafeLoader):
    """Keep a duplicate SDF title from being silently overwritten before validation."""

    def construct_mapping(self, node, deep=False):
        data = super().construct_mapping(node, deep)
        if "fractions" in data:
            for key, mapping in node.value:
                if key.value == "fractions" and isinstance(mapping, yaml.MappingNode):
                    seen = set()
                    for state, _ in mapping.value:
                        if isinstance(state, yaml.ScalarNode):
                            if state.value in seen:
                                raise ValueError(f"state_populations has duplicate fraction for {state.value!r}")
                            seen.add(state.value)
        return data


def config_yaml(path: Path) -> dict:
    return yaml.load(path.read_text(), Loader=_ConfigLoader) or {}


def load_config_with_notices(path: str | Path) -> tuple[Config, list[str]]:
    """:func:`load_config`, and the notices about settings of earlier versions in the file."""
    path = Path(path)
    data = config_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the top level of the configuration must be a mapping")
    data, notices = migrate_settings(data)
    data = absolute_input_paths(data, INPUT_PATHS, path.resolve().parent)
    cfg = Config.model_validate(data)
    notices += unpaired_threshold_notices(data, cfg)
    return cfg, notices


def load_config(path: str | Path) -> Config:
    """Read a YAML file. Relative input paths are resolved against the YAML's directory.

    A file written by an earlier version is read as far as its settings still exist or held their
    defaults (:func:`migrate_settings`); :func:`load_config_with_notices` also returns what was
    ignored or converted.
    """
    return load_config_with_notices(path)[0]


def dump_config(cfg: Config, path: str | Path | None = None) -> str:
    """Serialize a configuration to YAML (and write it if ``path`` is given)."""
    text = yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, default_flow_style=False)
    if path is not None:
        from cufep.files import publish_text

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        publish_text(path, text)
    return text
