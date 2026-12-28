"""Configuration of a relative binding free energy run (``cufep rbfe``): its own YAML.

Only ``system.protein`` and ``system.ligands`` are required. The sections that mean what they mean in the
ABFE (``membrane``, ``forcefield``, ``backend``, ``thermodynamics``, ``dynamics``, ``solvation``,
``resources``) are those the two configurations share (:class:`cufep.config.schema.CommonConfig`);
``sampling`` and ``analysis`` too, with the defaults of a relative calculation. The rest is of the relative
calculation alone: the ligands and their network, the mapping, the hybrid topology and the lambda windows of its
one coordinate.
``docs/rbfe.md`` gives every setting with the basis of its default; a unit test keeps its YAML block equal to
the defaults here.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictInt, field_validator, model_validator

from cufep.config.schema import (
    AdaptivePlacement,
    AnalysisConfig,
    CommonConfig,
    GcmcConfig,
    InteractionsConfig,
    LegLengths,
    OutputConfig,
    PrecalculationLengths,
    Rest2Config,
    SamplingConfig,
    _of_leg,
    _Section,
    common_problems,
    gcmc_problems,
    interaction_frame_problems,
)


class RbfeSystem(_Section):
    protein: Path
    cofactors: list[Path] = Field(default_factory=list)
    cofactor_chains: list[str] = Field(default_factory=list)
    #: every ligand of the network, each with its pose in the pocket, all in one frame (an SDF)
    ligands: Path
    #: the ligands of the run, by name (default: every record of the SDF)
    ligand_names: list[str] | None = None
    #: experimental binding free energies (kcal/mol): a CSV with the columns ``ligand`` and ``dg``; without it
    #: the tags ``r_exp_dg`` or ``exp_dg`` of the SDF records
    experiment: Path | None = None
    use_sdf_experiment: bool = Field(default=True, exclude_if=lambda value: value)


class NetworkConfig(_Section):
    #: the edges [ligand A, ligand B]; not given, the LOMAP network of the ligands (lomap2's
    #: generate_lomap_network with the default LOMAP score and Kartograf, as the OpenFE benchmark planned)
    edges: list[tuple[str, str]] | None = None
    #: LOMAP: edges of a score below this are not made
    distance_cutoff: float = Field(default=0.4, ge=0.0, le=1.0)
    #: LOMAP: the longest path between two ligands, in edges
    max_path_length: int = Field(default=6, ge=1)
    #: LOMAP: every ligand in a cycle, so that every ddG has a cycle closure
    require_cycle_covering: bool = True

    @field_validator("edges")
    @classmethod
    def _edges_join_two_ligands(cls, v):
        if v is not None:
            for a, b in v:
                if a == b:
                    raise ValueError(f"an edge joins {a} to itself")
            seen = set()
            for a, b in v:
                key = frozenset((a, b))
                if key in seen:
                    raise ValueError(f"the edge {a} - {b} is given twice")
                seen.add(key)
        return v


class MappingConfig(_Section):
    """Kartograf's settings (its defaults, OpenFE's)."""

    atom_max_distance_A: float = Field(default=0.95, gt=0.0)
    #: Automatic topology of an existing edge on which only hydrogens map.
    hydrogen_only: Literal["hybrid", "septop"] = Field(default="hybrid", exclude_if=lambda value: value == "hybrid")
    map_hydrogens_on_hydrogens_only: bool = True
    map_exact_ring_matches_only: bool = True
    allow_partial_fused_rings: bool = True
    allow_bond_breaks: bool = False

    def settings(self):
        """The settings of the mapper, for the network, the plan and the preparation alike."""
        from cufep.rbfe.mapping import MappingSettings

        return MappingSettings(atom_max_distance=self.atom_max_distance_A,
                               map_hydrogens_on_hydrogens_only=self.map_hydrogens_on_hydrogens_only,
                               map_exact_ring_matches_only=self.map_exact_ring_matches_only,
                               allow_partial_fused_rings=self.allow_partial_fused_rings,
                               allow_bond_breaks=self.allow_bond_breaks)


class SepTopAnchors(_Section):
    """Zero-based indices in one physical complex, before the two endpoints are merged."""

    host_atoms: tuple[StrictInt, StrictInt, StrictInt]
    guest_atoms: tuple[StrictInt, StrictInt, StrictInt]

    @model_validator(mode="after")
    def _indices(self):
        atoms = self.host_atoms + self.guest_atoms
        if len(set(atoms)) != 6 or min(atoms) < 0:
            raise ValueError("SepTop needs six distinct nonnegative indices in each physical complex")
        return self


class SepTopRestraints(_Section):
    """Use the supplied pose for explicit legacy SepTop, or independent physical endpoint MD."""

    selection: Literal["auto", "pose", "interactions", "manual"] = "auto"
    interactions: InteractionsConfig = Field(default_factory=InteractionsConfig)
    force_constants: Literal["openfe", "auto", "custom"] = Field(default="openfe", exclude_if=lambda v: v == "openfe")
    k_r_kcal_per_A2: float = Field(default=10.0, gt=0, allow_inf_nan=False, exclude_if=lambda v: v == 10)
    k_angle_kcal_per_rad2: float = Field(default=80.0, gt=0, allow_inf_nan=False, exclude_if=lambda v: v == 80)
    host_min_distance_nm: float | None = Field(default=None, ge=0, allow_inf_nan=False, exclude_if=lambda v: v is None)
    host_max_distance_nm: float | None = Field(default=None, gt=0, allow_inf_nan=False, exclude_if=lambda v: v is None)
    dssp_filter: bool | None = Field(default=None, exclude_if=lambda v: v is None)
    a: SepTopAnchors | None = Field(default=None, exclude_if=lambda v: v is None)
    b: SepTopAnchors | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def custom_springs(self):
        return self.k_r_kcal_per_A2 != 10 or self.k_angle_kcal_per_rad2 != 80

    @property
    def pose_settings(self):
        return self.custom_springs or self.host_min_distance_nm is not None or self.host_max_distance_nm is not None

    @model_validator(mode="after")
    def _selection(self):
        if self.selection == "auto" and (self.interactions.model_fields_set or self.force_constants != "openfe"
                                         or self.pose_settings or self.dssp_filter is not None):
            self.selection = "interactions"
        if self.selection != "interactions" and self.interactions != InteractionsConfig():
            raise ValueError("septop_restraints.interactions requires selection: interactions")
        if self.selection != "interactions" and self.dssp_filter is not None:
            raise ValueError("septop_restraints.dssp_filter requires selection: interactions")
        if self.selection == "manual":
            if self.a is None or self.b is None:
                raise ValueError("septop_restraints.selection: manual needs both a and b anchor sets")
            if self.host_min_distance_nm is not None or self.host_max_distance_nm is not None:
                raise ValueError("manual SepTop anchors cannot use distance search filters")
        elif self.a is not None or self.b is not None:
            raise ValueError("septop_restraints.a and b require selection: manual")
        if self.force_constants == "auto" and (self.selection == "pose" or self.custom_springs):
            raise ValueError("septop_restraints.force_constants: auto requires MD and no custom spring values")
        lo, hi = self.host_min_distance_nm, self.host_max_distance_nm
        if self.selection == "pose":
            lo, hi = (0.5 if lo is None else lo), (1.5 if hi is None else hi)
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError("septop_restraints.host_min_distance_nm must be less than host_max_distance_nm")
        return self


# Minimum separation used for co-alchemical water selection before it was configurable.
ION_MIN_DISTANCE_NM = 0.8


class HybridAlchemyConfig(_Section):
    #: Two complete ligands, independent Boresch restraints and no common atom mapping.
    topology: Literal["hybrid", "septop"] = "hybrid"
    septop_edges: list[tuple[str, str]] = Field(default_factory=list, exclude_if=lambda pairs: not pairs)
    septop_restraints: SepTopRestraints = Field(
        default_factory=SepTopRestraints,
        exclude_if=lambda r: r.selection == "auto" and not r.interactions.model_fields_set,
    )
    #: Equivalent binding orientations omitted by a single-pose SepTop calculation (one per ligand by default).
    septop_multiplicity: dict[str, StrictInt] = Field(default_factory=dict)
    #: Resolved for both legs from charge differences in ordinary calculations.
    charge_change: Literal["reject", "water_to_ion"] = "reject"
    #: All sites of a selected water from both solutes and any other selected water.
    ion_min_distance_nm: float = Field(default=ION_MIN_DISTANCE_NM, ge=ION_MIN_DISTANCE_NM, strict=True,
                                       allow_inf_nan=False, exclude_if=lambda d: d == ION_MIN_DISTANCE_NM)
    #: alpha of the soft-core Lennard-Jones of Gapsys et al. 2012 (OpenFE's softcore_alpha)
    softcore_alpha: float = Field(default=0.85, gt=0.0, le=1.0)
    #: the bonded terms between the atoms that are dummies at an end and the physical atoms. separated (the default;
    #: the owner's decision of 2026-11-30): at the junctions the rule treats, those that would make the dummies'
    #: contribution depend on physical coordinates go to zero towards that end (Fleck, Wieder and Boresch 2021;
    #: cufep.rbfe.junctions). all: every term is kept (OpenFE's hybrid topology; the default until 2026-11-30)
    dummy_bonded_terms: Literal["all", "separated"] = "separated"

    @model_validator(mode="after")
    def _endpoint_selection(self):
        # On explicit SepTop, only the written value 'auto' opts into endpoint MD.
        # A legacy full template can also supply 'auto' for a wholly mapped network.
        rc = self.septop_restraints
        if ((self.topology == "septop" or self.septop_edges)
                and rc.selection == "auto" and "selection" in rc.model_fields_set):
            self.septop_restraints = rc.model_copy(update={"selection": "interactions"})
        return self


DEFAULT_RBFE_WINDOWS = 12


class HybridAdaptiveConfig(AdaptivePlacement):
    """Adaptive lambda scheduling for relative transformations (Midgley et al. 2025).

    By default each leg starts from up to 12 windows and adapts independently (docs/rbfe.md).
    """

    overlap_threshold: float = Field(default=0.04, gt=0.0, lt=0.5)
    overlap_matrix: Literal["stage", "pair"] = "stage"
    candidates: int = Field(default=101, ge=3)
    #: the windows of the first iteration: a number of evenly spaced windows or the lambda values
    initial_windows: int | list[float] = DEFAULT_RBFE_WINDOWS
    #: MD per new window of the precalculation, recorded (one value, or one per leg): the paper's 50 ps in the
    #: solvent leg; in the complex leg those of the ABFE (500 ps after 500 ps of equilibration), because the pocket
    #: takes hundreds of picoseconds to adapt to a changed ligand (docs/protocol.md, "What was measured on TYK2")
    window_ps: float | PrecalculationLengths = Field(
        default_factory=lambda: PrecalculationLengths(complex=500.0, solvent=50.0))
    equilibration_ps: float | PrecalculationLengths = Field(
        default_factory=lambda: PrecalculationLengths(complex=500.0, solvent=0.0))
    sample_interval_ps: float = Field(default=0.5, gt=0.0)
    start_configurations: Literal["walk", "sequential"] = "walk"
    walk_ps: float = Field(default=5.0, gt=0.0)
    max_windows: int = Field(default=100, ge=2)
    #: each: each leg has a precalculation of its own (as the ABFE; the owner's choice of 2026-11-25, after the
    #: windows of the solvent leg left a pair of windows of a complex leg of TYK2 at an overlap of 0.013); solvent:
    #: the precalculation of the solvent leg decides the windows of both legs (the paper's)
    legs: Literal["solvent", "each"] = "each"

    @model_validator(mode="after")
    def _fit_default_start_to_limits(self):
        if "initial_windows" not in self.model_fields_set:
            # Keep this implicit so later overrides of either limit can also raise the count again.
            self.__dict__["initial_windows"] = min(DEFAULT_RBFE_WINDOWS, self.candidates, self.max_windows)
        return self

    def window(self, leg: str) -> float:
        return float(_of_leg(self.window_ps, leg))

    def equilibration(self, leg: str) -> float:
        return float(_of_leg(self.equilibration_ps, leg))


class LegWindows(_Section):
    """The lambda windows of each leg: a number of evenly spaced windows or the lambda values."""

    complex: int | list[float]
    solvent: int | list[float]

    @field_validator("complex", "solvent")
    @classmethod
    def _windows(cls, v):
        from cufep.config.schema import _check_stage

        return _check_stage(v)


class HybridLambdaSchedule(_Section):
    #: thermodynamic_length redistributes the given windows once, independently in each leg.
    mode: Literal["adaptive", "fixed", "thermodynamic_length"] = "adaptive"
    #: A frozen morph schedule or a directory of <edge>/<leg>_r<repeat>.yaml files.
    file: Path | None = Field(default=None, exclude_if=lambda path: path is None)
    #: fixed mode: a number of evenly spaced windows or the lambda values, for both legs or
    #: {complex: ..., solvent: ...}
    windows: int | list[float] | LegWindows = DEFAULT_RBFE_WINDOWS
    #: what the replicas of windows start from that a leg does not choose itself: the windows of fixed mode, those
    #: the complex leg takes from the solvent leg (``adaptive.legs: solvent``), and windows a leg keeps whose start
    #: configurations are made again. pre_equilibration: the end of the
    #: pre-equilibration, minimised in each window, and 10 ps of MD in it. precalculation: what the windows of the
    #: first iteration of adaptive lambda scheduling start from (a walk through the windows with
    #: ``adaptive.walk_ps`` in each, then in each window the MD of a window of the precalculation,
    #: ``adaptive.equilibration_ps`` and ``adaptive.window_ps``), so that given windows and windows that the
    #: precalculation chose differ in their lambda values alone (with ``adaptive.start_configurations: walk``, the
    #: start this is made as)
    start_configurations: Literal["pre_equilibration", "precalculation"] = "pre_equilibration"
    adaptive: HybridAdaptiveConfig = Field(default_factory=HybridAdaptiveConfig)

    def precalculated_legs(self) -> list[str]:
        """The legs that run a precalculation of adaptive lambda scheduling."""
        if self.file is not None or self.mode != "adaptive":
            return []
        return ["complex", "solvent"] if self.adaptive.legs == "each" else ["solvent"]

    def placed_legs(self) -> list[str]:
        """Both legs use the two half-length placements checked by md_segments."""
        return ["complex", "solvent"] if self.mode == "thermodynamic_length" else []

    def length_start(self, leg: str) -> list[float]:
        """Use exactly the candidates checked at input, including for unevenly spaced values."""
        from cufep.alchemy.candidates import initial_window_indices

        count = self.adaptive.candidates
        return [i / (count - 1) for i in initial_window_indices(self.windows_of(leg), count)]

    def window_md_legs(self) -> list[str]:
        """The legs whose windows get the MD of a window of the precalculation (``adaptive.equilibration_ps`` and
        ``adaptive.window_ps``): those that run one, and with ``start_configurations: precalculation`` every
        leg, whose given windows (fixed mode, the windows the complex leg takes from the solvent leg, windows a leg
        keeps) start with that MD."""
        if self.start_configurations == "precalculation":
            return ["complex", "solvent"]
        return self.precalculated_legs()

    def windows_of(self, leg: str) -> int | list[float]:
        """The windows of ``leg`` in fixed mode."""
        return getattr(self.windows, leg) if isinstance(self.windows, LegWindows) else self.windows

    def windows_text(self) -> str:
        """The windows of fixed mode as a run says them: one value, or that of each leg."""
        if isinstance(self.windows, LegWindows):
            return f"{self.windows.complex} (complex leg) and {self.windows.solvent} (solvent leg)"
        return str(self.windows)

    @field_validator("windows")
    @classmethod
    def _windows(cls, v):
        from cufep.config.schema import _check_stage

        return v if isinstance(v, LegWindows) else _check_stage(v)


def initial_window_problems(schedule: HybridLambdaSchedule, gamd: bool = False, rest2_scale: float = 1.0) -> list[str]:
    """REST2 and GaMD need an interior window on the single morph stage of each leg, including the first
    placement of an adaptive schedule. Why adaptive lambda scheduling could not start from
    ``initial_windows`` (review of PR #17: nine windows to
    start with and ``max_windows: 2`` were accepted, and the precalculation ran nine): the windows must be
    candidates, and no more than ``max_windows``. The rule of the ABFE
    (:func:`cufep.config.schema.initial_window_problems`)."""
    from cufep.alchemy.candidates import initial_window_indices
    from cufep.engine.protocol import rest2_scale_along_leg

    def heated(values):
        # A point so close to an endpoint that the scale rounds to 1 does not heat the replica.
        return any(rest2_scale_along_leg(["morph"], "morph", x, rest2_scale) > 1 for x in values)

    if schedule.file is not None:
        if schedule.mode == "thermodynamic_length":
            return ["lambda_schedule.file supplies the final windows and cannot use mode thermodynamic_length"]
        return []  # The file supplies the states to be checked for REST2 and GaMD before the run.
    if schedule.mode != "adaptive":
        problems = []
        if schedule.placed_legs():
            if gamd:
                problems.append("sampling.gamd.enabled cannot use lambda_schedule.mode: thermodynamic_length")
            if schedule.adaptive.legs != "each" or schedule.adaptive.start_configurations != "walk":
                problems.append("thermodynamic_length requires adaptive.legs: each and "
                                "adaptive.start_configurations: walk")
        for leg in ("complex", "solvent"):
            windows = schedule.windows_of(leg)
            if leg in schedule.placed_legs():
                try:
                    windows = schedule.length_start(leg)
                except ValueError as exc:
                    problems.append(f"lambda_schedule.windows.{leg} for thermodynamic_length: {exc}")
                    continue
            n = windows if isinstance(windows, int) else len(windows)
            if gamd and n < 3:
                problems.append(f"sampling.gamd.enabled needs an intermediate window in the {leg} leg. "
                                "lambda_schedule.windows gives only the two ends, where the boost is zero")
            if rest2_scale > 1 and (n < 3 or isinstance(windows, list) and not heated(windows[1:-1])):
                problems.append(f"REST2 needs an intermediate window with scale above 1 in the {leg} leg. "
                                "Give lambda_schedule.windows at least 3 windows including both endpoints")
        return problems
    a = schedule.adaptive
    try:
        indices = initial_window_indices(a.initial_windows, a.candidates)
    except ValueError as exc:
        return [f"lambda_schedule.adaptive.initial_windows: {exc} (lambda_schedule.adaptive.candidates = "
                f"{a.candidates})"]
    n = len(indices)
    if n > a.max_windows:
        return [f"lambda_schedule.adaptive.initial_windows gives {n} lambda windows to start with, more than "
                f"lambda_schedule.adaptive.max_windows = {a.max_windows}"]
    if gamd and n < 3:
        return ["sampling.gamd.enabled needs an intermediate window in lambda_schedule.adaptive.initial_windows. "
                "The boost is zero at both ends"]
    if rest2_scale > 1 and not heated(i / (a.candidates - 1) for i in indices[1:-1]):
        return ["REST2 needs an intermediate window with scale above 1 in lambda_schedule.adaptive.initial_windows. "
                "Use at least 3 windows and set max_windows to at least 3"]
    return []


class RbfeGcmcConfig(GcmcConfig):
    """Grand canonical moves of water in the complex leg, on by default in a relative calculation (the owner's
    decision of 2026-11-28), also where the YAML gives only some of their settings; the settings and their basis
    are those of the ABFE (docs/configuration.md), where they are off by default."""

    enabled: bool = True


FlipAxis = tuple[Literal["A", "B"], StrictInt, StrictInt]


class EdgeFlipAxes(_Section):
    """Axes in the SDF numbering of a directed ligand pair."""

    edge: tuple[str, str]
    axes: list[FlipAxis] = Field(min_length=1)


class TerminalFlipConfig(_Section):
    """Terminal flip Monte Carlo (:mod:`cufep.sampling.terminal_flip`): half a turn of a terminal aromatic group of
    the hybrid ligand whose two orientations differ, accepted with the potential energy of the replica's state;
    in both legs. On by default, with the second move (the owner's decision of 2026-11-30, plan of 2026-11-28); a
    leg whose hybrid ligand has no group that the moves turn is sampled, and recorded, as without them."""

    enabled: bool = True
    #: MD of a replica for which one move is attempted: 2.5 ps, one move per iteration of the default length
    #: (SOMD2 attempts one move per cycle of its replica exchange)
    interval_ps: float = Field(default=2.5, gt=0.0)
    #: a second move for a group whose ring atom opposite the pivot carries a substituent with atoms beyond its
    #: first (a hydroxyl group in the para position): the ring turns and those atoms stay where they are. cuFEP's
    #: own (not in SOMD2's implementation)
    opposite_substituent_stays: bool = True
    #: [endpoint, anchor, pivot]. Empty keeps automatic aromatic selection and old records.
    axes: list[FlipAxis] | Literal["auto"] = Field(default_factory=list, exclude_if=lambda axes: not axes)
    axes_by_edge: list[EdgeFlipAxes] = Field(default_factory=list, exclude_if=lambda entries: not entries)

    @model_validator(mode="after")
    def _check_axes(self):
        if (self.axes or self.axes_by_edge) and not self.enabled:
            raise ValueError("terminal_flip.axes and axes_by_edge require terminal_flip.enabled")
        if self.axes and self.axes_by_edge:
            raise ValueError("give only one of terminal_flip.axes and terminal_flip.axes_by_edge")
        if len({frozenset(item.edge) for item in self.axes_by_edge}) != len(self.axes_by_edge):
            raise ValueError("terminal_flip.axes_by_edge lists an edge twice")
        for axes in [self.axes, *(item.axes for item in self.axes_by_edge)]:
            if axes == "auto":
                continue
            seen = set()
            for endpoint, a, b in axes:
                key = (endpoint, frozenset((a, b)))
                if min(a, b) < 0 or a == b or key in seen:
                    raise ValueError("terminal_flip.axes needs distinct bonds with nonnegative, distinct indices")
                seen.add(key)
        return self

    def check_edges(self, edges) -> None:
        if not self.axes_by_edge:
            return
        directed = set(map(tuple, edges))
        for item in self.axes_by_edge:
            if item.edge not in directed:
                a, b = item.edge
                why = "reversed" if (b, a) in directed else "unknown"
                raise ValueError(f"terminal_flip.axes_by_edge: {why} edge {a} -> {b}")

    def axes_for(self, a: str, b: str) -> list[FlipAxis] | Literal["auto"]:
        """An unlisted edge uses automatic selection."""
        return next((item.axes for item in self.axes_by_edge if item.edge == (a, b)), self.axes)


class RbfeRest2Config(Rest2Config):
    """REST2 of a relative calculation: the settings of the ABFE, with a third region, which is its default.

    ``region: perturbed`` (the default; the owner's decision of 2026-11-30) heats, in both legs, only the atoms of
    the hybrid ligand that the transformation changes (:func:`cufep.rbfe.hybrid.perturbed_atoms`) and no residue of
    the protein; ``ligand`` and ``pocket`` heat the whole hybrid ligand, ``pocket`` (the default of the ABFE, and
    of a relative run until 2026-11-30) also the residues around it in the complex leg."""

    region: Literal["ligand", "pocket", "perturbed", "protein", "sidechains"] = "perturbed"

    @model_validator(mode="before")
    @classmethod
    def _selected_protein(cls, data):
        # Only add atoms explicitly requested, with no extra pocket residues.
        if isinstance(data, dict) and "region" not in data and (data.get("atoms") or data.get("residues")):
            return {**data, "region": "ligand"}
        return data

    @field_validator("scale")
    @classmethod
    def _finite_scale(cls, value):
        if not math.isfinite(value):
            raise ValueError("the REST2 scale must be finite")
        return value


class RbfeSampling(SamplingConfig):
    #: per lambda window, used for the estimate: 5 ns, the default of OpenFE's relative protocol; one number or
    #: {complex: ..., solvent: ...}
    production_ns: float | LegLengths = 5.0
    #: one calculation per edge, as the relative benchmark records were made (the three of the absolute calculation,
    #: the owner's decision of 2026-12-05, are not the relative one's)
    repeats: int = Field(default=1, ge=1)
    rest2: RbfeRest2Config = Field(default_factory=RbfeRest2Config)
    gcmc: RbfeGcmcConfig = Field(default_factory=RbfeGcmcConfig)
    terminal_flip: TerminalFlipConfig = Field(default_factory=TerminalFlipConfig)

    @model_validator(mode="after")
    def _no_water_moves(self):
        if self.relocation_mc.enabled:
            raise ValueError("sampling.relocation_mc is a move of the ABFE; a relative calculation does not have it "
                             "(it has sampling.gcmc)")
        if not isinstance(self.equilibration_ns, (int, float)):
            raise ValueError("sampling.equilibration_ns is one value for both legs")
        if self.record_every_window:
            raise ValueError("sampling.record_every_window is a record of the complex leg of the ABFE; a relative "
                             "calculation does not make it")
        if self.record_torsions:
            raise ValueError("sampling.record_torsions is a record of the legs of the ABFE; a relative calculation "
                             "does not make it")
        if self.record_whole_system_frames:
            raise ValueError("sampling.record_whole_system_frames is available only for ABFE restraint MD")
        if self.boosted_end_replicas:
            raise ValueError("sampling.boosted_end_replicas are replicas of the complex leg of the ABFE; a relative "
                             "calculation does not have them")
        return self

    def production_text(self) -> str:
        """The production per lambda window (ns) as a run says it: one length, or that of each leg."""
        if isinstance(self.production_ns, LegLengths):
            return f"{self.production('complex'):g} (complex leg) and {self.production('solvent'):g} (solvent leg)"
        return f"{float(self.production_ns):g}"


class RbfeAnalysis(AnalysisConfig):
    #: the Lennard-Jones of the ligand with its surroundings beyond the cutoff is not corrected (OpenFE's
    #: use_dispersion_correction: False for the hybrid; the NonbondedForce of the environment keeps its own)
    lrc: Literal["none"] = "none"


class RbfeOutput(OutputConfig):
    dir: Path = Path("runs/cufep_rbfe")


class RbfeConfig(CommonConfig):
    """The configuration of a relative calculation: the sections it shares with the ABFE
    (:class:`cufep.config.schema.CommonConfig`, ``sampling``, ``analysis`` and ``output`` with the defaults of a
    relative calculation) and its own."""

    system: RbfeSystem
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    mapping: MappingConfig = Field(default_factory=MappingConfig)
    alchemy: HybridAlchemyConfig = Field(default_factory=HybridAlchemyConfig)
    lambda_schedule: HybridLambdaSchedule = Field(default_factory=HybridLambdaSchedule)
    sampling: RbfeSampling = Field(default_factory=RbfeSampling)
    analysis: RbfeAnalysis = Field(default_factory=RbfeAnalysis)
    output: RbfeOutput = Field(default_factory=RbfeOutput)

    @property
    def implicit_gcmc_off(self):
        return not self.sampling.gcmc.model_fields_set and not self.sampling.gcmc.enabled

    @model_validator(mode="after")
    def _agree(self):
        edges = self.alchemy.septop_edges
        separated = self.alchemy.topology == "septop"
        # Omitted RBFE GCMC follows the selected water protocol. Never discard a
        # user's detailed GCMC settings, and do this before common_problems checks both movers.
        moves = self.sampling.gcmc
        default_moves = not (separated or edges or self.sampling.water_swap.enabled)
        if not moves.model_fields_set and moves.enabled != default_moves:
            # A caller can reuse a sampling model for a different topology. Detach
            # both levels without turning the derived value into an explicit input.
            sampling = self.sampling.model_copy()
            object.__setattr__(sampling, "gcmc", moves.model_copy())
            object.__setattr__(sampling.gcmc, "enabled", default_moves)
            object.__setattr__(self, "sampling", sampling)
        problems = common_problems(self)
        if self.alchemy.septop_restraints.selection == "interactions":
            problems += interaction_frame_problems(self.alchemy.septop_restraints.interactions,
                                                   self.dynamics.timestep_fs,
                                                   "alchemy.septop_restraints.interactions")
        if self.analysis.state_populations:
            if len(self.analysis.state_populations) < 2:
                problems.append("relative state_populations requires at least two compounds")
        if self.network.edges is not None:
            self.sampling.terminal_flip.check_edges(self.network.edges)
        if edges:
            if separated:
                problems.append("alchemy.septop_edges requires topology: hybrid")
            if len(set(map(frozenset, edges))) != len(edges) or any(a == b for a, b in edges):
                problems.append("alchemy.septop_edges requires distinct ligand pairs, once per edge")
            if self.network.edges is not None and not set(edges) <= set(self.network.edges):
                problems.append("alchemy.septop_edges must match the direction and selection of network.edges")
        if separated or edges:
            if self.sampling.gcmc.enabled or self.sampling.water_swap.enabled or self.sampling.gamd.enabled:
                problems.append("septop requires sampling.gcmc.enabled, sampling.water_swap.enabled and "
                                "sampling.gamd.enabled false")
            if any(n < 1 for n in self.alchemy.septop_multiplicity.values()):
                problems.append("alchemy.septop_multiplicity requires a positive integer per ligand")
        elif self.alchemy.septop_multiplicity:
            problems.append("alchemy.septop_multiplicity requires alchemy.topology: septop")
        if self.membrane.enabled and self.membrane.complex_leg != "bilayer":
            problems.append("membrane.complex_leg: water is a setting of the ABFE; a relative calculation runs the "
                            "complex leg in the bilayer")
        rest2 = self.sampling.rest2
        problems += initial_window_problems(self.lambda_schedule, gamd=self.sampling.gamd.enabled,
                                            rest2_scale=rest2.scale)
        if self.lambda_schedule.mode == "fixed" and self.lambda_schedule.file is None:
            for leg in ("complex", "solvent"):
                problems += self.sampling.gamd.window_problems(leg, [self.lambda_schedule.windows_of(leg)])
        schedule = self.lambda_schedule
        if schedule.start_configurations == "precalculation" and schedule.adaptive.start_configurations != "walk":
            # (review of 3367749: such windows were started by the walk whatever the precalculation was set to)
            problems.append("lambda_schedule.start_configurations: precalculation starts the windows as a "
                            "precalculation with lambda_schedule.adaptive.start_configurations: walk starts "
                            f"its first windows; with {schedule.adaptive.start_configurations} there is no such "
                            "start for given windows")
        problems += gcmc_problems(self)
        if rest2.region == "perturbed" and rest2.residues:
            problems.append("sampling.rest2.region: perturbed heats atoms of the ligand only, and "
                            f"sampling.rest2.residues names {len(rest2.residues)} residue(s) of the protein; "
                            "residues are added to the regions ligand and pocket")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def holds_solute(self, leg: str) -> bool:
        """The complex leg: the pose that was given, held through NVT and NPT (and through the equilibration of a
        new bilayer), without free MD, as OpenFE starts its relative legs from the minimised input pose; the
        equilibration of the replica exchange follows."""
        return leg == "complex"


#: the settings of a relative configuration that name input files: a relative one is relative to the file it is
#: written in (:func:`cufep.config.schema.absolute_input_paths`)
INPUT_PATHS = (("system", "protein"), ("system", "ligands"), ("system", "experiment"), ("system", "cofactors"),
               ("analysis", "compound_experiment"),
               ("forcefield", "residue_templates"), ("lambda_schedule", "file"), ("output", "reuse_solvent_from"))


def load_rbfe_config(path: str | Path) -> RbfeConfig:
    """Read a YAML; relative paths of the system are relative to the file."""
    from cufep.config.schema import absolute_input_paths, config_yaml

    path = Path(path)
    data = config_yaml(path)
    return RbfeConfig.model_validate(absolute_input_paths(data, INPUT_PATHS, path.resolve().parent))
