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

import yaml
from pydantic import Field, field_validator, model_validator

from cufep.config.schema import (
    AnalysisConfig,
    CommonConfig,
    GcmcConfig,
    LegLengths,
    OutputConfig,
    PrecalculationLengths,
    Rest2Config,
    SamplingConfig,
    _of_leg,
    _Section,
    common_problems,
    gcmc_problems,
)


class RbfeSystem(_Section):
    protein: Path
    #: every ligand of the network, each with its pose in the pocket, all in one frame (an SDF)
    ligands: Path
    #: the ligands of the run, by name (default: every record of the SDF)
    ligand_names: list[str] | None = None
    #: experimental binding free energies (kcal/mol): a CSV with the columns ``ligand`` and ``dg``; without it
    #: the tags ``r_exp_dg`` or ``exp_dg`` of the SDF records
    experiment: Path | None = None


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


class HybridAlchemyConfig(_Section):
    charge_change: Literal["none", "water_to_ion"] = "none"
    ion_min_distance_nm: float = Field(default=0.8, gt=0, allow_inf_nan=False)
    same_charge_balance: Literal["none", "solvent_ions", "mapped_core"] = "none"
    lambda_path: Literal["openfe", "grandfep"] = "openfe"
    #: Apply the homogeneous ligand-environment correction in the Hamiltonian, including MC and NPT.
    ligand_lj_lrc: bool = False
    #: alpha of the soft-core Lennard-Jones of Gapsys et al. 2012 (OpenFE's softcore_alpha)
    softcore_alpha: float = Field(default=0.85, gt=0.0, le=1.0)
    #: the bonded terms between the atoms that are dummies at an end and the physical atoms. separated (the default;
    #: the owner's decision of 2026-11-30): at the junctions the rule treats, those that would make the dummies'
    #: contribution depend on physical coordinates go to zero towards that end (Fleck, Wieder and Boresch 2021;
    #: cufep.rbfe.junctions). all: every term is kept (OpenFE's hybrid topology; the default until 2026-11-30)
    dummy_bonded_terms: Literal["all", "separated"] = "separated"


DEFAULT_RBFE_WINDOWS = 12
BAR_PLACEMENTS = ("bar", "als_then_bar")


class BarOptions(_Section):
    """Bounds on one redistribution in stage lambda and as a fraction of the adjacent interval."""

    ratio_threshold: float = Field(default=1.4, ge=1.0, strict=True, allow_inf_nan=False)
    damping: float = Field(default=0.8, gt=0, le=1, strict=True)
    max_shift: float = Field(default=0.08, gt=0, lt=1, strict=True)
    max_relative_shift: float = Field(default=0.8, gt=0, lt=1, strict=True)


class HybridAdaptiveConfig(_Section):
    """Adaptive lambda scheduling for relative transformations (Midgley et al. 2025).

    By default each leg starts from up to 12 windows and adapts independently (docs/rbfe.md).
    """

    placement: Literal["overlap", "bar", "als_then_bar"] = "overlap"
    bar_iterations: int = Field(default=5, ge=1, strict=True)
    bar_exchange_ps: float = Field(default=0.8, gt=0.0, allow_inf_nan=False)
    bar_window_ps: float | PrecalculationLengths = 1000.0
    bar_options: BarOptions = Field(default_factory=BarOptions)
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

    @property
    def uses_als(self) -> bool:
        return self.placement in ("overlap", "als_then_bar")

    @property
    def uses_bar(self) -> bool:
        return self.placement in BAR_PLACEMENTS

    @model_validator(mode="after")
    def _fit_default_start_to_limits(self):
        if not self.uses_bar and (self.bar_iterations != 5 or self.bar_options != BarOptions()
                                  or self.bar_exchange_ps != 0.8 or self.bar_window_ps != 1000.0):
            raise ValueError("BAR options require lambda_schedule.adaptive.placement: bar or als_then_bar")
        if "initial_windows" not in self.model_fields_set:
            # Direct BAR has no candidate grid. A preceding ALS pass still needs one.
            limit = min(DEFAULT_RBFE_WINDOWS, self.max_windows)
            self.__dict__["initial_windows"] = min(limit, self.candidates) if self.uses_als else limit
        if self.uses_bar:
            for leg in ("solvent", "complex"):
                length = self.bar_window(leg)
                if not math.isfinite(length) or length <= 0:
                    raise ValueError(f"bar_window_ps must be positive and finite for the {leg} leg")
        return self

    def bar_window(self, leg: str) -> float:
        return float(_of_leg(self.bar_window_ps, leg))

    def bar_steps(self, leg: str, timestep_fs: float, *, barostat_frequency: int | None = None) -> tuple[int, int]:
        """Count complete exchanges and MD steps. Never shorten or extend a requested BAR round."""
        if not math.isfinite(timestep_fs) or timestep_fs <= 0:
            raise ValueError("BAR requires a positive finite timestep_fs")
        exchanges = self.bar_window(leg) / self.bar_exchange_ps
        if (not math.isfinite(exchanges) or round(exchanges) < 2
                or not math.isclose(exchanges, round(exchanges), rel_tol=0., abs_tol=1e-9)):
            raise ValueError(f"bar_window_ps for {leg} must be an integer multiple of bar_exchange_ps "
                             "with at least two exchanges")
        steps = 1000. * self.bar_exchange_ps / timestep_fs
        if (not math.isfinite(steps) or round(steps) < 1
                or not math.isclose(steps, round(steps), rel_tol=0., abs_tol=1e-9)):
            raise ValueError(f"bar_exchange_ps must span a whole number of MD steps at {timestep_fs:g} fs")
        if barostat_frequency is not None:
            from cufep.steps import barostat_segment_problem

            problem = barostat_segment_problem(round(steps), barostat_frequency,
                                               "lambda_schedule.adaptive.bar_exchange_ps")
            if problem:
                raise ValueError(problem)
        return round(exchanges), round(steps)

    def bar_initial_lambda(self) -> list[float]:
        """The first continuous BAR schedule, with no rounding to ALS candidates."""
        values = self.initial_windows
        n = values if isinstance(values, int) else len(values)
        if n < 2 or n > self.max_windows:
            raise ValueError(f"initial_windows must have at least two windows and at most max_windows "
                             f"({self.max_windows}), got {n}")
        if isinstance(values, int):
            return [i / (n - 1) for i in range(n)]
        if values[0] != 0 or values[-1] != 1 or not all(x < y for x, y in zip(values, values[1:])):
            raise ValueError("initial_windows must increase strictly from 0 to 1")
        return list(values)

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
    #: adaptive: adaptive lambda scheduling; fixed: the windows below
    mode: Literal["adaptive", "fixed"] = "adaptive"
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
        if self.mode != "adaptive":
            return []
        return ["complex", "solvent"] if self.adaptive.legs == "each" else ["solvent"]

    def window_md_legs(self) -> list[str]:
        """The legs whose windows get the MD of a window of the precalculation (``adaptive.equilibration_ps`` and
        ``adaptive.window_ps``): those that run one, and with ``start_configurations: precalculation`` every
        leg, whose given windows (fixed mode, the windows the complex leg takes from the solvent leg, windows a leg
        keeps) start with that MD."""
        if self.start_configurations == "precalculation":
            return ["complex", "solvent"]
        return self.precalculated_legs() if self.adaptive.uses_als else []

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


def initial_window_problems(schedule: HybridLambdaSchedule, gamd: bool = False, rest2_scale: float = 1.0,
                            rest2_schedule: str = "lambda_linear") -> list[str]:
    """REST2 and GaMD need an interior window on the single morph stage of each leg, including the first
    placement of an adaptive schedule. Why adaptive lambda scheduling could not start from
    ``initial_windows`` (review of PR #17: nine windows to
    start with and ``max_windows: 2`` were accepted, and the precalculation ran nine): the windows must be
    candidates for overlap placement, and no more than ``max_windows``. The rule of the ABFE
    (:func:`cufep.config.schema.initial_window_problems`)."""
    from cufep.alchemy.candidates import initial_window_indices
    from cufep.engine.protocol import rest2_scale_along_leg

    def heated(values):
        if rest2_schedule != "lambda_linear":
            # The middle window(s) reach the peak independently of their lambda values.
            return any(True for _ in values)
        # A point so close to an endpoint that the scale rounds to 1 does not heat the replica.
        return any(rest2_scale_along_leg(["morph"], "morph", x, rest2_scale) > 1 for x in values)

    if schedule.mode != "adaptive":
        problems = []
        if schedule.adaptive.uses_bar:
            problems.append(f"lambda_schedule.adaptive.placement: {schedule.adaptive.placement} "
                            "needs lambda_schedule.mode: adaptive")
        for leg in ("complex", "solvent"):
            windows = schedule.windows_of(leg)
            n = windows if isinstance(windows, int) else len(windows)
            if gamd and n < 3:
                problems.append(f"sampling.gamd.enabled needs an intermediate window in the {leg} leg. "
                                "lambda_schedule.windows gives only the two ends, where the boost is zero")
            if rest2_scale > 1 and (n < 3 or isinstance(windows, list) and not heated(windows[1:-1])):
                problems.append(f"REST2 needs an intermediate window with scale above 1 in the {leg} leg. "
                                "Give lambda_schedule.windows at least 3 windows including both endpoints")
        return problems
    a = schedule.adaptive
    if not a.uses_als:
        try:
            values = a.bar_initial_lambda()
        except ValueError as exc:
            return [f"lambda_schedule.adaptive.{exc}"]
    else:
        try:
            indices = initial_window_indices(a.initial_windows, a.candidates)
        except ValueError as exc:
            return [f"lambda_schedule.adaptive.initial_windows: {exc} (lambda_schedule.adaptive.candidates = "
                    f"{a.candidates})"]
        values = [i / (a.candidates - 1) for i in indices]
    n = len(values)
    if n > a.max_windows:
        return [f"lambda_schedule.adaptive.initial_windows gives {n} lambda windows to start with, more than "
                f"lambda_schedule.adaptive.max_windows = {a.max_windows}"]
    if gamd and n < 3:
        return ["sampling.gamd.enabled needs an intermediate window in lambda_schedule.adaptive.initial_windows. "
                "The boost is zero at both ends"]
    if rest2_scale > 1 and not heated(values[1:-1]):
        return ["REST2 needs an intermediate window with scale above 1 in lambda_schedule.adaptive.initial_windows. "
                "Use at least 3 windows and set max_windows to at least 3"]
    return []


class GcmcNcmcConfig(_Section):
    """GrandFEP GCNCMC. Presence of this section enables the protocol."""

    ligand_atom: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda v: v is None)
    radius_nm: float = Field(default=0.85, gt=0.0, allow_inf_nan=False)


class WaterSwapConfig(GcmcNcmcConfig):
    enabled: bool = False


def disabled_ncmc(settings) -> bool:
    """The explicit off switch is equivalent to null, with no ignored protocol options."""
    return isinstance(settings, dict) and len(settings) == 1 and settings.get("enabled") is False


class RbfeGcmcConfig(GcmcConfig):
    """Grand canonical moves in the complex leg. The ordinary RBFE default is on, even
    with partial settings. RbfeConfig resolves the water_to_ion default for the whole map."""

    enabled: bool = True
    ncmc: GcmcNcmcConfig | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="before")
    @classmethod
    def _single_trial(cls, data):
        if isinstance(data, dict) and data.get("ncmc") is not None:
            settings = data["ncmc"]
            if disabled_ncmc(settings):
                return {**data, "ncmc": None}
            if isinstance(settings, dict) and settings.get("enabled") is True:
                data = {**data, "ncmc": {k: v for k, v in settings.items() if k != "enabled"}}
            return {"attempts": 1, "batch_size": 1, "interval_ps": 25.6, **data}
        return data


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


class RbfeRest2Config(Rest2Config):
    """REST2 of a relative calculation: the settings of the ABFE, with a third region, which is its default.

    ``region: perturbed`` (the default; the owner's decision of 2026-11-30) heats, in both legs, only the atoms of
    the hybrid ligand that the transformation changes (:func:`cufep.rbfe.hybrid.perturbed_atoms`) and no residue of
    the protein; ``ligand`` and ``pocket`` heat the whole hybrid ligand, ``pocket`` (the default of the ABFE, and
    of a relative run until 2026-11-30) also the residues around it in the complex leg."""

    region: Literal["ligand", "pocket", "perturbed"] = "perturbed"
    schedule: Literal["lambda_linear", "index_square_h", "index_linear_h"] = "lambda_linear"
    boundary_torsions: bool = False

    @field_validator("scale")
    @classmethod
    def _finite_scale(cls, value):
        if not math.isfinite(value):
            raise ValueError("the REST2 scale must be finite")
        return value


class RbfeSampling(SamplingConfig):
    #: All windows, all atoms (independent of the sparse state-0 solute frames).
    trajectory_interval_ps: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    #: per lambda window, used for the estimate: 5 ns, the default of OpenFE's relative protocol; one number or
    #: {complex: ..., solvent: ...}
    production_ns: float | LegLengths = 5.0
    #: one calculation per edge, as the relative benchmark records were made (the three of the absolute calculation,
    #: the owner's decision of 2026-12-05, are not the relative one's)
    repeats: int = Field(default=1, ge=1)
    rest2: RbfeRest2Config = Field(default_factory=RbfeRest2Config)
    gcmc: RbfeGcmcConfig = Field(default_factory=RbfeGcmcConfig)
    water_swap: WaterSwapConfig = Field(default_factory=WaterSwapConfig, exclude_if=lambda v: v == WaterSwapConfig())
    terminal_flip: TerminalFlipConfig = Field(default_factory=TerminalFlipConfig)

    @property
    def water_switch(self) -> GcmcNcmcConfig | None:
        """The one active switching protocol of the complex leg, if any."""
        return self.water_swap if self.water_swap.enabled else self.gcmc.ncmc

    @model_validator(mode="after")
    def _relative_sampling(self):
        if self.water_swap.enabled and "gcmc" not in self.model_fields_set:
            self.gcmc.enabled = False
        if self.water_swap.enabled and self.gcmc.enabled:
            raise ValueError("sampling.water_swap requires sampling.gcmc.enabled: false")
        if self.gcmc.ncmc is not None and (
                self.gcmc.interval_ps != 25.6 or self.gcmc.ghost_waters != "auto" or self.gcmc.radius_margin_nm != 0.3):
            raise ValueError("grandfep gcmc requires interval_ps: 25.6, automatic ghosts and no radius margin override")
        if self.gcmc.ncmc is not None and (not self.gcmc.enabled or self.gcmc.attempts != 1
                                           or self.gcmc.batch_size != 1 or not math.isfinite(self.gcmc.interval_ps)):
            raise ValueError("sampling.gcmc.ncmc requires enabled, one attempt, batch_size: 1 and a finite interval")
        if self.trajectory_interval_ps is not None:
            steps = self.trajectory_interval_ps / self.time_per_iteration_ps
            if not math.isfinite(steps) or round(steps) < 1 or not math.isclose(steps, round(steps), rel_tol=1e-12):
                raise ValueError("sampling.trajectory_interval_ps must be a positive multiple of "
                                 "sampling.time_per_iteration_ps")
        if self.relocation_mc.enabled:
            raise ValueError("sampling.relocation_mc is a move of the ABFE; a relative calculation does not have it "
                             "(it has sampling.gcmc)")
        if not isinstance(self.equilibration_ns, (int, float)):
            raise ValueError("sampling.equilibration_ns is one value for both legs")
        if self.water_switch is not None:
            from cufep.sampling.grandfep_clock import SLOT_STEPS

            eq_steps = 1e6 * self.equilibration("complex") / 4
            if not math.isfinite(eq_steps) or not math.isclose(eq_steps, round(eq_steps), rel_tol=1e-12) or (
                    round(eq_steps) % SLOT_STEPS):
                raise ValueError("GrandFEP equilibration must end on a 200-step (0.8 ps) slot boundary")
            step_count = self.time_per_iteration_ps * 1000 / 4
            if not math.isfinite(step_count) or not math.isclose(step_count, round(step_count), rel_tol=1e-12):
                raise ValueError("GrandFEP sampling.time_per_iteration_ps must be an integer number of MD steps")
            if self.exchange != "hrex":
                raise ValueError("grandfep requires sampling.exchange: hrex")
            for length in (self.equilibration("complex"), self.production("complex")):
                rows = 1000 * length / self.time_per_iteration_ps
                if not math.isfinite(rows) or not math.isclose(rows, round(rows), rel_tol=1e-12):
                    raise ValueError("grandfep complex lengths must be multiples of sampling.time_per_iteration_ps")
        if self.record_every_window:
            raise ValueError("sampling.record_every_window is a record of the complex leg of the ABFE; a relative "
                             "calculation does not make it")
        if self.record_torsions:
            raise ValueError("sampling.record_torsions is a record of the legs of the ABFE; a relative calculation "
                             "does not make it")
        if self.record_whole_system_frames:
            raise ValueError("sampling.record_whole_system_frames is a record of the MD for the restraint of the ABFE; "
                             "a relative calculation does not make that MD")
        if self.boosted_end_replicas:
            raise ValueError("sampling.boosted_end_replicas are replicas of the complex leg of the ABFE; a relative "
                             "calculation does not have them")
        return self

    def production_text(self) -> str:
        """The production per lambda window (ns) as a run says it: one length, or that of each leg."""
        if isinstance(self.production_ns, LegLengths):
            return f"{self.production('complex'):g} (complex leg) and {self.production('solvent'):g} (solvent leg)"
        return f"{float(self.production_ns):g}"


#: Methods a stored RBFE result can report. Older releases may omit the method.
RBFE_LRC_METHODS = ("none", "hamiltonian")


class RbfeAnalysis(AnalysisConfig):
    #: The optional ligand LJ correction is part of the Hamiltonian (alchemy.ligand_lj_lrc).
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

    @model_validator(mode="after")
    def _agree(self):
        # Use one ensemble for the whole network, including neutral edges selected
        # from a charge-changing map. A GCNCMC section is itself an explicit opt-in.
        # Keep inferred values out of model_fields_set until the settings are saved.
        gcmc = self.sampling.gcmc
        enabled = self.alchemy.charge_change != "water_to_ion" or gcmc.ncmc is not None
        if "enabled" not in gcmc.model_fields_set and enabled != gcmc.enabled:
            # A caller can reuse the same sampling instance for another network.
            self.__dict__["sampling"] = self.sampling.model_copy(deep=True)
            self.sampling.gcmc.__dict__["enabled"] = enabled
        problems = common_problems(self)
        if self.membrane.enabled and self.membrane.complex_leg != "bilayer":
            problems.append("membrane.complex_leg: water is a setting of the ABFE; a relative calculation runs the "
                            "complex leg in the bilayer")
        rest2 = self.sampling.rest2
        if rest2.boundary_torsions and rest2.scale <= 1:
            problems.append("sampling.rest2.boundary_torsions requires sampling.rest2.scale > 1")
        if rest2.boundary_torsions and rest2.region == "ligand" and not rest2.residues:
            problems.append("sampling.rest2.boundary_torsions requires residues for region: ligand. "
                            "The whole ligand has no covalent boundary with the environment")
        if rest2.schedule != "lambda_linear" and rest2.scale <= 1:
            problems.append("an index-based sampling.rest2.schedule requires sampling.rest2.scale > 1")
        problems += initial_window_problems(self.lambda_schedule, gamd=self.sampling.gamd.enabled,
                                            rest2_scale=rest2.scale, rest2_schedule=rest2.schedule)
        if self.lambda_schedule.mode == "fixed":
            for leg in ("complex", "solvent"):
                windows = self.lambda_schedule.windows_of(leg)
                independent = self.alchemy.lambda_path != "openfe" or rest2.schedule != "lambda_linear"
                if independent and isinstance(windows, list):
                    if windows[0] != 0 or windows[-1] != 1 or not all(map(math.isfinite, windows)):
                        problems.append(f"{leg} needs finite lambda windows with exact endpoints 0 and 1")
                problems += self.sampling.gamd.window_problems(leg, [windows])
        schedule = self.lambda_schedule
        if schedule.adaptive.uses_bar:
            # BAR uses NPT even for a leg with fixed-volume grand canonical production.
            try:
                for leg in ("complex", "solvent"):
                    schedule.adaptive.bar_steps(leg, self.dynamics.timestep_fs,
                                                barostat_frequency=self.dynamics.barostat_frequency)
            except ValueError as exc:
                problems.append(str(exc))
        if schedule.start_configurations == "precalculation" and schedule.adaptive.start_configurations != "walk":
            # (review of 3367749: such windows were started by the walk whatever the precalculation was set to)
            problems.append("lambda_schedule.start_configurations: precalculation starts the windows as a "
                            "precalculation with lambda_schedule.adaptive.start_configurations: walk starts "
                            f"its first windows; with {schedule.adaptive.start_configurations} there is no such "
                            "start for given windows")
        problems += gcmc_problems(self)
        switch = self.sampling.water_switch
        if switch is not None:
            from cufep.sampling.grandfep_clock import SLOT_STEPS
            from cufep.steps import HMR_THRESHOLD_AMU, barostat_segment_problem

            if self.sampling.water_swap.enabled:
                steps = round(self.sampling.time_per_iteration_ps * 1000 / 4)
                problem = barostat_segment_problem(math.gcd(steps, SLOT_STEPS), self.dynamics.barostat_frequency,
                                                   "the shortest MD segment between exchanges and samples")
                if problem:
                    problems.append(problem)

            if self.forcefield.water != "amber14/tip3p.xml":
                problems.append("sampling.water_swap and sampling.gcmc.ncmc support amber14/tip3p.xml only")
            if self.dynamics.timestep_fs != 4 or self.sampling.gamd.enabled:
                problems.append("sampling.water_swap and sampling.gcmc.ncmc require 4 fs without GaMD")
            if self.dynamics.constraints != "hbonds" or not self.dynamics.hmr_mass_amu > HMR_THRESHOLD_AMU:
                problems.append("4 fs water switching requires dynamics.constraints: hbonds and hydrogen "
                                f"mass repartitioning (dynamics.hmr_mass_amu > {HMR_THRESHOLD_AMU:g})")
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
INPUT_PATHS = (("system", "protein"), ("system", "ligands"), ("system", "experiment"))


def load_rbfe_config(path: str | Path) -> RbfeConfig:
    """Read a YAML; relative paths of the system are relative to the file."""
    from cufep.config.schema import absolute_input_paths

    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    return RbfeConfig.model_validate(absolute_input_paths(data, INPUT_PATHS, path.resolve().parent))
