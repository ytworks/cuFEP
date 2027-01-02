"""Continuous GrandFEP BAR placement with all-water NPT replica exchange."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cufep.alchemy.bar_placement import optimize_bar_schedule
from cufep.alchemy.schedule import Schedule
from cufep.engine.leg import LegRun, pre_equilibrated, start_of_the_process
from cufep.rbfe.states import hybrid_states_from_lambdas
from cufep.sampling.hrex import FAILURES_DIR
from cufep.sampling.worker import BAR_STREAM, LEG_PROCESS_WORKER, LegSpec, stream_seed
from cufep.steps import md_steps, precalculation_steps
from cufep.workflow import (
    WorkflowError,
    equil_made_with,
    equil_notes,
    fatal_gpu_error_record,
    recovery_time_step,
    sample_leg,
)


def bar_settings(cfg, leg):
    """Settings of the source leg, also used to check an inherited schedule on restart."""
    a = cfg.lambda_schedule.adaptive
    origin = "solvent" if a.legs == "solvent" else leg
    p = {"method": "bar", "bar_iterations": a.bar_iterations, "bar_options": a.bar_options.model_dump(),
         "bar_source_leg": origin, "bar_window_ps": a.bar_window(origin), "bar_exchange_ps": a.bar_exchange_ps,
         "lambda_path": cfg.alchemy.lambda_path, "rest2_schedule": cfg.sampling.rest2.schedule}
    if a.placement == "als_then_bar":
        p["placement"] = a.placement  # The first continuous windows are determined by the ALS measurements.
    else:
        p["initial_lambda"] = {"morph": a.bar_initial_lambda()}
    return p


def als_history_matches(cfg, p, *, inherited=False):
    """Replay the morph decisions, including redistribution of old candidates and the stopping rule."""
    from cufep.alchemy.candidates import initial_window_indices
    from cufep.alchemy.gamd_schedule import als_calibration_matches
    from cufep.alchemy.schedule import als_decision

    a, leg = cfg.lambda_schedule.adaptive, p["bar_source_leg"]
    if a.placement != "als_then_bar":
        return "placement" not in p and "als" not in p
    als = p.get("als")
    if not isinstance(als, dict):
        return False
    dt = als.get("timestep_fs")
    if type(dt) not in (float, int) or not 0 < dt <= cfg.dynamics.timestep_fs:
        return False
    top = a.candidates - 1
    indices = initial_window_indices(a.initial_windows, a.candidates)
    equil, samples, steps = precalculation_steps(a.window(leg), a.equilibration(leg), a.sample_interval_ps, dt)
    expected = {"method": "adaptive lambda scheduling", "candidates": a.candidates, "max_windows": a.max_windows,
                "overlap_threshold": a.overlap_threshold, "overlap_matrix": a.overlap_matrix,
                "window_ps": a.window(leg), "equilibration_ps": a.equilibration(leg),
                "sample_interval_ps": a.sample_interval_ps, "start_configurations": a.start_configurations,
                "window_ps_integrated": samples * steps * dt / 1000., "equilibration_ps_integrated": equil * dt / 1000.,
                "initial_windows": {"morph": len(indices)},
                "initial_lambda": {"morph": [round(i / top, 6) for i in indices]}}
    if (any(als.get(key) != value for key, value in expected.items())
            or als.get("walk_ps") != (a.walk_ps if a.start_configurations == "walk" else None)
            or als.get("lambda_path", "openfe") != p["lambda_path"]
            or als.get("rest2_schedule", "lambda_linear") != p["rest2_schedule"]):
        return False
    records = als.get("iterations")
    if not isinstance(records, list) or not 1 <= len(records) <= a.max_windows - len(indices) + 1:
        return False
    indexed = p["rest2_schedule"] != "lambda_linear" and cfg.sampling.rest2.scale > 1
    seen, simulated = set(), 0
    for iteration, record in enumerate(records, 1):
        if not isinstance(record, dict) or record.get("iteration") != iteration or record.get("stage") != "morph":
            return False
        raw = record.get("decision_overlap")
        # NaN marks a deficient pair. Infinities and impossible probabilities cannot be measurements.
        upper = 0.5 if a.overlap_matrix == "pair" else 1.
        if (not isinstance(raw, list) or len(raw) != len(indices) - 1
                or any(type(x) not in (float, int) or x < 0 or x > upper + 1e-10 for x in raw)):
            return False
        key = "pair_overlap" if a.overlap_matrix == "pair" else "superdiagonal"
        if not np.array_equal(record.get(key), [round(x, 4) for x in raw], equal_nan=True):
            return False
        simulated += len(indices) if indexed else len(set(indices) - seen)
        seen.update(indices)
        new, decision = als_decision(indices, raw, a.overlap_threshold, a.max_windows - len(indices), top)
        if any(record.get(key) != value for key, value in decision.items()):
            return False
        if new is None:
            final = {"morph": [i / top for i in indices]}
            return (iteration == len(records) and "section" not in record and "new_lambda" not in record
                    and als.get("windows_simulated") == simulated
                    and als.get("final_lambda") == final == p.get("initial_lambda")
                    and als_calibration_matches(p, cfg.sampling.gamd, inherited=inherited))
        indices = new
    return False


def _schedule(windows, scale, provenance):
    states = hybrid_states_from_lambdas(windows, scale, lambda_path=provenance["lambda_path"],
                                         rest2_schedule=provenance["rest2_schedule"])
    return Schedule(stages=["morph"], states=states, stage_of_state=[0] * len(states), stage_lambda=list(windows),
                    mode="adaptive", rest2_scale=scale, provenance=provenance)


def _all_water_config(cfg):
    wet = cfg.model_copy(deep=True)
    wet.sampling.gcmc.enabled = False
    return wet


def _wet_record(leg_dir):
    return fatal_gpu_error_record(leg_dir / "bar_npt.npz")


def _bar_steps(cfg, leg, timestep_fs):
    try:
        return cfg.lambda_schedule.adaptive.bar_steps(leg, timestep_fs,
                                                      barostat_frequency=cfg.dynamics.barostat_frequency)
    except ValueError as exc:
        raise WorkflowError(f"BAR placement of the {leg} leg: {exc}") from exc


def check_bar_step(cfg, leg, leg_dir, timestep_fs, seed, in_membrane, has_ghosts):
    """Check both the step inherited from production and any independent recovery of wet NPT."""
    _bar_steps(cfg, leg, timestep_fs)
    record = _wet_record(leg_dir)
    if has_ghosts and record.exists():
        made = equil_made_with(_all_water_config(cfg), leg, in_membrane, seed)
        _bar_steps(cfg, leg, recovery_time_step(record, made, timestep_fs))


def _all_water_start(run, built, start, timestep_fs, has_ghosts):
    """Never re-enable overlapping ghosts in a fixed-cell production configuration.

    Only conventional GCMC has already disabled water interactions at pre-equilibration.
    Rebuild that leg from the prepared ends and run the ordinary pre-equilibration separately.
    All other legs already have a fully interacting pre-equilibrated system.
    """
    if not has_ghosts:
        return run.cfg, built, start, timestep_fs
    from cufep.rbfe.leg import build_leg

    cfg = _all_water_config(run.cfg)
    wet = build_leg(cfg, built.edge_dir, run.job.leg, run.log)
    run.log("BAR: pre-equilibrating the NPT system with all water molecules active")
    with TemporaryDirectory(dir=run.leg_dir, prefix=".bar-npt-") as tmp:
        # Placement already times this entire preparation. The wet system has
        # its own timings and recovery record but inherits the leg's MD step.
        wet_run = LegRun(run.job, cfg, Path(tmp), run.log, run.seed)
        eq, _ = pre_equilibrated(wet_run, wet.prep, wet.hybrid.system, wet.barostat, wet.membrane_info,
                                 timestep_fs=timestep_fs, recovery_record=_wet_record(run.leg_dir))
        with eq:
            start = tuple(np.asarray(eq[name]) for name in ("positions", "box", "velocities"))
            timestep_fs = min(timestep_fs, float(eq["timestep_fs"]))
            # Keep fallback and recovery notes after the temporary equil.npz goes away.
            run.notes.extend(f"BAR wet preparation: {note}" for note in equil_notes(eq))
    return cfg, wet, start, timestep_fs


def bar_windows(run, built, backend, start, timestep_fs, *, has_ghosts, als_schedule=None):
    """Optimize windows. Only their schedule is transferred to production."""
    from cufep.mps import thread_percentage
    from cufep.rbfe.leg import START_MD_PS, hybrid_leg_spec, relaxed_starts

    job = run.job
    p = bar_settings(run.cfg, job.leg)
    if p.get("placement") == "als_then_bar":
        if als_schedule is None:
            raise WorkflowError("ALS followed by BAR requires the completed ALS schedule")
        first = list(als_schedule.stage_lambda)
        p["initial_lambda"] = {"morph": first}
        p["als"] = {**als_schedule.provenance, "final_lambda": {"morph": list(first)},
                    "max_windows": run.cfg.lambda_schedule.adaptive.max_windows, "timestep_fs": float(timestep_fs)}
        if not als_history_matches(run.cfg, p):
            raise WorkflowError("The ALS measurements do not reproduce the initial BAR windows")
    elif als_schedule is not None:
        raise WorkflowError("An ALS schedule can only seed BAR with placement: als_then_bar")
    check_bar_step(run.cfg, job.leg, run.leg_dir, timestep_fs, run.seed,
                   job.leg == "complex" and run.cfg.membrane.enabled, has_ghosts)
    cfg, wet, start, dt = _all_water_start(run, built, start, timestep_fs, has_ghosts)
    run = replace(run, cfg=cfg)
    samples, steps = _bar_steps(cfg, job.leg, dt)
    scale = max(1., cfg.sampling.rest2.scale)
    first = p["initial_lambda"]["morph"]
    initial = _schedule(first, scale, p)
    spec = hybrid_leg_spec(cfg, wet, None, job.leg, job.tag, [s.to_dict() for s in initial.states],
                           backend, dt, steps, preparing_windows=True,
                           mps_thread_percentage=thread_percentage(job.oversubscription))
    spec = replace(spec, exchange="hrex", flip=None, relocation=None)
    # Keep the initial relaxation stream separate from BAR rounds and production starts.
    seed = stream_seed(run.seed, start_of_the_process(job), LEG_PROCESS_WORKER, BAR_STREAM)
    configs = relaxed_starts(replace(run, seed=seed), replace(spec, seed=seed), initial, start, wet.hybrid.system)

    def sample(iteration, windows, current):
        schedule = _schedule(windows, scale, p)
        this_round = replace(spec, bar_precalculation=True, states=[s.to_dict() for s in schedule.states])
        if this_round.charge_totals:
            from cufep.rbfe.charge import hybrid_totals

            this_round.charge_totals = hybrid_totals(wet.hybrid.system, schedule.states, spec.settings["charge"])
        run.log(f"BAR round {iteration + 1}/{p['bar_iterations']}: NPT, {samples} exchanges "
                f"every {steps * dt / 1000:g} ps, lambda {windows}")
        return sample_bar_round(run, this_round, current, iteration, samples, steps)

    final, status, history = optimize_bar_schedule(first, configs, sample, temperature_K=spec.temperature_K,
                                                   bar_iterations=p["bar_iterations"], **p["bar_options"])
    run.log(f"BAR: {status} after {len(history)} round(s), last measured max/mean uncertainty "
            f"{history[-1]['max_over_mean']:.3f}, final lambda {final}")
    p.update(status=status, bar_history=history, initial_windows={"morph": len(first)},
             windows_simulated=len(first) * len(history), window_ps_integrated=samples * steps * dt / 1000.,
             equilibration_ps_integrated=0., bar_start_ps=md_steps(START_MD_PS, dt) * dt / 1000.,
             bar_start_backend=spec.backend, bar_timestep_fs=dt)
    schedule = _schedule(final, scale, p)
    if als_schedule is not None:
        schedule.notes.extend(als_schedule.notes)
    return schedule


def sample_bar_round(run, spec: LegSpec, configs: list, iteration: int, n_samples: int,
                     steps_per_sample: int) -> tuple[np.ndarray, list]:
    """Return U/kT [sampling window, time, evaluated window] and final (x, box, v) by window.

    GrandFEP sampler/base.py logs the energies in window order before each exchange,
    then writes its restart files by the window assignment after the last exchange.
    Each placement runs all windows afresh. Only the final configurations carry over.
    """
    if len(configs) != spec.n_states or any(len(c) != 3 for c in configs):
        raise WorkflowError("Each BAR window needs a fully interacting NPT start (positions, box, velocities)")
    if n_samples < 1 or steps_per_sample < 1:
        raise WorkflowError("BAR placement requires at least one MD step and one sample per window")
    seed = stream_seed(run.seed, start_of_the_process(run.job), iteration, BAR_STREAM)
    spec = replace(spec, name=f"{spec.name} BAR {iteration}", seed=seed, steps_per_iteration=steps_per_sample,
                   bar_precalculation=True, exchange="hrex", flip=None, trajectory=None)
    starts = tuple(np.stack(column) for column in zip(*configs, strict=True))
    # Use the leg's ordinary scheduler, worker pool and error handling. Keep the samples
    # and checkpoints separate from production. The leg times placement as a whole.
    with TemporaryDirectory(dir=run.leg_dir, prefix=".bar-") as tmp:
        hrex = Path(tmp) / "hrex"
        samples = sample_leg(spec, hrex, run.job, starts, 0, n_samples, run.cfg, run.log, {},
                             lambda *_: None, ckpt_stride=0, failures_dir=run.leg_dir / FAILURES_DIR)
        with np.load(hrex / "checkpoint.npz") as final:
            order = np.argsort(final["state_of_replica"])
            end = [final[name][order] for name in ("positions", "boxes", "velocities")]
    # The stored assignment is the state that sampled each replica, before mixing.
    replicas = np.argsort(samples["states"], axis=1)
    energies = samples["u"][np.arange(n_samples)[:, None], replicas]
    return energies.swapaxes(0, 1), list(zip(*end, strict=True))
