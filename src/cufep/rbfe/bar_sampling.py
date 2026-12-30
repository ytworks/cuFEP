"""Continuous GrandFEP BAR placement with all-water NPT replica exchange."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cufep.alchemy.bar_placement import optimize_bar_schedule
from cufep.alchemy.schedule import Schedule
from cufep.engine.leg import LegRun, pre_equilibrated, start_of_the_process, starts_from
from cufep.rbfe.states import hybrid_states_from_lambdas
from cufep.sampling.hrex import FAILURES_DIR
from cufep.sampling.worker import BAR_STREAM, LEG_PROCESS_WORKER, LegSpec, stream_seed
from cufep.steps import md_steps
from cufep.workflow import (
    WorkflowError,
    _precision,
    equil_made_with,
    fatal_gpu_error_record,
    recovery_time_step,
    sample_leg,
)


def bar_settings(cfg, leg):
    """Settings of the source leg, also used to check an inherited schedule on restart."""
    a = cfg.lambda_schedule.adaptive
    origin = "solvent" if a.legs == "solvent" else leg
    return {"method": "bar", "bar_iterations": a.bar_iterations, "bar_options": a.bar_options.model_dump(),
            "bar_source_leg": origin, "bar_window_ps": a.bar_window(origin), "bar_exchange_ps": a.bar_exchange_ps,
            "initial_lambda": {"morph": a.bar_initial_lambda()}, "lambda_path": cfg.alchemy.lambda_path,
            "rest2_schedule": cfg.sampling.rest2.schedule}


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
    return cfg, wet, start, timestep_fs


def bar_windows(run, built, backend, start, timestep_fs, *, has_ghosts):
    """Optimize windows. Only their schedule is transferred to production."""
    from cufep.mps import thread_percentage
    from cufep.rbfe.leg import MINIMIZE_STEPS, START_MD_PS, hybrid_leg_spec

    job = run.job
    p = bar_settings(run.cfg, job.leg)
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
    # Minimise and relax at every initial lambda on the standard OpenMM backend, in a
    # stream separate from both the BAR rounds and the later production starts.
    seed = stream_seed(run.seed, start_of_the_process(job), LEG_PROCESS_WORKER, BAR_STREAM)
    start_spec = replace(spec, backend="openmm", precision=_precision(cfg, "openmm"), seed=seed)
    configs = starts_from(replace(run, seed=seed), start_spec, initial, start, wet.hybrid.system,
                          spec.n_atoms, MINIMIZE_STEPS, START_MD_PS)

    def sample(iteration, windows, current):
        schedule = _schedule(windows, scale, p)
        this_round = replace(spec, bar_precalculation=True, states=[s.to_dict() for s in schedule.states])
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
             bar_timestep_fs=dt)
    return _schedule(final, scale, p)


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
