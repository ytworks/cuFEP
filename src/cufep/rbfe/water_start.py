"""Wet, restrained per-window starts of the two water protocols of Hui and de Groot.

JCTC, doi:10.1021/acs.jctc.6c00593, section 2.5. The common cell is constructed
only after every final lambda state has equilibrated with its own barostat.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np

from cufep.workflow import WorkflowError

RESTRAINT = "cufep_grandfep_window_restraints"
SPRING_K = 1000.0  # kJ mol^-1 nm^-2
NPT_PS = 200.0
BOX_SCALE = 0.996


def add_restraints(system, heavy):
    """Called only on a disposable copy of the fully interacting system."""
    import openmm as mm

    for index in reversed(range(system.getNumForces())):
        if isinstance(system.getForce(index), mm.CMMotionRemover):
            system.removeForce(index)
    force = mm.CustomExternalForce(f"{SPRING_K/2}*periodicdistance(x,y,z,x0,y0,z0)^2")
    force.setName(RESTRAINT)
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    for atom in heavy:
        force.addParticle(int(atom), [0., 0., 0.])
    system.addForce(force)


def set_reference(context, positions):
    """Each pool task uses its own heavy-atom positions, even after worker reuse."""
    system = context.getSystem()
    force = next(f for f in system.getForces() if f.getName() == RESTRAINT)
    for k in range(force.getNumParticles()):
        i, _ = force.getParticleParameters(k)
        force.setParticleParameters(k, i, positions[i])
    force.updateParametersInContext(context)


def _restrained_npt(run, built, wet, schedule, configs):
    import openmm as mm

    from cufep.alchemy.schedule import run_window
    from cufep.backends.base import release_runtime_contexts
    from cufep.engine.leg import granted_devices, leg_context, start_of_the_process
    from cufep.sampling.hrex import FAILURES_DIR, WindowPool
    from cufep.steps import md_steps
    from cufep.workflow import md_work

    solute = set(built.prep["protein"]) | set(built.prep["ligand"])
    heavy = [a.index for a in built.prep["topology"].atoms()
             if a.index in solute and a.element is not None and a.element.atomic_number > 1]
    if not heavy or not wet.has_barostat or wet.gcmc is not None or wet.relocation is not None:
        raise WorkflowError("Restrained window preparation requires a wet NPT system with solute heavy atoms")
    system = mm.XmlSerializer.deserialize(wet.system_xml)
    add_restraints(system, heavy)
    # The plugin also removes COM motion inside its integrator unless disabled.
    spec = replace(wet, system_xml=mm.XmlSerializer.serialize(system), remove_com=False)
    steps = md_steps(NPT_PS, spec.timestep_fs)
    spec.check_segment(steps, "the restrained NPT of a lambda window")
    tasks = [{"state": state.to_dict(), "protocol": state.protocol, "config": config, "stages": [],
              "candidates": 2, "temperature_K": spec.temperature_K, "equilibration_steps": steps,
              "n_samples": 0, "steps_per_sample": 1, "grandfep_reference": True}
             for state, config in zip(schedule.states, configs, strict=True)]
    if any(len(task["config"]) != 3 for task in tasks):
        raise WorkflowError("The windows of restrained NPT must start with every water interacting")
    work = md_work(NPT_PS, spec.n_atoms, run.cfg.sampling.time_per_iteration_ps)
    devices = granted_devices(run.job, len(tasks), work, "restrained NPT of the lambda windows")
    start = start_of_the_process(run.job)
    run.log(f"GrandFEP: {NPT_PS:g} ps restrained NPT in each of {len(tasks)} windows, "
            f"{len(heavy)} heavy atoms, {SPRING_K:g} kJ/mol/nm^2")
    if not run.job.inline and len(devices) >= 2:
        with WindowPool(spec, devices[:len(tasks)], run.log, start=start,
                        failures_dir=run.leg_dir / FAILURES_DIR) as pool:
            results = pool.run(tasks)
    else:
        positions, box, velocities = configs[0]
        ctx, integ = leg_context(spec, system, box, positions, velocities, run.device0, spec.seed,
                                 start=start, log=run.log)
        results = [run_window(ctx, integ, task) for task in tasks]
        del ctx, integ
        release_runtime_contexts(run.log)
    return [row["config"] for row in results], len(heavy)


def common_cell(boxes, n_waters, standard_volume, seed):
    """Preserve density fluctuations via the per-window change in volume, in units of one water.

    The mean lattice scales each axis separately for membranes. Select the
    ghosts uniformly, without replacement so a water cannot be removed twice.
    """
    cells = np.asarray(boxes, dtype=float)
    volumes = np.linalg.det(cells)
    cell = BOX_SCALE * cells.mean(axis=0)
    volume = float(np.linalg.det(cell))
    if not np.isfinite(volumes).all() or (volumes <= 0).any() or not 0 < volume < np.inf:
        raise WorkflowError("Invalid cell from restrained NPT")
    n_ghost = np.rint((volumes - volume) / standard_volume).astype(int)
    if (n_ghost < 1).any() or (n_ghost >= n_waters).any():
        raise WorkflowError(f"GrandFEP common cell ({volume:g} nm^3) cannot provide active and ghost waters "
                            f"for every window: {n_ghost.tolist()} ghosts out of {n_waters} waters")
    rng = np.random.default_rng(seed)
    masks = np.ones((len(cells), n_waters), dtype=bool)
    for row, count in zip(masks, n_ghost, strict=True):
        row[rng.choice(n_waters, size=count, replace=False)] = False
    return cell, masks


def _relax_common_cell(run, spec, states, configs, cell, masks, gcmc):
    """Translate whole molecules and minimise at the target volume with the actual water mask.

    Minimise on stock OpenMM, as for given-window starts. The analytical
    fixed-volume LJ offset has no coordinate derivatives. Leave it out
    in this temporary minimisation context before changing water parameters.
    """
    import openmm as mm
    import openmm.unit as u

    from cufep.backends.base import release_runtime_contexts
    from cufep.engine.leg import leg_context, start_of_the_process
    from cufep.rbfe.leg import MINIMIZE_STEPS
    from cufep.sampling.gcmc import WaterSwitch, hybrid_lj_force
    from cufep.sampling.states import set_state
    from cufep.workflow import positions_in_cell

    system = mm.XmlSerializer.deserialize(spec.system_xml)
    lj, _ = hybrid_lj_force(system)
    if lj is not None:
        lj.setUseLongRangeCorrection(False)
    spec = replace(spec, backend="openmm", pressure_bar=None, barostat="none")
    ctx, integ = leg_context(spec, system, cell, configs[0][0], configs[0][2], run.device0, spec.seed,
                             start=start_of_the_process(run.job), log=run.log)
    switch = WaterSwitch(ctx, gcmc)
    molecules = ctx.getMolecules()
    out = []
    rng = np.random.default_rng(spec.seed)
    for state, (positions, box, _), mask in zip(states, configs, masks, strict=True):
        ctx.setPeriodicBoxVectors(*box)
        ctx.setPositions(positions)
        set_state(ctx, state)
        switch.apply(mask)
        # Keep each molecule whole, and carry forward the minimum from the previous cell.
        last_box = np.asarray(box)
        for fraction in np.linspace(0., 1., 5):
            next_box = (1. - fraction) * box + fraction * cell
            ctx.setPeriodicBoxVectors(*next_box)
            ctx.setPositions(positions_in_cell(positions, last_box, next_box, molecules))
            mm.LocalEnergyMinimizer.minimize(ctx, 10.0, MINIMIZE_STEPS)
            ctx.applyConstraints(integ.getConstraintTolerance())
            positions = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
            last_box = next_box
        ctx.setVelocitiesToTemperature(spec.temperature_K, int(rng.integers(1, 2**31)))
        ctx.applyVelocityConstraints(integ.getConstraintTolerance())
        final = ctx.getState(getPositions=True, getVelocities=True, getEnergy=True)
        x = final.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        v = final.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        if not (np.isfinite(x).all() and np.isfinite(v).all()
                and np.isfinite(final.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))):
            raise WorkflowError("GrandFEP common-cell minimisation produced a nonfinite configuration")
        out.append((x, cell, v, mask))
    del switch, ctx, integ
    release_runtime_contexts(run.log)
    return out


def _digest(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.dtype, array.shape)).encode())
        digest.update(array.view(np.uint8))
    return digest.hexdigest()


def check_starts(configs, record, gc, backend):
    """A retained set of starts includes the masks derived from these NPT windows."""
    saved = record.get("grandfep_npt") or {}
    if (not isinstance(saved, dict) or saved.get("integrator") != "lfmiddle" or saved.get("backend") != backend
            or len(configs) != (4 if gc else 3)
            or saved.get("starts_sha256") != _digest(configs)
            or saved.get("ps_per_window") != NPT_PS or saved.get("spring_kj_mol_nm2") != SPRING_K
            or (gc and saved.get("box_scale") != BOX_SCALE)):
        raise WorkflowError("GrandFEP start_configs.npz has incompatible restrained starts, backend, velocity "
                            "convention or water masks. Use --reschedule to make new windows")


def prepare_starts(run, built, wet, schedule, configs, gcmc):
    """Prepare both protocols with identical all-water NPT. Only GC fixes a cell."""
    from cufep.sampling.relocation_mc import RelocationError, check_cell, exchangeable_waters

    # HOH labels persist even at the ion endpoint. Keep the same mobile inventory
    # for both protocols, density reports and the common-cell masks.
    excluded = built.prep.get("alchemical_waters", ())
    try:
        count = len(exchangeable_waters(built.prep["topology"], excluded))
    except RelocationError as exc:
        raise WorkflowError(str(exc)) from exc
    if gcmc is not None and (count != len(gcmc.waters) or np.isin(gcmc.waters, excluded).any()):
        raise WorkflowError("Restrained NPT and GCNCMC differ in their exchangeable waters")
    prepared, n_heavy = _restrained_npt(run, built, wet, schedule, configs)
    boxes = np.array([c[1] for c in prepared])
    volumes = np.linalg.det(boxes)
    if not np.isfinite(volumes).all() or (volumes <= 0).any():
        raise WorkflowError("Invalid cell after per-window NPT")
    area = np.linalg.norm(np.cross(boxes[:, 0], boxes[:, 1]), axis=1)
    metadata = dict(integrator="lfmiddle", backend=wet.backend, ps_per_window=NPT_PS,
                    spring_kj_mol_nm2=SPRING_K, heavy_atoms=n_heavy,
                    restraints_released=True, barostat=wet.barostat, npt_boxes_nm=boxes.tolist(),
                    npt_volumes_nm3=volumes.tolist(), npt_xy_area_nm2=area.tolist(),
                    npt_z_nm=(volumes / area).tolist(), npt_active_waters=count,
                    npt_water_number_density_nm3=(count / volumes).tolist(),
                    active_waters=[count] * len(boxes), ghost_waters=[0] * len(boxes),
                    initial_water_number_density_nm3=(count / volumes).tolist())
    if gcmc is not None:
        cell, masks = common_cell(boxes, count, gcmc.standard_volume_nm3, wet.seed)
        try:
            check_cell(cell, gcmc.radius_nm, gcmc.cutoff_nm)
        except RelocationError as exc:
            raise WorkflowError(f"GrandFEP common cell: {exc}") from exc
        volume = float(np.linalg.det(cell))
        active = masks.sum(axis=1)
        metadata.update(box_scale=BOX_SCALE, common_cell_nm=cell.tolist(), volume_nm3=volume,
                        center_atom_index=int(gcmc.centre), radius_nm=float(gcmc.radius_nm),
                        active_waters=active.tolist(), ghost_waters=(count - active).tolist(),
                        initial_water_number_density_nm3=(active / volume).tolist())
        run.log(f"GrandFEP: common volume {volume:g} nm^3, per-window ghost counts {(count - active).tolist()}")
        prepared = _relax_common_cell(run, wet, schedule.states, prepared, cell, masks, gcmc)
    metadata["starts_sha256"] = _digest(np.stack(a) for a in zip(*prepared, strict=True))
    return prepared, metadata
