"""Environment report and a quick functional test of both backends."""
from __future__ import annotations


def check_environment(device: int = 0, echo=print) -> bool:
    import numpy as np
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    from cufep import __version__
    from cufep.backends import get_backend
    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.scheduler import detect_gpus

    echo(f"cufep {__version__}, OpenMM {mm.__version__}")
    platforms = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    echo(f"OpenMM platforms: {', '.join(platforms)}")
    echo(f"GPUs not busy: {detect_gpus() or 'none'}")
    ok_plugin, why = CuPotentialBackend.available()
    echo(f"cuPotential plugin: {'available' if ok_plugin else 'NOT available'} ({why})")
    if "CUDA" not in platforms:
        echo("CUDA platform missing: start the container with `--gpus all` and a recent NVIDIA driver.")
        return False

    ff = app.ForceField("amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    T = 298.15 * u.kelvin
    stock = get_backend("openmm")
    integ = stock.make_integrator(T, 1 / u.picosecond, 2 * u.femtoseconds, seed=1)
    ctx = stock.make_context(stock.prepare_system(system), integ, device)
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300)
    if ok_plugin:
        # At the minimum even a tiny force error can dominate the relative
        # difference. Use the final MD configuration for both evaluations.
        start = ctx.getState(getPositions=True)
        cupo = get_backend("cupotential")
        md = cupo.make_integrator(T, 1 / u.picosecond, 2 * u.femtoseconds, seed=1)
        trial = cupo.make_context(cupo.prepare_system(system, device), md, device)
        trial.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())
        trial.setPositions(start.getPositions(asNumpy=True))
        md.step(1000)
        final = trial.getState(getPositions=True, getEnergy=True, getForces=True)
        e = final.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        f = np.asarray(final.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        pos = final.getPositions(asNumpy=True)
        if not (np.isfinite(e) and np.isfinite(f).all() and np.isfinite(pos.value_in_unit(u.nanometer)).all()):
            echo(f"cuPotential on GPU {device}: MISMATCH (dynamics unstable)")
            return False
        ctx.setPeriodicBoxVectors(*final.getPeriodicBoxVectors())
        ctx.setPositions(pos)
    else:
        integ.step(1000)
    st = ctx.getState(getEnergy=True, getForces=True)
    e_stock = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    f_stock = np.asarray(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
    task = "static reference" if ok_plugin else "1000 MD steps"
    echo(f"stock OpenMM on GPU {device}: OK ({task}, {system.getNumParticles()} atoms, E = {e_stock:.1f} kJ/mol)")
    if not ok_plugin:
        echo("cuPotential test skipped; cuFEP will fall back to stock OpenMM.")
        return True
    rel_e = abs(e - e_stock) / abs(e_stock)
    rel_f = float(np.linalg.norm(f - f_stock) / np.linalg.norm(f_stock))
    good = rel_e < 1e-4 and rel_f < 5e-3
    echo(f"cuPotential on GPU {device}: {'OK' if good else 'MISMATCH'} "
         f"(relative energy difference {rel_e:.1e}, relative force difference {rel_f:.1e}, dynamics stable)")
    return good
