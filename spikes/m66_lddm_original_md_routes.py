"""How the restraint of LDDM in its original coordinates (``restraints.coordinates: spherical_euler``) reaches MD:
the two routes of issue #34, stage 3A.4, measured on the Reference and CPU platforms (no GPU is needed; with
``--platform CUDA`` the same measurements run on one).

    scripts/in_docker.sh python spikes/m66_lddm_original_md_routes.py [--platform CPU] [--large]

Route 1, forces of stock OpenMM: ``SphericalEulerRestraint.create_force``, one ``CustomCVForce`` over twenty
``OrientationRestraintForce`` and three ``CustomCentroidBondForce``. Route 2, a force handed over at every MD
step: the derivative that NumPy computes (``SphericalEulerRestraint.energy_and_gradient``) as the per-particle
parameters of a ``CustomExternalForce`` whose energy is linear in the positions, U(x_n) + g_n . (x - x_n), set
anew before every step, so that the force of the step is the exact one at its start.

What is printed, for two alanine dipeptides in water (the second plays the ligand):

1. the plugins OpenMM loaded, and the molecules OpenMM makes of the System with route 1;
2. energy and forces of both routes against NumPy in configurations of an MD;
3. NVE: the spread of the total energy over a run without a thermostat, for no restraint, route 1 and route 2
   (the energy of route 2 is counted with the true energy of the restraint, which is what its parameters hold at
   the start of every step), and how far the configurations of route 2 are from those of route 1 at the end;
4. a move of a Monte Carlo barostat (every molecule moved as a whole, its centre scaled with the cell): the
   change of the energy of the restraint by NumPy, by route 1 and by the linear energy of route 2, with the
   receptor atoms and the ligand as two molecules and as one. As one molecule (route 1 ties them; route 2 needs
   a bond of no energy between the two groups for it) the complex is moved rigidly, the true change is zero and
   so is that of the linear energy, the forces of the restraint having no sum. As two molecules the linear
   energy changes by another amount than the true one: a barostat would accept moves by a wrong energy;
5. NPT: the mean volume over a short run with a barostat, without the restraint and with route 1;
6. the time of an MD step: plain MD, route 1 and route 2, as ratios to plain MD. ``--large``: also on the TYK2
   protein in water (about 2300 receptor atoms; the 30 heavy atoms of its last residues stand for a ligand of
   that size in the cost of the force only).

Numbers without a verdict. Times of the CPU and Reference platforms of stock OpenMM only.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

from cufep.alchemy.factory import RESTRAINT_GROUP
from cufep.alchemy.lddm import SphericalEulerRestraint
from cufep.alchemy.lrc import minimum_image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
KJ = u.kilojoule_per_mole
SURROGATE_GROUP = 5


def restraint_of(system, topology, positions, host_molecule, guest_molecule) -> SphericalEulerRestraint:
    """The restraint between the heavy atoms of two molecules, its reference values a little off the
    configuration, with springs of the size a fit to a complex gives."""
    atoms = list(topology.atoms())
    heavy = lambda molecule: tuple(i for i in molecule if atoms[i].element.symbol != "H")            # noqa: E731
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])
    host, guest = heavy(host_molecule), heavy(guest_molecule)
    probe = SphericalEulerRestraint(host, guest, masses[list(host)], masses[list(guest)], positions[list(host)],
                                    positions[list(guest)])
    here = probe.values(positions)
    return dataclasses.replace(probe, r0=float(here[0]) + 0.03, polar_theta0=float(here[1]) + 0.05,
                               polar_phi0=float(here[2]) - 0.05, euler_theta0=0.05, euler_phi0=-0.05, euler_psi0=0.05,
                               k_r=4000.0, k_polar_theta=400.0, k_polar_phi=400.0, k_euler_theta=300.0,
                               k_euler_phi=300.0, k_euler_psi=300.0)


class HandedOver:
    """Route 2: the restraint as a linear energy whose slope and place are set from NumPy before every step."""

    def __init__(self, restraint: SphericalEulerRestraint, one_molecule: bool = True):
        self.restraint = restraint
        self.atoms = [*restraint.host_atoms, *restraint.guest_atoms]
        force = mm.CustomExternalForce("e0 + gx * (x - x0) + gy * (y - y0) + gz * (z - z0)")
        for name in ("e0", "gx", "gy", "gz", "x0", "y0", "z0"):
            force.addPerParticleParameter(name)
        for atom in self.atoms:
            force.addParticle(int(atom), [0.0] * 7)
        force.setForceGroup(SURROGATE_GROUP)
        self.force = force
        self.forces = [force]
        if one_molecule:
            # a bond of no energy between the two groups: OpenMM then moves receptor atoms and ligand as one molecule
            tie = mm.CustomCentroidBondForce(2, "0 * distance(g1, g2)")
            tie.addGroup([int(i) for i in restraint.host_atoms])
            tie.addGroup([int(i) for i in restraint.guest_atoms])
            tie.addBond([0, 1], [])
            tie.setUsesPeriodicBoundaryConditions(True)
            self.forces.append(tie)
        self.energy = 0.0

    def whole(self, positions: np.ndarray, box: np.ndarray) -> np.ndarray:
        """The configuration with the ligand in the periodic image next to the receptor atoms."""
        r = self.restraint
        host, guest = list(r.host_atoms), list(r.guest_atoms)
        apart = (np.average(positions[guest], axis=0, weights=r.guest_weights)
                 - np.average(positions[host], axis=0, weights=r.host_weights))
        out = positions.copy()
        out[guest] += minimum_image(apart[None], box)[0] - apart
        return out

    def refresh(self, context: mm.Context) -> float:
        """Sets energy, slope and place of the linear energy to those of the configuration of the Context."""
        state = context.getState(getPositions=True)
        written = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        self.energy, gradient = self.restraint.energy_and_gradient(self.whole(written, box))
        share = self.energy / len(self.atoms)
        for k, atom in enumerate(self.atoms):
            self.force.setParticleParameters(k, int(atom), [share, *gradient[atom], *written[atom]])
        self.force.updateParametersInContext(context)
        return self.energy

    def step(self, context: mm.Context, steps: int) -> None:
        for _ in range(steps):
            self.refresh(context)
            context.getIntegrator().step(1)


def context_of(system, positions, box, platform: str, integrator=None, velocities_seed: int | None = 7,
               handed: "HandedOver | None" = None):
    """A Context at ``positions`` with velocities of 300 K. ``handed``: the linear energy of route 2 in the
    System, which is set to the configuration before the velocities are: OpenMM computes the forces there to
    move the velocities of a leapfrog integrator half a step back, and with the parameters as they were before
    (no force) the two routes started with velocities that differed by that much."""
    integrator = integrator or mm.VerletIntegrator(0.001)
    properties = {"Threads": "1", "DeterministicForces": "true"} if platform == "CPU" else {}
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform), properties)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(positions)
    if handed is not None:
        handed.refresh(ctx)
    if velocities_seed is not None:
        ctx.setVelocitiesToTemperature(300 * u.kelvin, velocities_seed)
    return ctx


def with_forces(system, *forces) -> mm.System:
    out = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    for force in forces:
        out.addForce(force)
    return out


def configuration(ctx) -> tuple[np.ndarray, np.ndarray]:
    state = ctx.getState(getPositions=True)
    return (np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
            np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)))


def group_energy_and_forces(ctx, group: int) -> tuple[float, np.ndarray]:
    state = ctx.getState(getEnergy=True, getForces=True, groups={group})
    return (state.getPotentialEnergy().value_in_unit(KJ),
            np.asarray(state.getForces(asNumpy=True).value_in_unit(KJ / u.nanometer)))


def total_energy(ctx, replace_group: int | None = None, by: float = 0.0) -> float:
    state = ctx.getState(getEnergy=True)
    energy = (state.getPotentialEnergy() + state.getKineticEnergy()).value_in_unit(KJ)
    if replace_group is not None:
        energy += by - ctx.getState(getEnergy=True, groups={replace_group}).getPotentialEnergy().value_in_unit(KJ)
    return energy


def barostat_move(positions, box, molecules, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """A move of OpenMM's Monte Carlo barostat: the cell times ``scale`` in every direction, every molecule
    moved as a whole so that its centre (the mean of the positions of its atoms) is scaled with it."""
    moved = positions.copy()
    for molecule in molecules:
        atoms = list(molecule)
        moved[atoms] += (scale - 1.0) * positions[atoms].mean(axis=0)
    return moved, box * scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--platform", default="CPU")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--large", action="store_true", help="also time the force on the TYK2 protein in water")
    args = parser.parse_args()
    from conftest import build_dipeptides_in_water

    print("OpenMM", mm.__version__, "| plugins:", ", ".join(Path(p).name for p in mm.pluginLoadedLibNames))
    system, topology, positions, box, ligand, other = build_dipeptides_in_water(box_nm=2.4)
    n = system.getNumParticles()
    restraint = restraint_of(system, topology, positions, other, ligand)
    route1 = with_forces(system, restraint.create_force(particles=n))
    plain_molecules = context_of(system, positions, box, "Reference").getMolecules()
    tied_molecules = context_of(route1, positions, box, "Reference").getMolecules()
    host0 = restraint.host_atoms[0]
    print(f"1. molecules of the System: {len(plain_molecules)}; with route 1: {len(tied_molecules)}; the molecule of "
          f"the first receptor atom then holds {len(next(m for m in tied_molecules if host0 in m))} atoms "
          f"(the two peptides have {len(other)} and {len(ligand)})")

    # 2. energy and forces against NumPy, in configurations of an MD with the restraint
    for platform in dict.fromkeys(("Reference", args.platform)):
        handed = HandedOver(restraint)
        ctx1 = context_of(route1, positions, box, platform)
        ctx2 = context_of(with_forces(system, *handed.forces), positions, box, platform)
        worst = np.zeros(4)
        for _ in range(5):
            ctx1.getIntegrator().step(20)
            x, cell = configuration(ctx1)
            energy, gradient = restraint.energy_and_gradient(handed.whole(x, cell))
            e1, f1 = group_energy_and_forces(ctx1, RESTRAINT_GROUP)
            ctx2.setPositions(x)
            handed.refresh(ctx2)
            e2, f2 = group_energy_and_forces(ctx2, SURROGATE_GROUP)
            scale = np.abs(gradient).max()
            worst = np.maximum(worst, [abs(e1 - energy) / energy, np.abs(f1 + gradient).max() / scale,
                                       abs(e2 - energy) / energy, np.abs(f2 + gradient).max() / scale])
        print(f"2. {platform}: largest relative difference from NumPy over 5 configurations of an MD: route 1 energy "
              f"{worst[0]:.1e}, forces {worst[1]:.1e}; route 2 energy {worst[2]:.1e}, forces {worst[3]:.1e} "
              f"(energy {energy:.2f} kJ/mol, largest force {scale:.1f} kJ/mol/nm)")

    # 3. NVE
    steps, every = args.steps, 20
    spreads, early, ends = {}, {}, {}
    for name in ("no restraint", "route 1", "route 2"):
        handed = HandedOver(restraint)
        extra = {"no restraint": [], "route 1": [restraint.create_force(particles=n)], "route 2": handed.forces}[name]
        ctx = context_of(with_forces(system, *extra), positions, box, args.platform, mm.VerletIntegrator(0.0005),
                         handed=handed if name == "route 2" else None)
        totals, of_restraint = [], []
        for k in range(steps // every):
            if name == "route 2":
                handed.step(ctx, every)
                totals.append(total_energy(ctx, SURROGATE_GROUP, handed.refresh(ctx)))
                of_restraint.append(handed.energy)
            else:
                ctx.getIntegrator().step(every)
                totals.append(total_energy(ctx))
                of_restraint.append(group_energy_and_forces(ctx, RESTRAINT_GROUP)[0] if name == "route 1" else 0.0)
            if k == 0:
                early[name] = configuration(ctx)[0]
        spreads[name] = (np.ptp(totals), np.std(totals), np.ptp(of_restraint))
        ends[name] = configuration(ctx)[0]
    for name, (spread, deviation, of_restraint) in spreads.items():
        print(f"3. NVE, {steps} steps of 0.5 fs on {args.platform}, {name}: total energy spread {spread:.4f} "
              f"(standard deviation {deviation:.4f}) kJ/mol; energy of the restraint spread {of_restraint:.2f}")
    # (two MD runs whose forces differ in the last digit move apart with time: the first steps tell the routes)
    print(f"   route 2 against route 1: largest difference of a position after {every} steps "
          f"{np.abs(early['route 2'] - early['route 1']).max():.2e} nm, after {steps} steps "
          f"{np.abs(ends['route 2'] - ends['route 1']).max():.2e} nm; no restraint against route 1 after {every} "
          f"steps {np.abs(early['no restraint'] - early['route 1']).max():.2e} nm")

    # 4. a move of a barostat
    ctx = context_of(route1, positions, box, "Reference")
    ctx.getIntegrator().step(50)
    x, cell = configuration(ctx)
    handed = HandedOver(restraint)
    energy, gradient = restraint.energy_and_gradient(handed.whole(x, cell))
    for label, molecules in (("two molecules", plain_molecules), ("one molecule", tied_molecules)):
        moved, moved_cell = barostat_move(x, cell, molecules, 1.01 ** (1 / 3))
        true = restraint.energy_and_gradient(handed.whole(moved, moved_cell))[0] - energy
        linear = float(np.sum(gradient * (moved - x)))
        line = f"4. barostat move (+1 % volume), receptor atoms and ligand as {label}: true change {true:+.4f} kJ/mol"
        if label == "one molecule":
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in moved_cell])
            ctx.setPositions(moved)
            line += f", route 1 {group_energy_and_forces(ctx, RESTRAINT_GROUP)[0] - energy:+.2e}"
        print(line + f", linear energy of route 2 {linear:+.4f}")

    # 5. NPT
    volumes = {}
    for name in ("no restraint", "route 1"):
        extra = [] if name == "no restraint" else [restraint.create_force(particles=n)]
        barostat = mm.MonteCarloBarostat(1.0 * u.bar, 300 * u.kelvin, 5)
        barostat.setRandomNumberSeed(11)
        integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integrator.setRandomNumberSeed(12)
        ctx = context_of(with_forces(system, barostat, *extra), positions, box, args.platform, integrator)
        trace = []
        for _ in range(5 * steps // 50):
            integrator.step(50)
            trace.append(ctx.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3))
        volumes[name] = (np.mean(trace[len(trace) // 5:]), np.std(trace[len(trace) // 5:]))
    print(f"5. NPT, {5 * steps} steps of 2 fs with a barostat every 5 steps: volume without the restraint "
          f"{volumes['no restraint'][0]:.3f} (standard deviation {volumes['no restraint'][1]:.3f}) nm^3, with route 1 "
          f"{volumes['route 1'][0]:.3f} ({volumes['route 1'][1]:.3f})")

    # 6. the time of a step
    def time_of_steps(sys_, name, handed=None, n_steps=200, x=positions, cell=box):
        integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        ctx = context_of(sys_, x, cell, args.platform, integrator, handed=handed)
        (handed.step(ctx, 5) if handed else integrator.step(5))
        t0 = time.perf_counter()
        (handed.step(ctx, n_steps) if handed else integrator.step(n_steps))
        return (time.perf_counter() - t0) / n_steps

    def timings(sys_, r, label, n_steps, x, cell):
        handed = HandedOver(r)
        plain = time_of_steps(sys_, "plain", None, n_steps, x, cell)
        one = time_of_steps(with_forces(sys_, r.create_force(particles=sys_.getNumParticles())), "route 1", None,
                            n_steps, x, cell)
        two = time_of_steps(with_forces(sys_, *handed.forces), "route 2", handed, n_steps, x, cell)
        t0 = time.perf_counter()
        for _ in range(20):
            r.energy_and_gradient(x)
        numpy_alone = (time.perf_counter() - t0) / 20
        print(f"6. time of a step on {args.platform}, {label} ({sys_.getNumParticles()} particles, "
              f"{len(r.host_atoms)} receptor and {len(r.guest_atoms)} ligand atoms): plain MD {1e3 * plain:.2f} ms; "
              f"route 1 / plain MD {one / plain:.3f} (+{1e3 * (one - plain):.2f} ms), route 2 / plain MD "
              f"{two / plain:.3f} (+{1e3 * (two - plain):.2f} ms); the derivative by NumPy alone takes "
              f"{1e3 * numpy_alone:.2f} ms")

    timings(system, restraint, "two dipeptides in water", 200, positions, box)
    if args.large:
        from cufep.prep.protein import prepare_protein

        protein = prepare_protein(REPO / "examples/kinase_tyk2/protein.pdb")
        forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
        modeller = app.Modeller(protein.topology, protein.positions)
        modeller.addSolvent(forcefield, padding=1.0 * u.nanometer)
        large = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                                        constraints=app.HBonds, hydrogenMass=3.0 * u.amu)
        x = np.asarray(modeller.positions.value_in_unit(u.nanometer))
        cell = np.asarray(modeller.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
        ctx = context_of(large, x, cell, args.platform, velocities_seed=None)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        x = configuration(ctx)[0]
        del ctx
        residues = [res for res in modeller.topology.residues() if res.name not in ("HOH", "NA", "CL")]
        tail = [a.index for res in residues[-4:] for a in res.atoms()]
        body = [a.index for res in residues[:-4] for a in res.atoms()]
        timings(large, restraint_of(large, modeller.topology, x, body, tail),
                "the TYK2 protein in water, its last four residues in the place of a ligand", 20, x, cell)


if __name__ == "__main__":
    main()
