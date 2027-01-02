"""Charged PME with HMR, mobile waters and the volume-dependent dispersion correction."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from conftest import build_dipeptides_in_water
from test_charged_abfe import check_backends
from test_gpu import minimised_on_stock_openmm, needs_cuda, needs_plugin

from cufep.alchemy.charge import VOLUME_FORCE, WATER_COUNT, base_charge, heavy_solute, total_charges
from cufep.backends import get_backend
from cufep.rbfe.charge import prepare_charge
from cufep.rbfe.hybrid import make_hybrid_system
from cufep.rbfe.states import HybridState
from cufep.sampling.states import set_state

pytestmark = [pytest.mark.gpu, needs_cuda]
BACKENDS = ["openmm", pytest.param("cupotential", marks=[needs_plugin, pytest.mark.cupotential])]
MODELS = ["amber14/tip3p.xml", "amber14/opc.xml", "amber14/tip4pew.xml"]


def _peptides(water):
    """A solvated pair with real H-bond constraints, 3 u solute H and rigid water."""
    _, top, pos, box, ligand, protein = build_dipeptides_in_water(box_nm=3.2, water=water)
    ff = app.ForceField("amber14/protein.ff14SB.xml", water)
    system = ff.createSystem(top, nonbondedMethod=app.PME, nonbondedCutoff=.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, hydrogenMass=3 * u.amu,
                             ewaldErrorTolerance=5e-4)
    assert all(system.getParticleMass(a.index).value_in_unit(u.amu) == pytest.approx(3.)
               for a in top.atoms() if a.index in ligand and a.element == app.element.hydrogen)
    return system, app.Modeller(top, pos * u.nanometer), ff, pos, box, ligand, protein, water


@pytest.fixture(scope="module", params=MODELS)
def peptides(request):
    return _peptides(request.param)


def _nb(system):
    return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def _edge(peptides, delta, *, disappearing=False):
    """Synthetic +1 guest, −1 environment. Heat one charged part of the environment.

    Distribute each formal charge on its heavy atoms and retain the Amber 1–4 scale.
    Both end states share the same HMR masses, molecular geometry and solvent.
    """
    system, model, ff, pos, box, ligand, protein, water = peptides
    guest = heavy_solute(model.topology, ligand)
    receptor = heavy_solute(model.topology, protein)
    pocket = [a.index for a in next(model.topology.residues()).atoms()]
    # At the end of the deletion stage a positively charged unique group is
    # already discharged, while the hydrogens on Na-bound waters still carry q.
    caps = {a.index for a in model.topology.atoms() if disappearing and a.index in ligand
            and a.residue.name in ("ACE", "NME")}
    cap_heavy = [i for i in guest if i in caps]
    mapped = [i for i in guest if i not in caps]

    def endpoint(formal, other):
        end = mm.XmlSerializer.clone(system)
        nb = _nb(end)
        for ids, change in ((guest, formal), (receptor, -1)):
            for i in ids:
                q, sigma, eps = nb.getParticleParameters(i)
                dq = change / len(ids)
                if disappearing and ids is guest:
                    dq = ((formal - (1 + delta)) / len(cap_heavy) if i in caps
                          else (1 + delta) / len(mapped))
                elif other and ids is guest:
                    dq += .15 * ((i == guest[0]) - (i == guest[-1]))
                nb.setParticleParameters(i, q + dq * u.elementary_charge, sigma, eps)
        for k in range(nb.getNumExceptions()):
            i, j, qq, sigma, epsilon = nb.getExceptionParameters(k)
            if qq.value_in_unit(u.elementary_charge ** 2):
                product = nb.getParticleParameters(i)[0] * nb.getParticleParameters(j)[0]
                nb.setExceptionParameters(k, i, j, product / 1.2, sigma, epsilon)
        assert abs(base_charge(nb, pocket)) > .05
        return end

    a, b = endpoint(1, False), endpoint(1 + delta, True)
    core = {i: i for i in ligand if i not in caps}
    plan = {"formal_charges_e": [1, 1 + delta], "water": water, "method": "mapped_core"}
    if delta:
        plan.update(method="water_to_ion", ion="Na+", ion_min_distance_nm=.8)
    sites = prepare_charge(plan, model, a, ligand, model, b, ligand, core, ff, {})
    waters = sites.get("alchemical_waters", [])
    assert len(waters) == -delta
    other_pos = pos.copy()
    # Avoid exactly coincident particles of the two independent copies before minimization.
    other_pos[sorted(caps), 0] += .002
    hybrid = make_hybrid_system(a, pos, ligand, b, other_pos, ligand, core, rest2=True, rest2_atoms=pocket,
                                alchemical_waters=waters, balance_atoms=[] if delta else sites["atoms"])
    volume = [f for f in hybrid.system.getForces() if f.getName() == VOLUME_FORCE]
    assert len(volume) == (2 if delta else 1) and all(isinstance(f, mm.CustomVolumeForce) for f in volume)
    prep = dict(topology=model.topology, positions=hybrid.positions, box=box, ligand=hybrid.ligand_atoms,
                alchemical_waters=waters)
    return SimpleNamespace(hybrid=hybrid, prep=prep, ligand_a=ligand,
                           info={"legs": {"complex": {"charge": sites}}})


def _charge(system, state, atom):
    nb, params = _nb(system), state.as_parameters()
    offsets = (nb.getParticleParameterOffset(k) for k in range(nb.getNumParticleParameterOffsets()))
    return base_charge(nb, [atom]) + sum(dq * params[key] for key, i, dq, _, _ in offsets if i == atom)


@pytest.mark.cupotential
@needs_plugin
def test_mapped_core_with_a_charged_pocket_agrees_at_two_volumes(tip3p):
    built = _edge(tip3p, 0)
    hybrid = built.hybrid
    states = [HybridState(x, scale) for x, scale in [(0., 1.), (.25, 1.3), (.5, 1.5), (.75, 1.3), (1., 1.)]]
    target = built.info["legs"]["complex"]["charge"]["atoms"][0]
    q = [_charge(hybrid.system, state, target) for state in states]
    assert q[2] != pytest.approx((q[0] + q[-1]) / (2 * np.sqrt(1.5)))
    check_backends(hybrid.system, states, hybrid.positions, built.prep["box"])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("delta", [-1, -2])
def test_sodium_path_keeps_rigid_water_and_finite_forces_in_npt(peptides, delta, backend):
    """The transforming oxygen has Na parameters at B and still has charged H during the switch."""
    built = _edge(peptides, delta, disappearing=True)
    hybrid, box = built.hybrid, built.prep["box"]
    waters = built.prep["alchemical_waters"]
    assert all(len(w) == (3 if peptides[-1] == MODELS[0] else 4) for w in waters)
    states = [HybridState(.5, 1.5), HybridState(1 / 3, 1.5, three_stage=True)]
    total_charges(hybrid.system, [HybridState(0.), *states, HybridState(1.)])
    for w in waters:
        np.testing.assert_allclose([_charge(hybrid.system, HybridState(1.), i) for i in w],
                                   [1.] + [0.] * (len(w) - 1), atol=1e-10)
    for state in states:
        assert all(_charge(hybrid.system, state, w[0]) > 0 for w in waters)
        assert all(_charge(hybrid.system, state, i) > 0 for w in waters for i in w[1:3])
        pos = minimised_on_stock_openmm(hybrid.system, hybrid.positions, box, state)
        _run_npt(get_backend(backend), hybrid.system, pos, box, state)


def _run_npt(be, source, pos, box, state):
    system = be.prepare_system(source)
    assert sum(f.getName() == VOLUME_FORCE for f in system.getForces()) == 2
    system.addForce(be.make_isotropic_barostat(1 * u.bar, 300 * u.kelvin, 5, seed=3))
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds, seed=3)
    ctx = be.make_context(system, integ, 0)
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(pos)
    ctx.computeVirtualSites()
    set_state(ctx, state)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    constraints = [system.getConstraintParameters(k) for k in range(system.getNumConstraints())]
    i, j, lengths = zip(*constraints, strict=True)
    lengths = np.array([r.value_in_unit(u.nanometer) for r in lengths])
    volumes = [np.linalg.det(box)]
    for _ in range(4):
        integ.step(250)
        point = ctx.getState(getPositions=True, getEnergy=True, getForces=True)
        volumes.append(point.getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3))
        assert np.isfinite(point.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
        assert np.isfinite(point.getKineticEnergy().value_in_unit(u.kilojoule_per_mole))
        assert np.isfinite(point.getForces(asNumpy=True).value_in_unit_system(u.md_unit_system)).all()
        x = point.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        np.testing.assert_allclose(np.linalg.norm(x[list(i)] - x[list(j)], axis=1), lengths, rtol=0., atol=1e-6)
        ctx.computeVirtualSites()
        reset = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        np.testing.assert_allclose(x, reset, rtol=0., atol=1e-6)
    assert np.ptp(volumes) > 1e-3


@pytest.fixture(scope="module")
def tip3p():
    return _peptides(MODELS[0])


def _moving_leg(peptides, method, backend):
    """Use the production selection of mobile waters, excluding the two becoming sodium."""
    from cufep.alchemy.charge import charge_solute
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import hybrid_gcmc
    from cufep.sampling.gcmc import farthest_waters
    from cufep.sampling.swap_spec import water_swap_spec
    from cufep.sampling.worker import LegSpec

    built = _edge(peptides, -2)
    hybrid, prep = built.hybrid, built.prep
    wet = mm.XmlSerializer.clone(hybrid.system)
    charge = built.info["legs"]["complex"]["charge"]
    sampling = {"gcmc": {"gcmc": {"enabled": True, "interval_ps": .4, "attempts": 20, "batch_size": 10,
                                  "ghost_waters": 24}},
                "gcncmc": {"gcmc": {"ncmc": {}}}, "swap": {"water_swap": {"enabled": True}}}[method]
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "sampling": sampling,
                                    "alchemy": {"charge_change": "water_to_ion"},
                                    "dynamics": {"cutoff_nm": .9, "timestep_fs": 4, "hmr_mass_amu": 3.}})
    gcmc = hybrid_gcmc(cfg, built, "complex")
    grand = method != "gcmc"
    states = [HybridState(1 / 3 if grand else .5, 1.5, three_stage=grand), HybridState(.75, 1.3, three_stage=grand)]
    on, swap = None, None
    if method == "swap":
        swap = water_swap_spec(cfg.sampling.water_swap, prep, ligand=built.ligand_a, core=hybrid.core)
    else:
        on = np.stack([gcmc.initial_on() for _ in states])
        if grand:
            # Each replica starts with its own mask in a fully wet system.
            for i, mask in enumerate(on):
                ghosts = farthest_waters(gcmc.waters, hybrid.positions, prep["box"], gcmc.ligand_heavy, 20 + i)
                mask[ghosts] = False
    mobile = (gcmc or swap).waters
    assert len(mobile) + 2 == sum(r.name == "HOH" for r in prep["topology"].residues())
    assert not np.intersect1d(mobile, prep["alchemical_waters"]).size
    spec = LegSpec("charged-water", mm.XmlSerializer.serialize(hybrid.system), [s.to_dict() for s in states],
                   hybrid.system.getNumParticles(), protocol="hybrid", backend=backend, seed=3, timestep_fs=4.,
                   steps_per_iteration=600 if grand else 100, grandfep_equilibration_steps=1200 if grand else None,
                   settings={"charge": charge}, charge_solute=charge_solute(prep["topology"], prep["ligand"]),
                   charge_totals=total_charges(hybrid.system, states), gcmc=gcmc, relocation=swap,
                   pressure_bar=None if gcmc else 1., barostat="none" if gcmc else "isotropic")
    return wet, spec, on, hybrid.positions, prep["box"]


def _check_counts(be, wet, spec, on, pos, box):
    """Compare a live count and its volume correction with independently masked static systems."""
    from cufep.alchemy.charge import install_dispersion
    from cufep.sampling.gcmc import WaterSwitch, ghosts_off

    def context(system):
        ctx = be.make_context(be.prepare_system(system),
                              be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds), 0)
        ctx.setPeriodicBoxVectors(*box)
        ctx.setPositions(pos)
        set_state(ctx, spec.lambda_states()[0])
        return ctx

    def energy(ctx):
        return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    live = context(mm.XmlSerializer.deserialize(spec.system_xml))
    if spec.relocation is not None:
        # A swap changes positions only. Its dispersion uses all physical waters.
        assert WATER_COUNT not in live.getParameters()
        assert energy(live) == pytest.approx(energy(context(wet)), abs=.05)
        return
    switch = WaterSwitch(live, spec.gcmc)
    for mask in (on[0], np.ones_like(on[0]), on[1]):
        switch.apply(mask)
        assert live.getParameter(WATER_COUNT) == mask.sum()
        system = mm.XmlSerializer.clone(wet)
        ghosts_off(system, spec.gcmc.waters[~mask].ravel())
        install_dispersion(system, spec.settings["charge"]["alchemical_waters"])
        assert energy(live) == pytest.approx(energy(context(system)), abs=.05)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("method", ["gcmc", "gcncmc", "swap"])
def test_charged_hybrid_water_moves_and_restart(tmp_path, tip3p, backend, method):
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples

    wet, spec, on, pos, box = _moving_leg(tip3p, method, backend)
    pos = minimised_on_stock_openmm(wet, pos, box, spec.lambda_states()[0])
    _check_counts(get_backend(backend), wet, spec, on, pos, box)
    with ReplicaExchangeSampler(spec, tmp_path, devices=[0]) as sampler:
        sampler.initialize(pos, box, water_on=on)
        sampler.run(1, checkpoint_stride=1)
        assert sampler.restarts == 0
        saved = sampler.arrays.won[sampler.cur].copy() if on is not None else None
    with ReplicaExchangeSampler(spec, tmp_path, devices=[0]) as sampler:
        assert sampler.restore()
        if on is not None:
            np.testing.assert_array_equal(sampler.arrays.won[sampler.cur], saved)
        sampler.run(1, checkpoint_stride=1)
        assert sampler.restarts == 0
        if on is not None:
            final = sampler.arrays.won[sampler.cur].copy()
    data = read_samples(tmp_path)
    assert np.isfinite(data["u"]).all()
    assert data["ion_distances"].shape == (2, spec.n_states, 2, 2)
    assert np.isfinite(data["ion_distances"]).all()
    if method == "gcmc":
        counts = data["gcmc"]
        assert (counts[..., 0] + counts[..., 2] == spec.gcmc.attempts).all()
        assert final.sum() == on.sum() + counts[..., 1].sum() - counts[..., 3].sum()
    else:
        trials = data["ncmc"]
        valid = np.isfinite(trials[..., 0])
        assert (valid.sum(axis=(0, 2)) == (2 if method == "gcncmc" else 3)).all()
        assert np.isfinite(trials[valid][:, 3:]).all() and (trials[valid][:, 5] == 3160).any()
        if on is not None:
            np.testing.assert_array_equal(data["active_waters"], [saved.sum(axis=1), final.sum(axis=1)])
        else:
            assert (data["active_waters"] == len(spec.relocation.waters)).all()
    if on is not None:
        np.testing.assert_allclose(data["volume"], np.linalg.det(box), rtol=1e-6)
