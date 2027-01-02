"""PME-neutral hybrid paths, including REST2 and the two independent unique-atom schedules."""
from __future__ import annotations

import json
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.factory import ONE_4PI_EPS0, AlchemyError
from cufep.rbfe.hybrid import LIGAND_COULOMB_FORCE_NAME, make_hybrid_system
from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
from cufep.sampling.states import set_state

BOX = np.eye(3) * 2.8


def _edge(delta, four=False, dispersion=False, mobile=False):
    """Two core atoms and one unique atom per ligand. B puts the environment first.

    Bring the transforming waters within the cutoff of one another, pocket and ligand.
    A non-neutral pocket makes REST2 compensation of the environment observable.
    """
    formal = -1 if delta > 0 else 1
    waters = []

    def endpoint(b):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(*BOX)
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(nb.PME)
        nb.setCutoffDistance(0.95)
        nb.setUseDispersionCorrection(dispersion)
        system.addForce(nb)
        xyz = []

        def add(pos, q, sigma=.29, eps=.4, mass=16.):
            xyz.append(pos)
            nb.addParticle(q, sigma, eps)
            return system.addParticle(mass)

        def ligand():
            charges = ([-.1, .7, formal + delta - .6] if b else [.5, .2, formal - .7])
            return [add([.9, 1, 1], charges[0]), add([1.3, 1, 1], charges[1]),
                    add([1.1, .6 if b else 1.4, 1], charges[2])]

        if not b:
            atoms = ligand()
        add([1.1, 1, 1.53], .3)
        add([1.6, 1.2, 1.25], -.3)
        add([1.4, 1.42, 1.6], -formal)
        if mobile:
            for x in (1.5, 1.9):
                o = add([x, .7, 1.4], -.8, .31, .62)
                for y in (.62, .78):
                    add([x + .06, y, 1.4], .4, 1., 0., 1.)
                for i, j in combinations(range(o, o+3), 2):
                    nb.addException(i, j, 0., 1., 0.)
                    system.addConstraint(i, j, .1 if i == o else .16)
        for x in (.95, 1.4)[:abs(delta)]:
            p = np.array([x, 1, .57])
            oq = -np.sign(delta) if b else (0. if four else -.8)
            o = add(p, oq, .26 if b else .31, .2 if b else .62)
            hs = [add(p + [.06, y, 0], 0. if b else .4, 1., 0., 1.) for y in (.08, -.08)]
            water = [o, *hs]
            if four:
                m = add(p + [.012, 0, 0], 0. if b else -.8, 1., 0., 0.)
                system.setVirtualSite(m, mm.ThreeParticleAverageSite(o, *hs, .8, .1, .1))
                water.append(m)
            for i, j in combinations(water, 2):
                nb.addException(i, j, 0., 1., 0.)
            for i in hs:
                system.addConstraint(o, i, .1)
            system.addConstraint(*hs, .16)
            if not b:
                waters.append(water)
        if b:
            atoms = ligand()
        return system, np.array(xyz), atoms

    a, b = endpoint(False), endpoint(True)
    return (*a, *b, dict(zip(a[2][:2], b[2][:2]))), waters


def _charges(ctx):
    (nb,) = [f for f in ctx.getSystem().getForces() if isinstance(f, mm.NonbondedForce)]
    q = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                  for i in range(nb.getNumParticles())])
    for k in range(nb.getNumParticleParameterOffsets()):
        name, i, dq, *_ = nb.getParticleParameterOffset(k)
        q[i] += dq * ctx.getParameter(name)
    return q


def _check_path(hybrid, rest2, grandfep=False):
    ctx = reference_context(hybrid.system, hybrid.positions, BOX)
    ctx.computeVirtualSites()
    states = [HybridState(x, scale if rest2 else 1., three_stage=grandfep)
              for x, scale in [(0., 1.), (.17, 1.3), (.5, 1.5625), (.78, 1.2), (1., 1.)]]
    evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
    fast, _ = evaluator.reduced_potentials()
    for state, value in zip(states, fast, strict=True):
        set_state(ctx, state)
        assert abs(_charges(ctx).sum()) < 1e-8
        assert value == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
    return ctx


@pytest.mark.parametrize("pocket", [False, True])
def test_endpoint_neutral_path_retains_the_uncompensated_pme_energy(pocket):
    from cufep.alchemy.charge import VOLUME_FORCE
    from cufep.rbfe.charge import hybrid_totals

    edge, _ = _edge(0, dispersion=True)
    hybrid = make_hybrid_system(*edge, rest2=True, rest2_atoms=[3] if pocket else [], endpoint_only=True)
    assert any(f.getName() == VOLUME_FORCE for f in hybrid.system.getForces()) == pocket
    ctx = reference_context(hybrid.system, hybrid.positions, BOX)
    sites = {"method": "none", "formal_charges_e": [1, 1], "atoms": []}
    for staged in (False, True):
        states = [HybridState(x, scale, three_stage=staged)
                  for x, scale in [(0., 1.), (.25, 1.), (.5, 1.5625), (.81, 1.2), (1., 1.)]]
        totals = hybrid_totals(hybrid.system, states, sites)
        assert totals[2] == pytest.approx(-.54 if pocket else -.48)
        evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
        fast, _ = evaluator.reduced_potentials()
        for state, value, q in zip(states, fast, totals, strict=True):
            set_state(ctx, state)
            assert _charges(ctx).sum() == pytest.approx(q, abs=1e-12)
            assert value == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
    with pytest.raises(AlchemyError, match="charge"):
        hybrid_totals(hybrid.system, states, {"method": "mapped_core"})


@pytest.mark.parametrize("rest2,region,target", [(False, "ligand", [5]), (True, "ligand", [5]),
                                                (True, "ligand", [0, 1]), (True, "perturbed", [0, 1])])
def test_balancing_equal_charges_also_updates_intraligand_coulomb(rest2, region, target):
    # This A→B with charge +1 at both ends had -0.35 e at x=0.5 (-0.48 e at sqrt(s)=0.8).
    edge, _ = _edge(0)
    hybrid = make_hybrid_system(*edge, balance_atoms=target, rest2=rest2, rest2_region=region)
    ctx = _check_path(hybrid, rest2)
    for x, expected in ((0., [.5, .2, .3, -1., 0.]), (1., [-.1, .7, 0., -1., .4])):
        set_state(ctx, HybridState(x))
        np.testing.assert_allclose(_charges(ctx)[[0, 1, 2, 5, 6]], expected, atol=1e-12)
    state = HybridState(.5, 1.5625 if rest2 else 1.)
    set_state(ctx, state)
    q = _charges(ctx)
    a = .8 if rest2 and region == "ligand" else 1.
    shift = (1. - .65 * a) / 2 if target == [0, 1] else 0.
    np.testing.assert_allclose(q[:3], [.2 * a + shift, .45 * a + shift, 0.], atol=1e-12)
    # Unique charges are zero here, only the two mapped sites interact directly.
    for f in hybrid.system.getForces():
        if f.getName() == LIGAND_COULOMB_FORCE_NAME:
            f.setForceGroup(12)
    ctx.reinitialize(preserveState=True)
    assert potential(ctx, {12}) == pytest.approx(ONE_4PI_EPS0 * q[0] * q[1] / .4, abs=1e-8)


@pytest.mark.parametrize("region,hot_scale", [("ligand", .64), ("perturbed", 1.)])
def test_mapped_core_one_four_keeps_interpolated_exception(region, hot_scale):
    """A 1–4 exception interpolates its force-field products even when both atoms balance PME."""
    edge, _ = _edge(0)
    products = (.5 * .2 / 1.2, -.1 * .7 / 1.2)
    for system, atoms, qq in [(edge[0], edge[2], products[0]), (edge[3], edge[5], products[1])]:
        system.getForce(0).addException(atoms[0], atoms[1], qq, .3, .1)
    hybrid = make_hybrid_system(*edge, balance_atoms=[0, 1], rest2=True, rest2_region=region)
    for force in hybrid.system.getForces():
        if force.getName() == LIGAND_COULOMB_FORCE_NAME:
            force.setForceGroup(12)
    ctx = reference_context(hybrid.system, hybrid.positions, BOX)
    set_state(ctx, HybridState(.5, 1.5625))
    charges = _charges(ctx)
    assert abs(charges.sum()) < 1e-8
    assert charges[2] == pytest.approx(0.) and charges[6] == pytest.approx(0.)
    # Only the two mapped sites contribute at the midpoint. The shifted charge
    # product would give a different energy and radial force.
    qq = hot_scale * sum(products) / 2
    assert qq != pytest.approx(charges[0] * charges[1] / 1.2)
    expected = ONE_4PI_EPS0 * qq / .4
    assert potential(ctx, {12}) == pytest.approx(expected, abs=1e-8)
    f = ctx.getState(getForces=True, groups={12}).getForces(asNumpy=True).value_in_unit_system(u.md_unit_system)
    np.testing.assert_allclose(f[:2, 0], [-expected / .4, expected / .4], atol=1e-8)


@pytest.mark.parametrize("delta,four,region", [(1, False, "off"), (-1, True, "perturbed"),
                                               (2, True, "pocket"), (-2, False, "ligand")])
def test_water_becomes_counterion_with_physical_endpoint_energies_and_forces(delta, four, region):
    edge, waters = _edge(delta, four)
    hybrid = make_hybrid_system(*edge, alchemical_waters=waters, rest2=region != "off",
                                rest2_region="perturbed" if region == "perturbed" else "ligand",
                                rest2_atoms=[3] if region == "pocket" else [])
    ctx = _check_path(hybrid, region != "off")
    for x, system, pos, mapping in [(0., edge[0], edge[1], hybrid.a_to_hybrid),
                                   (1., edge[3], edge[4], hybrid.b_to_hybrid)]:
        set_state(ctx, HybridState(x))
        if x:
            for w in waters:
                np.testing.assert_allclose(_charges(ctx)[w], [-np.sign(delta)] + [0.] * (len(w) - 1), atol=1e-12)
        ref = reference_context(system, pos, BOX)
        ref.computeVirtualSites()
        assert potential(ctx) == pytest.approx(potential(ref), abs=2e-5)
        f, g = [c.getState(getForces=True).getForces(asNumpy=True).value_in_unit_system(u.md_unit_system)
                for c in (ctx, ref)]
        np.testing.assert_allclose(f[[mapping[i] for i in range(len(pos))]], g, atol=2e-5)


def test_charge_changing_pocket_with_volume_dependent_dispersion():
    from cufep.alchemy.charge import VOLUME_FORCE

    edge, waters = _edge(-2, dispersion=True)
    hybrid = make_hybrid_system(*edge, alchemical_waters=waters, rest2=True, rest2_atoms=[3])
    _check_path(hybrid, True)
    _check_path(hybrid, True, grandfep=True)
    # Isolate both pieces of the volume term. The native endpoint correction includes
    # environment LJ only and OpenMM normalises it with the hybrid particle count.
    for f in hybrid.system.getForces():
        if f.getName() == VOLUME_FORCE:
            f.setForceGroup(12)
    ctx = reference_context(hybrid.system, hybrid.positions, BOX)
    for x, system, ids, mapping in [(0., edge[0], edge[2], hybrid.a_to_hybrid),
                                    (1., edge[3], edge[5], hybrid.b_to_hybrid)]:
        nb = system.getForce(0)
        for i in range(nb.getNumParticles()):
            q, sigma, epsilon = nb.getParticleParameters(i)
            nb.setParticleParameters(i, q, sigma, epsilon * (0. if i in ids else .64 if mapping[i] == 3 else 1.))
        system.addParticle(1.)
        nb.addParticle(0., 1., 0.)
        plain = mm.XmlSerializer.clone(system)
        plain.getForce(0).setUseDispersionCorrection(False)
        pos = np.vstack((hybrid.positions[[mapping[i] for i in range(len(mapping))]], [2., 2., 2.]))
        set_state(ctx, HybridState(x, 1.5625))
        for cell in (BOX, 1.08 * BOX):
            ctx.setPeriodicBoxVectors(*cell)
            expected = potential(reference_context(system, pos, cell)) - potential(reference_context(plain, pos, cell))
            assert potential(ctx, {12}) == pytest.approx(expected, abs=1e-10)


def _water_leg(sampling, lrc=False):
    from cufep.rbfe.config import RbfeConfig

    edge, waters = _edge(2, dispersion=True, mobile=True)
    hybrid = make_hybrid_system(*edge, alchemical_waters=waters, rest2=True, rest2_atoms=[3], ligand_lj_lrc=lrc)
    top = app.Topology()
    chain = top.addChain()
    for name in ("LIG", "ENV"):
        residue = top.addResidue(name, chain)
        for i in range(3):
            top.addAtom(f"C{i}", app.element.carbon, residue)
    for _ in range(4):
        residue = top.addResidue("HOH", chain)
        o = top.addAtom("O", app.element.oxygen, residue)
        for h in ("H1", "H2"):
            top.addBond(o, top.addAtom(h, app.element.hydrogen, residue))
    top.addAtom("C", app.element.carbon, top.addResidue("LIG", chain))
    prep = dict(topology=top, ligand=hybrid.ligand_atoms, box=BOX, positions=hybrid.positions, alchemical_waters=waters)
    charge = dict(method="water_to_ion", ion="Cl-", alchemical_waters=waters)
    built = SimpleNamespace(hybrid=hybrid, prep=prep, ligand_a=edge[2], info={"legs": {"complex": {"charge": charge}}})
    if "gcmc" in sampling:
        # One ghost in the toy common cell with only two mobile waters.
        sampling["gcmc"].update(standard_volume_nm3=.25, excess_chemical_potential_kcal_per_mol=-6.)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "sampling": sampling,
                                     "dynamics": {"cutoff_nm": .95}, "alchemy": {"ligand_lj_lrc": lrc}})
    return cfg, built, charge


def test_charged_fixed_cell_tail_matches_native_lrc_after_switching_mobile_waters():
    """The O-ion pairs with the changing ligand, ordinary solvent and one another all contribute."""
    from cufep.alchemy.charge import install_dispersion
    from cufep.rbfe.dispersion import fixed_cell_correction
    from cufep.rbfe.leg import hybrid_gcmc
    from cufep.sampling.gcmc import WaterSwitch, ghosts_off

    cfg, built, charge = _water_leg({"gcmc": {"ghost_waters": 1}}, lrc=True)
    hybrid, waters = built.hybrid, charge["alchemical_waters"]
    native = mm.XmlSerializer.clone(hybrid.system)
    spec = hybrid_gcmc(cfg, built, "complex")
    np.testing.assert_array_equal(spec.waters, np.arange(6, 12).reshape(2, 3))
    np.testing.assert_array_equal(spec.initial_on(), [True, False])
    fixed_cell_correction(hybrid, spec, BOX)
    ctx = reference_context(hybrid.system, hybrid.positions, BOX)
    switch = WaterSwitch(ctx, spec)
    for n in (1, 0, 2):
        on = np.arange(2) < n
        switch.apply(on)
        system = mm.XmlSerializer.clone(native)
        ghosts_off(system, spec.waters[~on].ravel())
        install_dispersion(system, waters)
        ref = reference_context(system, hybrid.positions, BOX)
        for state in (HybridState(0.), HybridState(.24, 1.5), HybridState(.71, 1.3), HybridState(1.)):
            set_state(ctx, state)
            set_state(ref, state)
            assert potential(ctx) == pytest.approx(potential(ref), abs=1e-5)
        del ref


@pytest.mark.parametrize("delta", [0, 1])
def test_monovalent_sites_accept_roundoff_but_not_another_charge(delta):
    from cufep.alchemy.charge import total_charges

    edge, waters = _edge(delta)
    # B places all environment atoms before its ligand.
    sites = [(edge[3], waters[0][0] - len(edge[2]))] if delta else [(edge[0], 5), (edge[3], 2)]

    def build(charge):
        for system, index in sites:
            nb = system.getForce(0)
            _, sigma, epsilon = nb.getParticleParameters(index)
            nb.setParticleParameters(index, charge, sigma, epsilon)
        return make_hybrid_system(*edge, rest2=True, alchemical_waters=waters, balance_atoms=[] if delta else [5])

    hybrid = build(-1. + 5e-9)
    states = [HybridState(.0), HybridState(.5, 1.5), HybridState(1.)]
    assert max(map(abs, total_charges(hybrid.system, states))) < 1e-8
    for wrong in (-1. + 2e-8, 1.):
        with pytest.raises(AlchemyError, match="opposite ion|monovalent"):
            build(wrong)


def test_alchemical_water_cannot_be_hot_or_repeated():
    edge, waters = _edge(2)
    with pytest.raises(AlchemyError, match="distinct cold water"):
        make_hybrid_system(*edge, alchemical_waters=waters, rest2=True, rest2_atoms=[waters[0][1]])
    with pytest.raises(AlchemyError, match="distinct cold water"):
        make_hybrid_system(*edge, alchemical_waters=waters[:1] * 2)


@pytest.mark.parametrize("gc", [False, True])
def test_grandfep_counts_only_exchangeable_waters_from_npt_to_trajectory(tmp_path, monkeypatch, gc):
    from test_water_swap import _compare_physical_endpoints

    from cufep.rbfe import water_start
    from cufep.rbfe.leg import hybrid_gcmc
    from cufep.sampling.gcncmc import GrandCanonicalMover
    from cufep.sampling.storage import LegStorage
    from cufep.sampling.swap_spec import water_swap_spec
    from cufep.sampling.trajectory import TrajectorySpec, export_trajectory
    from cufep.sampling.water_swap import WaterSwapMover
    from cufep.sampling.worker import LegSpec

    sampling = {"gcmc": {"ncmc": {}}} if gc else {"water_swap": {"enabled": True}}
    cfg, built, charge = _water_leg(sampling)
    hybrid, x = built.hybrid, built.hybrid.positions
    gcmc = hybrid_gcmc(cfg, built, "complex")
    if gc:
        spec = gcmc
    else:
        spec = water_swap_spec(cfg.sampling.water_swap, built.prep, ligand=built.ligand_a, core=hybrid.core)
    np.testing.assert_array_equal(spec.waters, np.arange(6, 12).reshape(2, 3))
    xml = mm.XmlSerializer.serialize(hybrid.system)
    states = [HybridState(0.), HybridState(1.)]
    wet = LegSpec("toy", xml, [s.to_dict() for s in states], len(x), protocol=HybridState.protocol,
                  backend="openmm", platform="Reference", seed=42)
    run = SimpleNamespace(job=SimpleNamespace(inline=True), device0=None, log=lambda _: None)
    configs = [(x, BOX, np.zeros_like(x))] * 2
    monkeypatch.setattr(water_start, "_restrained_npt", lambda *args: (configs, 2))
    starts, record = water_start.prepare_starts(run, built, wet, SimpleNamespace(states=states), configs, gcmc)
    assert record["npt_active_waters"] == 2
    assert record["active_waters"] == [1 if gc else 2] * 2
    arrays = [np.stack(a) for a in zip(*starts, strict=True)]
    water_start.check_starts(arrays, {"grandfep_npt": record}, gc, "openmm")
    ctx = reference_context(hybrid.system, x, BOX)
    set_state(ctx, HybridState(.42, 1.3))
    if gc:
        mover = GrandCanonicalMover(spec, ctx, 14, xml, 4.)
        mover.set_on(arrays[3][0])
        assert abs(_charges(ctx).sum()) < 1e-8
    else:
        mover = WaterSwapMover(ctx, spec.waters, spec.centre, 298.15, 3)
        _compare_physical_endpoints(mover, x, BOX)

    trajectory = TrajectorySpec.from_topology(1, built.prep["topology"], gcmc)
    store = LegStorage(tmp_path / "hrex", 2, 2)
    store.check_conditions({"trajectory": trajectory.conditions(), "settings": {"charge": charge},
                            "timestep_fs": 4., "steps_per_iteration": 625})
    store.set_meta(states=wet.states, iteration_ps=2.5)
    store.set_plan(0, 1)
    snapshots = SimpleNamespace(wrapped=arrays[0], box=[arrays[1]], won=[arrays[3]] if gc else None)
    store.append(np.zeros((2, 2)), [1, 0], [np.linalg.det(b) for b in arrays[1]],
                 trajectory=trajectory.snapshot(0, snapshots, 0, gc))
    store.close()
    export_trajectory(tmp_path, tmp_path / "export")
    end = json.loads((tmp_path / "export" / "window_001.jsonl").read_text())
    assert end["ghost_water_atoms"] == (spec.waters[~arrays[3][0]].tolist() if gc else [])
    assert end["alchemical_water_atoms"] == charge["alchemical_waters"]
    assert end["alchemical_ion"] == "Cl-"
