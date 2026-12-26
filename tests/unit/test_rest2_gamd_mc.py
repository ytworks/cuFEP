"""Detailed balance of a terminal flip and both stages of GCMC on a boosted hybrid."""
from unittest.mock import Mock

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest
from conftest import potential, reference_context
from test_relocation_mc import nonbonded
from test_rest2_gamd import _hybrid_end

from cufep.alchemy.gamd import GAMD_GROUP, install_gamd
from cufep.engine.protocol import make_state_evaluator
from cufep.rbfe.hybrid import make_hybrid_system
from cufep.rbfe.states import HybridState
from cufep.sampling.gcmc import GcmcMover, GcmcSpec, ghosts_off, hybrid_parameters
from cufep.sampling.hrex import mix_replicas
from cufep.sampling.states import R_GAS, set_state
from cufep.sampling.terminal_flip import FlipGroup, FlipMover, FlipSpec, half_turn

BOX = np.eye(3) * 3
TEMPERATURE = 298.15
BETA = 1 / (R_GAS * TEMPERATURE)
STATE = HybridState(0.45, 1.45, gamd=((40.0, 0.015),))


def _end(second):
    """Three uncharged, three-site waters. Only the oxygen has Lennard-Jones interactions."""
    system, x, ligand = _hybrid_end(second)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    for oxygen in ([0.54, -0.19, 0], [0.54, 1.2, 0], [1.8, 1.8, 1.8]):
        x = np.vstack((x, oxygen + np.array([[0, 0, 0], [0.0957, 0, 0], [-0.024, 0.0927, 0]])))
        for mass, epsilon in ((16, 0.6), (1, 0), (1, 0)):
            system.addParticle(mass)
            nb.addParticle(0, 0.3, epsilon)
    return system, x, ligand


@pytest.fixture
def boosted():
    hybrid = make_hybrid_system(*_end(False), *_end(True), {i: i for i in range(6)}, rest2=True,
                                rest2_region="perturbed", dummy_bonded_terms="separated")
    system, ligand = hybrid.system, np.array(hybrid.ligand_atoms)
    install_gamd(system, ligand, (), hybrid.bonds, hybrid=True, hot_atoms=hybrid.rest2_ligand_atoms)
    q, sigma, epsilon = nonbonded(system).T
    mass = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(len(q))])
    spec = GcmcSpec(waters=np.arange(8, 17).reshape(3, 3), ligand=ligand, ligand_heavy=ligand,
                    radius_nm=0.6, charge=q, sigma=sigma, epsilon=epsilon, mass=mass, cutoff_nm=0.9,
                    softcore_alpha=0.5, softcore_b=1, temperature_K=TEMPERATURE, interval_ps=4.0,
                    attempts=1, batch_size=1, excess_chemical_potential_kj_per_mol=-6.09 * 4.184,
                    standard_volume_nm3=0.030345, ghosts=np.array([2]), hybrid=hybrid_parameters(hybrid, ligand))
    ghosts_off(system, spec.waters[2])
    ctx = reference_context(system, hybrid.positions, BOX)
    ctx.setVelocities(np.random.default_rng(6).normal(size=hybrid.positions.shape))
    set_state(ctx, STATE)
    return ctx, spec


def _snapshot(ctx):
    st = ctx.getState(getPositions=True, getVelocities=True)
    return (st.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
            st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer))


def test_flip_uses_the_boost_difference_once_and_rejection_restores_the_configuration(boosted):
    ctx, spec = boosted
    # Both terminal atoms, one unique to A and one to B, turn together.
    group = FlipGroup(anchor=4, pivot=5, mobile=(6, 17))
    mover = FlipMover(FlipSpec([group], TEMPERATURE, 4.0), ctx, seed=5)
    x, v, box = _snapshot(ctx)
    y, rotation = half_turn(x, box, group)

    def energies(pos):
        ctx.setPositions(pos)
        return potential(ctx, ~(1 << GAMD_GROUP)), potential(ctx, {GAMD_GROUP})

    base, boost = energies(x)
    other_base, other_boost = energies(y)
    assert abs(boost - other_boost) > 0.01
    log_r = -BETA * (other_base - base + other_boost - boost)
    if log_r > 0:  # try the uphill direction first
        x, y, log_r = y, x, -log_r
    ctx.setPositions(x)
    assert log_r < -1e-3
    mover.rng = Mock()
    mover.rng.integers.return_value = 0
    mover.rng.random.side_effect = [np.exp(log_r + 1e-4), np.exp(log_r - 1e-4), 0.99]
    rejected = mover.attempt(STATE)
    assert not rejected["accepted"] and rejected["log_r"] == pytest.approx(log_r)
    for current, saved in zip(_snapshot(ctx), (x, v, box), strict=True):
        np.testing.assert_array_equal(current, saved)
    assert mover.attempt(STATE)["accepted"]
    turned, velocity, _ = _snapshot(ctx)
    np.testing.assert_allclose(turned, y, atol=1e-12)
    np.testing.assert_allclose(velocity[[6, 17]], v[[6, 17]] @ rotation.T)
    np.testing.assert_array_equal(velocity[spec.waters], v[spec.waters])
    back = mover.attempt(STATE)
    assert back["accepted"] and back["log_r"] == pytest.approx(-log_r)
    for current, saved in zip(_snapshot(ctx), (x, v, box), strict=True):
        np.testing.assert_allclose(current, saved, atol=1e-12)


def _insertion(first, second):
    """Choose one pose inside the sphere and the uniforms for the two Metropolis decisions."""
    rng = Mock()
    rng.integers.return_value = np.array([1])
    rng.choice.return_value = 2
    rng.normal.side_effect = [np.array([[0., 0., 1.]]), np.array([[0., 1., 0., 0.]])]
    rng.random.side_effect = [np.array([(0.5 / 0.6) ** 3]), np.array([first]), second]
    return rng


def test_gcmc_rejects_at_either_test_and_has_the_grand_canonical_forward_reverse_ratio(boosted):
    ctx, spec = boosted
    mover = GcmcMover(spec, ctx, seed=7)
    x, v, box = _snapshot(ctx)
    on = mover.on
    configuration = mover.configuration(x, box, STATE, on)
    assert on.sum() == 2 and configuration["inside"].tolist() == [0]
    adams = BETA * (-6.09 * 4.184) + np.log(4 * np.pi * 0.6 ** 3 / (3 * 0.030345))
    assert mover.b == pytest.approx(adams) and mover.beta == pytest.approx(BETA)
    mover.rng = _insertion(0.5, 0.5)
    trial = mover.trials(configuration, 1)
    stand_in = trial["u"][0]
    first = adams - np.log(2) - BETA * stand_in  # n + 1 in the sphere, three in the box
    assert trial["log_p"][0] == pytest.approx(first)

    # Measure the true cost directly with both the nonbonded and hybrid LJ switches on.
    before, boost = potential(ctx), potential(ctx, {GAMD_GROUP})
    y = x.copy()
    y[spec.waters[2]] = trial["poses"][0]
    ctx.setPositions(y)
    mover.set_on(np.ones(3, dtype=bool))
    delta = potential(ctx) - before
    assert boost > 0 and potential(ctx, {GAMD_GROUP}) == pytest.approx(boost)
    second = -BETA * (delta - stand_in)
    assert first < -1e-5 and second < -1e-5  # only the full energy weakens the attraction by REST2
    ctx.setPositions(x)
    mover.set_on(on)

    # Probe just above and below each acceptance threshold. The second rejection
    # has already changed the ghost mask and the coordinates in the live Context.
    for a, b, draws in ((1, -1, 2), (-1, 1, 3)):
        mover.rng = _insertion(np.exp(first + a * 1e-6), np.exp(second + b * 1e-6))
        counts = mover.attempt(STATE)
        assert mover.rng.random.call_count == draws
        assert counts["insertions_accepted"] == 0 and counts["waters_in_the_sphere"] == 1
        np.testing.assert_array_equal(mover.on, on)
        np.testing.assert_array_equal(mover.switch.on, on)
        for current, saved in zip(_snapshot(ctx), (x, v, box), strict=True):
            np.testing.assert_array_equal(current, saved)
        assert potential(ctx) == pytest.approx(before, abs=1e-8)
    mover.rng = _insertion(np.exp(first - 1e-6), np.exp(second - 1e-6))
    counts = mover.attempt(STATE)
    assert counts["insertions_accepted"] == 1 and counts["waters_in_the_sphere"] == 2
    assert mover.on.all() and mover.switch.on.all()
    np.testing.assert_allclose(_snapshot(ctx)[0], y)
    assert potential(ctx) - before == pytest.approx(delta)

    def deletion():
        rng = Mock()
        rng.integers.side_effect = [np.array([0]), np.array([1])]  # second of the two waters inside
        rng.random.side_effect = [np.array([0.99]), 0.99]
        return rng

    mover.rng = deletion()
    reverse = mover.trials(mover.configuration(y, box, STATE, mover.on), 1)
    assert reverse["delete"][0] == 2 and reverse["u"][0] == pytest.approx(-stand_in)
    assert reverse["log_p"][0] == pytest.approx(-first)
    mover.rng = deletion()
    counts = mover.attempt(STATE)
    assert counts["deletions_accepted"] == 1 and counts["waters_in_the_sphere"] == 1
    np.testing.assert_array_equal(mover.on, on)
    np.testing.assert_array_equal(mover.switch.on, on)
    assert potential(ctx) == pytest.approx(before, abs=1e-8)
    assert first + second == pytest.approx(adams - np.log(2) - BETA * delta)


def test_exchange_cancels_the_common_reservoir_and_only_configuration_independent_boost_differences(boosted):
    ctx, spec = boosted
    mover = GcmcMover(spec, ctx, seed=7)
    x, _, box = _snapshot(ctx)
    y, _ = half_turn(x, box, FlipGroup(anchor=4, pivot=5, mobile=(6, 17)))
    states = [HybridState(0), STATE, HybridState(0.73, 1.27, gamd=((34., 0.009),)), HybridState(1)]
    evaluator = make_state_evaluator(ctx, states, TEMPERATURE, None)

    def frame(pos, on):
        mover.set_on(on)
        ctx.setPositions(pos)
        reduced, _ = evaluator.reduced_potentials(restore=STATE)
        direct, boosts = [], []
        for state in states[1:3]:
            set_state(ctx, state)
            direct.append(BETA * (potential(ctx) - spec.excess_chemical_potential_kj_per_mol * mover.on.sum()))
            boosts.append(BETA * potential(ctx, {GAMD_GROUP}))
        set_state(ctx, STATE)
        return reduced[1:3], np.array(direct), np.array(boosts)

    first = frame(x, [True, True, False])
    for changed, pos in ((False, x), (True, y)):
        second = frame(pos, [False, True, False])
        u, grand, boost = (np.stack(pair) for pair in zip(first, second, strict=True))

        def ratio(pair):
            return pair[0, 0] + pair[1, 1] - pair[0, 1] - pair[1, 0]

        # Two real waters vs one. The chemical potential term is a constant per row.
        assert ratio(u) == pytest.approx(ratio(grand), abs=1e-7)
        if not changed:
            assert ratio(boost) == pytest.approx(0, abs=1e-10)
            continue
        assert abs(ratio(boost)) > 0.001
        log_p = -abs(ratio(grand))
        assert -100 < log_p < -1e-4
        order = np.array([0, 1] if ratio(grand) < 0 else [1, 0])
        rng = Mock()
        rng.integers.return_value = np.array([[0, 1]])
        for offset, accept in ((1e-5, False), (-1e-5, True)):
            rng.random.return_value = np.array([np.exp(log_p + offset)])
            after, accepted, attempts = mix_replicas(u, order, rng, n_attempts=1)
            assert attempts == 1 and accepted == int(accept)
            np.testing.assert_array_equal(after, order[::-1] if accept else order)
