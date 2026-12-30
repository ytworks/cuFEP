"""The BAR optimizer sees pre-exchange energies and inherits post-exchange window starts."""
from types import SimpleNamespace

import numpy as np
import openmm as mm
import pytest

from cufep.engine.leg import LegRun
from cufep.engine.protocol import HYBRID
from cufep.rbfe.bar_sampling import sample_bar_round
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.states import hybrid_states_from_lambdas
from cufep.sampling.hrex import ReplicaExchangeSampler, keep_failure
from cufep.sampling.states import R_GAS
from cufep.sampling.worker import LegSpec
from cufep.workflow import md_work


def test_bar_round_preserves_worker_failure_and_requests_its_own_md_length(tmp_path, monkeypatch):
    requests = []
    control = SimpleNamespace(request_devices=lambda n, work: requests.append(work))
    job = SimpleNamespace(devices=[None], inline=True, control=control, oversubscription=1)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    run = LegRun(job, cfg, tmp_path, lambda _: None, 73)
    states = hybrid_states_from_lambdas([0., 1.], 1.)
    spec = LegSpec("edge", "system", [s.to_dict() for s in states], 1, protocol=HYBRID)
    configs = [(np.ones((1, 3)), 3. * np.eye(3), np.zeros((1, 3)))] * 2

    def fail(sampler, *args, **kwargs):
        keep_failure(sampler.failures_dir, "failed", {}, *configs[0])
        raise RuntimeError("mock worker failure")

    monkeypatch.setattr(ReplicaExchangeSampler, "run", fail)
    with pytest.raises(RuntimeError, match="mock worker failure"):
        sample_bar_round(run, spec, configs, iteration=1, n_samples=3, steps_per_sample=200)
    with np.load(tmp_path / "failures" / "failed.npz") as record:
        np.testing.assert_array_equal(record["positions"], configs[0][0])
    assert list(tmp_path.iterdir()) == [tmp_path / "failures"]
    assert requests == pytest.approx([2 * 3 * md_work(0.8, 1, cfg.sampling.time_per_iteration_ps)])


@pytest.mark.parametrize("barostat", ["isotropic", "membrane"])
def test_round_samples_all_windows_at_pressure_and_exchanges_neighbours_in_alternation(tmp_path, barostat):
    # U = x + lambda in kJ/mol gives unit acceptance for every proposed swap.
    # Different starting x and volumes label the three replicas through two short sweeps.
    system = mm.System()
    system.addParticle(12.)
    nb = mm.NonbondedForce()
    nb.addParticle(0., 0.3, 0.)
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.5)
    system.addForce(nb)
    states = hybrid_states_from_lambdas([0., 0.4, 1.], 1., lambda_path="grandfep")
    force = mm.CustomExternalForce("x + lambda_electrostatics_core")
    for name, value in states[0].as_parameters().items():
        force.addGlobalParameter(name, value)
    force.addParticle(0, [])
    system.addForce(force)
    spec = LegSpec("BAR", mm.XmlSerializer.serialize(system), [s.to_dict() for s in states], 1,
                   protocol=HYBRID, platform="Reference", backend="openmm", timestep_fs=1.,
                   barostat=barostat, barostat_frequency=1)
    job = SimpleNamespace(devices=[None], inline=True, control=None, oversubscription=1)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    run = LegRun(job, cfg, tmp_path, lambda _: None, 73)
    configs = [(np.array([[x, 0., 0.]]), b * np.eye(3), np.zeros((1, 3)))
               for x, b in [(0.25, 2.), (0.85, 2.5), (1.45, 3.)]]
    u, final = sample_bar_round(run, spec, configs, iteration=0, n_samples=2, steps_per_sample=2)
    assert u.shape == (3, 2, 3)
    # Replica indices by window are [0,1,2] -> [1,0,2] -> [1,2,0].
    kt = R_GAS * spec.temperature_K
    np.testing.assert_allclose(u[:, 0, 0] * kt, [0.25, 0.85, 1.45], atol=0.1)
    x = np.array([positions[0, 0] for positions, _, _ in final])
    np.testing.assert_allclose(x, [0.85, 1.45, 0.25], atol=0.1)
    # The last sample came just before exchanging windows 1 and 2. There is no pV in U.
    np.testing.assert_allclose(u[:, 1] * kt, x[[0, 2, 1], None] + [0., 0.4, 1.], atol=1.e-10, rtol=0)
    volumes = np.array([np.linalg.det(box) for _, box, _ in final])
    initial = np.array([2.5, 3., 2.]) ** 3
    np.testing.assert_allclose(volumes, initial, rtol=0.1)
    assert not np.allclose(volumes, initial)
    assert not list(tmp_path.iterdir())
