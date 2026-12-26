"""The same calibration limits and preflight checks through both commands."""
from __future__ import annotations

import pytest
import yaml
from click.testing import CliRunner

from cufep.cli import main
from cufep.config.schema import Config
from cufep.rbfe.config import RbfeConfig


def _input(relative, **settings):
    return {"system": {"protein": "p.pdb", "ligands" if relative else "ligand": "l.sdf"},
            "sampling": {"gamd": {"enabled": True}, "rest2": {"scale": 1}}, **settings}


@pytest.mark.parametrize("relative", [False, True])
def test_gamd_needs_two_complete_sampling_intervals_at_the_actual_timestep(relative):
    # At 3 fs one sample takes 167 steps. 101 ps rounds to 33667 steps and the discarded
    # part to 33333, leaving exactly 334. One MD step less cannot give a variance.
    data = _input(relative, dynamics={"timestep_fs": 3.0})
    data["sampling"]["gamd"]["calibration_ns"] = 0.101
    model = RbfeConfig if relative else Config
    cfg = model.model_validate(data)
    assert cfg.sampling.gamd.calibration_steps(3.0) == (33333, 2, 167)
    assert cfg.sampling.gamd.calibration_steps(2.0) == (50000, 2, 250)
    data["sampling"]["gamd"]["calibration_ns"] -= 0.000003
    with pytest.raises(ValueError, match="calibration_ns"):
        model.model_validate(data)


@pytest.mark.parametrize("relative", [False, True])
def test_enabling_gamd_preserves_every_other_setting(relative):
    model = RbfeConfig if relative else Config
    data = _input(relative, sampling={})
    expected = model.model_validate(data).model_dump()
    assert expected["sampling"]["rest2"]["scale"] > 1 and not expected["sampling"]["gamd"]["enabled"]
    data["sampling"]["gamd"] = {"enabled": True}
    expected["sampling"]["gamd"]["enabled"] = True
    assert model.model_validate(data).model_dump() == expected


@pytest.mark.parametrize("relative, changes, message", [
    (False, {"sampling": {"gamd": {"enabled": True}, "rest2": {"scale": float("inf")}}}, "sampling.rest2.scale"),
    (True, {"sampling": {"gamd": {"enabled": True}, "rest2": {"scale": float("inf")}}}, "sampling.rest2.scale"),
    (False, {"alchemy": {"restraint_schedule": "sequential"},
             "sampling": {"gamd": {"enabled": True}, "rest2": {"scale": 1}, "boosted_end_replicas": 1}},
     "boosted_end_replicas"),
    (False, {"receptor_reorganization": {"mode": "confine_release"}}, "receptor_reorganization"),
    (False, {"lambda_schedule": {"mode": {"complex": "adaptive", "solvent": "thermodynamic_length"}}},
     "thermodynamic_length"),
    # An iteration has 27500 steps, but calibration only 25250. A window sharing a Context
    # with another can therefore miss all of its barostat moves.
    (False, {"lambda_schedule": {"mode": "fixed"}, "dynamics": {"barostat_frequency": 26000},
             "sampling": {"rest2": {"scale": 1}, "gamd": {"enabled": True, "calibration_ns": 0.101},
                          "time_per_iteration_ps": 110}}, "25250 MD step"),
    (True, {"lambda_schedule": {"mode": "fixed", "windows": {"complex": 3, "solvent": [0.0, 1.0]}}},
     "intermediate window in the solvent leg"),
    (True, {"lambda_schedule": {"adaptive": {"initial_windows": 2}}}, "intermediate window"),
    (True, {"lambda_schedule": {"mode": "fixed", "windows": [1e-10, 0.5, 1]}}, "exact endpoints"),
    (False, {"lambda_schedule": {"mode": "fixed", "windows": {
        "solvent": {"discharge": [0, 0.3, 0.9999999999], "vanish": 4}}}}, "exact endpoints"),
])
def test_incompatible_gamd_run_is_refused_before_any_write(tmp_path, relative, changes, message):
    config, out = tmp_path / "config.yaml", tmp_path / "run"
    config.write_text(yaml.safe_dump(_input(relative, **changes)))
    command = ["rbfe", "run"] if relative else ["run"]
    result = CliRunner().invoke(main, [*command, str(config), "-o", str(out)])
    assert result.exit_code == 1 and message in result.output, result.output
    assert not out.exists()
