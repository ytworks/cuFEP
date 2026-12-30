"""GrandFEP keeps the ligand site common to both endpoints and follows an exact MC clock."""
import numpy as np
import openmm.app as app
import pytest

from cufep.rbfe.config import RbfeConfig
from cufep.sampling.swap_spec import grandfep_centre
from cufep.workflow import WorkflowError


def test_site_follows_shared_ligand_atom_across_pbc_even_if_dummy_is_closest():
    top = app.Topology()
    res = top.addResidue("LIG", top.addChain())
    for i in range(4):
        top.addAtom(f"C{i}", app.element.carbon, res)
    x = np.zeros((4, 3))
    x[:, 0] = [1.6, 2.9, 0.05, 0.25]
    prep = dict(topology=top, positions=x, box=np.eye(3) * 3.)
    ligand = [1, 2, 3]
    assert grandfep_centre(prep, ligand, core=[1, 3]) == 1
    assert grandfep_centre(prep, ligand, core=[1, 3], ligand_atom=2) == 3
    with pytest.raises(WorkflowError, match="common"):
        grandfep_centre(prep, ligand, core=[1, 3], ligand_atom=1)


BASE = {"system": {"protein": "p", "ligands": "l"}}


@pytest.mark.parametrize("field", ["grandfep", "switching_timestep_fs", "stages", "steps_per_stage", "center_atom"])
@pytest.mark.parametrize("gc", [False, True])
def test_removed_protocol_options_are_rejected(field, gc):
    options = {field: 1}
    sampling = {"gcmc": {"ncmc": options}} if gc else {"water_swap": {"enabled": True, **options}}
    with pytest.raises(ValueError, match=field):
        RbfeConfig.model_validate({**BASE, "sampling": sampling})


@pytest.mark.parametrize("bad,reason", [
    ({"gcmc": {"ncmc": {}, "ghost_waters": 120}}, "automatic ghosts"),
    ({"gcmc": {"ncmc": {}}, "equilibration_ns": 0.614, "time_per_iteration_ps": 2.}, "200-step"),
    ({"gcmc": {"ncmc": {}}, "exchange": "none"}, "hrex"),
    ({"water_swap": {"enabled": True, "radius_nm": 0.0}}, "radius_nm"),
    ({"gcmc": {"ncmc": {"radius_nm": float("nan")}}}, "radius_nm"),
])
def test_prevent_a_different_protocol_being_recorded_as_grandfep(bad, reason):
    with pytest.raises(ValueError, match=reason):
        RbfeConfig.model_validate({**BASE, "sampling": bad})


def test_default_protocol_and_exact_slot_boundary():
    default = RbfeConfig.model_validate(BASE).sampling
    assert default.gcmc.enabled and default.water_switch is None and not default.water_swap.enabled
    for settings in ({}, {"enabled": True}):
        cfg = RbfeConfig.model_validate({**BASE, "sampling": {"gcmc": {"ncmc": settings},
                                         "equilibration_ns": 0.6144, "time_per_iteration_ps": 0.8}})
        assert cfg.sampling.water_switch.model_dump() == {"radius_nm": 0.85}
        assert cfg.sampling.gcmc.interval_ps == 25.6


@pytest.mark.parametrize("settings", [{}, {"ncmc": {}}])
def test_automatic_bulk_water_values_require_the_calibrated_salt_concentration(settings):
    data = {**BASE, "thermodynamics": {"ionic_strength_M": 0.20}}
    with pytest.raises(ValueError, match="ionic_strength_M"):
        RbfeConfig.model_validate({**data, "sampling": {"gcmc": settings}})
    explicit = {**settings, "standard_volume_nm3": 0.0303, "excess_chemical_potential_kcal_per_mol": -6.1}
    RbfeConfig.model_validate({**data, "sampling": {"gcmc": explicit}})


def test_water_protocol_refuses_bad_calibration_or_missing_npt_moves_before_preparation():
    with pytest.raises(ValueError, match="ionic_strength_M"):
        RbfeConfig.model_validate({**BASE, "thermodynamics": {"ionic_strength_M": float("nan")}})
    with pytest.raises(ValueError, match="barostat_frequency"):
        RbfeConfig.model_validate({**BASE, "sampling": {"water_swap": {"enabled": True}},
                                   "dynamics": {"barostat_frequency": 50}})


@pytest.mark.parametrize("placement", ["overlap", "bar"])
def test_gc_windows_are_prepared_in_npt_even_when_production_has_a_fixed_cell(placement):
    schedule = {"start_configurations": "precalculation",
                "adaptive": {"placement": placement, "window_ps": {"complex": .04, "solvent": 1.},
                             "equilibration_ps": 0., "sample_interval_ps": .004}}
    base = {**BASE, "lambda_schedule": schedule}
    RbfeConfig.model_validate(base)  # instantaneous GCMC keeps the cell fixed from pre-equilibration
    with pytest.raises(ValueError, match="barostat_frequency"):
        RbfeConfig.model_validate({**base, "sampling": {"gcmc": {"ncmc": {}}}})
