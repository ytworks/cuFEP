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


@pytest.mark.parametrize("bad", [{"water_swap": {"enabled": True, "grandfep": True, "switching_timestep_fs": 1}},
                                  {"gcmc": {"ncmc": {"grandfep": True}, "ghost_waters": 120}},
                                  {"gcmc": {"ncmc": {"grandfep": True}}, "equilibration_ns": 0.614},
                                  {"gcmc": {"ncmc": {"grandfep": True}}, "exchange": "none"}])
def test_prevent_a_different_protocol_being_recorded_as_grandfep(bad):
    with pytest.raises(ValueError, match="grandfep"):
        RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "sampling": bad})
