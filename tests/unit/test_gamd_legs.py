"""The GaMD regions of a leg and the force in the XML sent to a worker."""
from __future__ import annotations

import hashlib

import openmm as mm
import pytest
from conftest import build_hybrid_edge

from cufep.alchemy.gamd import GAMD_FORCE_NAME
from cufep.backends.base import clone_system
from cufep.config.schema import Config
from cufep.rbfe.config import RbfeConfig
from cufep.workflow import WorkflowError, alchemical_leg


def _check_regions(built, ligand, pocket=None):
    expected = {"ligand": sorted(ligand)}
    if pocket is not None:
        expected["pocket"] = sorted(pocket)
    assert {r["name"]: r["atom_indices"] for r in built.gamd["regions"]} == expected
    system = mm.XmlSerializer.deserialize(built.xml)
    force, = [f for f in system.getForces() if f.getName() == GAMD_FORCE_NAME]
    assert hashlib.sha256(mm.XmlSerializer.serialize(force).encode()).hexdigest() == built.gamd["sha256"]


@pytest.mark.parametrize("scale", [1, 1.5])
def test_abfe_pocket_uses_the_gamd_cutoff_only_in_the_complex(dipeptides_in_water, scale):
    system, top, pos, box, ligand, protein = dipeptides_in_water
    prep = {"topology": top, "positions": pos, "ligand": ligand, "protein": protein}
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                 "alchemy": {"torsion_softening": "off"},
                                 "sampling": {"rest2": {"scale": scale, "region": "ligand"},
                                              "gamd": {"enabled": True, "pocket_cutoff_nm": 5}}})

    def build(complex_leg):
        return alchemical_leg(cfg, clone_system(system), prep, box, None, complex_leg)

    _check_regions(build(True), ligand, protein)
    _check_regions(build(False), ligand)
    cfg.sampling.gamd.pocket_cutoff_nm = 0.05
    with pytest.raises(WorkflowError, match="selects no protein residues"):
        build(True)
    cfg.sampling.gamd.enabled = False
    plain = build(True)
    assert plain.gamd is None and GAMD_FORCE_NAME not in plain.xml


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("scale", [1, 1.5])
def test_rbfe_keeps_the_whole_hybrid_boost_when_waters_are_switched_off(tmp_path, monkeypatch, scale):
    from cufep.rbfe import prep
    from cufep.rbfe.leg import build_leg, hybrid_gcmc

    a, xa, la, b, xb, lb, core, box, (ta, tb) = build_hybrid_edge(with_topologies=True)
    ends = {"a": {"system_xml": mm.XmlSerializer.serialize(a), "positions": xa, "topology": ta,
                  "ligand": la, "solute": la, "protein": [], "box": box},
            "b": {"system_xml": mm.XmlSerializer.serialize(b), "positions": xb, "topology": tb, "ligand": lb},
            "core_map": core, "info": {"legs": {leg: {"barostat": "isotropic"} for leg in ("complex", "solvent")}}}
    monkeypatch.setattr(prep, "load_end_states", lambda *_: ends)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                     "sampling": {"rest2": {"scale": scale}, "gamd": {"enabled": True},
                                                  "terminal_flip": {"enabled": False}, "gcmc": {"ghost_waters": 4}}})
    for leg in ("complex", "solvent"):
        built = build_leg(cfg, tmp_path, leg)
        moves = hybrid_gcmc(cfg, built, leg)
        assert (moves is not None) == (leg == "complex")
        _check_regions(built, set(la) | set(built.hybrid.unique_new))
