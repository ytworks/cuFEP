"""Retain the supplied chemistry in the public receptor structures."""
from __future__ import annotations

import math

import openmm as mm
import openmm.unit as u
import pytest

from cufep.prep.forcefield import ForceFieldSpec, make_forcefield
from cufep.rbfe.config import load_rbfe_config
from cufep.run import prepare_protein_and_settings
from cufep.workflow import _solute_of

pytestmark = pytest.mark.needs("openff.toolkit", "openff.nagl", "rdkit", "pdbfixer", "openmmforcefields")


@pytest.mark.parametrize("protocol,residue,q", [("cdk2_charge", "TPO", -2), ("thrombin_core_relative", "X01", -5)])
def test_ross_modified_receptor_atoms_and_charges(repo, protocol, residue, q):
    cfg = load_rbfe_config(repo / f"benchmarks/protocols/{protocol}.yaml")
    _, _, protein = prepare_protein_and_settings(cfg, cfg.system.protein)
    ff = make_forcefield(ForceFieldSpec.from_config(cfg.forcefield), protein.cofactors)
    system = ff.createSystem(protein.topology)
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    modified, = [r for r in protein.topology.residues() if r.name == residue]
    atoms = list(modified.atoms())
    assert {a.index for a in atoms} <= set(_solute_of(protein.topology, [])["protein"])
    assert math.fsum(nb.getParticleParameters(a.index)[0].value_in_unit(u.elementary_charge)
                     for a in atoms) == pytest.approx(q, abs=1e-8)
    if residue == "X01":
        assert len(atoms) == 159 and sum(a.element.symbol == "S" for a in atoms) == 1
        # These waters also have chain ID I. They are still independent waters.
        assert {"3130", "3151"} <= {r.id for r in protein.topology.residues() if r.name == "HOH"}
    else:
        assert sum(a.element.symbol == "P" for a in atoms) == 1
        assert sum((a.residue == modified) != (b.residue == modified)
                   for a, b in protein.topology.bonds()) == 2
