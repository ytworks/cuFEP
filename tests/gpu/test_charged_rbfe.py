"""Charged hybrid energies and forces on cuPotential, stock mixed and tight double PME."""
from __future__ import annotations

import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from conftest import build_hybrid_edge
from test_charged_abfe import check_backends, ion_box
from test_gpu import needs_plugin

from cufep.alchemy.schedule import fixed_schedule
from cufep.rbfe.charge import prepare_charge
from cufep.rbfe.hybrid import make_hybrid_system

pytestmark = [pytest.mark.gpu, pytest.mark.cupotential, needs_plugin]


def _check(hybrid, box):
    states = fixed_schedule(["morph"], {"morph": 4}, rest2_scale=1.5).states
    check_backends(hybrid.system, states, hybrid.positions, box)


@pytest.mark.parametrize("change", [False, True], ids=["equal-charge", "two-opc-waters"])
def test_compensated_guest_in_a_box_of_salt(change):
    """Equal charge with a changing LJ well, or two transforming waters and a heated environment."""
    a, model, ff, ligand, pos, box, water = ion_box(-1, change)
    b = mm.XmlSerializer.clone(a)
    nb, = [f for f in b.getForces() if isinstance(f, mm.NonbondedForce)]
    _, sigma, eps = nb.getParticleParameters(ligand[0])
    nb.setParticleParameters(ligand[0], 1. if change else -1., sigma, eps * .8)
    model.positions = pos * u.nanometer
    core = {ligand[0]: ligand[0]}
    plan = {"formal_charges_e": [-1, 1 if change else -1], "water": water, "ion": "Cl-",
            "method": "water_to_ion" if change else "solvent_ions", "ion_min_distance_nm": .8}
    sites = prepare_charge(plan, model, a, ligand, model, b, ligand, core, ff, {})
    hybrid = make_hybrid_system(a, pos, ligand, b, pos, ligand, core, rest2=True,
                                rest2_atoms=[0] if change else [], alchemical_waters=sites.get("alchemical_waters", ()),
                                balance_atoms=() if change else sites["atoms"])
    _check(hybrid, box)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_toluene_to_phenolate_with_a_transforming_tip3p_water():
    """Exercise distinct insert/delete, hot and cold core offsets on the same oxygen."""
    ring = {**{i: i for i in range(1, 7)}, **{10 + k: 7 + k for k in range(5)}}
    a, pa, ia, b, pb, ib, core, box, (ta, tb) = build_hybrid_edge(
        "[O-]c1ccccc1", ring, box_nm=3.2, with_topologies=True)
    plan = {"formal_charges_e": [0, -1], "method": "water_to_ion", "ion": "Na+", "ion_min_distance_nm": .8}
    sites = prepare_charge(plan, app.Modeller(ta, pa * u.nanometer), a, ia,
                           app.Modeller(tb, pb * u.nanometer), b, ib, core, app.ForceField("amber14/tip3p.xml"), {})
    hybrid = make_hybrid_system(a, pa, ia, b, pb, ib, core, rest2=True, rest2_region="perturbed",
                                alchemical_waters=sites["alchemical_waters"])
    _check(hybrid, box)
