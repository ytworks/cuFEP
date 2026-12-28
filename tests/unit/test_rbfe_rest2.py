"""RBFE P1 controls. All energies use single configurations on OpenMM Reference."""
from __future__ import annotations

import math

import numpy as np
import openmm as mm
import pytest
from conftest import build_hybrid_edge, potential, reference_context

from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.hybrid import make_hybrid_system
from cufep.rbfe.leg import hybrid_settings
from cufep.rbfe.states import HybridState
from cufep.sampling.states import set_state
from cufep.workflow import equil_made_with


def config(**sampling):
    return RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"}, "sampling": sampling})


def test_p1_settings_and_reuse():
    old = config()
    disabled = config(rest2={"normalize_improper_order": False}, record_amides=False)
    alternative = config(rest2={"normalize_improper_order": True}, record_amides=True)
    original = old.model_dump(mode="json")
    assert original == disabled.model_dump(mode="json")
    assert "normalize_improper_order" not in original["sampling"]["rest2"]
    assert "record_amides" not in original["sampling"]
    assert RbfeConfig.model_validate(alternative.model_dump(mode="json")) == alternative
    for leg in ("complex", "solvent"):
        assert hybrid_settings(old, leg) == hybrid_settings(disabled, leg)
        assert hybrid_settings(alternative, leg)["sampling.rest2"]["normalize_improper_order"]
        # Neither the region nor the observation changes the unheated pre-equilibration.
        assert equil_made_with(old, leg, False, 10) == equil_made_with(alternative, leg, False, 10)
    for setting in ({"region": "ligand"}, {"region": "pocket"}, {"scale": 1}):
        with pytest.raises(ValueError, match="normalize_improper_order"):
            config(rest2={**setting, "normalize_improper_order": True})


@pytest.fixture(scope="module")
def edge():
    return build_hybrid_edge()


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("phase", [0.0, math.pi, 0.2])
def test_improper_selection_and_unchanged_force_terms(edge, phase):
    sa, xa, ia, sb, xb, ib, mapping, box = edge
    options = dict(rest2=True, rest2_region="perturbed")
    control = make_hybrid_system(*edge[:-1], **options)
    cold = set(control.core) - set(control.rest2_ligand_atoms)
    # Add one matched improper in the ring that includes cold atoms, in opposite orders.
    a, b = (mm.XmlSerializer.clone(s) for s in (sa, sb))
    force_a, force_b = (next(f for f in s.getForces() if isinstance(f, mm.PeriodicTorsionForce)) for s in (a, b))
    atoms = next(q for k in range(force_a.getNumTorsions())
                 if set(q := tuple(force_a.getTorsionParameters(k)[:4])) <= set(mapping) and set(q) & cold
                 and any(all(tuple(sorted((c, i))) in control.bonds for i in q if c != i) for c in q))
    force_a.addTorsion(*atoms, 2, phase, 1.234)
    i, j, k, m = (mapping[index] for index in atoms)
    swapped = (i, k, j, m)
    term = force_b.addTorsion(*swapped, 2, phase, 1.234)
    args = (a, xa, ia, b, xb, ib, mapping)
    default = make_hybrid_system(*args, **options)
    normalized = make_hybrid_system(*args, normalize_improper_order=True, **options)
    assert set(default.rest2_ligand_atoms) == set(control.rest2_ligand_atoms) | set(atoms)
    expected = default if phase == 0.2 else control
    assert normalized.rest2_ligand_atoms == expected.rest2_ligand_atoms
    for lam in (0.0, 0.5, 1.0):
        energies = []
        for hybrid in (default, normalized):
            ctx = reference_context(hybrid.system, hybrid.positions, box)
            set_state(ctx, HybridState(lam))
            energies.append(potential(ctx))
        assert energies[0] == pytest.approx(energies[1], abs=1e-6)
    if phase == 0.0:
        for parameters in ((3, phase, 1.234), (2, 0.1, 1.234), (2, phase, 1.233)):
            force_b.setTorsionParameters(term, *swapped, *parameters)
            changed = make_hybrid_system(*args, normalize_improper_order=True, **options)
            assert changed.rest2_ligand_atoms == default.rest2_ligand_atoms
        force_b.setTorsionParameters(term, *swapped, 2, phase, 1.234)
        force_b.addTorsion(*swapped, 2, phase, 1.234)
        doubled = make_hybrid_system(*args, normalize_improper_order=True, **options)
        assert doubled.rest2_ligand_atoms == default.rest2_ligand_atoms


@pytest.mark.needs("rdkit")
def test_amides_use_each_ligand_mapping_and_periodic_coordinates():
    from types import SimpleNamespace

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from cufep.rbfe.amides import amide_columns, amide_site
    from cufep.sampling.site import site_numbers

    a, b = (Chem.AddHs(Chem.MolFromSmiles(smiles)) for smiles in ("CC(=O)NC", "CN(C)C(=O)C"))
    for ligand in (a, b):
        assert AllChem.EmbedMolecule(ligand, randomSeed=127) == 0
    mapping = {0: 5, 1: 3, 2: 4, 3: 1, 4: 0}
    columns = amide_columns(a, b, mapping)
    assert [c["atoms"] for c in columns] == [[2, 1, 3, 4], [4, 3, 1, 0], [4, 3, 1, 2]]
    assert [c["opposite_end"] for c in columns] == ["amide", "amide", "dummy"]
    hybrid = SimpleNamespace(a_to_hybrid={i + 10: i + 10 for i in range(5)},
                             b_to_hybrid={**{j + 40: i + 10 for i, j in mapping.items()}, 42: 23})
    built = SimpleNamespace(ligand_a=range(10, 15), ligand_b=range(40, 46), hybrid=hybrid)
    site = amide_site(columns, built)
    assert site["torsions"] == [[12, 11, 13, 14], [12, 11, 13, 14], [12, 11, 13, 23]]
    positions = np.zeros((24, 3))
    for j in range(6):
        positions[hybrid.b_to_hybrid[j + 40]] = b.GetConformer().GetPositions()[j] / 10
    positions[11] += [0, 0, 3]
    angles = site_numbers(positions, 3 * np.eye(3), site)
    assert angles[1:] == pytest.approx([c["reference_rad"] for c in columns[1:]], abs=1e-6)
    assert angles[0] == angles[1]


def test_amide_record_follows_replicas_before_exchange_and_skips_dummies(tmp_path):
    from cufep.rbfe.amides import amide_numbers
    from cufep.sampling.storage import ConditionsError, LegStorage, read_samples

    # The input pose is just below pi. Crossing -pi is not isomerization.
    columns = [{"end": "a", "atoms": [0, 1, 2, 3], "reference_rad": 3.1, "opposite_end": "dummy"}]
    conditions = {"settings": {"sampling.record_amides": columns},
                  "states": [HybridState(x).to_dict() for x in (0, 0.5, 1)]}
    store = LegStorage(tmp_path, 3, 3)
    store.check_conditions(conditions)
    # (window by replica, angle by window). Replica 0 stays near pi when it swaps to window 1,
    # then changes isomer there. A return from a dummy window never counts as a transition.
    for assignment, angles in [([0, 1, 2], [0., 0., 0.]),  # equilibration
                               ([0, 1, 2], [-3., 0., 0.]),
                               ([1, 2, 0], [0., 3., 0.]),
                               ([1, 0, 2], [-3., 0., 0.])]:
        store.append(np.zeros((3, 3)), np.array(assignment), np.ones(3), site=np.array(angles)[:, None],
                     states_after=np.array([2, 1, 0]))
    store.close()
    samples = read_samples(tmp_path)
    record = amide_numbers(samples, 1, samples["attrs"]["conditions"])[0]
    assert record["flipped_fraction_by_window"] == [1 / 3, 2 / 3, None]
    assert record["transitions_by_replica"] == [1, 0, 0]
    assert record["valid_pairs_by_replica"] == [2, 0, 0]
    with pytest.raises(ConditionsError):
        LegStorage(tmp_path, 3, 3).check_conditions({**conditions, "settings": {}})
    assert amide_numbers({}, 0, {}) is None
    assert amide_numbers({}, 0, {"settings": {"sampling.record_amides": []}}) == []


def test_ladders_at_initial_and_added_windows(monkeypatch, repo):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    from rbfe_rest2 import LADDERS, ladder

    for profile, peak in LADDERS:
        scales = [s.rest2_scale for s in ladder([0., .45, .5, .55, 1.], profile, peak)]
        maximum = 1 + (peak - 1) * .9 if profile == "linear" else peak**.9
        assert scales == pytest.approx([1., maximum, peak, maximum, 1.])
