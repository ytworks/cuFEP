"""Charged relative transformations with stock OpenMM."""
from __future__ import annotations

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import potential, reference_context
from test_rbfe_run import _config, _protein

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap")


def _charged_pair(tmp_path, monkeypatch, second):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    from cufep.prep.ligand import load_ligands

    mols = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in ("[O-]c1ccccc1", second)]
    with Chem.SDWriter(str(tmp_path / "ligands.sdf")) as writer:
        for name, mol in zip(("A", "B"), mols):
            mol.SetProp("_Name", name)
            AllChem.EmbedMolecule(mol, randomSeed=11)
            if name == "A":
                for i, p in enumerate(mol.GetConformer().GetPositions() + [16, 14, 16]):
                    mol.GetConformer().SetAtomPosition(i, p.tolist())
            else:
                rdMolAlign.AlignMol(mol, mols[0], atomMap=[(i, i) for i in range(7)])
            writer.write(mol)
    monkeypatch.setattr("cufep.prep.ligand.assign_partial_charges",
                        lambda lig, *args, **kwargs: lig.offmol.assign_partial_charges("gasteiger"))
    return load_ligands(tmp_path / "ligands.sdf")


@pytest.mark.parametrize("second,reverse", [("[O-]c1ccccc1F", False), ("Oc1ccccc1", False), ("Oc1ccccc1", True),
                                             ("[NH3+]c1ccccc1", False), ("[NH3+]c1ccccc1", True)])
def test_both_legs_of_an_anion_have_neutral_endpoints(tmp_path, monkeypatch, second, reverse):
    from cufep.rbfe.leg import build_leg, hybrid_leg_spec
    from cufep.rbfe.prep import prepare_edge, prepared_edge
    from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
    from cufep.sampling.states import set_state
    from cufep.workflow import WorkflowError

    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    cfg.solvation.padding_solvent_nm = 1.0
    a, b = _charged_pair(tmp_path, monkeypatch, second)
    if reverse:
        a, b = b, a
        cfg.sampling.rest2.region = "ligand"
    delta = b.formal_charge - a.formal_charge
    cfg.sampling.gcmc.enabled = False
    if delta:
        cfg.alchemy.charge_change = "water_to_ion"
    if abs(delta) == 2:
        cfg.alchemy.dummy_bonded_terms = "all"
    edge = tmp_path / "edge"
    info = prepare_edge(cfg, a, b, _protein(), edge, "cube")
    assert info == prepared_edge(cfg, a, b, edge, "cube")
    for leg in ("complex", "solvent"):
        waters = info["legs"][leg]["charge"].get("alchemical_waters", [])
        assert len(waters) == abs(delta)
        built = build_leg(cfg, edge, leg)
        ctx = reference_context(built.hybrid.system, built.prep["positions"], built.prep["box"])
        nb, = [f for f in built.hybrid.system.getForces() if isinstance(f, mm.NonbondedForce)]
        base = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                         for i in range(nb.getNumParticles())])
        states = [HybridState(0), HybridState(0.17, 1.2), HybridState(0.5, 1.5), HybridState(0.79, 1.25),
                  HybridState(1)]
        spec = hybrid_leg_spec(cfg, built, None, leg, leg, [s.to_dict() for s in states], "openmm", 2., 100)
        records = spec.conditions()["charge_totals_e"]
        if not delta:
            assert spec.settings["charge"]["method"] == "none"
            assert not spec.charge_solute and not built.hybrid.balance_atoms
        evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
        fast, _ = evaluator.reduced_potentials()
        for state, row, value in zip(states, records, fast):
            x = state.lambda_hybrid
            set_state(ctx, state)
            q = base.copy()
            for i in range(nb.getNumParticleParameterOffsets()):
                param, atom, dq, _, _ = nb.getParticleParameterOffset(i)
                q[atom] += dq * ctx.getParameter(param)
            assert np.isfinite(value)
            assert value == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
            assert row == pytest.approx(q.sum(), abs=1e-8)
            if delta or x in (0, 1):
                assert q.sum() == pytest.approx(0.0, abs=1e-8)
            if x in (0, 1):
                assert q[built.prep["ligand"]].sum() == pytest.approx(a.formal_charge + x * delta)
                if x:
                    for water in waters:
                        assert q[water] == pytest.approx([-np.sign(delta), 0.0, 0.0], abs=1e-8)
        del evaluator, ctx
    if delta:
        cfg.alchemy.charge_change = "none"
        with pytest.raises(WorkflowError, match="water_to_ion"):
            prepared_edge(cfg, a, b, edge, "cube")
        assert prepared_edge(cfg, a, b, edge, "cube", selected=False) == info
        minimum = cfg.alchemy.ion_min_distance_nm
        cfg.alchemy.ion_min_distance_nm += .1
        with pytest.raises(WorkflowError, match="other inputs or settings"):
            prepared_edge(cfg, a, b, edge, "cube", selected=False)
        cfg.alchemy.ion_min_distance_nm = minimum
    else:
        cfg.alchemy.same_charge_balance = "solvent_ions"
        assert prepared_edge(cfg, a, b, edge, "cube", selected=False) == info
        with pytest.raises(WorkflowError, match="other inputs or settings"):
            prepared_edge(cfg, a, b, edge, "cube")
    endpoint = edge / "prep" / "complex_b_system.xml"
    endpoint.write_bytes(endpoint.read_bytes() + b" ")
    with pytest.raises(WorkflowError, match="compensating sites"):
        prepared_edge(cfg, a, b, edge, "cube", selected=False)


def test_only_one_leg_has_a_counterion_at_zero_salt(tmp_path, monkeypatch):
    import json

    import openmm.app as app

    from cufep.alchemy.charge import ChargeSiteError
    from cufep.rbfe.charge import prep_digest
    from cufep.rbfe.prep import prepare_edge, prepared_edge
    from cufep.workflow import WorkflowError

    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    cfg.sampling.gcmc.enabled = False
    cfg.alchemy.same_charge_balance = "solvent_ions"
    cfg.alchemy.ion_min_distance_nm = .1
    a, b = _charged_pair(tmp_path, monkeypatch, "[O-]c1ccccc1F")
    # A structural Na+ neutralises this complex. The free ligand gets an added Na+.
    protein = _protein()
    top = protein.topology
    top.addAtom("NA", app.element.sodium, top.addResidue("NA", top.addChain()))
    protein.positions = [*protein.positions.value_in_unit(u.nanometer), mm.Vec3(.4, .5, .5)] * u.nanometer
    edge = tmp_path / "edge"
    with pytest.raises(ChargeSiteError, match="complex.*eligible bulk"):
        prepare_edge(cfg, a, b, protein, edge, "cube")
    assert not (edge / "prep").exists()
    cfg.alchemy.same_charge_balance = "mapped_core"
    info = prepare_edge(cfg, a, b, protein, edge, "cube")
    assert info == prepared_edge(cfg, a, b, edge, "cube")
    # Earlier versions recorded solvent_ions in made_from even when both
    # Hamiltonians actually used mapped_core. Retain that provenance on disk.
    info["made_from"]["charge"].update(method="solvent_ions", ion_min_distance_nm=.1)
    path = edge / "prep/prep.json"

    def save():
        for leg, item in info["legs"].items():
            item["charge_sha256"] = prep_digest(edge / "prep", leg, {k: item[k] for k in ("charge", "mapping")})
        path.write_text(json.dumps(info))
        return path.read_bytes()

    for leg, n in (("complex", 0), ("solvent", 1)):
        record = info["legs"][leg]["charge"]
        assert record["method"] == "mapped_core" and record["atoms"]
        record.update(requested_method="solvent_ions", ion_min_distance_nm=.1, candidate_ion="Na+",
                      ion_candidate_count=n, eligible_ion_count=n, fallback_reason="complex: missing ions")
    original = save()
    assert prepared_edge(cfg, a, b, edge, "cube") == info
    for mode in ("none", "solvent_ions"):
        cfg.alchemy.same_charge_balance = mode
        with pytest.raises(WorkflowError, match="mapped_core"):
            prepared_edge(cfg, a, b, edge, "cube")
        # A different edge can be continued with its own method in a mixed
        # historical network. No leg of this edge is sampled or relabelled.
        assert prepared_edge(cfg, a, b, edge, "cube", selected=False) == info
    assert path.read_bytes() == original
    cfg.alchemy.same_charge_balance = "mapped_core"
    info["legs"]["solvent"]["charge"]["method"] = "solvent_ions"
    save()
    with pytest.raises(WorkflowError, match="compensating sites"):
        prepared_edge(cfg, a, b, edge, "cube")


def test_balance_requires_an_independent_opposite_ion_beyond_the_minimum():
    import openmm.app as app

    from cufep.alchemy.charge import ChargeSiteError
    from cufep.rbfe.charge import prepare_charges

    system, nb, top = mm.System(), mm.NonbondedForce(), app.Topology()
    system.addForce(nb)
    top.setPeriodicBoxVectors(10. * np.eye(3) * u.nanometer)
    chain = top.addChain()
    # One of the four chlorides is close across a box face, one has an
    # exception, and one is a neutral site. The extra cations are like-signed.
    for i, (element, charge) in enumerate(zip(("C", "Cl", "Cl", "Cl", "Cl", "Na", "Na"),
                                              (1., -1., -1., -1., 0., 1., 1.), strict=True)):
        top.addAtom(element, app.element.get_by_symbol(element), top.addResidue("LIG" if not i else element, chain))
        system.addParticle(12.)
        nb.addParticle(charge, .31, .42)
    nb.addException(0, 3, 0., .2, 0.)

    def leg(x, mapped=True):
        xyz = np.zeros((7, 3))
        xyz[:, 0] = [0., 9.8, x, 4., 5., 3., 2.]
        model = app.Modeller(top, xyz * u.nanometer)
        return (model, system, [0], model, system, [0], {0: 0} if mapped else {}, None, {})

    plan = {"method": "solvent_ions", "formal_charges_e": [1, 1], "ion_min_distance_nm": .8}
    legs = {"complex": leg(1.3), "solvent": leg(1.2)}
    records = prepare_charges(plan, legs)
    for name, distance in (("complex", 1.3), ("solvent", 1.2)):
        sites = records[name]
        assert sites["atoms"] == [2] and sites["ion"] == "Cl-"
        assert sites["ion_candidate_count"] == 2 and sites["eligible_ion_count"] == 1
        assert sites["initial_separation_nm"] == pytest.approx([distance])
        assert sites["sigma_nm_epsilon_kj_mol"] == [[.31, .42]]
    legs["solvent"] = leg(.7)
    with pytest.raises(ChargeSiteError, match="solvent.*0.8 nm"):
        prepare_charges(plan, legs)
    legs["complex"] = leg(1.3, mapped=False)
    with pytest.raises(ChargeSiteError, match="mapped heavy atom"):
        prepare_charges(dict(plan, method="mapped_core"), legs)


@pytest.mark.parametrize("change", [False, True], ids=["uncompensated", "water-to-ion"])
def test_charged_gcmc_samples_restart_and_tamper(tmp_path, monkeypatch, change):
    from cufep.rbfe import leg
    from cufep.rbfe.prep import prepare_edge
    from cufep.rbfe.run import _check_charge_result
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import ConditionsError
    from cufep.workflow import WorkflowError

    monkeypatch.setattr(leg, "MINIMIZE_STEPS", 100)
    monkeypatch.setattr(leg, "START_MD_PS", 0.1)
    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    if change:
        cfg.alchemy.charge_change = "water_to_ion"
    else:
        cfg.sampling.rest2.region = "ligand"
    cfg.sampling.gcmc.enabled = True
    cfg.sampling.production_ns = 0.002
    cfg.sampling.equilibration_ns = 0.001
    a, b = _charged_pair(tmp_path, monkeypatch, "Oc1ccccc1" if change else "[O-]c1ccccc1F")
    edge = tmp_path / "edges" / "A~B"
    info = prepare_edge(cfg, a, b, _protein(), edge, "cube")
    job = leg.EdgeLegJob(edge=edge.name, leg="complex", repeat=0, edge_dir=str(edge), devices=[None],
                         config=cfg.model_dump(mode="json"), production_ns=cfg.sampling.production_ns, inline=True)

    def stop(*args, **kwargs):
        raise RuntimeError("stop after the initial checkpoint")

    def changed_system(*args, **kwargs):
        built = build(*args, **kwargs)
        built.hybrid.system.addForce(mm.CustomExternalForce("0"))
        return built

    with monkeypatch.context() as patch:
        patch.setattr(ReplicaExchangeSampler, "run", stop)
        assert "stop after the initial checkpoint" in leg.run_hybrid_leg_safe(job)["error"]
    checkpoint = edge / "repeat_0/complex/hrex/checkpoint.npz"
    manifest = checkpoint.with_name("manifest.json")
    original = manifest.read_bytes()
    build = leg.build_leg
    with monkeypatch.context() as patch:
        patch.setattr(leg, "build_leg", changed_system)
        with pytest.raises(ConditionsError, match="System"):
            leg.check_leg_reuse(cfg, edge, "complex", 0)
    assert manifest.read_bytes() == original
    leg.check_leg_reuse(cfg, edge, "complex", 0)
    result = leg.run_hybrid_leg_safe(job)
    assert "error" not in result, result
    assert result["water_moves"]["enabled"]
    record = result["charge"]
    assert record["sites"] == info["legs"]["complex"]["charge"]
    assert len(record["windows"]) == 3
    totals = [w["total_charge_e"] for w in record["windows"]]
    assert abs(totals[0]) < 1e-8 and abs(totals[-1]) < 1e-8
    if change:
        assert abs(totals[1]) < 1e-8
        assert len(record["distances"]) == 3
        assert all(sites[0]["separation_nm"]["min"] > 0. for sites in record["distances"])
    else:
        assert abs(totals[1]) > 1e-8 and record["distances"] is None
    leg.check_leg_reuse(cfg, edge, "complex", 0)
    _check_charge_result(info, checkpoint.parents[1], result)
    record["windows"][1]["total_charge_e"] = 0.5
    with pytest.raises(WorkflowError, match="charged windows"):
        _check_charge_result(info, checkpoint.parents[1], result)
    with np.load(checkpoint) as ckpt:
        arrays = dict(ckpt)
    arrays["positions"][0, 0, 0] += 0.1
    np.savez(checkpoint, **arrays)
    before = checkpoint.read_bytes()
    with pytest.raises(ConditionsError, match="charged checkpoint"):
        leg.check_leg_reuse(cfg, edge, "complex", 0)
    assert before == checkpoint.read_bytes()


def test_uncompensated_windows_with_and_without_a_retained_manifest(tmp_path):
    import json

    from cufep.rbfe.run import _check_charge_result
    from cufep.workflow import WorkflowError

    leg = tmp_path / "complex"
    sites = {"method": "none", "formal_charges_e": [-1, -1], "atoms": [], "water": "amber14/opc.xml"}
    prep = {"legs": {"complex": {"charge": sites}}}
    states = [{"lambda_hybrid": x, "rest2_scale": s} for x, s in [(0., 1.), (.5, 1.5), (1., 1.)]]
    totals = [0., .26579, 0.]
    windows = [{"lambda": state["lambda_hybrid"], "rest2_scale": state["rest2_scale"], "total_charge_e": q}
               for state, q in zip(states, totals, strict=True)]
    result = {"edge": "A~B", "n_states": 3, "charge": {"sites": sites, "windows": windows, "distances": None}}
    _check_charge_result(prep, leg, result)
    for index, key, bad in ((0, "total_charge_e", .1), (-1, "total_charge_e", -.1), (1, "total_charge_e", np.nan),
                            (-1, "lambda", .9), (0, "rest2_scale", 1.2)):
        original = windows[index][key]
        windows[index][key] = bad
        with pytest.raises(WorkflowError, match="charged windows"):
            _check_charge_result(prep, leg, result)
        windows[index][key] = original
    for key, bad in (("atoms", [7]), ("formal_charges_e", [-1, 0])):
        original = sites[key]
        sites[key] = bad
        with pytest.raises(WorkflowError, match="charged windows"):
            _check_charge_result(prep, leg, result)
        sites[key] = original
    conditions = {"settings": {"charge": sites}, "states": states, "charge_totals_e": totals}
    (leg / "hrex").mkdir(parents=True)
    (leg / "hrex/manifest.json").write_text(json.dumps({"parts": [], "attrs": {"conditions": conditions}}))
    _check_charge_result(prep, leg, result)
    windows[1]["total_charge_e"] += .1
    with pytest.raises(WorkflowError, match="charged windows"):
        _check_charge_result(prep, leg, result)
    windows[1]["total_charge_e"] = totals[1]
    totals[-1] = .1
    (leg / "hrex/manifest.json").write_text(json.dumps({"parts": [], "attrs": {"conditions": conditions}}))
    with pytest.raises(WorkflowError, match="charged windows"):
        _check_charge_result(prep, leg, result)


def test_reject_before_output(tmp_path, monkeypatch):
    from cufep.rbfe.prep import prepare_edge
    from cufep.rbfe.run import run_rbfe
    from cufep.workflow import WorkflowError

    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    a, b = _charged_pair(tmp_path, monkeypatch, "Oc1ccccc1")
    cfg.network.edges = [("A", "B")]
    with pytest.raises(WorkflowError, match="water_to_ion"):
        run_rbfe(cfg)
    cfg.alchemy.charge_change = "water_to_ion"
    cfg.alchemy.ion_min_distance_nm = 10.
    with pytest.raises(WorkflowError, match="eligible bulk"):
        prepare_edge(cfg, a, b, _protein(), cfg.output.dir / "edge", "cube")
    _charged_pair(tmp_path, monkeypatch, "[NH3+]c1ccc([NH3+])cc1")
    with pytest.raises(WorkflowError, match="±1 or ±2"):
        run_rbfe(cfg)
    assert not (cfg.output.dir / "network.json").exists()
    assert not list(cfg.output.dir.rglob("prep.json"))
    assert not list(cfg.output.dir.rglob("hrex"))


def test_cached_nonintegral_residue_is_normalized(tmp_path, monkeypatch):
    import json

    from openff.units import unit

    from cufep.prep.ligand import assign_partial_charges

    a, b = _charged_pair(tmp_path, monkeypatch, "[NH3+]c1ccccc1")
    for ligand in (a, b):
        digest = ligand.digest()
        cache = tmp_path / f"charges_am1bcc_{digest}.json"
        q = [ligand.formal_charge + 1e-4] + [0.] * (ligand.n_atoms - 1)
        cache.write_text(json.dumps({"digest": digest, "method": "am1bcc", "charges": q}))
        assign_partial_charges(ligand, "am1bcc", tmp_path)
        charges = ligand.offmol.partial_charges.m_as(unit.elementary_charge)
        assert sum(charges) == pytest.approx(ligand.formal_charge, abs=1e-12)
        assert charges[1] == pytest.approx(-1e-4 / ligand.n_atoms)


def test_membrane_selects_only_added_bulk_waters_in_both_poses_and_all_images():
    import openmm.app as app

    from cufep.rbfe.charge import select_sites
    from cufep.workflow import WorkflowError

    topology = app.Topology()
    chain = topology.addChain()
    xyz = []

    def atom(name, res, pos):
        a = topology.addAtom(name, app.element.get_by_symbol(name), res)
        xyz.append(list(pos))
        return a.index

    def water(x, z):
        res = topology.addResidue("HOH", chain)
        return [atom("O", res, [x, 0., z]), atom("H", res, [x - .06, .08, z]),
                atom("H", res, [x + .06, .08, z])]

    water(4., -4.)                 # crystal water before LIG
    i = atom("C", topology.addResidue("LIG", chain), [.1, 0., 3.])
    water(4., 0.)                  # in the bilayer
    water(9.9, 3.)                 # close to A in its next image
    water(1.5, -3.)                # close to B
    water(3., -3.)                 # too close to the next eligible site at z = -3
    kept = [water(2., 3.), water(3.1, -3.)]
    topology.setPeriodicBoxVectors(10. * np.eye(3) * u.nanometer)
    a = app.Modeller(topology, np.array(xyz) * u.nanometer)
    xyz[i] = [1.5, 0., -3.]
    b = app.Modeller(topology, np.array(xyz) * u.nanometer)
    options = dict(water=True, membrane_info={"phosphate_plane_nm": 2.})
    sites, distances = select_sites(a, [i], b, [i], 2, .8, **options)
    # The two neighbouring candidates cannot both be selected.
    assert sites == kept
    assert min(distances) >= .8
    with pytest.raises(WorkflowError, match="eligible bulk"):
        select_sites(a, [i], b, [i], 3, .8, **options)

    # This water straddles the z wrap. Every site is in bulk despite the opposite signs.
    wrapped = water(5., 4.99)
    xyz[wrapped[1]] = [4.94, 0., -4.93]
    b = app.Modeller(topology, np.asarray(xyz) * u.nanometer)
    xyz[i] = [.1, 0., 3.]
    a = app.Modeller(topology, np.asarray(xyz) * u.nanometer)
    sites, _ = select_sites(a, [i], b, [i], 3, .8, **options)
    assert wrapped in sites


@pytest.mark.parametrize("metal", [False, True])
def test_water_pair_exists_but_the_farthest_site_blocks_both(metal):
    import openmm.app as app

    from cufep.rbfe.charge import select_sites

    box = np.array([[10., 0., 0.], [0., 10., 0.], [5., 5., np.sqrt(50.)]])
    top = app.Topology()
    top.setPeriodicBoxVectors(box * u.nanometer)
    chain, xyz = top.addChain(), []
    if metal:
        top.addAtom("ZN", app.element.zinc, top.addResidue("ZN", chain))
        xyz.append([3., 3., 0.])
    ligand = top.addAtom("C", app.element.carbon, top.addResidue("LIG", chain)).index
    xyz.append([0., 0., 0.])

    def water(point):
        r = top.addResidue("HOH", chain)
        for element in (app.element.oxygen, app.element.hydrogen, app.element.hydrogen):
            top.addAtom(element.symbol, element, r)
        xyz.extend(point + np.array([[0., 0., 0.], [-.06, .08, 0.], [.06, .08, 0.]]))
        return [i.index for i in r.atoms()]

    if metal:
        water([3., 3.1, 0.] + 2 * box[2])  # closer than .8 nm to a structural ion in another image
    water([3., 0., 0.])
    pair = [water([2.4, 0., 0.]), water([3.6, 0., 0.])]
    a = app.Modeller(top, np.asarray(xyz) * u.nanometer)
    xyz[ligand] = [6., 0., 0.]
    b = app.Modeller(top, np.asarray(xyz) * u.nanometer)
    sites, d = select_sites(a, [ligand], b, [ligand], 2, .8, water=True, membrane_info={})
    assert sorted(sites) == pair
    assert min(d) == pytest.approx(1.08)


def test_charge_reversal_and_closed_cycle_against_a_symmetric_electrostatic_reference():
    """One fixed configuration per leg. A dipole in the complex is antisymmetric about
    the plane of all spectator waters and ions. Only the off-plane ligand couples to it.
    Thus the exact free energy change is proportional to the ligand charge change,
    even though the number of compensating waters differs from one edge to another.
    """
    from itertools import combinations

    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state

    box = np.eye(3)*3.

    def end(qa, qb, bound, final):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(*box)
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(nb.PME)
        nb.setUseDispersionCorrection(False)
        nb.setCutoffDistance(1.)
        system.addForce(nb)
        xyz, sites = [], []

        def add(pos, charge, eps=.2):
            xyz.append(pos)
            nb.addParticle(float(charge), .2, eps)
            return system.addParticle(16.)

        add([.6, .8, 1.], qb if final else qa)
        add([0., .5, .5], -qa)
        add([.2, .8, 1.], .5 if bound else 0.)
        add([-.2, .8, 1.], -.5 if bound else 0.)
        for z in (.9, 1.4)[:abs(qb-qa)]:
            o = add([0., 1.4, z], -np.sign(qb-qa) if final else -.8)
            h = [add([0., 1.46, z+d], 0. if final else .4, 0.) for d in (.08, -.08)]
            sites.append([o, *h])
            for i, j in combinations(sites[-1], 2):
                nb.addException(i, j, 0., 1., 0.)
        return (system, np.array(xyz), [0]), sites

    def leg(qa, qb, bound, direct=False):
        a, sites = end(qa, qb, bound, False)
        b, _ = end(qa, qb, bound, True)
        if direct:
            return potential(reference_context(b[0], b[1], box)) - potential(reference_context(a[0], a[1], box))
        hy = make_hybrid_system(*a, *b, {0: 0}, alchemical_waters=sites)
        ctx = reference_context(hy.system, hy.positions, box)
        set_state(ctx, HybridState(0.))
        e0 = potential(ctx)
        set_state(ctx, HybridState(1.))
        return potential(ctx) - e0

    reference = leg(0, 1, True, True) - leg(0, 1, False, True)
    assert reference > 0
    cycle = []
    for a, b in [(0, 1), (1, -1), (-1, 0)]:
        forward = leg(a, b, True) - leg(a, b, False)
        backward = leg(b, a, True) - leg(b, a, False)
        assert forward == pytest.approx((b-a)*reference, abs=2e-5)
        assert backward == pytest.approx(-forward, abs=2e-5)
        cycle.append(forward)
    assert sum(cycle) == pytest.approx(0., abs=2e-5)
