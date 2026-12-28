"""The chemical state and connectivity of extra receptor components survive preparation."""
from __future__ import annotations

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest

from cufep.prep.forcefield import ForceFieldSpec, make_forcefield
from cufep.prep.protein import ProteinError, prepare_protein

pytestmark = pytest.mark.needs("pdbfixer", "openmmforcefields")


@pytest.mark.parametrize("item", ["cofactors", "cofactor_chains", "residue_templates", "phosphorylated",
                                  "coordination_bonds"])
def test_legacy_abfe_cannot_have_extra_receptor_parameters(tmp_path, item):
    from types import SimpleNamespace

    from cufep.config.schema import Config
    from cufep.receptor_cycle import check_apo
    from cufep.workflow import WorkflowError, check_prepared

    cfg = Config.model_validate(dict(system=dict(protein=tmp_path/"protein.pdb", ligand=tmp_path/"ligand.sdf")))
    ligand = SimpleNamespace(name="ejm_31", digest=lambda: "digest", formal_charge=0)
    prep = tmp_path/"prep"
    prep.mkdir()
    record = '{"ligand":"ejm_31"}'
    source = tmp_path/"component"
    source.write_text("parameter data")
    changed = cfg.model_copy(deep=True)
    if item == "phosphorylated":
        changed.forcefield.phosphorylated = True
    elif item == "residue_templates":
        changed.forcefield.residue_templates = [source]
    elif item == "cofactor_chains":
        changed.system.cofactor_chains = ["I"]
    elif item == "coordination_bonds":
        changed.forcefield.residue_templates = [source]
        changed.forcefield.coordination_bonds = [("Z:4:ZN", "D:5:CL")]
    else:
        changed.system.cofactors = [source]
    for key, check in (("prep", check_prepared), ("apo", check_apo)):
        path = prep/f"{key}.json"
        path.write_text(record)
        assert check(cfg, ligand, tmp_path, False, "cube") == {"ligand": "ejm_31"}
        with pytest.raises(WorkflowError, match=item):
            check(changed, ligand, tmp_path, False, "cube")
        assert path.read_text() == record


def _atom(i, name, residue, chain, n, xyz, symbol=None):
    x, y, z = xyz
    return (f"HETATM{i:5d} {name:<4s} {residue:>3s} {chain}{n:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00  0.00          {symbol or name[0]:>2s}")


def _peptide(path, name="ALA", extra=()):
    left = {"N": (-1.25, 0.85, 0), "CA": (0, 0, 0), "C": (1.25, .85, 0), "O": (1.25, 2.08, 0)}
    middle = {"N": (2.45, .2, 0), "CA": (3.7, .95, 0), "CB": (3.7, 1.75, 1.30),
              "C": (4.95, .1, 0), "O": (4.95, -1.13, 0)}
    right = {"N": (6.15, .75, 0), "CA": (7.4, 0, 0), "C": (8.65, .85, 0),
             "O": (8.65, 2.08, 0), "OXT": (9.75, .25, 0)}
    if name in ("SEP", "S1P", "TPO", "T1P", "PTR", "Y1P"):
        if name in ("TPO", "T1P"):
            middle["CG2"] = (4.94, 2.63, 1.49)
        if name in ("PTR", "Y1P"):
            middle.update(CG=(3.7, 1.75, 2.8), CD1=(2.49, 1.75, 3.5), CD2=(4.91, 1.75, 3.5),
                          CE1=(2.49, 1.75, 4.9), CE2=(4.91, 1.75, 4.9), CZ=(3.7, 1.75, 5.6))
        z = 7 if name in ("PTR", "Y1P") else 2.7
        middle[{"PTR": "OH", "TPO": "OG1", "T1P": "OG1"}.get(name, "OG")] = (3.7, 1.75, z)
        middle.update(P=(2.3, 1.75, z+.8), O1P=(2.4, 1.75, z+2.3),
                      O2P=(1.6, .55, z+.3), O3P=(1.6, 2.95, z+.3))
    lines = []
    for n, (residue, atoms) in enumerate([("GLY", left), (name, middle), ("GLY", right)], 1):
        lines.extend(_atom(len(lines)+1, atom, residue, "A", n, xyz) for atom, xyz in atoms.items())
    path.write_text("\n".join([*lines, "TER", *extra, "END", ""]))
    return path


def _charges(ff, protein):
    system = ff.createSystem(protein.topology)
    nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    return np.array([nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                     for i in range(system.getNumParticles())])


def test_ion_name_alone_cannot_force_a_polyatomic_template():
    import openmm.app as app

    ff = make_forcefield(ForceFieldSpec())
    top = app.Topology()
    res = top.addResidue("CL", top.addChain())
    top.addBond(top.addAtom("C", app.element.carbon, res), top.addAtom("O", app.element.oxygen, res))
    assert ff.getUnmatchedResidues(top) == [res]


@pytest.mark.parametrize(("source", "number"), [("NGLY", 1), ("ALA", 2), ("CGLY", 3)])
def test_external_peptide_without_a_metal_keeps_its_charge_and_links(tmp_path, source, number):
    from xml.etree import ElementTree as ET

    from cufep.alchemy.restraints import backbone_hosts
    from cufep.analysis.interactions import protein_atoms_of
    from cufep.workflow import _solute_of

    # Same graph as one standard residue on the other chain, with a different charge.
    base = make_forcefield(ForceFieldSpec())._templates[source]
    xml = ET.Element("ForceField")
    res = ET.SubElement(ET.SubElement(xml, "Residues"), "Residue", name="XAA")
    for a in base.atoms:
        ET.SubElement(res, "Atom", name=a.name, type=a.type, charge=str(a.parameters["charge"] + (a.name == "CA")))
    for i, j in base.bonds:
        ET.SubElement(res, "Bond", atomName1=base.atoms[i].name, atomName2=base.atoms[j].name)
    for i in base.externalBonds:
        ET.SubElement(res, "ExternalBond", atomName=base.atoms[i].name)
    path = tmp_path/"parameters.xml"
    ET.ElementTree(xml).write(path)
    ff = make_forcefield(ForceFieldSpec(residue_templates=(path,)))
    pdb = _peptide(tmp_path/"modified.pdb")
    plain = pdb.read_text().split("END")[0]
    mixed = plain.replace(f"{source[-3:]} A   {number}", f"XAA A   {number}")
    shifted = [ln[:21]+"B"+ln[22:30]+f"{float(ln[30:38])+20:8.3f}"+ln[38:]
               for ln in plain.splitlines() if ln.startswith("HETATM")]
    pdb.write_text(mixed+"\n".join(shifted)+"\nTER\nEND\n")
    prepared = prepare_protein(pdb, forcefield=ff)
    top = prepared.topology
    assert sum(a.residue != b.residue for a, b in top.bonds()) == 4
    assert _solute_of(top, [])["protein"] == list(range(top.getNumAtoms()))
    assert len(backbone_hosts(top)) == 6 and len(protein_atoms_of(top)) == top.getNumAtoms()
    assert _charges(ff, prepared).sum() == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("relative", [False, True])
def test_phosphate_resolution_respects_the_input_state_and_explicit_overrides(tmp_path, relative):
    from cufep.config.auto import resolve_phosphorylation
    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig
    from cufep.run import prepare_protein_and_settings

    pdb = _peptide(tmp_path/"input.pdb", "S1P")
    system = {"protein": pdb, "ligands" if relative else "ligand": "input.sdf"}
    model = RbfeConfig if relative else Config
    cfg = model.model_validate({"system": system, "backend": {"name": "openmm", "platform": "CPU"}})
    cfg_resolved, _, prepared = prepare_protein_and_settings(cfg, pdb)
    assert cfg_resolved.forcefield.phosphorylated and not cfg.forcefield.phosphorylated
    assert sum(a.name == "H1P" for a in prepared.topology.atoms()) == 1
    for ff in ({"phosphorylated": False}, {"protein": "unrelated.xml"}):
        pinned = model.model_validate({"system": system, "forcefield": ff})
        assert not resolve_phosphorylation(pinned).forcefield.phosphorylated
    cfg.system.cofactor_chains = ["A"]
    assert not resolve_phosphorylation(cfg).forcefield.phosphorylated
    cfg.system.cofactor_chains = []
    xml = tmp_path/"own.xml"
    xml.write_text('<ForceField><Residues><Residue name="S1P"/></Residues></ForceField>')
    cfg.forcefield.residue_templates = [xml]
    assert not resolve_phosphorylation(cfg).forcefield.phosphorylated


def test_mixed_case_phosphate_reaches_atom_selection_before_any_md(tmp_path):
    from cufep.config.schema import Config
    from cufep.run import check_protein_selectors

    pdb = _peptide(tmp_path/"protein.pdb", "SEP")
    pdb.write_text(pdb.read_text().replace("SEP", "sEp"))
    cfg = Config.model_validate({"system": {"protein": pdb, "ligand": "pose.sdf"},
                                 "sampling": {"rest2": {"region": "ligand", "atoms": ["A:2:P"]}}})
    protein = check_protein_selectors(cfg)
    assert [r.name for r in protein.topology.residues()] == ["GLY", "SEP", "GLY"]
    assert "phosphorylated" not in cfg.forcefield.model_fields_set
    cfg.forcefield.phosphorylated = False
    with pytest.raises(ProteinError, match="modified residues.*SEP"):
        check_protein_selectors(cfg)


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf", "lomap")
@pytest.mark.parametrize("protocol", ["abfe", "rbfe"])
def test_benchmark_phosphate_selection_uses_the_set_pdb_after_overrides(tmp_path, monkeypatch, protocol):
    from click.testing import CliRunner

    from cufep.benchmarks import configs, published, relative, runner
    from cufep.cli import main

    # The examples are ordinary TYK2 inputs. Only the set receptor needs phosphate parameters.
    pdb = _peptide(tmp_path/"set.pdb", "TPO")
    registry = runner.load_registry()
    registry["tyk2"]["protein"] = str(pdb)
    for module in (runner, relative, published):
        monkeypatch.setattr(module, "load_registry", lambda: registry)
    settings = tmp_path/"settings.yaml"
    settings.write_text('sampling: {rest2: {region: ligand, atoms: ["A:2:P"]}, gcmc: {enabled: false}, '
                        'water_swap: {enabled: true, center_atom: "A:2:OG1"}}\n')
    args = ["benchmark", "plan", "tyk2", "--protocol", protocol, "--tier", "smoke", "--settings", str(settings)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    dest = tmp_path/"run"
    folder = configs.write_files("tyk2", protocol, "smoke", dest, settings_file=settings)
    index = configs.read_index(dest)
    whole, parts, errors = configs.load_files(dest, index)
    assert not errors and len(parts) == 1
    assert whole.forcefield.phosphorylated and parts[0][1].forcefield.phosphorylated
    # A hand-edited member must agree with the set on the actual receptor.
    member = folder/index["compounds"][0]["file"]
    member.write_text(member.read_text().replace("phosphorylated: true", "phosphorylated: auto"))
    assert configs.load_files(dest, index)[1][0][1].forcefield.phosphorylated
    member.write_text(member.read_text().replace("phosphorylated: auto", "phosphorylated: false"))
    with pytest.raises(configs.BenchmarkFilesError, match="phosphorylated"):
        configs.load_files(dest, index)
    settings.write_text(settings.read_text() + "forcefield: {phosphorylated: false}\n")
    result = CliRunner().invoke(main, args)
    assert result.exit_code and "modified residues" in result.output, result.output
    # The example can pin false, but an explicit auto in the settings regains inference.
    example = tmp_path/"example.yaml"
    key = "ligand" if protocol == "abfe" else "ligands"
    example.write_text(f"system: {{protein: p.pdb, {key}: l.sdf}}\nforcefield: {{phosphorylated: false}}\n")
    registry["tyk2"]["example" if protocol == "abfe" else "rbfe_example"] = str(example)
    assert not configs.set_configuration("tyk2", protocol, "full", dest, {})["forcefield"]["phosphorylated"]
    restored = configs.set_configuration("tyk2", protocol, "full", dest, {"forcefield": {"phosphorylated": "auto"}})
    assert restored["forcefield"]["phosphorylated"]


@pytest.mark.parametrize(("name", "charge"), [("SEP", -2), ("TPO", -2), ("PTR", -2),
                                              ("S1P", -1), ("T1P", -1), ("Y1P", -1)])
def test_phosphate_state_and_both_peptide_bonds(tmp_path, name, charge):
    pdb = _peptide(tmp_path/"input.pdb", name)
    with pytest.raises(ProteinError, match="explicit parameters"):
        prepare_protein(pdb)
    ff = make_forcefield(ForceFieldSpec(phosphorylated=True))
    protein = prepare_protein(pdb, forcefield=ff)
    assert [r.name for r in protein.topology.residues()] == ["GLY", name, "GLY"]
    assert sum(a.residue != b.residue for a, b in protein.topology.bonds()) == 2
    assert sum(a.name == "H1P" for a in protein.topology.atoms()) == (charge == -1)
    assert _charges(ff, protein).sum() == pytest.approx(charge, abs=1e-5)


def test_phosphate_must_agree_with_input_hydrogens(tmp_path):
    pdb = _peptide(tmp_path/"input.pdb", "SEP")
    pdb.write_text(pdb.read_text().replace("HETATM    7", _atom(28, "H1P", "SEP", "A", 2, (2, 1.75, 6))
                                          + "\nHETATM    7"))
    with pytest.raises(ProteinError, match="H1P"):
        prepare_protein(pdb, forcefield=make_forcefield(ForceFieldSpec(phosphorylated=True)))


def test_phosphate_next_to_standard_residue_when_pdbfixer_builds_caps(tmp_path):
    # The phosphate inputs have the older 1HG2 spelling and a backbone N-H11. When a cap
    # is inserted, PDBFixer can also leave the TPO-Gly junction in its topology twice.
    pdb = _peptide(tmp_path/"caps.pdb", "TPO")
    text = pdb.read_text().replace("HETATM    2", _atom(70, "H11", "GLY", "A", 1, (-2., .2, 0))
                                   + "\nHETATM    2")
    text = text.replace("HETATM   11", _atom(71, "1HG2", "TPO", "A", 2, (5., 3.6, 1.5), "H")
                        + "\nHETATM   11")
    lines = [ln.replace("OXT", "O1 ")+"1-" if "OXT" in ln else ln for ln in text.splitlines()]
    pdb.write_text("\n".join([*lines[:-1], "CONECT    1   70", "END", ""]))
    ff = make_forcefield(ForceFieldSpec(phosphorylated=True))
    protein = prepare_protein(pdb, forcefield=ff)
    assert [r.name for r in protein.topology.residues()] == ["ACE", "GLY", "TPO", "GLY"]
    assert sum(a.residue != b.residue for a, b in protein.topology.bonds()) == 3
    assert _charges(ff, protein).sum() == pytest.approx(-3, abs=1e-5)
    pos = protein.positions_nm()
    hg = next(a for a in protein.topology.atoms() if a.name == "HG21")
    assert pos[hg.index] == pytest.approx([.5, .36, .15], abs=1e-5)


def test_explicit_terminal_methylamide_and_crystal_water_keep_their_atoms(tmp_path):
    # IRAK4 labels its terminal -NH-CH3 group ALA. The older FXa PDBs call the water
    # atoms OW/1HW/2HW, which would get two extra hydrogens on the PDB round trip.
    pdb = _peptide(tmp_path/"terminal.pdb", "SEP")
    atoms = [ln for ln in pdb.read_text().splitlines() if ln.startswith("HETATM") and "GLY A   3" not in ln]
    cap = [("N", (6.15, .75, 0)), ("CA", (7.4, 0, 0)), ("H", (6.1, 1.75, 0)),
           ("HA1", (7.65, -.4, 1)), ("HA2", (7.65, -.4, -1)), ("HA3", (8.1, .8, 0))]
    atoms.extend(_atom(i, name, "ALA", "A", 3, xyz) for i, (name, xyz) in enumerate(cap, 61))
    atoms.extend(["TER", _atom(71, "OW", "HOH", "B", 1, (9., 9., 9.), "O"),
                  _atom(72, "1HW", "HOH", "B", 1, (9.8, 9., 9.), "H"),
                  _atom(73, "2HW", "HOH", "B", 1, (8.8, 9.8, 9.), "H"), "CONECT   62   64   65   66"])
    pdb.write_text("\n".join([*atoms, "END", ""]))
    ff = make_forcefield(ForceFieldSpec(phosphorylated=True))
    protein = prepare_protein(pdb, forcefield=ff)
    _, _, nme, water = protein.topology.residues()
    assert nme.name == "NME" and len(list(nme.atoms())) == 6
    assert [a.name for a in water.atoms()] == ["O", "H1", "H2"]
    assert protein.positions_nm()[-3:] == pytest.approx(np.array([[.9, .9, .9], [.98, .9, .9], [.88, .98, .9]]))


def test_metal_oxidation_state_preserved_and_bonded_ion_refused(tmp_path):
    lines = [_atom(42, "FE", "FE", "B", 4, (10., 10., 10.), "Fe")+"2+",
             _atom(43, "FE", "FE", "B", 5, (10., 15., 10.), "Fe")+"3+"]
    ff = make_forcefield(ForceFieldSpec())
    protein = prepare_protein(_peptide(tmp_path/"iron.pdb", extra=lines), forcefield=ff)
    assert _charges(ff, protein)[-2:] == pytest.approx([2, 3])
    linked = _peptide(tmp_path/"linked.pdb", extra=[*lines, "CONECT   42    7"])
    with pytest.raises(ProteinError, match="nonbonded ions"):
        prepare_protein(linked, forcefield=ff)
    ambiguous = _peptide(tmp_path/"unspecified.pdb", extra=[lines[0][:-2]])
    with pytest.raises(ProteinError, match="formal charge"):
        prepare_protein(ambiguous, forcefield=ff)


def test_external_ffxml_bound_metal_complex_and_template_safety(tmp_path):
    # Synthetic coefficients distinguish the extra parameters from those of monatomic Zn/Cl.
    xml = tmp_path/"complex.xml"
    xml.write_text("""<ForceField>
      <AtomTypes>
        <Type name="coZn" class="coZn" element="Zn" mass="65.38"/>
        <Type name="coCl" class="coCl" element="Cl" mass="35.45"/>
      </AtomTypes>
      <Residues>
        <Residue name="ZNC">
          <Atom name="ZN" type="coZn" charge="1.4"/>
          <Atom name="CL1" type="coCl" charge="-0.7"/>
          <Atom name="CL2" type="coCl" charge="-0.7"/>
          <Bond atomName1="ZN" atomName2="CL1"/><Bond atomName1="ZN" atomName2="CL2"/>
        </Residue>
      </Residues>
      <HarmonicBondForce><Bond type1="coZn" type2="coCl" length="0.235" k="200000"/></HarmonicBondForce>
      <HarmonicAngleForce><Angle type1="coCl" type2="coZn" type3="coCl" angle="2.9" k="240"/></HarmonicAngleForce>
      <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">
        <UseAttributeFromResidue name="charge"/>
        <Atom type="coZn" sigma="0.29" epsilon="0.4"/><Atom type="coCl" sigma="0.4" epsilon="0.1"/>
      </NonbondedForce></ForceField>""")
    lines = [_atom(77, "ZN", "ZNC", "B", 4, (10, 10, 10), "Zn"),
             _atom(78, "CL1", "ZNC", "B", 4, (12.35, 10, 10), "Cl"),
             _atom(79, "CL2", "ZNC", "B", 4, (7.65, 10, 10), "Cl")]
    pdb = _peptide(tmp_path/"metal.pdb", extra=lines)
    spec = ForceFieldSpec(residue_templates=(xml,))
    ff = make_forcefield(spec)
    protein = prepare_protein(pdb, forcefield=ff)
    assert _charges(ff, protein)[-3:] == pytest.approx([1.4, -.7, -.7])
    assert sum(a.residue.name == "ZNC" for a, _ in protein.topology.bonds()) == 2
    link = "LINK        ZN   ZNC B   4                O    GLY A   1"
    with pytest.raises(ProteinError, match="connection absent"):
        prepare_protein(_peptide(tmp_path/"unsupported.pdb", extra=[*lines, link]), forcefield=ff)
    xml.write_text(xml.read_text().replace('type2="coZn" type3="coCl"', 'type2="coCl" type3="coZn"'))
    with pytest.raises(ValueError, match="missing harmonic bond or angle parameters"):
        prepare_protein(pdb, forcefield=make_forcefield(spec))
    xml.write_text("<ForceField><Script>raise RuntimeError()</Script></ForceField>")
    with pytest.raises(ValueError, match="without scripts"):
        make_forcefield(spec)


def test_only_the_membrane_lipid_is_trimmed_away_from_a_receptor_component():
    from types import SimpleNamespace

    import openmm.app as app

    from cufep.prep.membrane import lipid_atoms, trim_membrane
    from cufep.prep.protein import receptor_components
    from cufep.workflow import _solute_of

    def pair(top, name):
        r = top.addResidue(name, top.addChain())
        top.addBond(top.addAtom("C", app.element.carbon, r), top.addAtom("O", app.element.oxygen, r))

    top = app.Topology()
    pair(top, "ALA")
    pair(top, "X01")
    free = top.addResidue("NA", top.addChain())
    top.addAtom("NA", app.element.sodium, free)
    receptor = SimpleNamespace(topology=top)
    patch = app.Topology()
    pair(patch, "POP")
    model = app.Modeller(top, np.array([[0, 0, 0], [.1, 0, 0], [3, 0, 0], [3.1, 0, 0], [2, 0, 0]]) * unit.nanometer)
    model.add(patch, np.array([[-4, 0, 0], [-4.1, 0, 0]]) * unit.nanometer)
    model.topology.setPeriodicBoxVectors(np.eye(3)*12*unit.nanometer)
    assert lipid_atoms(model.topology, receptor) == [5, 6]
    trim_membrane(model, 0.6, components=receptor_components(top))
    assert [r.name for r in model.topology.residues()] == ["ALA", "X01", "NA"]
    assert _solute_of(model.topology, [], receptor)["solute"] == [0, 1, 2, 3]


def _formaldehyde():
    return [_atom(30, "C", "FMT", "I", 1, (12, 5, 5)),
            _atom(31, "O", "FMT", "I", 1, (13.2, 5, 5)),
            _atom(32, "H1", "FMT", "I", 1, (11.45, 6, 5)),
            _atom(33, "H2", "FMT", "I", 1, (11.45, 4, 5)), "CONECT   30   31   31   32   33"]


@pytest.mark.needs("rdkit", "openff.toolkit")
def test_cofactor_chain_requires_explicit_order_and_no_protein_bonds(tmp_path):
    from cufep.prep.cofactors import chain_molecule

    lines = _formaldehyde()
    pdb = _peptide(tmp_path/"connected.pdb", extra=[*lines, "CONECT    3   32"])
    with pytest.raises(ProteinError, match="bonded to another chain"):
        chain_molecule(pdb, "I")
    incomplete = _peptide(tmp_path/"incomplete.pdb", extra=[*lines[:-1], "CONECT   30   31   32   33"])
    with pytest.raises(ProteinError, match="CONECT"):
        chain_molecule(incomplete, "I")


@pytest.mark.needs("rdkit", "openff.toolkit")
def test_generated_cofactor_name_cannot_select_a_charged_ffxml_template(tmp_path, monkeypatch):
    from cufep.config.schema import Config
    from cufep.run import prepare_protein_and_settings

    # The chain is neutral. An identically connected X01 template would silently give it +1 e
    # after the LIG to X01 rename, even though the pre-rename template check succeeds.
    pdb = _peptide(tmp_path/"input.pdb", extra=_formaldehyde())
    xml = tmp_path/"residues.xml"
    xml.write_text("""<ForceField><Residues><Residue name="X01">
        <Atom name="C" type="protein-C" charge="1"/>
        <Atom name="O" type="protein-O" charge="0"/>
        <Atom name="H1" type="protein-H" charge="0"/>
        <Atom name="H2" type="protein-H" charge="0"/>
        <Bond atomName1="C" atomName2="O"/><Bond atomName1="C" atomName2="H1"/>
        <Bond atomName1="C" atomName2="H2"/>
    </Residue></Residues></ForceField>""")
    cfg = Config.model_validate(dict(system={"protein": pdb, "ligand": "ligand.sdf", "cofactor_chains": ["I"]},
                                     forcefield={"residue_templates": [xml]},
                                     backend={"name": "openmm", "platform": "CPU"}))
    monkeypatch.setattr("cufep.prep.cofactors.assign_partial_charges",
                        lambda m, method: m.offmol.assign_partial_charges("gasteiger"))
    with pytest.raises(ProteinError, match="X01"):
        prepare_protein_and_settings(cfg, pdb)


@pytest.mark.needs("rdkit", "openff.toolkit")
def test_cofactors_in_both_complex_endpoints_only_and_content_recorded(tmp_path, monkeypatch):
    import json

    from rdkit import Chem
    from rdkit.Chem import AllChem
    from test_rbfe_run import _config, _ligands

    from cufep.config.schema import Config
    from cufep.prep.cofactors import check_unique_templates
    from cufep.prep.membrane import lipid_atoms
    from cufep.rbfe.prep import edge_made_from, load_end_states, prepare_edge, prepared_edge
    from cufep.receptor_cycle import prepare_apo
    from cufep.run import prepare_protein_and_settings
    from cufep.workflow import (
        WorkflowError,
        load_prepared,
        prep_made_from,
        prepare_ligand,
        run_pre_equilibration,
        solute_correspondence,
    )

    out = tmp_path/"out"
    a, b = _ligands(tmp_path, out)
    cfg = _config(tmp_path, out, "fixed")
    _peptide(cfg.system.protein, extra=_formaldehyde())
    sdf = tmp_path/"acetate.sdf"
    acetate = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    AllChem.EmbedMolecule(acetate, randomSeed=142)
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(acetate)
    cfg.system.cofactors = [sdf]
    cfg.system.cofactor_chains = ["I"]
    cfg.forcefield.cofactor_charges = "am1bcc-nagl"
    ab = Config.model_validate(dict(system={"ligand": cfg.system.ligands, "protein": cfg.system.protein,
                                            "cofactors": [sdf], "cofactor_chains": ["I"]},
                                    forcefield=cfg.forcefield))

    def charges(molecule, method):
        # Use the same CPU-only charge fixture as _ligands.
        assert method == "am1bcc-nagl"
        molecule.offmol.assign_partial_charges("gasteiger")

    monkeypatch.setattr("cufep.prep.cofactors.assign_partial_charges", charges)
    cfg, _, protein = prepare_protein_and_settings(cfg, cfg.system.protein)
    with pytest.raises(ProteinError, match="same OpenMM template graph"):
        check_unique_templates([a, a], make_forcefield(ForceFieldSpec()))
    edge = out/"edge"
    info = prepare_edge(cfg, a, b, protein, edge, "cube")
    assert info["made_from"]["forcefield"] == prep_made_from(ab, a, False, "cube")["forcefield"]
    for leg in ("complex", "solvent"):
        saved = load_end_states(edge, leg)
        for endpoint in ("a", "b"):
            prepared = saved[endpoint]
            system = mm.XmlSerializer.deserialize(prepared["system_xml"])
            nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
            residues = {r.name: r for r in prepared["topology"].residues()}
            if leg == "solvent":
                assert "X01" not in residues and "X02" not in residues
                continue
            assert len(list(residues["X01"].atoms())) == 4
            ids = [atom.index for atom in residues["X02"].atoms()]
            assert set(ids).isdisjoint(prepared["ligand"])
            extras = set(prepared["solute"]) - set(prepared["protein"]) - set(prepared["ligand"])
            assert extras == set(ids) | {a.index for a in residues["X01"].atoms()}
            assert sum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                       for i in ids) == pytest.approx(-1)
            assert not lipid_atoms(prepared["topology"], protein)
    old = json.loads((edge/"prep/prep.json").read_text())
    del old["made_from"]["forcefield"]["receptor_selection_version"]
    (edge/"prep/prep.json").write_text(json.dumps(old))
    with pytest.raises(WorkflowError, match="other inputs"):
        prepared_edge(cfg, a, b, edge, "cube")

    ab.output.dir = out
    ab.backend = cfg.backend
    ab.solvation = cfg.solvation
    ab.dynamics = cfg.dynamics
    ab.thermodynamics = cfg.thermodynamics
    here = out/"absolute"
    prepare_ligand(ab, a, protein, here, False, "cube")
    prepare_apo(ab, a, protein, here, False, "cube")
    for name in ("complex", "apo"):
        built = load_prepared(here/"prep", name)
        extra = {atom.index for atom in built["topology"].atoms() if atom.residue.name in ("X01", "X02")}
        assert extra == set(built["solute"]) - set(built["ligand"]) - set(built["protein"])
        assert len(extra) == 11
        assert extra <= solute_correspondence(built, built).keys()
    built = load_prepared(here/"prep", "complex")

    class Checked(Exception):
        pass

    def check_restraints(system, positions, box, frame_atoms, settings, *args, **kwargs):
        extra = [a for a in built["topology"].atoms() if a.residue.name in ("X01", "X02")]
        assert {a.index for a in extra} <= set(frame_atoms)
        assert set(settings.restrained_atoms) & {a.index for a in extra} == {
            a.index for a in extra if a.element.atomic_number > 1}
        raise Checked

    monkeypatch.setattr("cufep.sampling.equilibrate.pre_equilibrate", check_restraints)
    with pytest.raises(Checked):
        run_pre_equilibration(ab, "complex", built, None, "isotropic", {}, 42, here/"equil.npz", 0)
    sdf.write_text(sdf.read_text()+"\n")
    assert edge_made_from(cfg, a, b, "cube")["forcefield"] != info["made_from"]["forcefield"]
