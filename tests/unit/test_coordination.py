"""Synthetic ffxml coefficients test explicit external metal bonds, not a parameter set for simulation."""
from __future__ import annotations

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest
from test_receptor_parameters import _atom, _charges, _peptide

from cufep.prep.forcefield import ForceFieldSpec, make_forcefield
from cufep.prep.protein import ProteinError, prepare_protein

pytestmark = pytest.mark.needs("pdbfixer")

_TERMS = """<ForceField>
  <AtomTypes>
    <Type name="mtZn" class="mtZn" element="Zn" mass="65.38"/>
    <Type name="mtCl" class="mtCl" element="Cl" mass="35.45"/>
    <Type name="mtO" class="mtO" element="O" mass="16"/>
    <Type name="mtH" class="mtH" element="H" mass="1.008"/>
  </AtomTypes>
  <Residues>
    <Residue name="MZN">
      <Atom name="ZN" type="mtZn" charge="1.4"/>
      <ExternalBond atomName="ZN"/><ExternalBond atomName="ZN"/>
    </Residue>
    <Residue name="MCL">
      <Atom name="CL" type="mtCl" charge="-0.7"/><ExternalBond atomName="CL"/>
    </Residue>
    <Residue name="MOH">
      <Atom name="O" type="mtO" charge="-1.1"/><Atom name="H" type="mtH" charge="0.4"/>
      <Bond atomName1="O" atomName2="H"/><ExternalBond atomName="O"/>
    </Residue>
  </Residues>
  <HarmonicBondForce>
    <Bond type1="mtZn" type2="mtCl" length="0.235" k="200000"/>
    <Bond type1="mtZn" type2="mtO" length="0.2" k="215000"/>
    <Bond type1="mtO" type2="mtH" length="0.1" k="300000"/>
  </HarmonicBondForce>
  <HarmonicAngleForce>
    <Angle type1="mtCl" type2="mtZn" type3="mtO" angle="2.9" k="240"/>
    <Angle type1="mtZn" type2="mtO" type3="mtH" angle="1.9" k="220"/>
  </HarmonicAngleForce>
  <PeriodicTorsionForce>
    <Proper type1="mtCl" type2="mtZn" type3="mtO" type4="mtH" periodicity1="2" phase1="0" k1="1"/>
  </PeriodicTorsionForce>
  <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">
    <UseAttributeFromResidue name="charge"/>
    <Atom type="mtZn" sigma="0.29" epsilon="0.4"/><Atom type="mtCl" sigma="0.4" epsilon="0.1"/>
    <Atom type="mtO" sigma="0.32" epsilon="0.8"/><Atom type="mtH" sigma="0.1" epsilon="0"/>
  </NonbondedForce></ForceField>"""

_PAIRS = (("Z:4:ZN", "D:5:CL"), ("Z:4:ZN", "D:6:O"))


def _inputs(tmp_path, pairs=_PAIRS, records=(), xml=_TERMS):
    metal = _atom(77, "ZN", "MZN", "Z", 4, (10, 10, 10), "Zn")
    donors = [_atom(78, "CL", "MCL", "D", 5, (12.35, 10, 10), "Cl"),
              _atom(79, "O", "MOH", "D", 6, (8.05, 10.5, 10)),
              _atom(80, "H", "MOH", "D", 6, (7.8, 11.4, 10.35))]
    pdb = _peptide(tmp_path/"protein.pdb", extra=[metal, *donors, *records])
    template = tmp_path/"metal.xml"
    template.write_text(xml)
    return pdb, ForceFieldSpec(residue_templates=(template,), coordination_bonds=pairs)


@pytest.mark.parametrize("records", [(), ("CONECT   77   78   79",)])
def test_explicit_coordination_energy_and_charge(tmp_path, records):
    from cufep.workflow import _solute_of

    pdb, spec = _inputs(tmp_path, records=records)
    ff = make_forcefield(spec)
    prepared = prepare_protein(pdb, forcefield=ff)
    assert _charges(ff, prepared)[-4:] == pytest.approx([1.4, -.7, -1.1, .4])
    assert _solute_of(prepared.topology, [])["protein"] == [
        a.index for a in prepared.topology.atoms() if a.residue.chain.id == "A"]
    assert _solute_of(prepared.topology, [], prepared)["solute"] == list(range(prepared.topology.getNumAtoms()))
    bonds = [(a.name, b.name) for a, b in prepared.topology.bonds() if a.name == "ZN" or b.name == "ZN"]
    assert len(bonds) == 2 and {s for pair in bonds for s in pair} == {"ZN", "CL", "O"}
    system = ff.createSystem(prepared.topology)
    bf = next(f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce))
    for f in system.getForces():
        if not isinstance(f, mm.HarmonicBondForce):
            f.setForceGroup(1)
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))

    def energy(xyz):
        context.setPositions(xyz)
        return context.getState(energy=True, groups={0}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    xyz = prepared.positions_nm().copy()
    before = energy(xyz)
    xyz[-3, 0] += .01
    assert energy(xyz)-before == pytest.approx(0.5*200000*.01**2, abs=1e-8)
    assert bf.getNumBonds() == prepared.topology.getNumBonds()


@pytest.mark.parametrize(("pairs", "records", "pattern"), [
    ((), (), "ExternalBond"),
    (_PAIRS[:1], (), "ExternalBond"),
    (_PAIRS, ("CONECT   77   78",), "LINK/CONECT"),
    (_PAIRS, ("LINK        ZN   MZN Z   4                O    GLY A   1",), "connection absent"),
    ((_PAIRS[0], ("Z:4:ZN", "A:1:O")), (), "dedicated residue template"),
    ((_PAIRS[0], ("Z:4:ZN", "D:6:BAD")), (), "exactly one atom"),
    ((_PAIRS[0], _PAIRS[0]), (), "unique inter-residue"),
])
def test_refuse_incomplete_or_conflicting_coordination(tmp_path, pairs, records, pattern):
    pdb, spec = _inputs(tmp_path, pairs=pairs, records=records)
    with pytest.raises(ProteinError, match=pattern):
        prepare_protein(pdb, forcefield=make_forcefield(spec))


@pytest.mark.parametrize(("remove", "pattern"), [
    ('<Bond type1="mtZn" type2="mtO"', "missing harmonic bond"),
    ('<Angle type1="mtCl"', "missing harmonic bond"),
    ('<Proper type1="mtCl"', "missing periodic torsion"),
])
def test_refuse_incomplete_energetic_terms(tmp_path, remove, pattern):
    xml = "\n".join(line for line in _TERMS.splitlines() if remove not in line)
    pdb, spec = _inputs(tmp_path, xml=xml)
    with pytest.raises(ValueError, match=pattern):
        prepare_protein(pdb, forcefield=make_forcefield(spec))


def _coordinated_cysteine(tmp_path):
    # Use the installed backbone only as a test fixture. Metal-bound SG has its own
    # charge and type. Its graph alone is indistinguishable from the default CYX.
    from xml.etree import ElementTree as ET

    base = app.ForceField("amber14/protein.ff14SB.xml")._templates["CYM"]
    tree = ET.fromstring(_TERMS)
    ET.SubElement(tree.find("AtomTypes"), "Type", {"name": "mtS", "class": "mtS", "element": "S", "mass": "32"})
    residue = ET.SubElement(tree.find("Residues"), "Residue", name="CZS")
    for atom in base.atoms:
        ET.SubElement(residue, "Atom", name=atom.name, type="mtS" if atom.name == "SG" else atom.type,
                      charge=str(atom.parameters["charge"]))
    for a, b in base.bonds:
        ET.SubElement(residue, "Bond", atomName1=base.atoms[a].name, atomName2=base.atoms[b].name)
    for site in ("N", "C", "SG"):
        ET.SubElement(residue, "ExternalBond", atomName=site)
    zn = tree.find("Residues/Residue")
    zn.remove(zn.find("ExternalBond"))
    for t in ("mtZn", "protein-CT"):
        ET.SubElement(tree.find("HarmonicBondForce"), "Bond", type1="mtS", type2=t, length=".2", k="210000")
    for t in ("protein-CX", "protein-H1"):
        ET.SubElement(tree.find("HarmonicAngleForce"), "Angle", type1="mtS", type2="protein-CT", type3=t,
                      angle="1.9", k="300")
    ET.SubElement(tree.find("HarmonicAngleForce"), "Angle", type1="mtZn", type2="mtS", type3="protein-CT",
                  angle="1.9", k="300")
    ET.SubElement(tree.find("PeriodicTorsionForce"), "Proper", type1="mtZn", type2="mtS", type3="protein-CT",
                  type4="", periodicity1="3", phase1="0", k1="1")
    ET.SubElement(tree.find("NonbondedForce"), "Atom", type="mtS", sigma=".3", epsilon="1")
    template = tmp_path/"donor.xml"
    ET.ElementTree(tree).write(template)
    ff = make_forcefield(ForceFieldSpec(residue_templates=(template,), coordination_bonds=(("Z:4:ZN", "A:2:SG"),)))
    pdb = _peptide(tmp_path/"bound.pdb", "CZS", extra=[_atom(77, "ZN", "MZN", "Z", 4, (5.7, 1.75, 3.1), "Zn"),
                                                     "CONECT   77   70"])
    pdb.write_text(pdb.read_text().replace("HETATM    8", _atom(70, "SG", "CZS", "A", 2, (3.7, 1.75, 3.1), "S")
                                          + "\nHETATM    8"))
    return prepare_protein(pdb, forcefield=ff), ff


def test_custom_cysteine_donor_keeps_peptide_links_and_its_own_parameters(tmp_path):
    from cufep.config.schema import Rest2Config
    from cufep.workflow import _solute_of, rest2_region

    protein, ff = _coordinated_cysteine(tmp_path)
    sg = next(a for a in protein.topology.atoms() if a.name == "SG")
    assert _charges(ff, protein)[sg.index] == pytest.approx(-.8844)
    assert sum(a.residue != b.residue for a, b in protein.topology.bonds()) == 3
    assert [r.name for r in protein.topology.residues()] == ["GLY", "CZS", "GLY", "MZN"]
    members = _solute_of(protein.topology, [], protein)
    hot, _ = rest2_region(Rest2Config(region="protein"), protein.topology, protein.positions_nm(),
                          [], members["protein"], protein.input_chains)
    donor = {a.index for a in sg.residue.atoms()}
    assert len(donor.intersection(hot)) == len(donor) == 10
    assert members["solute"] == list(range(protein.topology.getNumAtoms()))
    assert members["protein"] == sorted(hot) == [
        a.index for a in protein.topology.atoms() if a.residue.name != "MZN"]
    # Modeller copies topology objects when a cofactor or solvent is added. A molecule
    # on another chain with matching atom names must not inherit the donor's role.
    cofactor = app.Topology()
    residue = cofactor.addResidue("X01", cofactor.addChain("Z"))
    for atom in sg.residue.atoms():
        cofactor.addAtom(atom.name, atom.element, residue)
    model = app.Modeller(protein.topology, protein.positions)
    model.add(cofactor, protein.positions_nm()[sorted(donor)] * unit.nanometer)
    assert _solute_of(model.topology, [])["protein"] == members["protein"]


@pytest.mark.needs("rdkit", "openff.toolkit")
def test_coordination_yaml_both_complexes_and_restart(tmp_path):
    import yaml
    from test_rbfe_run import _ligands

    from cufep.config.schema import load_config
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.prep import prepare_edge, prepared_edge
    from cufep.run import prepare_protein_and_settings
    from cufep.workflow import WorkflowError, check_prepared, load_prepared, prepare_ligand

    out = tmp_path/"out"
    a, b = _ligands(tmp_path, out)
    _inputs(tmp_path, records=("CONECT   77   78   79",))
    for absolute in (True, False):
        path = tmp_path/"input.yaml"
        system = {"protein": "protein.pdb", "ligand" if absolute else "ligands": "ligands.sdf"}
        path.write_text(yaml.safe_dump({
            "system": system,
            "forcefield": {"coordination_bonds": _PAIRS, "residue_templates": ["metal.xml"]},
            "backend": {"name": "openmm", "platform": "Reference"},
            "output": {"dir": str(out)},
        }))
        cfg = (load_config if absolute else load_rbfe_config)(path)
        cfg, _, protein = prepare_protein_and_settings(cfg, cfg.system.protein)
        directory = out/("absolute" if absolute else "relative")
        if absolute:
            prepare_ligand(cfg, a, protein, directory, False, "cube")
            assert check_prepared(cfg, a, directory, False, "cube")
        else:
            prepare_edge(cfg, a, b, protein, directory, "cube")
            assert prepared_edge(cfg, a, b, directory, "cube")
        for suffix in (("",) if absolute else ("_a", "_b")):
            for leg in ("complex", "solvent"):
                saved = load_prepared(directory/"prep", leg+suffix)
                top = saved["topology"]
                centres = [atom for atom in top.atoms() if atom.residue.name == "MZN"]
                if leg == "solvent":
                    assert not centres
                    continue
                (centre,) = centres
                assert centre.index not in saved["ligand"]
                assert sum(centre in bond for bond in top.bonds()) == 2
                system = mm.XmlSerializer.deserialize(saved["system_xml"])
                nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
                assert nb.getParticleParameters(centre.index)[0].value_in_unit(unit.elementary_charge) == 1.4
                c = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
                c.setPositions(saved["positions"])
                assert np.isfinite(c.getState(energy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
                del c
        cfg.forcefield.coordination_bonds[0] = ("Z:4:ZN", "D:7:CL")
        with pytest.raises(WorkflowError, match="other input"):
            if absolute:
                check_prepared(cfg, a, directory, False, "cube")
            else:
                prepared_edge(cfg, a, b, directory, "cube")
