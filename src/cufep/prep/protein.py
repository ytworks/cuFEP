"""Protein preparation from a bare PDB file.

Goal: accept "a protein PDB" as the only receptor input and return a Topology that the
force field can parameterize, changing as little as possible and recording every change.

Rules (see docs/protocol.md, "Inputs"):

* Hydrogens present in the file are kept and define protonation/tautomer states.
  Missing hydrogens are added at the requested pH.
* Missing heavy atoms of standard residues are rebuilt (PDBFixer).
* Chain breaks split the chain; the two new ends get neutral ACE/NME caps. Missing
  loops are never modelled.
* Chain ends that are explicitly charged in the file (N with three hydrogens, C with
  OXT) stay charged. Ends carrying a hydrogen cap or a lone backbone hydrogen are
  capped with ACE/NME. In files without hydrogens, chain ends become charged termini.
* Water and monatomic ions are kept. Any other unknown residue stops the run.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
from openmm.app import element as elem

MODIFIED_AMINO_ACIDS = {"TYS", "TPO", "SEP", "PTR", "CSS", "CSO", "S1P", "T1P", "Y1P"}
AMINO_ACIDS = MODIFIED_AMINO_ACIDS | {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET",
    "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "CYX", "CYM", "ASH", "GLH", "LYN",
}
_CANONICAL = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
              "CYX": "CYS", "CYM": "CYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}
CAPS = {"ACE", "NME", "NMA"}
WATER = {"HOH", "WAT", "H2O", "TIP", "TIP3", "SOL"}
TITRATABLE = {"HIS", "ASP", "GLU", "LYS", "CYS", "TYR", "ARG"}
#: residues whose state infer_variant reads from the hydrogens of the file
INFERRED = {"HIS", "ASP", "GLU", "LYS", "CYS"}
MAX_PEPTIDE_BOND_NM = 0.16
#: neighbouring residues whose C-alpha atoms are this close are consecutive in the chain (3.8 A in a
#: peptide); used where the C or the N of the peptide bond is missing and PDBFixer is to rebuild it
MAX_CA_CA_NM = 0.42
#: protonated carboxyl groups: the two oxygens, the oxygen and the hydrogen names of the protonated
#: form in the force field (Amber: ASH carries HD2 on OD2, GLH HE2 on OE2), and the hydrogen names a
#: file may use
CARBOXYLS = {
    "ASP": (("OD1", "OD2"), "OD2", "HD2", ("HD1", "HD2")),
    "ASH": (("OD1", "OD2"), "OD2", "HD2", ("HD1", "HD2")),
    "GLU": (("OE1", "OE2"), "OE2", "HE2", ("HE1", "HE2")),
    "GLH": (("OE1", "OE2"), "OE2", "HE2", ("HE1", "HE2")),
}
MAX_OH_BOND_NM = 0.13
_CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


class ProteinError(ValueError):
    """The protein input cannot be prepared automatically."""


@dataclass
class ProteinReport:
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    had_hydrogens: bool = False
    chain_breaks: list[str] = field(default_factory=list)
    caps_added: list[str] = field(default_factory=list)
    protonation_assigned: list[str] = field(default_factory=list)
    net_charge: float | None = None

    def lines(self) -> list[str]:
        out = [f"note: {n}" for n in self.notes] + [f"WARNING: {w}" for w in self.warnings]
        return out


@dataclass
class PreparedProtein:
    topology: app.Topology
    positions: unit.Quantity
    report: ProteinReport
    #: chain of the input PDB of every chain of the prepared protein: the preparation gives every
    #: peptide segment a chain of its own (a chain break makes two), named A, B, ... in order, so
    #: residues named in the words of the input (sampling.rest2.residues) are found through this
    input_chains: dict[str, str] = field(default_factory=dict)
    cofactors: tuple = ()

    def positions_nm(self) -> np.ndarray:
        return np.asarray(self.positions.value_in_unit(unit.nanometer), dtype=float)

    def write_pdb(self, path: str | Path) -> None:
        from cufep.files import publish_with

        publish_with(path, lambda fh: app.PDBFile.writeFile(self.topology, self.positions, fh, keepIds=True))


# --------------------------------------------------------------------------- helpers
def residue_key(res) -> tuple[str, str, str]:
    """What identifies a residue in a PDB file: chain, residue number and insertion code.
    ``LYS 898`` and ``LYS 898A`` of one chain are two residues (review of PR 1)."""
    return (res.chain.id, str(res.id), (getattr(res, "insertionCode", "") or "").strip())


def _label(res) -> str:
    chain, number, code = residue_key(res)
    return f"{res.name}{number}{code}{'/' + chain if chain.strip() else ''}"


def _bonded(topology: app.Topology) -> dict[int, set[int]]:
    nbrs: dict[int, set[int]] = {a.index: set() for a in topology.atoms()}
    for b in topology.bonds():
        nbrs[b[0].index].add(b[1].index)
        nbrs[b[1].index].add(b[0].index)
    return nbrs


def _is_ion(res) -> bool:
    atoms = list(res.atoms())
    return len(atoms) == 1 and atoms[0].element is not None and atoms[0].element not in (elem.hydrogen, elem.carbon)


def _select_ions(topology, path, forcefield, report):
    """Match explicit charges before PDBFixer can drop them. No bonded metal model is implied."""
    # A user template with external bonds must pass the explicit connectivity check below.
    # Never reclassify its centre as an ordinary nonbonded ion.
    bonded = {name for name, t in getattr(forcefield, "_cufep_templates", {}).items() if t.externalBonds}
    ions = [r for r in topology.residues() if r.name not in WATER | AMINO_ACIDS | CAPS | bonded and _is_ion(r)]
    if not ions:
        return
    # PDBFile omits some metal CONECT bonds by design, so check the original records too.
    serials = {next(r.atoms()).id for r in ions}
    keys = {(r.chain.id, r.id, residue_key(r)[2]) for r in ions}
    for ln in path.read_text().splitlines():
        if ((ln.startswith("CONECT") and len(ln.rstrip()) > 11
             and any(ln[i:i+5].strip() in serials for i in range(6, len(ln), 5)))
                or (ln.startswith("LINK  ") and any((ln[i:i+1], ln[i+1:i+5].strip(), ln[i+5:i+6].strip()) in keys
                                                    for i in (21, 51)))):
            raise ProteinError("only nonbonded ions are supported, found a metal/ion link: " + ln.strip())
    for res in ions:
        atom = next(res.atoms())
        candidates = [t for t in forcefield._templates.values() if len(t.atoms) == 1
                      and t.atoms[0].element == atom.element and not t.externalBonds]
        if atom.formalCharge is not None:
            candidates = [t for t in candidates if t.atoms[0].parameters.get("charge") == atom.formalCharge]
        if len(candidates) > 1 and res.name in getattr(forcefield, "_cufep_templates", {}):
            candidates = [t for t in candidates if t.name == res.name]
        if len(candidates) != 1:
            raise ProteinError(f"{_label(res)}: no unique nonbonded {atom.element.symbol} template for formal "
                               f"charge {atom.formalCharge}. Specify the PDB formal charge and matching parameters.")
        template = candidates[0]
        report.notes.append(f"{_label(res)}: nonbonded ion {template.name}, "
                            f"charge {template.atoms[0].parameters.get('charge')}")
        res.name = template.name


def _template_names(topology, templates, report):
    """Unambiguous PDB aliases in the phosphate inputs. Retain coordinates and chemistry."""
    neighbors = _bonded(topology)
    for chain in topology.chains():
        residues = list(chain.residues())
        for res in residues:
            atoms = list(res.atoms())
            if res.name in templates:
                names = {a.name for a in templates[res.name].atoms}
                for a in atoms:
                    # An old PDB methyl hydrogen name, e.g. 1HG2 in TPO.
                    if a.element == elem.hydrogen and a.name[0].isdigit() and a.name not in names:
                        alias = a.name[1:] + a.name[0]
                        if alias in names:
                            report.notes.append(f"{_label(res)}: {a.name} named {alias} in the template")
                            a.name = alias
                continue
            if res.name not in AMINO_ACIDS:
                continue
            n = next((a for a in atoms if a.name == "N"), None)
            nh = [a for a in atoms if n and a.element == elem.hydrogen and a.index in neighbors[n.index]]
            if len(nh) == 1 and nh[0].name == "H11":
                report.notes.append(f"{_label(res)}: the sole hydrogen bonded to N (H11) named H")
                nh[0].name = "H"
            if res != residues[-1]:
                continue
            # OpenMM reads O1 as O. Two oxygens called O would collapse on the PDB round trip.
            oxygens = [a for a in atoms if a.name == "O" and a.element == elem.oxygen]
            charged = [a for a in oxygens if a.formalCharge == -1]
            if len(oxygens) == 2 and len(charged) == 1 and not any(a.name == "OXT" for a in atoms):
                report.notes.append(f"{_label(res)}: negatively charged terminal oxygen named OXT")
                charged[0].name = "OXT"
            # IRAK4 ends in an explicit –NH–CH3 with the residue label ALA.
            if res.name == "ALA" and n and len(nh) == 1 and len(atoms) == 6:
                ca = next((a for a in atoms if a.name == "CA" and a.element == elem.carbon), None)
                if (ca and ca.index in neighbors[n.index] and len(neighbors[n.index]) == 3
                        and sum(a.element == elem.hydrogen and a.index in neighbors[ca.index] for a in atoms) == 3):
                    report.notes.append(f"{_label(res)}: terminal N-methylamide named NME")
                    res.name = "NME"


def _backbone(atoms):
    return {("N", elem.nitrogen), ("CA", elem.carbon), ("C", elem.carbon), ("O", elem.oxygen)} <= {
        (a.name, a.element) for a in atoms}


def _peptide_templates(templates):
    """An internal or terminal peptide can have its own parameters without binding a metal."""
    names = set()
    for name, template in templates.items():
        if not (_backbone(template.atoms)
                and any(template.atoms[j].name in ("N", "C") for j in template.externalBonds)):
            continue
        bonds = {frozenset((template.atoms[i].name, template.atoms[j].name)) for i, j in template.bonds}
        if not all(frozenset(bond) in bonds for bond in (("N", "CA"), ("CA", "C"), ("C", "O"))):
            raise ProteinError(f"{name}: incomplete peptide backbone in the supplied template")
        names.add(name)
    return names


def peptide_residues(topology):
    """Recover nonstandard peptide residues from the actual junctions after topology copies."""
    residues = {r for r in topology.residues() if r.name in AMINO_ACIDS}
    for a, b in topology.bonds():
        if a.residue is not b.residue and a.residue.chain is b.residue.chain and {a.name, b.name} == {"N", "C"}:
            for r in (a.residue, b.residue):
                if r not in residues and _backbone(r.atoms()):
                    residues.add(r)
    return residues


def receptor_components(topology):
    """Identify additional receptor residues *before* adding solvent or a bilayer.

    Modeller can change atom numbers. Its copies preserve residue identifiers. Exclude
    all free ions, including those in the input, but retain explicitly bonded centres.
    """
    from cufep.prep.ligand import LIGAND_RESNAME

    bonded = {a.residue for pair in topology.bonds() for a in pair if pair[0].residue is not pair[1].residue}
    return {(*residue_key(r), r.name) for r in topology.residues()
            if r.name not in AMINO_ACIDS | CAPS | WATER and r.name != LIGAND_RESNAME
            and (r in bonded or not _is_ion(r))}


def _template_bonds(topology, positions_nm, templates, links=(), peptides=frozenset()):
    """Restore ffxml connectivity that would be lost on passing a PDB through PDBFixer.

    Atom names select the supplied protonation state. Refuse extra atoms, missing heavy
    atoms and undeclared links before addHydrogens can change the state of the residue.
    """
    hydrogens = {}
    if not templates:
        return hydrogens
    inter = {}
    for metal, donor in links:
        inter.setdefault(metal.residue, []).append((metal, donor))
        inter.setdefault(donor.residue, []).append((donor, metal))
    neighbors = _bonded(topology)
    for chain in topology.chains():
        residues = list(chain.residues())
        for i, res in enumerate(residues):
            template = templates.get(res.name)
            if template is None:
                continue
            atoms = {a.name: a for a in res.atoms()}
            expected = {a.name: a for a in template.atoms}
            missing = [a.name for a in template.atoms if a.name not in atoms and a.element != elem.hydrogen]
            extra = [n for n, a in atoms.items() if n not in expected or a.element != expected[n].element]
            if missing or extra or len(atoms) != len(list(res.atoms())):
                raise ProteinError(f"{_label(res)} differs from the ffxml template: "
                                   f"missing heavy atoms {missing}, unexpected atoms {extra}")
            by_index = {j: atoms.get(a.name) for j, a in enumerate(template.atoms)}
            pairs = list(inter.get(res, ()))
            declared = [template.atoms[j].name for j in template.externalBonds]
            for atom, _ in pairs:
                if atom.name not in declared:
                    raise ProteinError(f"{_label(res)}: missing ExternalBond for {atom.name}")
                declared.remove(atom.name)
            hydrogens[res.index] = []
            for a, b in template.bonds:
                left, right = template.atoms[a], template.atoms[b]
                if left.element == elem.hydrogen:
                    hydrogens[res.index].append((left.name, right.name))
                if right.element == elem.hydrogen:
                    hydrogens[res.index].append((right.name, left.name))
                if by_index[a] is not None and by_index[b] is not None:
                    pairs.append((by_index[a], by_index[b]))
            for name in declared:
                atom = atoms.get(name)
                if res.name not in peptides or atom is None or name not in ("N", "C"):
                    raise ProteinError(f"{_label(res)}: ExternalBond at {name} has no declared coordination partner")
                k, partner = (i-1, "C") if atom.name == "N" else (i+1, "N")
                other = (next((a for a in residues[k].atoms() if a.name == partner), None)
                         if 0 <= k < len(residues) else None)
                if (other is None or other.residue.name not in AMINO_ACIDS | CAPS | peptides
                        or np.linalg.norm(positions_nm[atom.index] - positions_nm[other.index]) > MAX_PEPTIDE_BOND_NM):
                    raise ProteinError(f"{_label(res)}: template requires a peptide bond at {atom.name}")
                pairs.append((atom, other))
            bonds = {frozenset((a.index, b.index)) for a, b in pairs}
            if any(frozenset((a.index, j)) not in bonds for a in atoms.values() for j in neighbors[a.index]):
                raise ProteinError(f"{_label(res)}: a PDB bond conflicts with the supplied residue template")
            for a, b in pairs:
                if b.index not in neighbors[a.index]:
                    topology.addBond(a, b)
                    neighbors[a.index].add(b.index)
                    neighbors[b.index].add(a.index)
    return hydrogens


def _check_template_links(path, topology, templates, links=()):
    """Do not silently omit a declared connection that PDBFile itself ignored, e.g. metal coordination."""
    atoms = {a.id: a for a in topology.atoms()}
    by_name = {(*residue_key(a.residue), a.name): a for a in atoms.values()}
    neighbors = _bonded(topology)
    reported = {}
    centres = {metal for metal, _ in links}
    directed = set()
    sites = {atom for pair in links for atom in pair}
    input_sites = set()

    def check(a, b, record):
        if not any(atom is not None and atom.residue.name in templates for atom in (a, b)):
            return
        if a is None or b is None or b.index not in neighbors[a.index]:
            raise ProteinError("connection absent from the supplied residue template: " + record.strip())
        if (a in centres or b in centres) and record.startswith("CONECT"):
            if (a, b) in directed:
                raise ProteinError("repeated CONECT partner for a single coordination bond: " + record.strip())
            directed.add((a, b))
        for left, right in ((a, b), (b, a)):
            if left in centres:
                reported.setdefault(left, set()).add(right)

    def endpoint(line, i):
        atom = by_name.get((line[i:i+1], line[i+1:i+5].strip(), line[i+5:i+6].strip(), line[i-9:i-5].strip()))
        if atom in sites and (line[i-4:i-1].strip() != atom.residue.name or line[i-5:i-4].strip()):
            raise ProteinError("ambiguous residue or alternate location for coordination: " + line.strip())
        return atom

    for line in path.read_text().splitlines():
        if sites and line.startswith(("ATOM  ", "HETATM")):
            atom = endpoint(line, 21)
            if atom in sites:
                if atom in input_sites:
                    raise ProteinError("duplicate input atom for coordination: " + line.strip())
                input_sites.add(atom)
        elif line.startswith("CONECT"):
            for i in range(11, len(line.rstrip()), 5):
                check(atoms.get(line[6:11].strip()), atoms.get(line[i:i+5].strip()), line)
        elif line.startswith("LINK  "):
            check(endpoint(line, 21), endpoint(line, 51), line)
    if sites != input_sites:
        raise ProteinError("coordination_bonds must name the original atoms in the PDB")
    for centre, partners in reported.items():
        if partners != {b for a, b in links if a == centre}:
            raise ProteinError(f"{_label(centre.residue)}: LINK/CONECT disagrees with coordination_bonds")


def _cap_kind(res, nbrs, atoms_by_index) -> tuple[str, int] | None:
    """Recognise an ACE or NME cap written as an unknown residue.

    Returns ``(kind, index of the protein atom it is bonded to)`` or ``None``.
    """
    atoms = list(res.atoms())
    heavy = sorted(a.element.symbol for a in atoms if a.element is not None and a.element != elem.hydrogen)
    own = {a.index for a in atoms}
    external = [(a, j) for a in atoms for j in nbrs[a.index] if j not in own]
    if len(external) != 1:
        return None
    cap_atom, partner_index = external[0]
    partner = atoms_by_index[partner_index]
    if heavy == ["C", "C", "O"] and cap_atom.element == elem.carbon and partner.name == "N":
        return "ACE", partner_index
    if heavy == ["C", "N"] and cap_atom.element == elem.nitrogen and partner.name == "C":
        return "NME", partner_index
    return None


def _rename_cap(kind: str, atoms, nbrs) -> dict[int, str]:
    """Standard atom names for a recognised cap."""
    own = {a.index for a in atoms}
    names: dict[int, str] = {}
    if kind == "ACE":
        carbonyl = next(a for a in atoms if a.element == elem.carbon and any(j not in own for j in nbrs[a.index]))
        names[carbonyl.index] = "C"
        for a in atoms:
            if a.element == elem.oxygen:
                names[a.index] = "O"
            elif a.element == elem.carbon and a.index != carbonyl.index:
                names[a.index] = "CH3"
        hs = [a for a in atoms if a.element == elem.hydrogen]
        for k, a in enumerate(hs):
            names[a.index] = f"H{k + 1}"
    else:  # NME
        n_atom = next(a for a in atoms if a.element == elem.nitrogen)
        names[n_atom.index] = "N"
        c_atom = next(a for a in atoms if a.element == elem.carbon)
        names[c_atom.index] = "C"
        k = 1
        for a in atoms:
            if a.element == elem.hydrogen:
                if a.index in nbrs[n_atom.index]:
                    names[a.index] = "H"
                else:
                    names[a.index] = f"H{k}"
                    k += 1
    return names


#: hydrogens of the backbone; every other hydrogen of an amino acid is on its side chain
BACKBONE_HYDROGENS = {"H", "H1", "H2", "H3", "HN", "HA", "HA2", "HA3"}


def carboxyl_renames(res, positions_nm) -> dict[int, str]:
    """New names for the atoms of a protonated carboxyl group, so that the proton keeps the oxygen it
    is bonded to in the file. The force field puts it on one named oxygen (OD2 of ASH, OE2 of GLH):
    a proton given as HD1 on OD1 was otherwise rebuilt on OD2, 2.9 A away from where it was, and the
    donor of a hydrogen bond in the pocket changed sides (review of PR 1). The two oxygens of a
    carboxyl group are equivalent, so the one with the proton takes the name of the force field and
    the other takes the other name. Empty if the residue has no single carboxyl proton bonded to one
    of its oxygens."""
    spec = CARBOXYLS.get(res.name)
    if spec is None:
        return {}
    oxygens, target_o, target_h, h_names = spec
    atoms = {a.name: a for a in res.atoms()}
    protons = [atoms[name] for name in h_names if name in atoms]
    if len(protons) != 1 or not all(name in atoms for name in oxygens):
        return {}
    h = protons[0]
    pos = np.asarray(positions_nm)
    distance = {name: float(np.linalg.norm(pos[atoms[name].index] - pos[h.index])) for name in oxygens}
    bonded = min(distance, key=distance.get)
    if distance[bonded] > MAX_OH_BOND_NM:
        return {}
    out = {h.index: target_h}
    if bonded != target_o:
        out[atoms[bonded].index] = target_o
        out[atoms[target_o].index] = bonded
    return out


def infer_variant(res) -> str | None:
    """Protonation variant implied by the hydrogens already on a residue, or None where they do
    not decide it; ``Modeller.addHydrogens`` then assigns the state at the pH of the run.

    The hydrogens decide nothing when the side chain carries none (a file with hydrogens on the
    backbone only), when a histidine has neither HD1 nor HE2 (a ring without its proton is no
    state of the force field: HIN has no template in Amber14, review of PR 1), when a lysine has
    neither two nor three HZ, and when a cysteine without HG is not in a disulfide bond (CYX
    belongs to a bonded pair; addHydrogens makes it from the bonds of the topology).
    """
    names = {a.name for a in res.atoms() if a.element == elem.hydrogen}
    if not names - BACKBONE_HYDROGENS:
        return None
    base = _CANONICAL.get(res.name, res.name)
    if base == "HIS":
        d, e = "HD1" in names, "HE2" in names
        return "HIP" if d and e else "HID" if d else "HIE" if e else None
    if base == "ASP":
        return "ASH" if names & {"HD2", "HD1"} else "ASP"
    if base == "GLU":
        return "GLH" if names & {"HE2", "HE1"} else "GLU"
    if base == "LYS":
        hz = len([n for n in names if n.startswith("HZ")])
        return "LYS" if hz >= 3 else "LYN" if hz == 2 else None
    if base == "CYS":
        return "CYS" if "HG" in names else None
    return None


# --------------------------------------------------------------------------- main
#: the seed of PDBFixer's integrator when it places missing atoms and caps. OpenMM reads 0 as "a new seed
#: for every Context", which made the caps of one input land up to 1.8 A apart from one preparation to the
#: next (review of PR 1)
PREPARATION_SEED = 1


class _SeededPythonRandom:
    """Python's own random numbers seeded with ``seed`` while the block runs, and as they were after it:
    OpenMM's Modeller.addHydrogens starts every new hydrogen from random.random(), so the hydrogens of
    the caps of one input landed up to 1.9 A apart from one preparation to the next."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)

    def __enter__(self):
        import random

        self.state = random.getstate()
        random.seed(self.seed)
        return self

    def __exit__(self, *exc) -> None:
        import random

        random.setstate(self.state)


def _preparation_platform():
    """The platform of the small minimisations of the preparation (missing atoms, caps, hydrogens): the
    Reference platform, whose results do not depend on the GPU or the order of summation, so that one
    input gives one prepared protein."""
    import openmm as mm

    return mm.Platform.getPlatformByName("Reference")


def _input_topology(pdb_path, forcefield, cofactor_chains, report):
    """Read the receptor and restore template bonds before rebuilding or moving any atoms."""
    from pdbfixer import PDBFixer

    from cufep.prep import coordination

    if not pdb_path.exists():
        raise ProteinError(f"protein file not found: {pdb_path}")

    # ---- 1. read; replace non-standard residues PDBFixer knows (e.g. MSE -> MET) -------------
    fixer0 = PDBFixer(filename=str(pdb_path))
    if cofactor_chains:
        # Already read as whole molecules in load_cofactors. Keep them out of PDBFixer's
        # replacements and cap decisions. add_cofactors restores them at their input positions.
        removed = [c for c in fixer0.topology.chains() if c.id in cofactor_chains]
        if sorted(c.id for c in removed) != sorted(cofactor_chains):
            raise ProteinError("each selected cofactor must be a unique, complete PDB chain")
        if any((a.residue.chain in removed) != (b.residue.chain in removed) for a, b in fixer0.topology.bonds()):
            raise ProteinError("a cofactor cannot be bonded to a protein chain")
        model = app.Modeller(fixer0.topology, fixer0.positions)
        model.delete(removed)
        fixer0.topology, fixer0.positions = model.topology, model.positions
    # Keep the scan of the input PDB and the residue keys used by PDBFixer and
    # the templates in agreement. Do not case-fold arbitrary user template names.
    from cufep.prep.forcefield import PHOSPHORYLATED

    for residue in fixer0.topology.residues():
        name = residue.name.upper()
        if name in PHOSPHORYLATED and name != residue.name:
            report.notes.append(f"{_label(residue)}: normalized phosphate residue name to {name}")
            residue.name = name
    _select_ions(fixer0.topology, pdb_path, forcefield, report)
    # These public inputs carry covalent modifications. PDBFixer would silently
    # remove the modified group when replacing the residue with its parent.
    templates = getattr(forcefield, "_cufep_templates", {})
    modified = [f"{r.name} {r.chain.id}:{r.id}" for r in fixer0.topology.residues()
                if r.name in MODIFIED_AMINO_ACIDS and r.name not in templates]
    if modified:
        raise ProteinError(f"{pdb_path.name}: modified residues need explicit parameters: "
                           + ", ".join(modified) + ". No parent substitutions were made.")
    fixer0.findNonstandardResidues()
    fixer0.nonstandardResidues = [(r, name) for r, name in fixer0.nonstandardResidues if r.name not in templates]
    if fixer0.nonstandardResidues:
        report.warnings.append("non-standard residues replaced by their standard parent: "
                               + ", ".join(f"{_label(r)}->{new}" for r, new in fixer0.nonstandardResidues))
        fixer0.replaceNonstandardResidues()
    top, pos = fixer0.topology, np.asarray(fixer0.positions.value_in_unit(unit.nanometer), dtype=float)
    bond_names = getattr(forcefield, "_cufep_coordination_bonds", ())
    links = coordination.resolve(top, bond_names, forcefield)
    peptides = _peptide_templates(templates)
    if templates:
        _template_names(top, templates, report)
        _template_bonds(top, pos, templates, links, peptides)
        _check_template_links(pdb_path, top, templates, links)
    for metal, donor in bond_names:
        report.notes.append(f"ffxml coordination bond between {metal} and {donor}")
    return top, pos, templates, links, peptides


def input_peptide_atoms(cfg):
    """Heavy-atom positions (nm) and residue indices for input-pose contact checks."""
    from cufep.prep.forcefield import ForceFieldSpec, make_forcefield

    ff = make_forcefield(ForceFieldSpec.from_config(cfg.forcefield))
    top, positions, _, _, _ = _input_topology(cfg.system.protein, ff, cfg.system.cofactor_chains, ProteinReport())
    residues = peptide_residues(top)
    atoms = [a for a in top.atoms() if a.residue in residues and a.element and a.element.atomic_number > 1]
    return positions[[a.index for a in atoms]], [a.residue.index for a in atoms]


def prepare_protein(pdb_path: str | Path, forcefield: app.ForceField | None = None, ph: float = 7.4,
                    keep_water: bool = True, seed: int = PREPARATION_SEED, cofactor_chains=()) -> PreparedProtein:
    """Prepare a protein PDB for simulation. See the module docstring for the rules. The result is
    the same every time for one input: the minimisations that place missing atoms, caps and
    hydrogens run on the Reference platform with the integrator seed ``seed`` (never 0)."""
    from pdbfixer import PDBFixer

    from cufep.prep import coordination

    if int(seed) == 0:
        raise ValueError("the seed of the preparation must not be 0: OpenMM reads 0 as a new seed every time")
    pdb_path = Path(pdb_path)
    report = ProteinReport()
    if forcefield is None:
        from cufep.prep.forcefield import ForceFieldSpec, make_forcefield

        forcefield = make_forcefield(ForceFieldSpec())
    top, pos, templates, links, peptides = _input_topology(pdb_path, forcefield, cofactor_chains, report)
    nbrs = _bonded(top)
    atoms_by_index = {a.index: a for a in top.atoms()}

    # ---- 2. classify residues ---------------------------------------------------------------
    kinds: dict[int, str] = {}                 # residue.index -> aa | cap | water | ion
    cap_info: dict[int, tuple[str, int]] = {}  # residue.index -> (ACE|NME, bonded protein atom index)
    unknown = []
    for res in top.residues():
        name = res.name.upper()
        if name in AMINO_ACIDS | peptides:
            kinds[res.index] = "aa"
        elif name in CAPS:
            kinds[res.index] = "cap"
        elif name in WATER:
            kinds[res.index] = "water"
        elif _is_ion(res):
            kinds[res.index] = "ion"
        elif name in templates:
            kinds[res.index] = "cofactor"
        else:
            cap = _cap_kind(res, nbrs, atoms_by_index)
            if cap is not None:
                kinds[res.index] = "cap"
                cap_info[res.index] = cap
            else:
                unknown.append(res)
    if unknown:
        names = ", ".join(sorted({_label(r) for r in unknown})[:12])
        raise ProteinError(
            f"{pdb_path.name}: residues that cannot be parameterized automatically: {names}. "
            "Remove them, or pass cofactors as SDF files through `system.cofactors`. "
            "The ligand must be given as an SDF file, not inside the PDB.")
    aa_res = [r for r in top.residues() if kinds[r.index] == "aa"]
    if not aa_res:
        raise ProteinError(f"{pdb_path.name}: no amino-acid residues found")
    n_with_h = sum(1 for r in aa_res if any(a.element == elem.hydrogen for a in r.atoms()))
    report.had_hydrogens = n_with_h > 0.5 * len(aa_res)
    report.notes.append("hydrogens found in the file: protonation states are taken from it" if report.had_hydrogens
                        else f"no hydrogens in the file: adding them at pH {ph}")

    # ---- 3. peptide segments: split chains at breaks -----------------------------------------
    def atom(res, name):
        return next((a for a in res.atoms() if a.name == name), None)

    segments: list[list] = []
    for chain in top.chains():
        current: list = []
        for res in chain.residues():
            if kinds[res.index] != "aa":
                continue
            if current:
                c_prev, n_cur = atom(current[-1], "C"), atom(res, "N")
                if c_prev is not None and n_cur is not None:
                    connected = np.linalg.norm(pos[c_prev.index] - pos[n_cur.index]) <= MAX_PEPTIDE_BOND_NM
                else:
                    # the C or the N of the bond is missing: PDBFixer rebuilds it (step 6) if the
                    # residues are neighbours, which their C-alpha atoms tell (review of PR 1: a
                    # missing N stopped the preparation as if the chain were broken there)
                    ca_prev, ca_cur = atom(current[-1], "CA"), atom(res, "CA")
                    connected = (ca_prev is not None and ca_cur is not None
                                 and np.linalg.norm(pos[ca_prev.index] - pos[ca_cur.index]) <= MAX_CA_CA_NM)
                    if connected:
                        report.notes.append(f"backbone atom missing between {_label(current[-1])} and {_label(res)}: "
                                            "rebuilt, the chain is not broken there")
                if not connected:
                    report.chain_breaks.append(f"{_label(current[-1])} | {_label(res)}")
                    segments.append(current)
                    current = []
            current.append(res)
        if current:
            segments.append(current)
    if report.chain_breaks:
        report.warnings.append("chain breaks (ends are capped, missing loops are not modelled): "
                               + "; ".join(report.chain_breaks))

    # existing caps (standard-named or recognised from unknown residues), keyed by protein residue
    ace_for: dict[int, object] = {}
    nme_for: dict[int, object] = {}
    for res in top.residues():
        if kinds[res.index] != "cap":
            continue
        if res.index in cap_info:
            kind, partner_index = cap_info[res.index]
        else:
            kind = "ACE" if res.name.upper() == "ACE" else "NME"
            own = {a.index for a in res.atoms()}
            partners = [j for a in res.atoms() for j in nbrs[a.index] if j not in own]
            if len(partners) != 1:
                raise ProteinError(f"cap residue {_label(res)} is not bonded to exactly one protein atom")
            partner_index = partners[0]
        (ace_for if kind == "ACE" else nme_for)[atoms_by_index[partner_index].residue.index] = res

    # ---- 4. decide what happens at every segment end ------------------------------------------
    drop_atoms: set[int] = set()
    add_ace: set[int] = set()     # protein residue.index that needs a new ACE before it
    add_nme: set[int] = set()
    no_oxt: set[int] = set()      # residues that must not get an OXT from PDBFixer
    for s, seg in enumerate(segments):
        first, last = seg[0], seg[-1]
        internal_start = s > 0 and seg[0].chain.index == segments[s - 1][-1].chain.index
        internal_end = s + 1 < len(segments) and seg[-1].chain.index == segments[s + 1][0].chain.index
        # N-terminus
        if first.index not in ace_for and first.name not in templates:
            n_atom = atom(first, "N")
            if n_atom is None:
                raise ProteinError(f"residue {_label(first)} has no backbone N")
            n_h = [j for j in nbrs[n_atom.index] if atoms_by_index[j].element == elem.hydrogen]
            full = 2 if first.name == "PRO" else 3
            if len(n_h) >= full:
                pass                                        # explicit charged N-terminus
            elif n_h or internal_start:
                drop_atoms.update(n_h)                      # hydrogen cap / lone amide H / break
                add_ace.add(first.index)
        # C-terminus
        if last.index not in nme_for and last.name not in templates:
            c_atom, oxt = atom(last, "C"), atom(last, "OXT")
            if c_atom is None:
                raise ProteinError(f"residue {_label(last)} has no backbone C")
            stray = [a.index for a in last.atoms() if a.name == "HXT"]
            c_h = [j for j in nbrs[c_atom.index] if atoms_by_index[j].element == elem.hydrogen]
            if oxt is not None:
                if stray:
                    drop_atoms.update(stray)
                    report.warnings.append(f"{_label(last)}: neutral COOH terminus made charged (HXT removed)")
            elif stray or c_h or internal_end or report.had_hydrogens:
                # no OXT in a file that carries hydrogens: not a charged terminus -> neutral cap
                drop_atoms.update(stray)
                drop_atoms.update(c_h)
                add_nme.add(last.index)
                no_oxt.add(last.index)
            # else: no hydrogens in file, chain end without OXT -> PDBFixer adds OXT (charged)
        else:
            no_oxt.add(last.index)

    # ---- 5. rebuild a clean PDB: one chain per segment, caps in sequence order ----------------
    new_top = app.Topology()
    new_pos: list = []
    old_to_new: dict[int, object] = {}
    cap_plan: dict[tuple[int, int], list[str]] = {}

    def copy_res(res, chain, name=None, rename=None, resid=None):
        # the insertion code goes along: without it the PDB written below is read back with two
        # residues of one number merged into one
        code = residue_key(res)[2] if resid is None else ""
        new_res = new_top.addResidue(name or res.name, chain, id=str(resid if resid is not None else res.id),
                                     insertionCode=code)
        for a in res.atoms():
            if a.index in drop_atoms:
                continue
            na = new_top.addAtom((rename or {}).get(a.index, a.name), a.element, new_res)
            old_to_new[a.index] = na
            new_pos.append(pos[a.index])
        return new_res

    if len(segments) > len(_CHAIN_IDS) - 1:
        raise ProteinError("too many protein segments for PDB chain identifiers")
    input_chains: dict[str, str] = {}
    for s, seg in enumerate(segments):
        chain = new_top.addChain(_CHAIN_IDS[s])
        input_chains[_CHAIN_IDS[s]] = seg[0].chain.id
        first, last = seg[0], seg[-1]
        n_in_chain = 0
        if first.index in ace_for:
            cap = ace_for[first.index]
            copy_res(cap, chain, "ACE", _rename_cap("ACE", list(cap.atoms()), nbrs), resid=_int_id(first.id) - 1)
            n_in_chain += 1
        elif first.index in add_ace:
            cap_plan[(s, 0)] = ["ACE"]
            report.caps_added.append(f"ACE before {_label(first)}")
        for res in seg:
            copy_res(res, chain, rename=carboxyl_renames(res, pos))
            n_in_chain += 1
        if last.index in nme_for:
            cap = nme_for[last.index]
            copy_res(cap, chain, "NME", _rename_cap("NME", list(cap.atoms()), nbrs), resid=_int_id(last.id) + 1)
        elif last.index in add_nme:
            cap_plan[(s, n_in_chain)] = ["NME"]
            report.caps_added.append(f"NME after {_label(last)}")
    # waters and ions keep their numbers in a chain for each chain of the input they come from: in one
    # chain two waters numbered 401 of chains A and B were read back as one (review of PR 1). Each such
    # chain is built in one piece, in the order in which its chain first appears: the residues of an
    # OpenMM chain must follow each other, and waters of chains A, B, A stopped the preparation (review
    # of PR 1)
    hetero: dict[str, list] = {}
    for res in top.residues():
        kind = kinds[res.index]
        if kind in ("ion", "cofactor") or (kind == "water" and keep_water):
            hetero.setdefault(res.chain.id, []).append(res)
    if len(segments) + len(hetero) > len(_CHAIN_IDS):
        raise ProteinError("too many chains of protein segments, waters and ions for PDB chain identifiers")
    n_water = n_ion = 0
    for k, residues in enumerate(hetero.values()):
        chain = new_top.addChain(_CHAIN_IDS[len(segments) + k])
        for res in residues:
            kind = kinds[res.index]
            rename = {}
            if kind == "water":
                # The FXa inputs also use OW/1HW/2HW. OpenMM would add two more hydrogens
                # after the PDB round trip if it did not recognize the original names.
                aliases = {"OW": "O", "1HW": "H1", "2HW": "H2", "HW1": "H1", "HW2": "H2"}
                rename = {a.index: aliases[a.name] for a in res.atoms() if a.name in aliases}
            copy_res(res, chain, "HOH" if kind == "water" else res.name, rename=rename)
            n_water += kind == "water"
            n_ion += kind == "ion"
    if report.caps_added:
        report.notes.append("caps added: " + ", ".join(report.caps_added))
    report.notes.append(f"{len(aa_res)} residues in {len(segments)} segment(s); kept {n_water} waters and {n_ion} ions")

    buf = io.StringIO()
    app.PDBFile.writeFile(new_top, np.asarray(new_pos) * unit.nanometer, buf, keepIds=True)
    buf.seek(0)

    # ---- 6. PDBFixer: missing heavy atoms, caps, charged C-termini ----------------------------
    fixer = PDBFixer(pdbfile=buf, platform=_preparation_platform())
    fixer.missingResidues = dict(cap_plan)
    fixer.findMissingAtoms()
    capped_last = {
        (_CHAIN_IDS[s], *residue_key(seg[-1])[1:]) for s, seg in enumerate(segments) if seg[-1].index in no_oxt
    }
    fixer.missingTerminals = {r: a for r, a in fixer.missingTerminals.items() if residue_key(r) not in capped_last}
    rebuilt = [f"{_label(r)}:{'+'.join(a.name for a in atoms)}" for r, atoms in fixer.missingAtoms.items()]
    if rebuilt:
        report.warnings.append("missing heavy atoms rebuilt: " + ", ".join(rebuilt[:20])
                               + (" ..." if len(rebuilt) > 20 else ""))
    fixer.addMissingAtoms(seed=seed)

    # ---- 7. hydrogens: keep what is there, add what is missing ----------------------------------
    if templates:
        # PDBFixer can emit the same peptide junction twice when a cap was inserted
        # and the preceding residue was unknown to it (e.g. SEP346–ARG347 of IRAK4).
        # Remove the duplicates before reconstructing the single declared bond.
        seen, duplicates = set(), []
        for bond in fixer.topology.bonds():
            a, b = bond
            edge = frozenset((a.index, b.index))
            if edge in seen and (a.residue.name in templates or b.residue.name in templates):
                duplicates.append(bond)
            seen.add(edge)
        if duplicates:
            clean = app.Modeller(fixer.topology, fixer.positions)
            clean.delete(duplicates)
            fixer.topology, fixer.positions = clean.topology, clean.positions
            report.notes.append(f"removed {len(duplicates)} duplicate template bond(s) from PDBFixer")
    # Chain letters and atom indices can both have changed. Translate the declared names
    # through the actual copy, then re-resolve after cap insertion and again after hydrogens.
    prepared_names = [(coordination.atom_name(old_to_new[a.index]), coordination.atom_name(old_to_new[b.index]))
                      for a, b in links]
    prepared_links = coordination.resolve(fixer.topology, prepared_names, forcefield)
    special = _template_bonds(fixer.topology, np.asarray(fixer.positions.value_in_unit(unit.nanometer)), templates,
                              prepared_links, peptides)
    variants = [special.get(res.index, infer_variant(res) if res.name in AMINO_ACIDS else None)
                for res in fixer.topology.residues()]
    # residues whose hydrogens were given but do not decide their state (infer_variant)
    undecided = {residue_key(r) for r, v in zip(fixer.topology.residues(), variants)
                 if v is None and r.name in AMINO_ACIDS and _CANONICAL.get(r.name, r.name) in INFERRED
                 and any(a.element == elem.hydrogen for a in r.atoms())}
    before = {(*residue_key(r), r.name): sum(1 for a in r.atoms() if a.element == elem.hydrogen)
              for r in fixer.topology.residues()}
    # Crystal waters get their hydrogens apart from the protein, from OpenMM's TIP3P template (the
    # geometry of every water model of cufep.prep.water): addHydrogens builds a System of what it is
    # given, and a water of a 4-site model given by its oxygen has no template before its hydrogens
    # and its extra site are there (review of PR 1). Their extra sites follow below.
    modeller = app.Modeller(fixer.topology, fixer.positions)
    waters = [r for r in modeller.topology.residues() if r.name == "HOH"]
    water_part = None
    if waters:
        water_part = app.Modeller(fixer.topology, fixer.positions)
        water_part.delete([r for r in water_part.topology.residues() if r.name != "HOH"])
        with _SeededPythonRandom(seed):
            water_part.addHydrogens(app.ForceField("amber14/tip3p.xml"), platform=_preparation_platform())
        modeller.delete(waters)
        variants = [v for r, v in zip(fixer.topology.residues(), variants) if r.name != "HOH"]
    with _SeededPythonRandom(seed):
        actual = modeller.addHydrogens(forcefield, pH=ph, variants=variants, platform=_preparation_platform())
    for res, variant, given in zip(modeller.topology.residues(), actual, variants):
        base = _CANONICAL.get(res.name, res.name)
        if given is None and base in TITRATABLE and (before.get((*residue_key(res), res.name), 0) == 0
                                                       or residue_key(res) in undecided):
            report.protonation_assigned.append(f"{_label(res)}={variant or res.name}")
    if report.protonation_assigned:
        his = [p for p in report.protonation_assigned if p.startswith("HIS")]
        report.notes.append(f"protonation assigned at pH {ph} for {len(report.protonation_assigned)} titratable "
                            f"residues (histidines: {', '.join(his) if his else 'none'})")

    if water_part is not None:
        modeller.add(water_part.topology, water_part.positions)
        # waters of a 4-site model need their extra site before their template can match (review of
        # PR 1: a crystal water stopped the preparation with amber14/tip4pew.xml); nothing is added
        # for a 3-site model
        modeller.addExtraParticles(forcefield)

    # ---- 8. check that every residue has a force-field template ----------------------------------
    unmatched = forcefield.getUnmatchedResidues(modeller.topology)
    if unmatched:
        raise ProteinError("no force-field template for: " + ", ".join(sorted({_label(r) for r in unmatched})[:12])
                           + ". Check termini, protonation and missing atoms of these residues.")
    if templates:
        from cufep.prep.forcefield import verify_template_terms

        final_links = coordination.resolve(modeller.topology, prepared_names, forcefield)
        verify_template_terms(forcefield, modeller.topology, final_links)
        for res, matched in zip(modeller.topology.residues(), forcefield.getMatchingTemplates(modeller.topology)):
            if res.name in templates and matched.name != res.name:
                raise ProteinError(f"{_label(res)} matched a different template ({matched.name})")
            if res.name in templates:
                report.notes.append(f"{_label(res)}: parameterized with the {matched.name} template")
    return PreparedProtein(modeller.topology, modeller.positions, report, input_chains)


def _int_id(res_id: str) -> int:
    try:
        return int(res_id)
    except ValueError:
        return 0
