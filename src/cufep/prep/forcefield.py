"""Force field assembly and System creation."""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import openmm as mm
import openmm.app as app
import openmm.unit as unit

PHOSPHORYLATED = frozenset({"SEP", "TPO", "PTR", "S1P", "T1P", "Y1P"})


@dataclass
class ForceFieldSpec:
    protein: str = "amber14/protein.ff14SB.xml"
    water: str = "amber14/tip3p.xml"
    lipid: str | None = "amber19/lipid21.xml"
    ligand: str = "openff-2.2.1"
    extra: tuple[str, ...] = ()
    phosphorylated: bool = False
    residue_templates: tuple[Path, ...] = ()
    coordination_bonds: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_config(cls, cfg) -> ForceFieldSpec:
        return cls(protein=cfg.protein, water=cfg.water, lipid=cfg.lipid, ligand=cfg.ligand,
                   phosphorylated=cfg.phosphorylated, residue_templates=tuple(cfg.residue_templates),
                   coordination_bonds=tuple(cfg.coordination_bonds))


def _phosphate_files() -> tuple[Path, Path]:
    import openmmforcefields

    # The phosaa14SB parameters refer to types N, CT, P etc., not the prefixed protein-N of
    # OpenMM's built-in protein-only XML. Use the pair distributed together in AmberTools.
    amber = Path(openmmforcefields.__file__).parent / "ffxml" / "amber"
    return amber / "ff14SB.xml", amber / "phosaa14SB.xml"


def forcefield_record(cfg) -> dict:
    """The common ABFE and RBFE provenance, preserving the earlier record when extensions are off."""
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    record = cfg.forcefield.model_dump(mode="json", exclude={"phosphorylated", "residue_templates",
                                                             "cofactor_charges", "coordination_bonds"})
    if cfg.forcefield.coordination_bonds:
        record["coordination_bonds"] = [list(pair) for pair in cfg.forcefield.coordination_bonds]
    if cfg.system.cofactors or cfg.system.cofactor_chains:
        record["cofactor_charges"] = cfg.forcefield.cofactor_charges or cfg.forcefield.ligand_charges
    if cfg.forcefield.phosphorylated:
        record["phosphorylated"] = {path.name: digest(path) for path in _phosphate_files()}
    if cfg.forcefield.residue_templates:
        record["residue_templates_sha256"] = [digest(path) for path in cfg.forcefield.residue_templates]
    if cfg.forcefield.residue_templates or cfg.system.cofactors or cfg.system.cofactor_chains:
        # Earlier systems omitted the extra receptor atoms from the solute. Neither their
        # pre-equilibration restraints nor their saved frames can be reused.
        record["receptor_selection_version"] = 2
    if cfg.system.cofactors:
        record["cofactors_sha256"] = [digest(path) for path in cfg.system.cofactors]
    if cfg.system.cofactor_chains:
        record["cofactor_chains"] = list(cfg.system.cofactor_chains)
    return record


def _load_residues(forcefield, path):
    # OpenMM ffxml can include and execute Python. These user files are parameter data only.
    xml = Path(path).read_bytes()
    root = ElementTree.fromstring(xml)
    sections = {"Info", "AtomTypes", "Residues", "HarmonicBondForce", "HarmonicAngleForce",
                "PeriodicTorsionForce", "NonbondedForce"}
    if root.tag != "ForceField" or any(node.tag not in sections for node in root):
        raise ValueError(f"{path}: use a self-contained residue ffxml without scripts or includes")
    templates = root.findall("./Residues/Residue")
    names = [node.get("name", "") for node in templates]
    if len(set(names)) != len(names) or any(not name or len(name) > 3 or name.strip() != name for name in names):
        raise ValueError(f"{path}: use unique PDB residue names of one to three characters")
    if not templates or any(node.get("override") or node.get("name") in forcefield._templates
                            or node.get("name") == "LIG" for node in templates):
        raise ValueError(f"{path}: supply new residue templates only, without overrides")
    forcefield.loadFile(io.BytesIO(xml))
    return {node.attrib["name"] for node in templates}


def _named_matcher(forcefield, residue, bonded, ignore_external, ignore_extra):
    # _select_ions records the chosen oxidation state in the residue name. Standard
    # graph matching cannot tell, for example, Fe2+ from Fe3+ after solvation.
    template = forcefield._templates.get(residue.name)
    # A metal-bound cysteine can have exactly CYX's graph. Constrain the match to its
    # explicitly named template. OpenMM still checks every atom and external bond.
    if template is None:
        return None
    if len(template.atoms) == 1:
        atoms = list(residue.atoms())
        return template if len(atoms) == 1 and atoms[0].element == template.atoms[0].element else None
    if residue.name in forcefield._cufep_user_templates:
        return template
    return None


def verify_template_terms(forcefield: app.ForceField, topology: app.Topology, links=()) -> None:
    """A matching ffxml graph does not guarantee parameters. OpenMM can omit unmatched terms."""
    from itertools import combinations

    names = forcefield._cufep_templates
    atoms = list(topology.atoms())
    selected = {a.index for a in atoms if a.residue.name in names}
    if not selected:
        return
    neighbors = {a.index: [] for a in atoms}
    for a, b in topology.bonds():
        neighbors[a.index].append(b.index)
        neighbors[b.index].append(a.index)
    needed = {(min(i, j), max(i, j)) for i in selected for j in neighbors[i]}
    needed.update((i, j, k) for j, bonded in neighbors.items() for i, k in combinations(sorted(bonded), 2)
                  if j in selected or i in selected or k in selected)
    system = forcefield.createSystem(topology, constraints=None)
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for n in range(force.getNumBonds()):
                a, b, length, k = force.getBondParameters(n)
                if links and (a in selected or b in selected):
                    strength = k.value_in_unit(unit.kilojoule_per_mole/unit.nanometer**2)
                    if not (0 < strength < math.inf and 0 < length.value_in_unit(unit.nanometer) < math.inf):
                        raise ValueError(f"invalid coordination template bond parameters for atoms {a}-{b}")
                needed.discard((min(a, b), max(a, b)))
        if isinstance(force, mm.HarmonicAngleForce):
            for n in range(force.getNumAngles()):
                a, b, c, angle, k = force.getAngleParameters(n)
                if links and (a in selected or b in selected or c in selected):
                    strength = k.value_in_unit(unit.kilojoule_per_mole/unit.radian**2)
                    if not (0 < strength < math.inf and math.isfinite(angle.value_in_unit(unit.radian))):
                        raise ValueError(f"invalid coordination template angle parameters for atoms {a}-{b}-{c}")
                needed.discard((min(a, c), b, max(a, c)))
    if needed:
        labels = ["-".join(f"{atoms[i].residue.name}.{atoms[i].name}" for i in term) for term in sorted(needed)[:5]]
        raise ValueError("missing harmonic bond or angle parameters for " + ", ".join(labels))
    if links:
        from cufep.prep.coordination import verify_terms

        verify_terms(system, neighbors, links)


@dataclass
class SystemSpec:
    """Nonbonded and constraint settings (defaults follow OpenFE's ABFE protocol)."""

    cutoff_nm: float = 0.9
    ewald_tolerance: float = 5e-4          # fixed by the cuPotential plugin
    constraints: str = "hbonds"
    rigid_water: bool = True
    hydrogen_mass_amu: float = 3.0
    remove_cm_motion: bool = True


def make_forcefield(spec: ForceFieldSpec, ligands=(), include_lipid: bool = False) -> app.ForceField:
    """Create a ForceField with SMIRNOFF templates registered for the given ligands.

    ``ligands`` are :class:`cufep.prep.ligand.Ligand` objects whose partial charges are
    already assigned; the template generator uses those charges as they are.
    """
    files = [spec.protein, spec.water]
    if include_lipid and spec.lipid:
        files.append(spec.lipid)
    files.extend(spec.extra)
    if spec.phosphorylated:
        if spec.protein != ForceFieldSpec.protein:
            raise ValueError("forcefield.phosphorylated requires amber14/protein.ff14SB.xml")
        base, extension = _phosphate_files()
        files[0] = str(base)
        files.append(str(extension))
    forcefield = app.ForceField(*files)
    residues = set(PHOSPHORYLATED) if spec.phosphorylated else set()
    user_templates = set()
    previous_types = set(forcefield._atomTypes)
    for path in spec.residue_templates:
        user_templates.update(_load_residues(forcefield, path))
    residues.update(user_templates)
    if spec.coordination_bonds and not user_templates:
        raise ValueError("forcefield.coordination_bonds requires dedicated forcefield.residue_templates")
    forcefield._cufep_user_templates = user_templates
    forcefield._cufep_user_types = set(forcefield._atomTypes) - previous_types
    forcefield._cufep_coordination_bonds = spec.coordination_bonds
    forcefield._cufep_templates = {name: forcefield._templates[name] for name in residues}
    if user_templates:
        # Explicit parameters belong only to their named residue. Otherwise a standard
        # residue with the same graph can also receive this template, or match two sets
        # of charges. Leave OpenMM's normal terminal and protonation matching intact.
        for candidates in forcefield._templateSignatures.values():
            candidates[:] = [t for t in candidates if t.name not in user_templates]
    forcefield.registerTemplateMatcher(_named_matcher)
    ligands = tuple(ligands)
    if len(ligands) > 1 or (ligands and residues):
        from cufep.prep.cofactors import check_unique_templates

        check_unique_templates(ligands, forcefield)
    molecules = [lig.offmol for lig in ligands]
    if molecules:
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator
        for mol in molecules:
            if mol.partial_charges is None:
                raise ValueError(f"ligand '{mol.name}' has no partial charges; assign them first")
        generator = SMIRNOFFTemplateGenerator(molecules=molecules, forcefield=spec.ligand)
        forcefield.registerTemplateGenerator(generator.generator)
    return forcefield


_CONSTRAINTS = {"none": None, "hbonds": app.HBonds, "allbonds": app.AllBonds}


def create_system(forcefield: app.ForceField, topology: app.Topology, spec: SystemSpec | None = None) -> mm.System:
    """Create a periodic PME System."""
    spec = spec or SystemSpec()
    kwargs = dict(
        nonbondedMethod=app.PME,
        nonbondedCutoff=spec.cutoff_nm * unit.nanometer,
        constraints=_CONSTRAINTS[spec.constraints.lower()],
        rigidWater=spec.rigid_water,
        ewaldErrorTolerance=spec.ewald_tolerance,
        removeCMMotion=spec.remove_cm_motion,
    )
    if spec.hydrogen_mass_amu and spec.hydrogen_mass_amu > 1.01:
        kwargs["hydrogenMass"] = spec.hydrogen_mass_amu * unit.amu
    system = forcefield.createSystem(topology, **kwargs)
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setUseDispersionCorrection(True)
            force.setUseSwitchingFunction(False)
    return system
