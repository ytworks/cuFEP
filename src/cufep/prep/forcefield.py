"""Force field assembly and System creation."""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import openmm as mm
import openmm.app as app
import openmm.unit as unit

#: ``forcefield.ligand`` names that begin so are GAFF versions (openmmforcefields' ``GAFFTemplateGenerator``:
#: atom types by AmberTools' antechamber, missing parameters by parmchk2); every other name is a SMIRNOFF force
#: field (``SMIRNOFFTemplateGenerator``)
GAFF_PREFIX = "gaff-"


def is_gaff(name: str) -> bool:
    """Whether the ligand force field ``name`` is a GAFF version."""
    return str(name).startswith(GAFF_PREFIX)


@functools.lru_cache(maxsize=1)
def _smirnoff_force_fields() -> frozenset[str]:
    from openff.toolkit.typing.engines.smirnoff import get_available_force_fields
    return frozenset(get_available_force_fields())


def ligand_forcefield_problem(name: str, setting: str = "forcefield.ligand") -> str | None:
    """Why the ligand force field ``name`` cannot be used, or None: a GAFF version openmmforcefields has, a
    SMIRNOFF force field the OpenFF toolkit has (with or without ``.offxml``), or a file of one."""
    name = str(name)
    if is_gaff(name):
        from openmmforcefields.generators import GAFFTemplateGenerator
        known = list(GAFFTemplateGenerator.INSTALLED_FORCEFIELDS)
        if name not in known:
            return f"{setting} = {name!r} is not a GAFF version openmmforcefields has; use one of {', '.join(known)}"
        return None
    known = _smirnoff_force_fields()
    if name in known or f"{name}.offxml" in known or Path(name).is_file():
        return None
    return (f"{setting} = {name!r} is neither a GAFF version (gaff-2.11, ...) nor a SMIRNOFF force field the OpenFF "
            "toolkit has (openff-2.2.1, ...) nor a file")


@dataclass
class ForceFieldSpec:
    protein: str = "amber14/protein.ff14SB.xml"
    water: str = "amber14/tip3p.xml"
    lipid: str | None = "amber19/lipid21.xml"
    ligand: str = "openff-2.2.1"
    extra: tuple[str, ...] = ()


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
    """Create a ForceField with templates registered for the given ligands: GAFF (``spec.ligand`` a GAFF
    version, :func:`is_gaff`) or SMIRNOFF.

    ``ligands`` are :class:`cufep.prep.ligand.Ligand` objects whose partial charges are
    already assigned; the template generator uses those charges as they are.
    """
    files = [spec.protein, spec.water]
    if include_lipid and spec.lipid:
        files.append(spec.lipid)
    files.extend(spec.extra)
    forcefield = app.ForceField(*files)
    molecules = [lig.offmol for lig in ligands]
    if molecules:
        for mol in molecules:
            if mol.partial_charges is None:
                raise ValueError(f"ligand '{mol.name}' has no partial charges; assign them first")
        if is_gaff(spec.ligand):
            from openmmforcefields.generators import GAFFTemplateGenerator
            gaff = GAFFTemplateGenerator(molecules=molecules, forcefield=spec.ligand)

            def generator(field, residue, _make=gaff.generator):
                # the generator runs antechamber and parmchk2 in a directory of its own and changes the working
                # directory of the process for it (os.chdir), and an error of parmchk2 leaves it there: the process
                # keeps its own, wherever a template is made (createSystem, Modeller.addSolvent, ...)
                cwd = os.getcwd()
                try:
                    return _make(field, residue)
                finally:
                    os.chdir(cwd)

            forcefield.registerTemplateGenerator(generator)
        else:
            from openmmforcefields.generators import SMIRNOFFTemplateGenerator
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
