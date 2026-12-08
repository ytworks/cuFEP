"""Force field assembly and System creation."""
from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import openmm as mm
import openmm.app as app
import openmm.unit as unit

#: ``forcefield.ligand`` names that begin so are GAFF versions (openmmforcefields' ``GAFFTemplateGenerator``:
#: atom types by AmberTools' antechamber, missing parameters by parmchk2); every other name is a SMIRNOFF force
#: field (``SMIRNOFFTemplateGenerator``)
GAFF_PREFIX = "gaff-"

#: GAFF versions cuFEP adds to those openmmforcefields carries: for each, the conda environment of the AmberTools
#: release that gives it and the first line of that release's gaff2.dat. openmmforcefields' generator takes every GAFF
#: parameter of a ligand from the frcmod that parmchk2 writes from the gaff.dat it is given (``-a Y``), with the atom
#: types of antechamber; for an added version both programs and the file are those of its release. GAFF2 2.30
#: (October 2025) is the gaff2.dat of AmberTools 26.0, which cannot share the environment of cuFEP (its
#: openmmforcefields needs OpenMM 8.5.1 or later, the cuPotential plugin 0.3.5 is built for 8.4); its parmchk2 is
#: needed too: given the same file, that of AmberTools 24.8 matches some impropers to the general term X-X-cc-X of 2.30
#: (10.5 kcal/mol where 26.0 gives 1.1, e.g. c-ca-ca-ca). The image installs the environment beside that of cuFEP.
ADDED_GAFF = {"gaff-2.2.30": ("ambertools26",
                              "AMBER General Force Field for organic molecules (Version 2.2.30, Oct 2025)")}


def is_gaff(name: str) -> bool:
    """Whether the ligand force field ``name`` is a GAFF version."""
    return str(name).startswith(GAFF_PREFIX)


def ambertools_environment(version: str) -> Path:
    """The conda environment of the AmberTools release of an added GAFF version, beside the environment of cuFEP
    (``/opt/conda/envs/ambertools26`` in the image)."""
    return Path(sys.prefix).parent / ADDED_GAFF[version][0]


def gaff_versions() -> list[str]:
    """Every GAFF version ``forcefield.ligand`` can name: openmmforcefields' and :data:`ADDED_GAFF`."""
    from openmmforcefields.generators import GAFFTemplateGenerator
    return list(GAFFTemplateGenerator.INSTALLED_FORCEFIELDS) + list(ADDED_GAFF)


def gaff_parameter_file(version: str) -> Path | None:
    """The gaff2.dat of the release of an added GAFF version; None for a version of openmmforcefields."""
    if version not in ADDED_GAFF:
        return None
    return ambertools_environment(version) / "dat" / "leap" / "parm" / "gaff2.dat"


def gaff_generator(molecules, version: str):
    """openmmforcefields' ``GAFFTemplateGenerator`` for ``version``, which may also be one of :data:`ADDED_GAFF`:
    antechamber and parmchk2 are then those of the version's AmberTools environment, given its gaff2.dat."""
    from openmmforcefields.generators import GAFFTemplateGenerator

    class Generator(GAFFTemplateGenerator):
        INSTALLED_FORCEFIELDS = gaff_versions()

        @property
        def gaff_dat_filename(self):
            added = gaff_parameter_file(self._forcefield)
            return str(added) if added is not None else super().gaff_dat_filename

        def _run_antechamber(self, *args, **kwargs):
            if self._forcefield not in ADDED_GAFF:
                return super()._run_antechamber(*args, **kwargs)
            # the programs are called by name (subprocess); AmberTools' wrappers set AMBERHOME from where they are
            path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{ambertools_environment(self._forcefield) / 'bin'}{os.pathsep}{path}"
            try:
                return super()._run_antechamber(*args, **kwargs)
            finally:
                os.environ["PATH"] = path

    return Generator(molecules=molecules, forcefield=version)


@functools.lru_cache(maxsize=1)
def _smirnoff_force_fields() -> frozenset[str]:
    from openff.toolkit.typing.engines.smirnoff import get_available_force_fields
    return frozenset(get_available_force_fields())


def ligand_forcefield_problem(name: str, setting: str = "forcefield.ligand") -> str | None:
    """Why the ligand force field ``name`` cannot be used, or None: a GAFF version openmmforcefields has, a
    SMIRNOFF force field the OpenFF toolkit has (with or without ``.offxml``), or a file of one."""
    name = str(name)
    if is_gaff(name):
        known = gaff_versions()
        if name not in known:
            return f"{setting} = {name!r} is not a GAFF version cuFEP has; use one of {', '.join(known)}"
        if name in ADDED_GAFF:
            env, first_line = ambertools_environment(name), ADDED_GAFF[name][1]
            dat = gaff_parameter_file(name)
            programs = [env / "bin" / p for p in ("antechamber", "parmchk2")]
            if not dat.is_file() or not all(p.is_file() for p in programs):
                return (f"{setting} = {name!r} needs the AmberTools environment {env} (antechamber, parmchk2, "
                        "gaff2.dat), which is not there (the image has it)")
            with open(dat) as fh:
                if fh.readline().strip() != first_line:
                    return f"{setting} = {name!r}: {dat} is not the file of that version ({first_line!r})"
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
            gaff = gaff_generator(molecules, spec.ligand)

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
