"""Automatic settings: turn every ``auto`` into a concrete value and explain the choice.

Static choices are made here (before any simulation). Dynamic ones are made later by the
step that has the necessary data and are recorded in the leg directories:
restraint atoms (``restraint.json``), the lambda windows (``schedule.yaml``) and any
fallback that was needed (``result.json``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from cufep.config.schema import Config


@dataclass
class AutoReport:
    decisions: list[tuple[str, str, str]] = field(default_factory=list)   # (key, value, reason)
    warnings: list[str] = field(default_factory=list)

    def add(self, key: str, value, reason: str) -> None:
        self.decisions.append((key, str(value), reason))

    def to_markdown(self) -> str:
        lines = ["# cuFEP automatic settings", "", "| setting | value | reason |", "|---|---|---|"]
        lines += [f"| `{k}` | {v} | {r} |" for k, v, r in self.decisions]
        if self.warnings:
            lines += ["", "## Warnings", ""] + [f"- {w}" for w in self.warnings]
        lines += ["", "Decided during the run and recorded per leg: restraint atoms (`restraint.json`), "
                  "lambda windows (`schedule.yaml`), fallbacks that were needed (`result.json`)."]
        return "\n".join(lines) + "\n"


def automatic_box_shape(cfg) -> str:
    """Shape for the alchemical complex, also used to verify recorded runs."""
    return "cube" if cfg.membrane.in_complex_leg else "dodecahedron"


def resolve_phosphorylation(cfg, log=print):
    """Enable the paired Amber phosphate files only for explicit PDB states without parameters.

    Run on the original input before a dump turns an omitted setting into an explicit False.
    A selected cofactor chain is processed as one molecule, outside the peptide force field.
    """
    ff = cfg.forcefield
    if ("phosphorylated" in ff.model_fields_set or ff.phosphorylated
            or ff.protein != type(ff).model_fields["protein"].default):
        return cfg
    path = Path(cfg.system.protein)
    if not path.is_file():
        return cfg  # The input reader owns errors for missing files.
    from cufep.prep.forcefield import PHOSPHORYLATED

    found = set()
    with path.open() as pdb:
        for line in pdb:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "HETATM")) and line[21:22] not in cfg.system.cofactor_chains:
                name = line[17:20].strip().upper()
                if name in PHOSPHORYLATED:
                    found.add(name)
    if not found:
        return cfg
    if ff.residue_templates:
        from xml.etree import ElementTree

        for file in ff.residue_templates:
            templates = ElementTree.parse(file).findall("./Residues/Residue")
            found.difference_update(t.get("name") for t in templates)
    if not found:
        return cfg
    chosen = cfg.model_copy(deep=True)
    chosen.forcefield.phosphorylated = True
    if log is not None:
        log("forcefield.phosphorylated: true (PDB residues " + ", ".join(sorted(found)) + ")")
    return chosen


def resolve(cfg: Config, protein=None) -> tuple[Config, AutoReport]:
    """Return a copy of ``cfg`` without static ``auto`` values, and the reasons."""
    from cufep.scheduler import check_gpus, detect_gpus

    out = cfg.model_copy(deep=True)
    report = AutoReport()

    # The membrane is not an automatic setting: it is built only if the configuration says so.
    membrane = bool(out.membrane.enabled)

    # ---- box --------------------------------------------------------------------------
    if out.solvation.box_shape == "auto":
        # the shape of the boxes of water. A bilayer is built in a rectangular box of its own whatever this says
        # (cufep.prep.membrane), so with membrane.complex_leg: water the complex of the alchemical run gets the
        # box of a complex in water
        in_leg = bool(out.membrane.in_complex_leg)
        out.solvation.box_shape = automatic_box_shape(out)
        report.add("solvation.box_shape", out.solvation.box_shape,
                   "bilayers need a rectangular box" if in_leg else
                   "fewest atoms for a complex in water (OpenFE's default); the bilayer of the MD for the "
                   "restraint has its rectangular box (membrane.complex_leg: water)" if membrane else
                   "fewest atoms for a soluble system (OpenFE's default)")

    # ---- backend --------------------------------------------------------------------------
    if out.backend.name == "cupotential":
        from cufep.backends.cupotential import CuPotentialBackend
        ok, why = CuPotentialBackend.available() if out.backend.platform == "CUDA" else (False, "platform is not CUDA")
        if ok:
            report.add("backend.name", "cupotential", why)
        elif out.backend.fallback == "openmm":
            out.backend.name = "openmm"
            report.add("backend.name", "openmm", f"cuPotential unavailable: {why}")
            report.warnings.append(f"cuPotential is not available ({why}); using stock OpenMM")
        else:
            raise ValueError(f"cuPotential is not available ({why}) and backend.fallback is 'none'")

    # ---- GPUs -----------------------------------------------------------------------------
    if out.backend.platform != "CUDA":
        out.resources.gpus = []
        report.add("resources.gpus", "none", f"platform {out.backend.platform}")
    elif out.resources.gpus == "auto":
        gpus = detect_gpus()
        out.resources.gpus = gpus
        report.add("resources.gpus", gpus or "none", "every visible GPU that is not busy computing")
        if not gpus:
            report.warnings.append("no GPU found; the run will be extremely slow")
    else:
        check_gpus(list(out.resources.gpus))          # CUDA device numbers this process has
    return out, report
