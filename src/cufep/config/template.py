"""Editable YAML for a new calculation, distinct from a record of resolved settings."""
from __future__ import annotations

from textwrap import indent
from typing import Literal, get_args, get_origin

import yaml
from pydantic import BaseModel

from cufep.config.schema import Config, GcncmcConfig
from cufep.rbfe.config import RbfeConfig

_ORDER = ("version", "system", "network", "mapping", "alchemy", "restraints", "receptor_reorganization",
          "membrane", "forcefield", "backend", "thermodynamics", "dynamics", "solvation", "lambda_schedule",
          "sampling", "analysis", "resources", "output")

_AUTO = {"alchemy.charge_change", "alchemy.topology", "forcefield.phosphorylated", "sampling.rest2.region"}

_HINTS = {
    "system.experiment": "Optional ligand,dg CSV in kcal/mol. Overrides the SDF values.",
    "analysis.compound_experiment": "Optional compound,dg CSV in kcal/mol for state_populations only.",
    "system.cofactors": "One SDF per cofactor, e.g. [cofactor.sdf]",
    "system.cofactor_chains": "Complete PDB chains, e.g. [C]",
    "system.ligand_names": "SDF titles, e.g. [A, B]. Null selects all poses.",
    "network.edges": "Directed pairs, e.g. [[A, B]]. Null uses LOMAP.",
    "alchemy.septop_edges": "Directed SepTop pairs in a hybrid network, e.g. [[A, B]]",
    "alchemy.septop_multiplicity": "Equivalent binding orientations, e.g. {A: 2}",
    "alchemy.ion_min_distance_nm": "For water_to_ion only. The minimum is 0.8 nm.",
    "forcefield.residue_templates": "OpenMM parameter files, e.g. [site.xml]",
    "forcefield.coordination_bonds": 'Metal and donor pairs, e.g. [["Z:4:ZN", "A:23:SG"]]. Supply site parameters.',
    "sampling.rest2.atoms": 'PDB atom selectors, e.g. ["H:189:CG"]. Choose a full-ligand region.',
    "sampling.rest2.residues": 'PDB residues, e.g. ["H:189"]',
    "sampling.water_swap.center_atom": 'Nearest protein C-alpha or an atom such as "H:189:CA"',
    "sampling.water_swap.steps_per_stage": "Null chooses the step count for the time step.",
    "sampling.terminal_flip.axes": "[] aromatic only | auto adds nonaromatic axes | [[B, 19, 20]] manual",
    "sampling.terminal_flip.axes_by_edge": 'Example [{edge: ["5", "2d pose 2"], axes: [[B, 19, 20]]}]',
    "output.reuse_solvent_from": "Directory of a matching completed control",
    "lambda_schedule.adaptive.bar_iterations": "At zero, auto uses overlap and either BAR method runs one round.",
}


def _guidance(relative: bool) -> dict[str, str]:
    trial = {"enabled": True, "attempts": 1, "batch_size": 1, "ncmc": GcncmcConfig().model_dump()}
    example = "gcmc: " + yaml.safe_dump(trial, default_flow_style=True, sort_keys=False, width=200).strip()
    return {
        "alchemy.septop_restraints": (
            "Omit selection for MD on automatic SepTop and pose on explicit SepTop.\n"
            "Explicit auto or interactions requests independent endpoint MD.\n"
            "For manual selection replace a and b with zero-based indices in each physical complex,\n"
            "e.g. a: {host_atoms: [0, 1, 2], guest_atoms: [500, 501, 502]}."
        ),
        "lambda_schedule.adaptive.bar_options": "Uncomment to tune BAR placement when using a BAR method.",
        "sampling.gamd": "Set rest2.scale to 1 before enabling GaMD.",
        "sampling.water_swap": "Water-Swap requires soluble TIP3P, no charge change, no GaMD and no other water mover.",
        "sampling.gcmc": (
            ("Any detailed setting makes GCMC explicit. Leave the defaults commented for automatic control.\n"
             if relative else "")
            + "For GCNCMC on a compatible system, replace the gcmc block with this example.\n" + example
        ),
        "sampling.terminal_flip": "Use axes or axes_by_edge. Get candidates with cufep rbfe plan --suggest-flip-axes.",
        "analysis.state_populations": (
            "Replace the empty list with one entry per compound. Cover every selected SDF title once.\n"
            "Use solution fractions or a known pKa. Example for the five JNK1 states at pH 7.2\n"
            "state_populations:\n"
            "  - {compound: 6a, fractions: {6a: 1.0}}\n"
            "  - {compound: 19a, deprotonated: 19a_neu, protonated: 19a_charg, pka: 9.46}\n"
            "  - {compound: 19b, deprotonated: 19b_charg, protonated: 19b_neu, pka: 2.13}"
        ),
    }


def _hint(path, annotation, relative):
    if relative and path == "lambda_schedule.file":
        return "Schedule file or directory with <A~B>/<leg>_r<repeat>.yaml"
    if relative and path == "sampling.rest2.region":
        return "auto (ligand with atoms/residues, else perturbed) | perturbed | ligand | pocket | protein | sidechains"
    if path == "sampling.gcmc.enabled" and relative:
        return "auto | true | false"
    if path == "forcefield.phosphorylated":
        return "auto | true | false"
    if path == "membrane.complex_leg" and relative:
        return "RBFE uses the bilayer for a membrane complex."
    if path == "sampling.relocation_mc.enabled" and relative:
        return "ABFE only. Keep false for RBFE."
    # Some scalar choices can also be supplied separately for the two legs.
    options = (annotation,) if get_origin(annotation) is Literal else get_args(annotation)
    choices = [v for item in options if get_origin(item) is Literal for v in get_args(item)]
    if len(choices) > 1:
        if type(None) in options:
            choices.append("null")
        if path in _AUTO:
            choices.insert(0, "auto")
        return " | ".join(map(str, choices))
    return _HINTS.get(path)


def full_template(cfg: Config | RbfeConfig) -> str:
    """Include fields omitted from saved records, preserving automatic choices on reload."""
    relative = isinstance(cfg, RbfeConfig)
    guidance = _guidance(relative)

    def section(model, parent=""):
        # A normal dump omits some inactive defaults to keep old records compatible.
        # Walk all model fields, using JSON mode for paths and tuples in active values.
        values = model.model_dump(mode="json")
        fields = type(model).model_fields
        names = fields if parent else [k for k in _ORDER if k in fields] + [k for k in fields if k not in _ORDER]
        lines = []
        for name in names:
            path = f"{parent}.{name}" if parent else name
            if path in guidance:
                lines.append(indent(guidance[path], "# "))
            value = getattr(model, name)
            if isinstance(value, BaseModel):
                block = name + ":\n" + indent(section(value, path), "  ")
            else:
                automatic = path in _AUTO or (relative and path == "sampling.gcmc.enabled")
                selected = "auto" if automatic and name not in model.model_fields_set else values.get(name, value)
                block = yaml.safe_dump({name: selected}, sort_keys=False, allow_unicode=True).rstrip()
                hint = _hint(path, fields[name].annotation, relative)
                if hint and "\n" not in block:
                    block += "  # " + hint
            # These sections opt in even if the user supplies only their defaults.
            if ((relative and parent == "sampling.gcmc" and name != "enabled" and not model.model_fields_set)
                    or (path == "alchemy.septop_restraints.selection" and value == "auto")
                    or (path == "alchemy.septop_restraints.interactions" and model.selection != "interactions")
                    or (path == "lambda_schedule.adaptive.bar_options" and not value.model_fields_set)):
                block = indent(block, "# ")
            lines.append(block)
        return "\n".join(lines)

    return "# cuFEP " + ("RBFE" if relative else "ABFE") + " input\n" + section(cfg) + "\n"
