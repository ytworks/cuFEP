"""Preparation of an edge: the end states A and B of its two legs, in one environment, and the mapping.

The complex leg: the protein with ligand A in its pose, waters of the input that overlap a heavy atom of A or B
removed (the ABFE removes those of its one ligand), then water and ions, or the POPC bilayer
(``membrane.enabled``), as the ABFE builds them (``cufep.workflow.prepare_ligand``). The solvent leg: ligand A
in water. System B of a leg is the same atoms with ligand A replaced by ligand B, in the pose of the SDF (the
ligands of a network are given in one frame, as the public benchmark gives them); the hybrid System is made
from the two (:mod:`cufep.rbfe.hybrid`) when the leg runs. OpenFE builds its state B the same way, from the
topology of state A with the ligand replaced.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cufep.files import publish_text


def edge_name(a: str, b: str) -> str:
    return f"{a}~{b}"


def check_septop_lipids(heavy_b, lipids, box, what):
    """A membrane built around A has never excluded lipid atoms from the pose of B."""
    from cufep.alchemy.lrc import nearest_image
    from cufep.prep.membrane import CLASH_NM
    from cufep.workflow import WorkflowError

    for point in heavy_b:
        distances = np.linalg.norm(nearest_image(lipids - point, box), axis=1)
        if np.any(distances < CLASH_NM):
            raise WorkflowError(f"{what}: SepTop ligand B overlaps a lipid at {distances.min():.4f} nm "
                                f"(less than {CLASH_NM} nm). Check the pose and membrane placement")


def rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t with ``source @ R.T + t`` closest to ``target`` (Kabsch)."""
    cs, ct = source.mean(axis=0), target.mean(axis=0)
    u, _s, vt = np.linalg.svd((source - cs).T @ (target - ct))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rotation, ct - cs @ rotation.T


def _modeller_with_ligand_replaced(modeller, ligand_a, ligand_b):
    """A copy of ``modeller`` in which the ligand residue (LIG, ligand A) is replaced by ``ligand_b``, appended
    last. The building of the system may have moved ligand A (a bilayer turns the complex, water centres the
    solute): ligand B is moved with the same rigid motion, which carries the pose of A in the SDF onto A as it is
    in ``modeller``."""
    import openmm.app as app
    import openmm.unit as unit

    from cufep.prep.ligand import LIGAND_RESNAME
    from cufep.prep.solvate import ligand_atom_indices

    now = np.asarray(modeller.positions.value_in_unit(unit.nanometer))[ligand_atom_indices(modeller.topology)]
    rotation, shift = rigid_transform(ligand_a.positions_nm(), now)
    out = app.Modeller(modeller.topology, modeller.positions)
    out.delete([res for res in out.topology.residues() if res.name == LIGAND_RESNAME])
    top, _pos = ligand_b.to_openmm()
    out.add(top, (ligand_b.positions_nm() @ rotation.T + shift) * unit.nanometer)
    return out


def _write_end_state(prep_dir: Path, name: str, modeller, system, ligand_atoms: list[int], receptor=None) -> None:
    from cufep.workflow import _write_system

    _write_system(prep_dir, name, modeller, system, ligand_atoms, receptor)


def system_mapping(mapping: dict[int, int], ligand_a_atoms: list[int], ligand_b_atoms: list[int]) -> dict[int, int]:
    """The mapping of molecule indices as indices of the Systems (the ligand atoms of a System are the atoms of
    its molecule, in their order)."""
    return {ligand_a_atoms[i]: ligand_b_atoms[j] for i, j in mapping.items()}


def _check_core(protocol, ligand_a, ligand_b, leg, mapping):
    """Only SepTop can be prepared or resumed without a common atom."""
    from cufep.workflow import WorkflowError

    if not mapping and "septop" not in protocol:
        raise WorkflowError(f"{ligand_a.name} -> {ligand_b.name}: empty hybrid core after applying constraints "
                            f"in the {leg} leg. Check the mapping or request SepTop before starting a new run.")


def prepare_edge(cfg, ligand_a, ligand_b, protein, edge_dir: Path, box_shape: str, log=print) -> dict:
    """Build and write the end states of both legs of the edge A -> B and its mapping. ``cfg`` is the
    configuration of the run (:class:`cufep.rbfe.config.RbfeConfig`)."""
    from cufep.prep.forcefield import ForceFieldSpec, SystemSpec, create_system, make_forcefield
    from cufep.prep.ligand import assign_partial_charges
    from cufep.prep.solvate import SolvationSpec, combine, ligand_atom_indices, min_box_height_nm, solvate
    from cufep.rbfe.charge import prepare_charge
    from cufep.rbfe.mapping import constrained_bond_rule, edge_config, edge_mapping
    from cufep.workflow import _check_box, _remove_clashing_waters

    cfg = edge_config(cfg, ligand_a.name, ligand_b.name)
    prep_dir = Path(edge_dir) / "prep"
    done = prep_dir / "prep.json"
    made_from = edge_made_from(cfg, ligand_a, ligand_b, box_shape)
    info = prepared_edge(cfg, ligand_a, ligand_b, edge_dir, box_shape)
    if info is not None:
        return info
    prep_dir.mkdir(parents=True, exist_ok=True)
    for lig in (ligand_a, ligand_b):
        assign_partial_charges(lig, cfg.forcefield.ligand_charges, cache_dir=Path(cfg.output.dir) / "cache")
    mapping, score = edge_mapping(cfg, ligand_a, ligand_b)
    ffspec = ForceFieldSpec.from_config(cfg.forcefield)
    cofactors = getattr(protein, "cofactors", ())
    membrane = bool(cfg.membrane.enabled)
    # each end state with its own ligand alone: with both in one force field OpenMM matches a ligand of the same
    # bonded graph (E/Z isomers, another pose of one molecule) to the template of the other, and its System gets
    # the charges of the other (review of PR #17). The system is built (solvent, bilayer) with ligand A
    forcefield = make_forcefield(ffspec, [*cofactors, ligand_a], include_lipid=membrane)
    forcefield_b = make_forcefield(ffspec, [*cofactors, ligand_b], include_lipid=membrane)
    sysspec = SystemSpec(cutoff_nm=cfg.dynamics.cutoff_nm, hydrogen_mass_amu=cfg.dynamics.hmr_mass_amu,
                         constraints="hbonds" if cfg.dynamics.constraints in ("auto", "hbonds") else "none")
    plugin = cfg.backend.name == "cupotential"
    min_edge = min_box_height_nm(cfg.dynamics.cutoff_nm, cfg.backend.name)
    solvent_shape = "cube" if plugin else box_shape
    ionic = cfg.thermodynamics.ionic_strength_M
    heavy = np.vstack([ligand_a.positions_nm()[ligand_a.heavy_atom_indices()],
                       ligand_b.positions_nm()[ligand_b.heavy_atom_indices()]])
    notes: list[str] = []

    def edge_height(modeller, padding, shape):
        if cfg.alchemy.topology != "septop":
            return min_edge
        import openmm.unit as unit

        # addSolvent centres the sphere on the bounding-box centre of the A system.
        # An open chain replacing a ring can extend beyond that sphere.
        xyz = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
        centre = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))
        radius = float(np.linalg.norm(ligand_b.positions_nm() - centre, axis=1).max())
        width = 2 * radius + padding
        return max(min_edge, width / np.sqrt(2) if shape == "dodecahedron" else width)

    def build(with_protein: bool) -> tuple:
        modeller = combine((protein.topology, protein.positions) if with_protein else None, ligand_a)
        membrane_info: dict = {}
        if with_protein:
            n_removed = _remove_clashing_waters(modeller, heavy)
            if n_removed:
                notes.append(f"{n_removed} water(s) of the input overlapping ligand {ligand_a.name} or "
                             f"{ligand_b.name} were removed")
            if membrane:
                from cufep.prep.membrane import add_membrane

                # a water of more than three sites: the bilayer is built with the 3-site water of the lipid patch,
                # in a force field that add_membrane asks for (review of PR #17: none was given, TypeError)
                membrane_info = add_membrane(
                    modeller, forcefield, cfg, log, water=cfg.forcefield.water,
                    forcefield_with_water=lambda file: make_forcefield(replace(ffspec, water=file),
                                                                       [*cofactors, ligand_a],
                                                                       include_lipid=True))
                notes.extend(f"membrane: {w}" for w in membrane_info.pop("warnings", []))
            else:
                padding = cfg.solvation.padding_complex_nm
                solvate(modeller, forcefield, SolvationSpec(padding_nm=padding,
                                                            box_shape=box_shape, water=cfg.forcefield.water,
                                                            ionic_strength_M=ionic,
                                                            min_edge_nm=edge_height(modeller, padding, box_shape)))
        else:
            padding = cfg.solvation.padding_solvent_nm
            solvate(modeller, forcefield, SolvationSpec(padding_nm=padding,
                                                        box_shape=solvent_shape, water=cfg.forcefield.water,
                                                        ionic_strength_M=ionic,
                                                        min_edge_nm=edge_height(modeller, padding, solvent_shape)))
        what = f"{ligand_a.name} -> {ligand_b.name}: the {'complex' if with_protein else 'solvent'} leg"
        _check_box(modeller, cfg.dynamics.cutoff_nm, what)
        modeller_b = _modeller_with_ligand_replaced(modeller, ligand_a, ligand_b)
        if cfg.alchemy.topology == "septop":
            import openmm.unit as unit

            # New solvent molecules were placed with A alone. A larger B can
            # overlap their oxygens, even if all input waters were suitable.
            pos_b = np.asarray(modeller_b.positions.value_in_unit(unit.nanometer))
            heavy_b = pos_b[ligand_atom_indices(modeller_b.topology)][ligand_b.heavy_atom_indices()]
            if with_protein and membrane:
                from cufep.prep.membrane import lipid_atoms

                top = modeller_b.topology
                indices = set(lipid_atoms(top, protein))
                lipid = [a.index for a in top.atoms() if a.index in indices and a.element is not None
                         and a.element.atomic_number > 1]
                box = np.asarray(top.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
                check_septop_lipids(heavy_b, pos_b[lipid], box, what)
            removed = _remove_clashing_waters(modeller, heavy_b)
            if removed:
                notes.append(f"{what}: removed {removed} added water(s) overlapping ligand B")
                modeller_b = _modeller_with_ligand_replaced(modeller, ligand_a, ligand_b)
        system_a = create_system(forcefield, modeller.topology, sysspec)
        system_b = create_system(forcefield_b, modeller_b.topology, sysspec)
        return modeller, system_a, modeller_b, system_b, membrane_info

    info = {"ligand_a": ligand_a.name, "ligand_b": ligand_b.name, "lomap_score": score, "made_from": made_from,
            "membrane": membrane, "box_shape": box_shape, "solvent_box_shape": solvent_shape,
            "box_built_for_backend": cfg.backend.name, "input_chains": dict(protein.input_chains)}
    legs = {}
    for leg, with_protein in (("complex", True), ("solvent", False)):
        modeller_a, system_a, modeller_b, system_b, membrane_info = build(with_protein)
        atoms_a, atoms_b = ligand_atom_indices(modeller_a.topology), ligand_atom_indices(modeller_b.topology)
        charge = prepare_charge(modeller_a, system_a, atoms_a, ligand_a.formal_charge,
                                modeller_b, system_b, atoms_b, ligand_b.formal_charge, forcefield_b,
                                ion_min_distance_nm=cfg.alchemy.ion_min_distance_nm)
        hydrogens_a = {i for i, a in enumerate(ligand_a.offmol.atoms) if a.atomic_number == 1}
        hydrogens_b = {i for i, a in enumerate(ligand_b.offmol.atoms) if a.atomic_number == 1}
        kept = constrained_bond_rule(mapping, system_a, system_b, dict(enumerate(atoms_a)), dict(enumerate(atoms_b)),
                                     hydrogens_a, hydrogens_b)
        _check_core(made_from, ligand_a, ligand_b, leg, kept)
        receptor = protein if with_protein else None
        _write_end_state(prep_dir, f"{leg}_a", modeller_a, system_a, atoms_a, receptor)
        _write_end_state(prep_dir, f"{leg}_b", modeller_b, system_b, atoms_b, receptor)
        legs[leg] = {"n_atoms_a": system_a.getNumParticles(), "n_atoms_b": system_b.getNumParticles(),
                     "core_atoms": len(kept), "mapping": {str(i): j for i, j in sorted(kept.items())},
                     "barostat": "membrane" if (with_protein and membrane) else "isotropic",
                     "membrane_info": membrane_info, **charge}
        removed = sorted(set(mapping) - set(kept))
        if removed:
            notes.append(f"{leg} leg: {len(removed)} hydrogen(s) left the mapping because a constrained bond changes "
                         "(OpenFE's rule)")
    info["legs"] = legs
    info["mapping_kartograf"] = {str(i): j for i, j in sorted(mapping.items())}
    info["notes"] = notes
    publish_text(prep_dir / "ligand_a.json", ligand_a.offmol.to_json())
    publish_text(prep_dir / "ligand_b.json", ligand_b.offmol.to_json())
    publish_text(done, json.dumps(info, indent=1))       # last: the mark that the preparation is complete
    method = "SepTop" if score is None else f"{len(mapping)} atoms mapped (LOMAP score {score:.2f})"
    log(f"{ligand_a.name} -> {ligand_b.name}: {method}; complex "
        f"{legs['complex']['n_atoms_a']} atoms, solvent {legs['solvent']['n_atoms_a']}"
        + (f"; {'; '.join(notes)}" if notes else ""))
    return info


def prepared_edge(cfg, ligand_a, ligand_b, edge_dir: Path, box_shape: str) -> dict | None:
    """The record of the prepared systems of an edge if they exist and this run can take them, None if there are
    none yet; WorkflowError if they were made from other inputs or settings. Writes nothing: a run checks every edge
    it runs with it before it writes anything (review of PR #17)."""
    from cufep.rbfe.charge import check_edge_charge
    from cufep.workflow import WorkflowError

    check_edge_charge(cfg, ligand_a, ligand_b)
    prep_dir = Path(edge_dir) / "prep"
    info = prep_record(edge_dir)
    if info is None:
        return None
    if info.get("made_from") != edge_made_from(cfg, ligand_a, ligand_b, box_shape):
        raise WorkflowError(f"the prepared systems in {prep_dir} were made from other inputs or settings; "
                            "remove the directory of the edge to prepare it again")
    for leg, record in info.get("legs", {}).items():
        # A metadata-only record does not establish a zero-sized core. The
        # physical end states still require the mapping itself when loaded.
        if "mapping" in record or "mapping_kartograf" in info:
            _check_core(info["made_from"], ligand_a, ligand_b, leg, record.get("mapping"))
        if "core_atoms" in record:
            _check_core(info["made_from"], ligand_a, ligand_b, leg, record["core_atoms"])
    return info


def prep_record(edge_dir: Path) -> dict | None:
    """The record of the prepared systems of an edge (``prep/prep.json``), None if there is none. Raises
    WorkflowError, with the name of the file, for one that cannot be read (truncated, or not such a record): the
    run and the combination of the results read it for every edge, and a file that fails there fails for all."""
    from cufep.workflow import WorkflowError

    file = Path(edge_dir) / "prep" / "prep.json"
    if not file.exists():
        return None
    try:
        info = json.loads(file.read_text())
    except (OSError, ValueError) as exc:
        raise WorkflowError(f"{file} cannot be read ({type(exc).__name__}: {exc}); it is damaged. Put the file "
                            "back, or remove the directory of the edge to prepare it again") from exc
    if not isinstance(info, dict):
        raise WorkflowError(f"{file} is not the record of a prepared edge; it is damaged. Put the file back, or "
                            "remove the directory of the edge to prepare it again")
    return info


def edge_made_from(cfg, ligand_a, ligand_b, box_shape: str) -> dict:
    """What the prepared systems of an edge are made from: the inputs (digests) and the settings that enter."""
    import hashlib

    from cufep.prep.forcefield import forcefield_record
    from cufep.rbfe.config import ION_MIN_DISTANCE_NM
    from cufep.rbfe.mapping import edge_config

    if cfg.alchemy.septop_edges:
        cfg = edge_config(cfg, ligand_a.name, ligand_b.name)
    digest = hashlib.sha256(Path(cfg.system.protein).read_bytes()).hexdigest()
    protocol = {"charge_change": cfg.alchemy.charge_change} if ligand_a.formal_charge != ligand_b.formal_charge else {}
    if protocol and cfg.alchemy.ion_min_distance_nm != ION_MIN_DISTANCE_NM:
        protocol["ion_min_distance_nm"] = cfg.alchemy.ion_min_distance_nm
    if cfg.alchemy.topology == "septop":
        protocol["septop"] = {"temperature_K": cfg.thermodynamics.temperature_K,
                              "multiplicity": [cfg.alchemy.septop_multiplicity.get(lig.name, 1)
                                               for lig in (ligand_a, ligand_b)]}
        if cfg.membrane.enabled:
            from cufep.prep.membrane import CLASH_NM

            protocol["septop"]["lipid_clearance_nm"] = CLASH_NM
    return {"protein_sha256": digest, "ligand_a": ligand_a.digest(), "ligand_b": ligand_b.digest(), **protocol,
            "forcefield": forcefield_record(cfg), "membrane": cfg.membrane.model_dump(mode="json"),
            "solvation": cfg.solvation.model_dump(mode="json"), "box_shape": box_shape,
            "mapping": cfg.mapping.model_dump(mode="json"), "backend": cfg.backend.name,
            # the pH sets the protonation states of a protein given without hydrogens (review of PR #17)
            "thermodynamics": {"ionic_strength_M": cfg.thermodynamics.ionic_strength_M, "ph": cfg.thermodynamics.ph},
            "dynamics": {k: getattr(cfg.dynamics, k) for k in ("cutoff_nm", "hmr_mass_amu", "constraints")}}


def load_end_states(edge_dir: Path, leg: str) -> dict:
    """The prepared end states of a leg of an edge, and its mapping in indices of the Systems."""
    from cufep.workflow import load_prepared

    prep_dir = Path(edge_dir) / "prep"
    info = json.loads((prep_dir / "prep.json").read_text())
    a, b = load_prepared(prep_dir, f"{leg}_a"), load_prepared(prep_dir, f"{leg}_b")
    mol_map = {int(i): int(j) for i, j in info["legs"][leg]["mapping"].items()}
    return {"a": a, "b": b, "info": info, "core_map": system_mapping(mol_map, a["ligand"], b["ligand"])}
