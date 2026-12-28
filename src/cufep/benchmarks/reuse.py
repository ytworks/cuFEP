"""Seed a new full map with the completed solvent samples of a matched control."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
from pathlib import Path

from cufep.benchmarks.configs import SET_FILE, config_dir, load_files, read_index
from cufep.files import fsync_path, publish_text, publish_with


def implementation_digest() -> str:
    """Include the mounted implementation. A tag cannot identify a development tree."""
    import openmm

    base = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(openmm.version.full_version.encode())
    for path in sorted(base.rglob("*.py")):
        digest.update(path.relative_to(base).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _settings(cfg, *, resume=False) -> dict:
    # Device availability and scheduling can vary between invocations. The backend,
    # precision, seeds and every sample condition still need to match.
    settings = cfg.model_dump(mode="json", exclude={"resources", "output"})
    if resume:
        return settings
    # Only complex water proposals may differ.
    for name in ("gcmc", "water_swap"):
        settings["sampling"].pop(name, None)
    return settings


def paired_estimate(pairs):
    """Solvent cancels. A single pair with a shared seed cannot estimate complex covariance."""
    differences, solvent_errors = zip(*pairs)
    n = len(pairs)
    return {"difference_from_control": statistics.fmean(differences),
            "difference_se": statistics.stdev(differences) / math.sqrt(n) if n > 1 else None,
            "shared_solvent_variance": math.fsum(e * e for e in solvent_errors) / n ** 2}


def _check_run(path: Path, code: str):
    from cufep.workflow import refuse_links_on_the_way

    refuse_links_on_the_way(path, [config_dir(path)])
    idx = read_index(path)
    if (idx["protocol"], idx["tier"]) != ("rbfe", "full") or not idx.get("input_sha256"):
        raise ValueError("solvent reuse requires full public RBFE configurations")
    if idx.get("implementation_sha256") != code:
        raise ValueError(f"{path}: different or unknown implementation")
    if idx["set"] != SET_FILE or any(c["file"] != f"{c['name']}.yaml" or Path(c["file"]).name != c["file"]
                                    for c in idx["compounds"]):
        raise ValueError(f"{path}: invalid benchmark config paths")
    cfg, _, unreadable = load_files(path, idx)
    if unreadable:
        raise ValueError(f"{path}: unreadable configurations {unreadable}")
    return idx, cfg


def _sha256(file: Path) -> bytes:
    with file.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").digest()


def samples_digest(hrex: Path) -> str:
    """Bind the ordered HDF5 segments to their committed rows and conditions, independent of analysis metadata."""
    from cufep.sampling.storage import stored_layout

    if hrex.is_symlink() or any(p.is_symlink() for p in hrex.iterdir()):
        raise ValueError(f"{hrex}: cannot reuse a link")
    parts, attrs = stored_layout(hrex)
    if not parts or not attrs.get("conditions") or len({p[0] for p in parts}) != len(parts):
        raise ValueError(f"{hrex}: missing samples or conditions, or duplicate segments")
    digest = hashlib.sha256(json.dumps(attrs["conditions"], sort_keys=True).encode())
    for file, *counts in parts:
        if file.parent != hrex or not file.is_file() or min(counts) < 0:
            raise ValueError(f"{hrex}: invalid sample segment {file}")
        digest.update(json.dumps(counts).encode())
        digest.update(_sha256(file))
    return digest.hexdigest()


def _validated_samples(edge: Path, cfg, row: dict, *, absolute_prep=None) -> dict:
    from cufep.rbfe.leg import check_leg_reuse
    from cufep.rbfe.run import finished_leg_result
    from cufep.sampling.storage import read_samples, stored_attributes
    from cufep.workflow import analysis_record, leg_is_complete, planned_iterations

    repeat = row["repeat"]
    solvent = edge / f"repeat_{repeat}" / "solvent"
    if absolute_prep is None:
        from cufep.rbfe.mapping import edge_config

        cfg = edge_config(cfg, *edge.name.split("~"))
        result = finished_leg_result(solvent)
    else:
        from cufep.workflow import leg_state

        status, result = leg_state(solvent)
        if status != "finished":
            raise ValueError(f"{solvent}: incomplete result")
    if not result:
        raise ValueError(f"{solvent}: incomplete result")
    hrex = solvent / "hrex"
    digest = samples_digest(hrex)
    n, attrs = stored_attributes(hrex)
    conditions = attrs["conditions"]
    # production_ns describes the iterations MBAR retained, at the actual (rounded) time step.
    # Only the number stored, including equilibration, can be held to the requested length.
    s = cfg.sampling
    plan = planned_iterations(s.time_per_iteration_ps, conditions["timestep_fs"], s.equilibration("solvent"),
                              s.production("solvent"))
    if (not (solvent / "schedule.yaml").is_file() or n != plan.n_equilibration + plan.n_production
            or not leg_is_complete(hrex, n) or attrs.get("analysis_record") != analysis_record(cfg)
            or n != attrs.get("n_planned_iterations") or n != result["n_iterations_stored"]
            or plan.n_equilibration != attrs.get("n_equilibration_iterations")
            or plan.n_equilibration != result["n_equilibration_iterations"]
            or conditions["backend"] != result["backend"] or conditions["timestep_fs"] != result["timestep_fs"]):
        raise ValueError(f"{solvent}: incomplete or inconsistent samples, plan or schedule")
    states = result["n_states"]
    if read_samples(hrex)["u"].shape != (n, states, states):
        raise ValueError(f"{solvent}: sample dimensions do not match the result")
    if absolute_prep is None:
        check_leg_reuse(cfg, edge, "solvent", repeat)
    else:
        from cufep.workflow import check_leg_reuse as check_absolute_leg

        check_absolute_leg(cfg, edge, "solvent", repeat, absolute_prep, s.production("solvent"))
    return {"edge": edge.name, "repeat": repeat, "iterations": n, "samples_sha256": digest,
            "result_sha256": _sha256(solvent / "result.json").hex(),
            **{f"{key}_kcal_mol": row[key] for key in ("complex_dg", "complex_se", "solvent_dg", "solvent_se")}}


def _validated_control(source: Path, requested, index: dict) -> list[dict]:
    from cufep.benchmarks.map_report import full_configuration
    from cufep.config.auto import resolve
    from cufep.workflow import NOT_RUN_FILE

    for name in ("resolved_config.yaml", "network.json", "summary.json", NOT_RUN_FILE):
        if (source / name).is_symlink():
            raise ValueError(f"{source / name}: cannot reuse a link")
    cfg, _ = resolve(requested)
    written = full_configuration(source, index)
    if cfg.model_dump(exclude={"resources"}) != written.model_dump(exclude={"resources"}):
        raise ValueError(f"{source}: resolved configuration differs from the requested control")
    return validated_relative(source, cfg)


def validated_relative(source, cfg):
    from cufep.benchmarks.map_report import check_edge
    from cufep.rbfe.prep import edge_name, load_end_states
    from cufep.rbfe.run import check_pre_equilibrations, edges_of, ligands_of, network_differences
    from cufep.workflow import read_not_run_record, refuse_links_on_the_way

    ligands = {lig.name: lig for lig in ligands_of(cfg)}
    network = json.loads((source / "network.json").read_text())
    edges, _ = edges_of(cfg, list(ligands.values()), log=lambda msg: None)
    if network["ligands"] != list(ligands) or network["edges"] != [list(e) for e in edges]:
        raise ValueError(f"{source}: network differs from the requested map")
    summary = json.loads((source / "summary.json").read_text())
    stored = {e["edge"]: e for e in summary["edges"]}
    if (any(read_not_run_record(source, summary)) or summary.get("failed_in_this_run") or summary.get("not_run")
            or summary.get("inconsistent_edges") or len(summary["edges"]) != len(edges)
            or set(stored) != {edge_name(*pair) for pair in edges}):
        raise ValueError(f"{source}: incomplete or inconsistent control")
    records, current = [], []
    for a, b in edges:
        name = edge_name(a, b)
        edge = source / "edges" / name
        refuse_links_on_the_way(source, [edge])
        row = stored[name]
        if (row["ligand_a"], row["ligand_b"]) != (a, b):
            raise ValueError(f"{edge}: summary differs from the published map")
        # Read the live leg states. A failed or restarted leg can have a stale result and summary.
        try:
            fresh = check_edge(source, row, cfg, ligands)
        except ValueError as exc:
            raise ValueError(f"{edge}: incomplete control or stale summary: {exc}") from exc
        current.append(fresh)
        # The target also needs the complex system, even though only solvent samples move.
        info = load_end_states(edge, "complex")["info"]
        check_pre_equilibrations(cfg, source, [(a, b)], {name: info}, ["solvent"])
        records.extend(_validated_samples(edge, cfg, r) for r in fresh["repeats"])
    if network_differences(source, current):
        raise ValueError(f"{source}: inconsistent control")
    return records


def _copy_tree(src, dst, *, skip=()):
    if src.is_symlink() or not src.is_dir():
        raise ValueError(f"{src}: expected a directory")
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.is_symlink():
            raise ValueError(f"{item}: cannot reuse a link")
        if item.name in skip:
            continue
        if item.is_dir():
            _copy_tree(item, dst / item.name)
        elif item.is_file():
            with item.open("rb") as inp:
                publish_with(dst / item.name, lambda out, inp=inp: shutil.copyfileobj(inp, out), mode="wb")
        else:
            raise ValueError(f"{item}: expected a regular file")
    fsync_path(dst)


def reuse_solvent(source: Path, target: Path, *, dry_run: bool = False) -> list[dict]:
    """Copy only prep and solvent under both locks. The normal resume checks still run."""
    from cufep.run import lock_output_directory
    from cufep.workflow import NOT_RUN_FILE, STARTED_FILE

    source, target = source.resolve(), target.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("use separate run directories")
    with lock_output_directory(source), lock_output_directory(target):
        code = implementation_digest()
        left, old = _check_run(source, code)
        right, new = _check_run(target, code)
        if (left["benchmark"] != right["benchmark"] or left["input_sha256"] != right["input_sha256"]
                or _settings(old) != _settings(new)):
            raise ValueError("different map, inputs or solvent settings")
        keys = ("edges", "network.json", "summary.json", NOT_RUN_FILE, "resolved_config.yaml")
        if any(os.path.lexists(target / key) for key in keys):
            raise ValueError(f"{target}: expected fresh configs only")
        records = _validated_control(source, old, left)
        if dry_run:
            return records
        with tempfile.TemporaryDirectory(dir=target, prefix=".reuse-") as staged:
            work = Path(staged)
            for row in records:
                name = row["edge"]
                original = source / "edges" / name
                if row["repeat"] == 0:
                    _copy_tree(original / "prep", work / name / "prep")
                part = Path(f"repeat_{row['repeat']}") / "solvent"
                dest = work / name / part
                # An obsolete error must not become newer than the result by being copied last.
                _copy_tree(original / part, dest, skip=(STARTED_FILE, "error.json"))
                if (samples_digest(dest / "hrex") != row["samples_sha256"]
                        or _sha256(dest / "result.json").hex() != row["result_sha256"]):
                    raise ValueError(f"{original / part}: solvent records changed during transfer")
                fsync_path(dest.parent)
                fsync_path(work / name)
            record = {"source": str(source), "implementation_sha256": code,
                      "benchmark": left["benchmark"], "input_sha256": left["input_sha256"],
                      "shared_solvent": records}
            publish_text(work / "solvent_source.json", json.dumps(record, indent=2) + "\n")
            work.rename(target / "edges")
            fsync_path(target)
        return records
