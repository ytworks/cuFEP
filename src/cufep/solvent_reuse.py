"""Reuse of matched solvent legs in ordinary, non-benchmark calculations."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

from cufep.analysis.mbar import KCAL
from cufep.benchmarks import reuse
from cufep.files import fsync_path, publish_text
from cufep.workflow import STARTED_FILE, WorkflowError, ligand_directories, record_digest, refuse_links_on_the_way

ORIGIN = ".cufep-inputs.json"
RECEIPT = "solvent_source.json"
COMPARISON = "solvent_comparison.json"


def _inputs(cfg):
    """Hash the files at the start of an ordinary run. Never infer the code of an old calculation."""
    from cufep.config.schema import INPUT_PATHS as absolute
    from cufep.rbfe.config import INPUT_PATHS as relative

    relative_run = hasattr(cfg, "network")
    paths = {}
    for section, key in relative if relative_run else absolute:
        if section == "output":
            continue
        value = getattr(getattr(cfg, section), key)
        for file in value if isinstance(value, list) else [value]:
            if file is None:
                continue
            path = Path(file)
            if path.is_dir():
                for item in sorted(path.rglob("*.yaml")):
                    paths[str(item)] = reuse._sha256(item).hex()
            else:
                paths[str(path)] = reuse._sha256(path).hex()
    return {"protocol": "rbfe" if relative_run else "abfe", "inputs": paths,
            "implementation_sha256": reuse.implementation_digest()}


def record_inputs(root, cfg):
    """Only a run started and continued with one implementation may supply a new run."""
    path = root / ORIGIN
    if path.is_symlink():
        raise WorkflowError(f"{path}: input record is a link")
    if not path.exists() and ((root / "resolved_config.yaml").exists() or any(root.glob("*/prep/prep.json"))
                              or (root / "edges").exists()):
        return
    try:
        current = _inputs(cfg)
    except FileNotFoundError:
        # Older runs can be resumed without all of the original input files.
        current = None
    if path.exists():
        old = json.loads(path.read_text())
        if current == old or old is None:
            return
        current = None
    if current is not None or path.exists():
        publish_text(path, json.dumps(current, indent=2) + "\n")


def _absolute_control(root, cfg):
    from cufep.benchmarks.map_report import check_absolute_results
    from cufep.workflow import leg_state, read_not_run_record

    if any(read_not_run_record(root)):
        raise WorkflowError(f"{root}: incomplete control")
    summary = json.loads((root / "summary.json").read_text())
    check_absolute_results(root, summary, cfg)
    units = ligand_directories(root, [row["ligand"] for row in summary])
    records = []
    for row in summary:
        unit = units[row["ligand"]]
        prep = json.loads((unit / "prep/prep.json").read_text())
        for item in row["repeats"]:
            i = item["repeat"]
            solvent = unit / f"repeat_{i}/solvent"
            result = leg_state(solvent)[1]
            # Binding = solvent decoupling + the entire non-solvent contribution,
            # including restraint release and any receptor reorganization.
            data = {"repeat": i, "complex_dg": item["dg_bind"] - item["dg_solvent"],
                    "complex_se": leg_state(solvent.parent / "complex")[1]["delta_g_error"] / KCAL,
                    "solvent_dg": item["dg_solvent"], "solvent_se": result["delta_g_error"] / KCAL}
            records.append(reuse._validated_samples(unit, cfg, data, absolute_prep=prep))
    return records


def _prefix(cfg):
    return Path("edges") if hasattr(cfg, "network") else Path(".")


def _files_digest(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise WorkflowError(f"{path}: cannot reuse a link")
        if path.is_file():
            digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
            digest.update(reuse._sha256(path))
    return digest.hexdigest()


def _control(source, cfg, identity):
    from cufep.analysis.populations import record_experiment

    for name in (ORIGIN, "resolved_config.yaml", "network.json", "summary.json", "not_run.json"):
        if (source / name).is_symlink():
            raise WorkflowError(f"{source / name}: cannot reuse a link")
    if not (source / ORIGIN).is_file() or json.loads((source / ORIGIN).read_text()) != identity:
        raise WorkflowError(f"{source}: missing or different implementation or input files")
    saved = type(cfg).model_validate(yaml.safe_load((source / "resolved_config.yaml").read_text()))
    # The original paths and file hashes were checked above. The saved YAML points
    # at the selected measurements in the control. Verify them without writing.
    expected = record_experiment(source, cfg, verify_only=True)
    if reuse._settings(saved) != reuse._settings(expected):
        raise WorkflowError("different inputs or solvent settings. Only the complex water moves may differ")
    if saved.output.reuse_solvent_from is not None:
        raise WorkflowError("use the original control as the source")
    if hasattr(cfg, "network"):
        return reuse.validated_relative(source, saved)
    if cfg.lambda_schedule.start_from == "representative_frame" and cfg.lambda_schedule.start_well is None:
        raise WorkflowError("cannot establish the same solvent start from the new complex representative frame")
    return _absolute_control(source, saved)


def _check_copy(root, cfg, records):
    """Check the copied samples and the schedules, checkpoints and inputs they belong to."""
    if hasattr(cfg, "network"):
        from cufep.rbfe.prep import edge_name
        from cufep.rbfe.run import edges_of, ligands_of

        edges, _ = edges_of(cfg, ligands_of(cfg), log=lambda msg: None)
        names = [edge_name(*pair) for pair in edges]
    else:
        from cufep.workflow import ligands_of_run

        units = ligand_directories(root, [lig.name for lig in ligands_of_run(cfg)])
        names = [unit.name for unit in units.values()]
    expected = {(name, i) for name in names for i in range(cfg.sampling.repeats)}
    if (len(records) != len(expected) or any(type(row["repeat"]) is not int for row in records)
            or {(row["edge"], row["repeat"]) for row in records} != expected):
        raise WorkflowError(f"{root}: incomplete or duplicate solvent records")
    refuse_links_on_the_way(root, [root / _prefix(cfg) / name for name in names])
    for row in records:
        unit = root / _prefix(cfg) / row["edge"]
        part = unit / f"repeat_{row['repeat']}/solvent"
        if (row["samples_sha256"] != reuse.samples_digest(part / "hrex")
                or row["result_sha256"] != reuse._sha256(part / "result.json").hex()
                or row["prep_sha256"] != _files_digest(unit / "prep")
                or row["restart_digest"] != _restart_digest(part)):
            raise WorkflowError(f"{part}: shared solvent data changed")


def _restart_digest(part):
    files = ("schedule.yaml", "equil.npz", "start_configs.npz", "hrex/checkpoint.npz", "hrex/manifest.json")
    return record_digest({name: reuse._sha256(part / name).hex() for name in files if (part / name).is_file()})


def _target_digest(cfg):
    # Only the transfer from a control permits a different complex water protocol.
    # A resumed target must keep its own complete sampling settings.
    return record_digest(reuse._settings(cfg, resume=True))


def _copy_control(work, source, cfg, identity):
    records = _control(source, cfg, identity)
    for row in records:
        unit = _prefix(cfg) / row["edge"]
        if row["repeat"] == 0:
            reuse._copy_tree(source / unit / "prep", work / unit / "prep")
        row["prep_sha256"] = _files_digest(source / unit / "prep")
        part = unit / f"repeat_{row['repeat']}/solvent"
        row["restart_digest"] = _restart_digest(source / part)
        reuse._copy_tree(source / part, work / part, skip=(STARTED_FILE, "error.json"))
        fsync_path((work / part).parent)
        fsync_path(work / unit)
    _check_copy(work, cfg, records)
    fsync_path(work / _prefix(cfg))
    receipt = {"source": str(source), "identity": identity, "settings_digest": _target_digest(cfg),
               "shared_solvent": records, "records_digest": record_digest(records)}
    publish_text(work / RECEIPT, json.dumps(receipt, indent=2) + "\n")
    return receipt


def _compare(target, cfg, receipt):
    """Do not count the identical solvent error twice or claim independent complex RNG streams."""
    from cufep.workflow import combine_ligand, leg_state, read_not_run_record

    if not (target / "summary.json").is_file() or any(read_not_run_record(target)):
        return
    relative = hasattr(cfg, "network")
    summary = json.loads((target / "summary.json").read_text())
    if relative and any(summary.get(k) for k in ("failed_in_this_run", "not_run", "inconsistent_edges")):
        return
    if not relative and any(s.get("failed_in_this_run") or s.get("n_repeats") != cfg.sampling.repeats
                            for s in summary):
        return
    groups = {}
    combined = {}
    for row in receipt["shared_solvent"]:
        name, repeat = row["edge"], row["repeat"]
        unit = target / _prefix(cfg) / name
        if name not in combined:
            if relative:
                from cufep.rbfe.run import edge_result

                a, b = name.split("~")
                result = edge_result(unit, a, b, cfg.sampling.repeats)
                if "ddg" not in result or any("ddg" not in r for r in result["repeats"]):
                    return
            else:
                status, leg = leg_state(unit / f"repeat_{repeat}/complex")
                if status != "finished":
                    return
                result = combine_ligand(unit, leg["ligand"], cfg.sampling.repeats, cfg, publish=False)
            combined[name] = {r["repeat"]: r for r in result.get("repeats", [])}
            if len(combined[name]) != cfg.sampling.repeats:
                return
        entry = combined[name][repeat]
        contribution = entry["complex_dg"] if relative else entry["dg_bind"] - entry["dg_solvent"]
        solvent = entry["solvent_dg"] if relative else entry["dg_solvent"]
        if solvent != row["solvent_dg_kcal_mol"]:
            raise WorkflowError(f"{unit}: shared solvent estimate changed")
        groups.setdefault(name, []).append((contribution - row["complex_dg_kcal_mol"], row["solvent_se_kcal_mol"]))
    report = {"source": receipt["source"], "units": "kcal/mol", "differences": {}}
    for name, pairs in groups.items():
        report["differences"][name] = reuse.paired_estimate(pairs)
    publish_text(target / COMPARISON, json.dumps(report, indent=2, allow_nan=False) + "\n")


@contextmanager
def ordinary_run(cfg, reschedule, only_units, only_legs):
    """Lock both sides during transfer. Publish the entire new run with one directory rename."""
    from cufep.config.auto import resolve
    from cufep.run import lock_output_directory

    target = Path(cfg.output.dir)
    original = cfg.output.reuse_solvent_from
    if os.path.lexists(target) and not target.is_dir():
        raise WorkflowError(f"{target}: expected an output directory")
    if original is None:
        target.mkdir(parents=True, exist_ok=True)
        with lock_output_directory(target):
            if os.path.lexists(target / RECEIPT):
                raise WorkflowError(f"{target}: continue with the original output.reuse_solvent_from")
            yield only_legs
        return
    if target.is_symlink():
        raise WorkflowError(f"{target}: cannot reuse a linked output directory")
    source = Path(original).resolve()
    target = target.resolve()
    if source == target or source in target.parents or target in source.parents:
        raise WorkflowError("use separate run directories for output.reuse_solvent_from and output.dir")
    if reschedule or only_units or (only_legs and set(only_legs) != {"complex"}):
        raise WorkflowError("reuse_solvent_from requires the full selection without rescheduling the solvent")
    resolved, _ = resolve(cfg)
    identity = _inputs(resolved)
    path = target / RECEIPT
    if path.is_symlink():
        raise WorkflowError(f"{path}: cannot reuse a link")
    if not path.exists():
        if target.exists() and any(target.iterdir()):
            raise WorkflowError(f"{target}: solvent reuse requires a fresh destination")
        if not source.is_dir():
            raise WorkflowError(f"{source}: missing source")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".cufep-transfer-") as folder:
            work = Path(folder) / "run"
            work.mkdir()
            with lock_output_directory(work):
                with lock_output_directory(source):
                    receipt = _copy_control(work, source, resolved, identity)
                work.rename(target)
                fsync_path(target.parent)
                yield ["complex"]
                _compare(target, resolved, receipt)
    else:
        with lock_output_directory(target):
            receipt = json.loads(path.read_text())
            if (receipt["source"] != str(source) or receipt["identity"] != identity
                    or receipt["settings_digest"] != _target_digest(resolved)
                    or receipt["records_digest"] != record_digest(receipt["shared_solvent"])):
                raise WorkflowError(f"{target}: changed inputs, implementation or solvent source on resume")
            _check_copy(target, resolved, receipt["shared_solvent"])
            (target / COMPARISON).unlink(missing_ok=True)
            yield ["complex"]
            _compare(target, resolved, receipt)
