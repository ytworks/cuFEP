"""A benchmark set as configuration files, run one compound after another, the next one prepared meanwhile.

Every compound of the set (an absolute benchmark: a ligand; a relative benchmark: an edge of its network) gets a
configuration file of its own, an ordinary configuration of ``cufep run`` or ``cufep rbfe run``: the inputs of the set,
that ligand (``system.ligand_names``) or that edge (``network.edges`` and its two ligands), the directory of the set
(absolute), and the settings of the set's example with the settings of a settings file on top (``--settings``: what a
benchmark is run with, e.g. ``forcefield: {ligand: gaff-2.11}``). The files are written first (``cufep benchmark
configs``), so that they can be read before anything runs, and are run as they are.

``cufep benchmark run`` (owner, 2026-12-08: a compound runs in a set as it runs alone; review of 4b40bcb: how the
preparation is hidden):

- the process of the set holds the lock of the directory from the first check to the report, checks every compound
  before anything is written (the checks a run makes before it writes, for the whole set), writes the records of the
  set (``resolved_config.yaml``; of a relative set ``network.json``), and publishes the results of the set at the end
  (``summary.json``, ``timing.json``, the report);
- the compounds run in the order of the set on the GPUs, one at a time, each as the run of that compound alone does
  (its preparation, its legs, its results; :func:`cufep.run._run`, :func:`cufep.rbfe.run._run`);
- while a compound runs, one worker process prepares the next on the processor (:func:`prefetch`): a compound in
  water completely, a compound in a bilayer its charges (and the rest at its turn, where the relaxation of the bilayer
  in ``Modeller.addMembrane`` runs on the GPU as it does in a run alone). A compound whose preparation failed is not
  given to the GPUs; the reason is kept and the next goes on.
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import yaml

#: the directory of the configuration files under the directory of the set, and its index
CONFIG_DIR = "configs"
INDEX = "benchmark.yaml"
#: the configuration of the whole set (the settings of every compound's file, all compounds)
SET_FILE = "set.yaml"
#: what a settings file cannot hold: the benchmark gives the inputs and the output directory
GIVEN_BY_THE_BENCHMARK = ("system", "output")


class BenchmarkFilesError(ValueError):
    pass


def read_settings_file(path) -> dict:
    """The settings of a settings file (sections of a configuration); the inputs and the output directory are the
    benchmark's and refused."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise BenchmarkFilesError(f"{path}: the top level of a settings file must be a mapping")
    given = [key for key in GIVEN_BY_THE_BENCHMARK if key in data]
    if given:
        raise BenchmarkFilesError(
            f"{path}: {', '.join(given)} is given by the benchmark (its input files, its compounds and its output "
            "directory); a settings file holds the settings of the calculation only")
    return data


def merged(base: dict, top: dict) -> dict:
    """``base`` with the settings of ``top`` in place of its own (sections merged, other values replaced)."""
    out = copy.deepcopy(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merged(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_configuration(name: str, protocol: str, tier: str, out_dir, settings: dict) -> dict:
    """The configuration of the whole set: the benchmark's (the set's example, its inputs, its tier, ``out_dir``)
    with ``settings`` on top, checked as ``cufep run`` or ``cufep rbfe run`` checks it."""
    if protocol == "abfe":
        from cufep.benchmarks.runner import benchmark_config
        from cufep.config.schema import Config

        data = merged(benchmark_config(name, tier, out_dir).model_dump(mode="json"), settings)
        Config.model_validate(data)
        return data
    from cufep.benchmarks.relative import benchmark_rbfe_config
    from cufep.rbfe.config import RbfeConfig

    data = merged(benchmark_rbfe_config(name, tier, out_dir).model_dump(mode="json"), settings)
    RbfeConfig.model_validate(data)
    return data


def compound_configurations(protocol: str, data: dict, log=None) -> tuple[dict, list[tuple[str, dict]], str]:
    """(the configuration of the set, its compounds as (name, configuration) in the order of the set, how they were
    chosen). A relative set's network is planned here (LOMAP, unless the configuration gives the edges) and written
    into the configuration of the set, so that every file names an edge of one network."""
    data = copy.deepcopy(data)
    if protocol == "abfe":
        from cufep.config.schema import Config
        from cufep.workflow import ligands_of_run

        out = []
        for ligand in [lig.name for lig in ligands_of_run(Config.model_validate(data))]:
            one = copy.deepcopy(data)
            one["system"]["ligand_names"] = [ligand]
            out.append((ligand, one))
        return data, out, "the ligands of the set"
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.prep import edge_name
    from cufep.rbfe.run import edges_of, ligands_of

    rcfg = RbfeConfig.model_validate(data)
    edges, how = edges_of(rcfg, ligands_of(rcfg), log or (lambda _line: None))
    data["network"]["edges"] = [list(e) for e in edges]
    out = []
    for a, b in edges:
        one = copy.deepcopy(data)
        one["system"]["ligand_names"] = [a, b]
        one["network"]["edges"] = [[a, b]]
        out.append((edge_name(a, b), one))
    return data, out, how


def config_dir(out_dir) -> Path:
    return Path(out_dir) / CONFIG_DIR


def _dump(values: dict) -> str:
    return yaml.safe_dump(values, sort_keys=False, default_flow_style=False)


def write_files(name: str, protocol: str, tier: str, out_dir, settings_file=None, settings: dict | None = None,
                log=None) -> Path:
    """Write the configuration files of the set into ``<out_dir>/configs/`` and return that directory: every file
    first, the index last, each published whole (a stop in between leaves no index, and the files are written again).
    The directory of the set is absolute in every file. Refused if the index is there: those files are run as they
    are."""
    from cufep.files import publish_text

    out_dir = Path(out_dir).resolve()
    folder = config_dir(out_dir)
    if (folder / INDEX).exists():
        raise BenchmarkFilesError(
            f"{folder} holds the configuration files of a benchmark already; they are run as they are. To write them "
            "again, move that directory away")
    given = read_settings_file(settings_file) if settings_file else {}
    given = merged(given, settings or {})
    data = set_configuration(name, protocol, tier, out_dir, given)
    data, compounds, how = compound_configurations(protocol, data, log)
    folder.mkdir(parents=True, exist_ok=True)
    publish_text(folder / SET_FILE, _dump(data))
    for compound, values in compounds:
        publish_text(folder / f"{compound}.yaml", _dump(values))
    index = {"benchmark": name, "protocol": protocol, "tier": tier, "directory": str(out_dir),
             "settings_file": None if settings_file is None else str(settings_file), "settings": given,
             "compounds_from": how, "set": SET_FILE,
             "compounds": [{"name": compound, "file": f"{compound}.yaml"} for compound, _values in compounds]}
    publish_text(folder / INDEX, _dump(index))
    return folder


def read_index(out_dir) -> dict:
    path = config_dir(out_dir) / INDEX
    if not path.exists():
        raise BenchmarkFilesError(f"{path} is not there: write the configuration files first (cufep benchmark "
                                  "configs)")
    return yaml.safe_load(path.read_text())


# ------------------------------------------------------------------------------------------- the files of a set
def load_files(out_dir, index: dict) -> tuple[object, list[tuple[str, object]]]:
    """(the configuration of the set, (name, configuration) of every compound), read as ``cufep run`` or ``cufep rbfe
    run`` reads a file, and refused before anything runs where a file is not one of this set: another directory, a
    compound that is not its name, a number of repeats other than that of the set (the results of the set are put
    together with one number of repeats)."""
    from cufep.rbfe.prep import edge_name

    out_dir = Path(out_dir).resolve()
    folder = config_dir(out_dir)
    load = _loader(index["protocol"])
    whole = load(folder / index["set"])
    problems, compounds = [], []
    for entry in index["compounds"]:
        cfg = load(folder / entry["file"])
        compounds.append((entry["name"], cfg))
        if Path(cfg.output.dir).resolve() != out_dir:
            problems.append(f"{entry['file']}: output.dir is {cfg.output.dir}, not the directory of the set {out_dir}")
        named = (list(cfg.system.ligand_names or []) if index["protocol"] == "abfe"
                 else [edge_name(*e) for e in (cfg.network.edges or [])])
        if named != [entry["name"]]:
            problems.append(f"{entry['file']}: it runs {named}, not {entry['name']}")
        if cfg.sampling.repeats != whole.sampling.repeats:
            problems.append(f"{entry['file']}: sampling.repeats is {cfg.sampling.repeats}, the set's "
                            f"{whole.sampling.repeats}")
    if problems:
        raise BenchmarkFilesError(f"the configuration files in {folder} are not those of one set; nothing was run: "
                                  + "; ".join(problems))
    return whole, compounds


def _loader(protocol: str):
    if protocol == "abfe":
        from cufep.config.schema import load_config

        return load_config
    from cufep.rbfe.config import load_rbfe_config

    return load_rbfe_config


# ------------------------------------------------------------------------------------------- preparing ahead
def prefetch(protocol: str, data: dict, log) -> str:
    """Prepare a compound on the processor, in the worker process of the set, while the compound before it runs:
    ``data`` is its configuration with the ``auto`` settings resolved by the process of the set (no GPU is looked at
    here). A compound in water is prepared completely, as its run prepares it (its run then finds it prepared); of a
    compound in a bilayer only the charges are made, since building the bilayer relaxes it with ``Modeller.addMembrane``
    on the GPU, which its run does at its turn. Returns what was done."""
    from pathlib import Path as _Path

    from cufep.prep.ligand import assign_partial_charges

    if protocol == "abfe":
        from cufep.config.schema import Config
        from cufep.run import plan
        from cufep.workflow import ligand_directories, prepare_ligand

        cfg = Config.model_validate(data)
        resolved, _report, protein, ligands = plan(cfg, log)
        resolved.output.dir = _Path(cfg.output.dir)
        if resolved.membrane.enabled:
            for lig in ligands:
                assign_partial_charges(lig, resolved.forcefield.ligand_charges,
                                       cache_dir=_Path(resolved.output.dir) / "cache")
            return "charges"
        dirs = ligand_directories(resolved.output.dir, [lig.name for lig in ligands])
        for lig in ligands:
            prepare_ligand(resolved, lig, protein, dirs[lig.name], False, resolved.solvation.box_shape, log)
        return "prepared"
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.prep import edge_name, prepare_edge
    from cufep.rbfe.run import ligands_of
    from cufep.run import prepare_protein_and_settings

    rcfg = RbfeConfig.model_validate(data)
    ligands = ligands_of(rcfg)
    by_name = {lig.name: lig for lig in ligands}
    out_dir = _Path(rcfg.output.dir)
    if rcfg.membrane.enabled:
        for lig in ligands:
            assign_partial_charges(lig, rcfg.forcefield.ligand_charges, cache_dir=out_dir / "cache")
        return "charges"
    resolved, _report, protein = prepare_protein_and_settings(rcfg, rcfg.system.protein, log)
    rcfg = RbfeConfig.model_validate({**resolved.model_dump(mode="json"), "output": {"dir": str(out_dir)}})
    for a, b in rcfg.network.edges:
        prepare_edge(rcfg, by_name[a], by_name[b], protein, out_dir / "edges" / edge_name(a, b),
                     rcfg.solvation.box_shape, log)
    return "prepared"


#: what the worker process of the set runs (tests put a stand-in here)
PREFETCH = prefetch


def _prefetch_entry(function, protocol: str, data: dict, log_path: str, conn, parent_pid: int) -> None:
    """The worker process of the set: it ends with the process of the set and sends what it did or why it failed."""
    from cufep.processes import die_with_parent
    from cufep.workflow import _Log

    die_with_parent(parent_pid)
    # it uses no GPU; were it to make a context, it would not be one of the MPS daemon of a compound's run
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/cufep-no-mps"
    log = _Log(Path(log_path), prefix="[preparing ahead] ")
    t0 = time.time()
    try:
        done = function(protocol, data, log)
        conn.send({"done": done, "seconds": time.time() - t0})
    except BaseException as exc:  # noqa: BLE001  the reason goes to the process of the set
        conn.send({"error": f"{type(exc).__name__}: {exc}", "seconds": time.time() - t0})
    finally:
        conn.close()


class _Ahead:
    """The one worker process that prepares the next compound of the set."""

    def __init__(self, protocol: str, log_path: Path):
        self.protocol, self.log_path = protocol, str(log_path)
        self.ctx = mp.get_context("spawn")
        self.proc = self.conn = self.name = None
        self.t0 = 0.0

    def start(self, name: str, data: dict) -> None:
        parent, child = self.ctx.Pipe(duplex=False)
        self.name, self.conn, self.t0 = name, parent, time.time()
        self.proc = self.ctx.Process(target=_prefetch_entry,
                                     args=(PREFETCH, self.protocol, data, self.log_path, child, os.getpid()))
        self.proc.start()
        child.close()

    def wait(self) -> tuple[dict, float]:
        """What the worker sent, and how long its preparation took (seconds, as the worker measured it; the time
        this process waited for it is another: it waits while a compound runs)."""
        try:
            message = self.conn.recv()
        except EOFError:
            message = {"error": f"the preparing process ended without an answer (exit code {self.proc.exitcode})"}
        self.proc.join()
        self.conn.close()
        out = (message, float(message.get("seconds", time.time() - self.t0)))
        self.proc = self.conn = None
        return out

    def stop(self) -> None:
        if self.proc is not None and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(30)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join()


# ------------------------------------------------------------------------------------------- the run of a set
def _resolved(protocol: str, whole, out_dir: Path, log):
    """The configuration of the set with its ``auto`` settings resolved once, by the process of the set, and what a
    run records of it (report, protein)."""
    if protocol == "abfe":
        from cufep.run import plan

        resolved, report, protein, ligands = plan(whole, log)
        resolved.output.dir = out_dir
        return resolved, report, protein, ligands
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.run import ligands_of
    from cufep.run import prepare_protein_and_settings

    resolved, report, protein = prepare_protein_and_settings(whole, whole.system.protein, log)
    resolved = RbfeConfig.model_validate({**resolved.model_dump(mode="json"), "output": {"dir": str(out_dir)}})
    return resolved, report, protein, ligands_of(resolved)


def _check_and_record(index: dict, resolved, report, protein, ligands, out_dir: Path, chosen: list[str], log) -> None:
    """The checks a run makes before it writes, for every compound of the set that runs (and, of a relative set, for
    the whole network whose results are put together); then the records of the set."""
    from cufep.files import publish_text

    if index["protocol"] == "abfe":
        from cufep.run import check_before_writing, select_jobs, write_run_record

        selected = select_jobs([lig.name for lig in ligands], resolved.sampling.repeats, chosen)
        check_before_writing(resolved, ligands, selected, out_dir, False, log)
        write_run_record(out_dir, resolved, report, protein, log)
        return
    from cufep.benchmarks.relative import experiment
    from cufep.rbfe.prep import edge_name
    from cufep.rbfe.run import check_before_writing, write_run_files

    edges = [tuple(e) for e in resolved.network.edges]
    selected = [e for e in edges if edge_name(*e) in chosen]
    check_before_writing(resolved, out_dir, ligands, edges, selected, None, False, log)
    write_run_files(out_dir, resolved, [lig.name for lig in ligands], edges, index["compounds_from"],
                    experiment(index["benchmark"]))
    publish_text(out_dir / "auto_report.md", report.to_markdown())
    protein.write_pdb(out_dir / "protein_prepared.pdb")


def _run_compound(protocol: str, name: str, cfg, out_dir: Path, experiment_values, log) -> list[str]:
    """The run of one compound, as `cufep run` or `cufep rbfe run` of its file runs it, inside the lock the process
    of the set holds; what failed."""
    if protocol == "abfe":
        from cufep import run as driver

        summary = driver._run(cfg, out_dir, False, log, part_of_set=name)
        return driver.failed_legs(summary)
    from cufep.rbfe.run import _run

    summary = _run(cfg, out_dir, False, log, experiment=experiment_values, part_of_set=name)
    return list(summary.get("failed_in_this_run") or [])


#: what runs a compound on the GPUs (tests put a stand-in here)
RUN_COMPOUND = _run_compound


def run_files(out_dir, only=None, log=None) -> tuple[object, list[str]]:
    """Run the configuration files of the set in ``out_dir`` (``only``: these compounds), the next compound prepared
    while one runs, then put the results of the set together. Returns (the summary of the set, what failed)."""
    from cufep.run import _Log, lock_output_directory

    out_dir = Path(out_dir).resolve()
    index = read_index(out_dir)
    log = log or _Log(out_dir / "cufep.log")
    lock = lock_output_directory(out_dir)          # before anything of the set is read for a run, until the report
    ahead = _Ahead(index["protocol"], out_dir / "cufep.log")
    try:
        whole, compounds = load_files(out_dir, index)
        unknown = sorted(set(only or []) - {name for name, _cfg in compounds})
        if unknown:
            raise BenchmarkFilesError(f"not compounds of the benchmark in {config_dir(out_dir)}: {', '.join(unknown)}")
        chosen = [(name, cfg) for name, cfg in compounds if not only or name in only]
        t0 = time.time()
        resolved, report, protein, ligands = _resolved(index["protocol"], whole, out_dir, log)
        _check_and_record(index, resolved, report, protein, ligands, out_dir, [n for n, _c in chosen], log)
        experiment_values = None
        if index["protocol"] == "rbfe":
            from cufep.benchmarks.relative import experiment

            experiment_values = experiment(index["benchmark"])
        failed: list[str] = []
        timings: list[dict] = []
        resolved_data = resolved.model_dump(mode="json")

        def data_of(cfg) -> dict:
            one = copy.deepcopy(resolved_data)
            one["system"]["ligand_names"] = list(cfg.system.ligand_names or [])
            if index["protocol"] == "rbfe":
                one["network"]["edges"] = [list(e) for e in cfg.network.edges]
            return one

        if chosen:
            ahead.start(chosen[0][0], data_of(chosen[0][1]))
        for k, (name, cfg) in enumerate(chosen):
            message, seconds = ahead.wait()                     # its preparation on the processor is done
            if k + 1 < len(chosen):                             # the next is prepared while this one runs
                ahead.start(chosen[k + 1][0], data_of(chosen[k + 1][1]))
            log(f"benchmark {index['benchmark']}: {name} ({k + 1} of {len(chosen)}): prepared ahead "
                f"({message.get('done') or message.get('error')})")
            timings.append({"compound": name, "prepared_ahead_seconds": seconds,
                            "prepared_ahead": message.get("done"), "error": message.get("error")})
            if "error" in message:
                failed.append(f"{name}: the preparation failed: {message['error']}")
                log(f"benchmark {index['benchmark']}: {name} FAILED in its preparation; the next goes on")
                continue
            t_run = time.time()
            try:
                failed += RUN_COMPOUND(index["protocol"], name, cfg, out_dir, experiment_values, log)
            except Exception as exc:  # noqa: BLE001  one compound does not stop the others
                failed.append(f"{name}: {type(exc).__name__}: {exc}")
                log(f"benchmark {index['benchmark']}: {name} FAILED: {type(exc).__name__}: {exc}")
            timings[-1]["run_seconds"] = time.time() - t_run
        summary = combine_set(out_dir, index, failed)
        write_set_timing(out_dir, t0, timings)
        return summary, failed
    finally:
        ahead.stop()
        lock.close()


def write_set_timing(out_dir: Path, t0: float, timings: list[dict]) -> None:
    """``timing.json`` of the set: its wall time from the first preparation to the last result, and of every compound
    the time it was prepared ahead, the time of its run and the timing of its run (``timing/<compound>.json``)."""
    from cufep.files import publish_text

    for t in timings:
        f = out_dir / "timing" / f"{t['compound']}.json"
        t["run"] = json.loads(f.read_text()) if f.exists() else None
    publish_text(out_dir / "timing.json", json.dumps({"wall_seconds": time.time() - t0, "compounds": timings},
                                                     indent=1))


def combine_set(out_dir, index: dict, failed: list[str]):
    """The results of the set from the results its compounds have, written as a run of the whole set writes them;
    a compound without a directory (its preparation failed before it made one) is a row with the reason."""
    out_dir = Path(out_dir)
    if index["protocol"] == "abfe":
        from cufep.config.schema import load_config
        from cufep.run import write_summary
        from cufep.workflow import combine_ligand, ligand_directories, ligands_of_run

        cfg = load_config(config_dir(out_dir) / index["set"])
        cfg.output.dir = out_dir
        ligands = ligands_of_run(cfg)
        names = [lig.name for lig in ligands]
        dirs = ligand_directories(out_dir, names)
        repeats = cfg.sampling.repeats
        summary = []
        for n in names:
            reasons = [f for f in failed if f.startswith(f"{n}:")]
            if dirs[n].exists():
                s = combine_ligand(dirs[n], n, repeats, cfg)
            else:
                s = {"ligand": n, "n_repeats": 0, "warnings": [],
                     "failed_legs": reasons or ["no directory: the ligand was not run"]}
            s["failed_in_this_run"] = reasons
            s["selected_legs"] = sorted([r, leg] for r in range(repeats) for leg in ("complex", "solvent"))
            s["n_repeats_planned"] = repeats
            summary.append(s)
        write_summary(out_dir, summary, ligands)
        return summary
    from cufep.rbfe.run import analyse_directory, write_results

    summary = analyse_directory(out_dir)
    summary["failed_in_this_run"] = list(failed)
    write_results(out_dir, summary)
    return summary
