"""A benchmark set as configuration files, run one compound after another or as one parallel RBFE network.

Every compound of the set (an absolute benchmark: a ligand; a relative benchmark: an edge of its network) gets a
configuration file of its own, an ordinary configuration of ``cufep run`` or ``cufep rbfe run``: the inputs of the set,
that ligand (``system.ligand_names``) or that edge (``network.edges`` and its two ligands), the directory of the set
(absolute), and the settings of the set's example with the settings of a settings file on top (``--settings``: what a
benchmark is run with, e.g. ``forcefield: {ligand: openff-2.3.0}``). The files are written first (``cufep benchmark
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

With ``--parallel-edges`` the checked configuration of the set goes to the RBFE scheduler as a single network.
All selected edges are prepared before the scheduler starts. The network shares one MPS daemon and one job queue.
"""
from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import yaml

from cufep.benchmarks.runner import benchmark_entry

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
    data = yaml.safe_load(path.read_text())
    if data is None:                                   # an empty file: no settings
        return {}
    if not isinstance(data, dict):
        raise BenchmarkFilesError(f"{path}: the top level of a settings file must be a mapping of settings, not "
                                  f"{type(data).__name__} {data!r}")
    given = [key for key in GIVEN_BY_THE_BENCHMARK if key in data]
    if given:
        raise BenchmarkFilesError(
            f"{path}: {', '.join(given)} is given by the benchmark (its input files, its compounds and its output "
            "directory); a settings file holds the settings of the calculation only")
    return data


def _flat(values: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(_flat(value, name))
        else:
            out[name] = value
    return out


def settings_on_top(out_dir) -> list[tuple[str, object]] | None:
    """The settings the configuration files of the set in ``out_dir`` were written with on top of the set's example,
    setting by setting (empty: the example's settings); None where the index of the files is not there, which then
    tells nothing of them (the files kept of a run in benchmarks/results/ do not hold it)."""
    path = config_dir(out_dir) / INDEX
    if not path.exists():
        return None
    return sorted(_flat((yaml.safe_load(path.read_text()) or {}).get("settings") or {}).items())


def settings_differences(written: dict, given: dict) -> list[str]:
    """What differs between the settings the files of a set were written with and those of a command, setting by
    setting (``name: written -> given``); empty when they are the same."""
    a, b = _flat(written), _flat(given)
    return [f"{key}: {a.get(key, 'not set')} (the files) -> {b.get(key, 'not set')} (this command)"
            for key in sorted(set(a) | set(b)) if key not in a or key not in b or a[key] != b[key]]


def merged(base: dict, top: dict, *, _path=()) -> dict:
    """``base`` with the settings of ``top`` in place of its own (sections merged, other values replaced)."""
    out = copy.deepcopy(base)
    # Dumped examples carry instantaneous GCMC defaults. A switch of mover gets
    # the same defaults as a direct RBFE YAML, retaining explicit overrides.
    if _path == ("sampling", "gcmc") and top.get("ncmc") is not None:
        from cufep.rbfe.config import disabled_ncmc

        if disabled_ncmc(top["ncmc"]):
            top = {**top, "ncmc": None}
        elif base.get("ncmc") is None:
            for key in ("attempts", "batch_size", "interval_ps"):
                out.pop(key, None)
    if (_path == ("sampling",) and isinstance(top.get("water_swap"), dict)
            and top["water_swap"].get("enabled") and "gcmc" not in top):
        out.pop("gcmc", None)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merged(out[key], value, _path=(*_path, key))
        else:
            out[key] = copy.deepcopy(value)
    return out


def input_paths(protocol: str):
    """The settings of a configuration of ``protocol`` that name input files or directories."""
    if protocol == "abfe":
        from cufep.config.schema import INPUT_PATHS
        return INPUT_PATHS
    from cufep.rbfe.config import INPUT_PATHS
    return INPUT_PATHS


def set_configuration(name: str, protocol: str, tier: str, out_dir, settings: dict) -> dict:
    """The configuration of the whole set: the benchmark's (the set's example, its inputs, its tier, ``out_dir``)
    with ``settings`` on top, checked as ``cufep run`` or ``cufep rbfe run`` checks it. Every input path is absolute
    (one still relative is read against the working directory, as on the command line), so that the files written
    from it name the same inputs wherever they are read from (review of cd337cf)."""
    from cufep.benchmarks.published import check_settings
    from cufep.config.schema import absolute_input_paths

    entry = benchmark_entry(name, protocol)

    if protocol == "abfe":
        from cufep.benchmarks.runner import benchmark_config
        from cufep.config.schema import Config

        data = merged(benchmark_config(name, tier, out_dir).model_dump(mode="json"), settings)
        data = absolute_input_paths(data, input_paths(protocol), Path.cwd())
        config = Config.model_validate(data)
        if "states" in entry:
            check_settings(entry, config, protocol)
        return data
    from cufep.benchmarks.relative import benchmark_rbfe_data, validate_benchmark_rbfe

    base = benchmark_rbfe_data(name, tier, out_dir)
    data = merged(base, settings)
    data = absolute_input_paths(data, input_paths(protocol), Path.cwd())
    config = validate_benchmark_rbfe(data, tier)
    if "states" in entry:
        check_settings(entry, config, protocol)
    if entry.get("rbfe_edges") and data["network"]["edges"] != base["network"]["edges"]:
        raise BenchmarkFilesError(f"{name}: network.edges is fixed by the published benchmark map")
    data["lambda_schedule"]["adaptive"].setdefault("initial_windows", config.lambda_schedule.adaptive.initial_windows)
    data["lambda_schedule"]["adaptive"].setdefault("bar_window_ps", config.lambda_schedule.adaptive.bar_window_ps)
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
    """Write the configuration files of the set into ``<out_dir>/configs/`` and return that directory, inside the lock
    of the directory (a run of the set, or a second writer, does not meet half a set): every file first, the index
    last, each published whole (a stop in between leaves no index, and the files are written again). The directory of
    the set is absolute in every file. Refused if the index is there: those files are run as they are."""
    from cufep.run import lock_output_directory

    benchmark_entry(name, protocol)
    out_dir = Path(out_dir).resolve()
    given = _given(protocol, settings_file, settings)  # a settings file is refused before anything is made
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_output_directory(out_dir)
    try:
        return _write_files(name, protocol, tier, out_dir, settings_file, given, log)
    finally:
        lock.close()


def _given(protocol: str, settings_file, settings) -> dict:
    """The settings put on top of the set's example: those of the settings file, a relative input path in it read
    against the directory of that file (as a configuration file's own; review of cd337cf: a schedule directory beside
    the settings file was looked for beside the files written from it), with ``settings`` (of the command) on top."""
    from cufep.config.schema import absolute_input_paths

    from_file = {}
    if settings_file:
        from_file = absolute_input_paths(read_settings_file(settings_file), input_paths(protocol),
                                         Path(settings_file).resolve().parent)
    return merged(from_file, settings or {})


def _write_files(name: str, protocol: str, tier: str, out_dir: Path, settings_file, given: dict, log) -> Path:
    from cufep.files import publish_text
    from cufep.workflow import refuse_links_on_the_way

    folder = config_dir(out_dir)
    # (no file of the set written through a link: review of 97b74b9, configs/ a link had the settings where it led
    # replaced)
    refuse_links_on_the_way(Path(out_dir), [folder])
    if (folder / INDEX).exists():
        raise BenchmarkFilesError(
            f"{folder} holds the configuration files of a benchmark already; they are run as they are. To write them "
            "again, move that directory away")
    data = set_configuration(name, protocol, tier, out_dir, given)
    data, compounds, how = compound_configurations(protocol, data, log)
    entry = benchmark_entry(name, protocol)
    folder.mkdir(parents=True, exist_ok=True)
    publish_text(folder / SET_FILE, _dump(data))
    for compound, values in compounds:
        publish_text(folder / f"{compound}.yaml", _dump(values))
    index = {"benchmark": name, "protocol": protocol, "tier": tier, "directory": str(out_dir),
             "settings_file": None if settings_file is None else str(settings_file), "settings": given,
             "compounds_from": how, "set": SET_FILE,
             "compounds": [{"name": compound, "file": f"{compound}.yaml"} for compound, _values in compounds]}
    if "states" in entry:
        from cufep.benchmarks.published import fingerprints

        index["input_sha256"] = fingerprints(entry)
    publish_text(folder / INDEX, _dump(index))
    return folder


def read_index(out_dir) -> dict:
    path = config_dir(out_dir) / INDEX
    if not path.exists():
        raise BenchmarkFilesError(f"{path} is not there: write the configuration files first (cufep benchmark "
                                  "configs)")
    return yaml.safe_load(path.read_text())


# ------------------------------------------------------------------------------------------- the files of a set
#: what a compound's file may set otherwise than the file of the set: which compound it is
SELECTION = {"abfe": (("system", "ligand_names"),), "rbfe": (("system", "ligand_names"), ("network", "edges"))}


def _compounds_of_the_set(protocol: str, whole) -> list[str]:
    if protocol == "abfe":
        from cufep.workflow import ligands_of_run

        return [lig.name for lig in ligands_of_run(whole)]
    from cufep.rbfe.prep import edge_name

    return [edge_name(*e) for e in (whole.network.edges or [])]


def load_files(out_dir, index: dict, *, selected=None) -> tuple[object, list[tuple[str, object]], dict[str, str]]:
    """(the configuration of the set, (name, configuration) of every compound whose file can be read, the reason for
    every compound whose file cannot), read as ``cufep run`` or ``cufep rbfe run`` reads a file. Refused before
    anything runs where the files are not those of one set (reviews of 4b40bcb and be20e03): the compounds of the
    index are not those of the set (missing, extra, twice); a file sets anything but which compound it is otherwise
    than the file of the set (another force field, production, number of repeats, directory ...), or names another
    compound than its own. A file that cannot be read is that compound's failure alone."""
    from cufep.benchmarks.published import validate_selection
    from cufep.rbfe.prep import edge_name

    out_dir = Path(out_dir).resolve()
    folder = config_dir(out_dir)
    protocol = index["protocol"]
    load = _loader(protocol)
    whole = load(folder / index["set"])
    validate_selection(index, whole)
    if Path(whole.output.dir).resolve() != out_dir:
        raise BenchmarkFilesError(f"{folder / index['set']}: output.dir is {whole.output.dir}, not the directory of "
                                  f"the set {out_dir}; nothing was run")
    listed = [entry["name"] for entry in index["compounds"]]
    expected = _compounds_of_the_set(protocol, whole)
    twice = sorted({n for n in listed if listed.count(n) > 1})
    missing = [n for n in expected if n not in listed]
    extra = [n for n in listed if n not in expected]
    if twice or missing or extra:
        raise BenchmarkFilesError(
            f"the index {folder / INDEX} does not list the compounds of the set {folder / index['set']}; nothing was "
            "run:" + (f" missing {', '.join(missing)};" if missing else "") + (f" not of the set {', '.join(extra)};"
                                                                               if extra else "")
            + (f" listed twice {', '.join(twice)}" if twice else ""))
    reference = _flat(whole.model_dump(mode="json"))
    selection = {".".join(key) for key in SELECTION[protocol]}
    problems, compounds, unreadable = [], [], {}
    for entry in index["compounds"]:
        if selected is not None and entry["name"] not in selected:
            continue
        try:
            cfg = load(folder / entry["file"])
        except Exception as exc:  # noqa: BLE001  that compound fails, the others run
            unreadable[entry["name"]] = f"{entry['file']} cannot be read: {type(exc).__name__}: {exc}"
            continue
        compounds.append((entry["name"], cfg))
        mine = _flat(cfg.model_dump(mode="json"))
        differ = sorted(k for k in set(reference) | set(mine) if k not in selection and reference.get(k) != mine.get(k))
        if differ:
            problems.append(f"{entry['file']} differs from the set in " + ", ".join(
                f"{k} ({mine.get(k)!r}, the set {reference.get(k)!r})" for k in differ))
        named = (list(cfg.system.ligand_names or []) if protocol == "abfe"
                 else [edge_name(*e) for e in (cfg.network.edges or [])])
        if named != [entry["name"]]:
            problems.append(f"{entry['file']}: it runs {named}, not {entry['name']}")
        elif protocol == "rbfe" and sorted(cfg.system.ligand_names or []) != sorted(cfg.network.edges[0]):
            # review of 36d0dcc: [A, C] for the edge A~B passed and failed later, after the set's records
            problems.append(f"{entry['file']}: system.ligand_names is {list(cfg.system.ligand_names or [])}, not the "
                            f"two ends of its edge {list(cfg.network.edges[0])}")
    if problems:
        raise BenchmarkFilesError(f"the configuration files in {folder} are not those of one set; nothing was run: "
                                  + "; ".join(problems))
    return whole, compounds, unreadable


def _loader(protocol: str):
    if protocol == "abfe":
        from cufep.config.schema import load_config

        return load_config
    from cufep.rbfe.config import load_rbfe_config

    return load_rbfe_config


# ------------------------------------------------------------------------------------------- preparing ahead
def _membrane_charges(cfg, ligands):
    """The worker cannot validate a membrane's sites. Pass pending charges to its run."""
    from cufep.prep.ligand import DeferredChargeCache, assign_partial_charges

    cache = Path(cfg.output.dir) / "cache"
    charged = any(lig.formal_charge for lig in ligands)
    if charged:
        cache = DeferredChargeCache(cache)
    for lig in ligands:
        assign_partial_charges(lig, cfg.forcefield.ligand_charges, cache_dir=cache)
    return cache if charged else "charges"


def prefetch(protocol: str, data: dict, log):
    """Prepare a compound on the processor, in the worker process of the set, while the compound before it runs:
    ``data`` is its configuration with the ``auto`` settings resolved by the process of the set (no GPU is looked at
    here). A compound in water is prepared completely, as its run prepares it (its run then finds it prepared); of a
    compound in a bilayer only the charges are made, since building the bilayer relaxes it with ``Modeller.addMembrane``
    on the GPU, which its run does at its turn. Returns the status or the pending charge cache."""

    if protocol == "abfe":
        from cufep.config.schema import Config
        from cufep.run import plan
        from cufep.workflow import ligand_directories, prepare_ligand

        cfg = Config.model_validate(data)                 # the configuration its run gets, resolved
        _same, _report, protein, ligands = plan(cfg, log)  # the protein (and nothing else) is made here
        if cfg.membrane.enabled:
            return _membrane_charges(cfg, ligands)
        dirs = ligand_directories(cfg.output.dir, [lig.name for lig in ligands])
        for lig in ligands:
            prepare_ligand(cfg, lig, protein, dirs[lig.name], False, cfg.solvation.box_shape, log)
        return "prepared"
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.prep import edge_name, prepare_edge
    from cufep.rbfe.run import ligands_of
    from cufep.run import prepare_protein_and_settings

    rcfg = RbfeConfig.model_validate(data)
    ligands = ligands_of(rcfg)
    by_name = {lig.name: lig for lig in ligands}
    out_dir = Path(rcfg.output.dir)
    if rcfg.membrane.enabled:
        return _membrane_charges(rcfg, ligands)
    _same, _report, protein = prepare_protein_and_settings(rcfg, rcfg.system.protein, log)   # the protein only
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
        from cufep.prep.ligand import DeferredChargeCache

        done = function(protocol, data, log)
        payload = {"charge_cache": done, "done": "charges"} if isinstance(done, DeferredChargeCache) else {"done": done}
        conn.send({**payload, "seconds": time.time() - t0})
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
        self.proc = self.conn = self.name = None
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
    """The configuration of the set with its ``auto`` settings resolved once, by the process of the set (the GPUs it
    finds, the box ...), and what a run records of it (report, protein, ligands)."""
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


def for_compound(protocol: str, resolved, cfg):
    """The one configuration of a compound for its preparation ahead and for its run: that of the set as the process
    of the set resolved it (its GPUs), with which compound it is from the compound's file (the rest of the file is the
    set's: :func:`load_files`)."""
    data = resolved.model_dump(mode="json")
    for section, key in SELECTION[protocol]:
        data[section][key] = getattr(getattr(cfg, section), key)
        if key == "edges":
            data[section][key] = [list(e) for e in data[section][key]]
    return type(resolved).model_validate(data)


def _check_and_record(index: dict, resolved, report, protein, ligands, out_dir: Path, chosen: list[str], log,
                      unreadable: list[str] = ()) -> None:
    """The checks a run makes before it writes, for every compound of the set that runs (``chosen``: those whose
    files can be read; and, of a relative set, for the whole network whose results are put together, the compounds
    whose files cannot be read, ``unreadable``, as left out: review of 5c7d93b, a link in one of them stopped the
    set); then the records of the set."""
    from cufep.files import publish_text
    from cufep.workflow import units_not_run

    if index["protocol"] == "abfe":
        from cufep.run import check_before_writing, select_jobs, write_run_record

        # (no compound to run is none, not every compound: select_jobs takes no selection for all)
        selected = select_jobs([lig.name for lig in ligands], resolved.sampling.repeats, chosen) if chosen else []
        check_before_writing(resolved, ligands, selected, out_dir, False, log)
        write_run_record(out_dir, resolved, report, protein, log)
        return
    from cufep.benchmarks.relative import experiment
    from cufep.rbfe.prep import edge_name
    from cufep.rbfe.run import check_before_writing, write_run_files

    edges = [tuple(e) for e in resolved.network.edges]
    selected = [e for e in edges if edge_name(*e) in chosen]
    left_out = {**units_not_run(out_dir), **{name: "its file could not be read" for name in unreadable}}
    check_before_writing(resolved, out_dir, ligands, edges, selected, None, False, log, left_out=left_out)
    write_run_files(out_dir, resolved, [lig.name for lig in ligands], edges, index["compounds_from"],
                    experiment(index["benchmark"]))
    publish_text(out_dir / "auto_report.md", report.to_markdown())
    protein.write_pdb(out_dir / "protein_prepared.pdb")


def prepared_already(protocol: str, cfg, ligands, out_dir: Path) -> bool:
    """Whether the compound of ``cfg`` has prepared systems its run will use as they are (what its run checks before it
    prepares anything): then nothing of it is prepared ahead, not even the charges (review of be20e03)."""
    by_name = {lig.name: lig for lig in ligands}
    if protocol == "abfe":
        from cufep.workflow import check_prepared, ligand_directories

        (name,) = cfg.system.ligand_names
        directory = ligand_directories(out_dir, [name])[name]
        return check_prepared(cfg, by_name[name], directory, bool(cfg.membrane.enabled), cfg.solvation.box_shape,
                              lambda _line: None) is not None
    from cufep.rbfe.prep import edge_name, prepared_edge

    ((a, b),) = cfg.network.edges
    return prepared_edge(cfg, by_name[a], by_name[b], out_dir / "edges" / edge_name(a, b),
                         cfg.solvation.box_shape) is not None


def _run_compound(protocol: str, name: str, cfg, out_dir: Path, experiment_values, log, planned=None) -> list[str]:
    """The run of one compound, as `cufep run` or `cufep rbfe run` of its file runs it, inside the lock the process
    of the set holds, with the configuration, the protein and the ligands the process of the set made (``planned``);
    what failed."""
    if protocol == "abfe":
        from cufep import run as driver

        summary = driver._run(cfg, out_dir, False, log, part_of_set=name, planned=planned)
        finish = lambda: driver.failed_legs(summary)                   # noqa: E731
    else:
        from cufep.rbfe.run import _run

        summary = _run(cfg, out_dir, False, log, experiment=experiment_values, part_of_set=name, planned=planned)
        finish = lambda: list(summary.get("failed_in_this_run") or [])  # noqa: E731
    try:
        return finish()
    except BaseException as exc:
        # the run ended (its legs settled, its legs not run kept out): what raises now, an interruption among it, is
        # no run that did not end (an independent review of d9d4dc2: such a compound was recorded as not run)
        exc.run_ended = True
        raise


#: what runs a compound on the GPUs (tests put a stand-in here)
RUN_COMPOUND = _run_compound

#: why a compound is in the record of the units not run while its run in the set has not ended (written ahead of its
#: run, and taken out as it ends): what a set stopped in between leaves (an independent review of 7963da0)
STOPPED_IN_ITS_RUN = "its run in the set began and did not end (the set was stopped)"


def check_parallel_edges(protocol: str, parallel_edges: bool) -> None:
    if parallel_edges and protocol != "rbfe":
        raise BenchmarkFilesError("--parallel-edges requires --protocol rbfe")


def run_benchmark(name: str, protocol: str, tier: str, out_dir, settings_file=None, settings: dict | None = None,
                  only=None, log=None, *, parallel_edges: bool = False) -> tuple[object, list[str], str]:
    """`cufep benchmark run`: inside one lock of the directory of the set, the configuration files written if the
    directory has none (or the index there checked against ``name``, ``protocol`` and ``tier``), run, the results of the
    set put together and the report written from them (review of be20e03: the files were written before the lock and
    the report after it).
    Returns (the summary of the set, what failed, the report)."""
    from cufep.run import _Log, lock_output_directory

    check_parallel_edges(protocol, parallel_edges)
    benchmark_entry(name, protocol)
    out_dir = Path(out_dir).resolve()
    given = _given(protocol, settings_file, settings)  # a settings file is refused before anything is made
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_output_directory(out_dir)
    try:
        if not (config_dir(out_dir) / INDEX).exists():
            _write_files(name, protocol, tier, out_dir, settings_file, given, log)
        elif given:
            # the same command again continues the set (review of cd337cf); other settings are refused with what
            # differs: the files are run as they were written
            differ = settings_differences(read_index(out_dir).get("settings") or {}, given)
            if differ:
                raise BenchmarkFilesError(
                    f"{config_dir(out_dir)} holds the configuration files of this benchmark, written with other "
                    f"settings; they are run as they are: {'; '.join(differ)}")
        index = read_index(out_dir)
        given = {"benchmark": name, "protocol": protocol, "tier": tier}
        wrong = [f"{key} {value} (the files: {index[key]})" for key, value in given.items() if value != index[key]]
        if wrong:
            raise BenchmarkFilesError(f"{config_dir(out_dir)} holds the configuration files of another set: "
                                      + ", ".join(wrong))
        options = {"parallel_edges": True} if parallel_edges else {}
        summary, failed = _run_files(out_dir, index, only, log or _Log(out_dir / "cufep.log"), **options)
        if protocol == "rbfe":
            from cufep.benchmarks.relative import report
        else:
            from cufep.benchmarks.runner import report
        return summary, failed, report(name, out_dir)
    finally:
        lock.close()


def run_files(out_dir, only=None, log=None) -> tuple[object, list[str]]:
    """Run the configuration files of the set in ``out_dir`` (``only``: these compounds) inside the lock of the
    directory; returns (the summary of the set, what failed)."""
    from cufep.run import _Log, lock_output_directory

    out_dir = Path(out_dir).resolve()
    lock = lock_output_directory(out_dir)
    try:
        return _run_files(out_dir, read_index(out_dir), only, log or _Log(out_dir / "cufep.log"))
    finally:
        lock.close()


def _run_files(out_dir: Path, index: dict, only, log, *, parallel_edges=False) -> tuple[object, list[str]]:
    """The run of a set inside its lock: the files read and checked, the auto settings resolved once, the checks a run
    makes before it writes made for every compound, the records of the set written; then the compounds in the order of
    the set, each prepared ahead by the worker process while the one before it runs (nothing of one that is prepared
    already), run with the one configuration both stages get; then the results and the timing of the set."""
    from cufep.workflow import (
        NotRunRecord,
        RootRecordError,
        SetPlan,
        as_diagnostic,
        never_raising,
        record_units_not_run,
        refuse_links_on_the_way,
    )

    log = never_raising(log)              # (no decision depends on a line of the log)
    # (the files of the set read from its own configs/, never through a link: review of 97b74b9)
    refuse_links_on_the_way(out_dir, [config_dir(out_dir)])
    protocol = index["protocol"]
    listed = [entry["name"] for entry in index["compounds"]]
    unknown = sorted(set(only or []) - set(listed))
    if unknown:
        raise BenchmarkFilesError(f"not compounds of the benchmark in {config_dir(out_dir)}: {', '.join(unknown)}")
    chosen = [n for n in listed if not only or n in only]
    if parallel_edges and only:
        whole, compounds, unreadable = load_files(out_dir, index, selected=set(chosen))
    else:
        whole, compounds, unreadable = load_files(out_dir, index)
    if parallel_edges:
        from cufep.benchmarks.relative import experiment
        from cufep.rbfe.run import _run

        # load_files established that each file differs from the set only by the selection.
        # Do not silently run a missing or unreadable edge from the set's configuration.
        if unreadable:
            raise BenchmarkFilesError("; ".join(unreadable.values()))
        # The network driver checks both selected legs and results it combines, records interruptions,
        # and resumes samples. The caller holds the lock through the benchmark report.
        summary = _run(whole, out_dir, False, log, only_edges=chosen if only else None,
                       experiment=experiment(index["benchmark"]))
        return summary, summary["failed_in_this_run"]
    t0 = time.time()
    resolved, report, protein, ligands = _resolved(protocol, whole, out_dir, log)
    # the checks before anything is written, of the compounds that are to run: one whose file cannot be read does not
    # run, and is kept not run below (review of 5c7d93b: a link in such a compound stopped every other)
    files = dict(compounds)
    _check_and_record(index, resolved, report, protein, ligands, out_dir, [n for n in chosen if n in files], log,
                      unreadable=[n for n in chosen if n not in files])
    # the record of the units not run as the set finds it, before it writes in it: the compounds left out before. The
    # run of a compound takes only these out of it leg by leg (cufep.workflow.SetPlan; review of a75d8a3: one the set
    # wrote there ahead of its run was taken for one, and the other repeats of a compound that ran in full were kept
    # out), and one of them whose run does not end keeps its reason
    # (kept in memory from here on, under the lock of the set, and never read again to decide what is written:
    # cufep.workflow.NotRunRecord; review of 098f16a)
    record = NotRunRecord.read(out_dir)
    left_out = dict(record.units)
    # the compounds chosen whose files cannot be read are kept not run first, as soon as the checks have passed, before
    # anything else of the set is looked at, prepared or run (reviews of a75d8a3 and f73730c: a set stopped before it
    # came to them, or as it looked whether the first was prepared, left their earlier results to be combined)
    record_units_not_run(out_dir, [], {n: unreadable[n] for n in chosen if n not in files and n in unreadable}, log,
                         record=record)
    experiment_values = None
    if protocol == "rbfe":
        from cufep.benchmarks.relative import experiment

        experiment_values = experiment(index["benchmark"])
    config = {n: for_compound(protocol, resolved, files[n]) for n in chosen if n in files}
    ahead_needed = {n: n in config and not prepared_already(protocol, config[n], ligands, out_dir) for n in chosen}
    ahead = _Ahead(protocol, out_dir / "cufep.log")
    failed: list[str] = []
    not_run: dict[str, str] = {}                     # compounds of this run that did not run, and why
    ran: list[str] = []                              # compounds whose run ended
    timings: list[dict] = []

    def keep(ran_now: list[str], kept: dict[str, str], legs: dict | None = None) -> None:
        # the record of the units not run as the run of a compound leaves it (the compound taken out where its run
        # ended, what is to be kept not run kept), at once under the lock of the set; an interruption as it is written
        # writes it all the same before it goes on: one rule for a run that returned, an error and an interruption
        # (an independent review of 7963da0; review of f73730c: an interruption as the record was read after an error
        # raised once the run had ended left the compound out); the one rule of a run of its own too
        # (with the legs a stopped run of a compound did not settle, where it handed them over: review of 8913d6d)
        try:
            record_units_not_run(out_dir, ran_now, kept, log, record=record, legs=legs)
        except BaseException:
            record_units_not_run(out_dir, ran_now, kept, log, record=record, legs=legs)
            raise

    try:
        for k, name in enumerate(chosen):
            row = {"compound": name, "prepared_ahead": None, "prepared_ahead_seconds": None, "error": None,
                   "run_seconds": None, "run": None}
            timings.append(row)
            message = {"done": "prepared already"} if name in config else {"error": unreadable.get(name)}
            if name in config and name not in left_out:
                # the compound is written in the record of the units not run ahead of its preparation and its run, and
                # taken out of it as its run ends: a set stopped anywhere in between (a kill, a timeout, the machine,
                # the start of its preparation that fails) leaves it not run, whatever its directory holds (an
                # independent review of 7963da0; review of a75d8a3: written after its preparation, it was combined
                # from its earlier result where the set stopped as it was prepared). One left out before keeps its
                # reason; a compound the worker only began to prepare ahead is not written (its own turn does)
                record_units_not_run(out_dir, [], {name: STOPPED_IN_ITS_RUN}, log, record=record)
            if ahead_needed[name]:
                if ahead.name != name:                 # not started while the one before ran
                    ahead.start(name, config[name].model_dump(mode="json"))
                message, row["prepared_ahead_seconds"] = ahead.wait()
            row["prepared_ahead"], row["error"] = message.get("done"), message.get("error")
            log(f"benchmark {index['benchmark']}: {name} ({k + 1} of {len(chosen)}): "
                + (f"FAILED: {row['error']}; the next goes on" if row["error"] else f"{row['prepared_ahead']}"))
            if row["error"]:
                reason = row["error"] if name not in config else f"the preparation failed: {row['error']}"
                failed.append(f"{name}: {reason}")
                not_run[name] = reason
                # kept at once, with those of the runs before, under the lock of the set, before anything else of the
                # set starts: an interruption, or the preparation of the next that fails, does not lose it (reviews of
                # d32b816 and 3a6c3ed)
                record_units_not_run(out_dir, [], {name: reason}, log, record=record)
            following = next((n for n in chosen[k + 1:] if ahead_needed[n]), None)
            if following is not None and ahead.name is None:   # prepared while this one runs
                try:
                    ahead.start(following, config[following].model_dump(mode="json"))
                except BaseException as exc:
                    # the start of its preparation failed, and the set stops: what it began to write in its directory
                    # is not combined with its earlier legs; it is kept not run first (review of a75d8a3)
                    record_units_not_run(out_dir, [], {following: left_out.get(following) or
                                                       f"the start of its preparation ahead failed "
                                                       f"({type(exc).__name__}: {exc})"[:300]}, log, record=record)
                    raise
            if row["error"]:
                continue
            stale = out_dir / "timing" / f"{name}.json"

            def timing_here(stale=stale) -> Path:
                # (nothing of the timing is removed, read or written through a link: review of 5c7d93b, a link of
                # timing/ had a file where it led removed)
                refuse_links_on_the_way(out_dir, [stale.parent], inside=False)
                return stale

            # the timing of an earlier run is not this run's (a diagnostic: what fails of it fails nothing; review of
            # 499b243: a failed read of it stopped the set)
            as_diagnostic(lambda: timing_here().unlink(missing_ok=True), f"the timing of {name}", log)
            # (with the record of the units not run as the set found it: cufep.workflow.SetPlan)
            planned = SetPlan((config[name], report, protein, [lig for lig in ligands if lig.name == name])
                              if protocol == "abfe" else (config[name], report, protein), left_out)
            t_run = time.time()

            def settled(exc, name=name) -> bool:
                # whether the run of the compound ended for the set: it returned (run_ended: an error after it), or its
                # jobs ended with what it did not run of a compound left out before kept out leg by leg, and no unit of
                # it is to be kept not run (an independent review of 7963da0: an error raised after the run ended
                # recorded it as not run)
                kept = getattr(exc, "kept_not_run", None) or {}
                return bool(getattr(exc, "run_ended", False)) or (
                    bool(getattr(exc, "jobs_ended", False)) and name not in kept
                    and (bool(getattr(exc, "kept_out", False)) or name not in left_out))

            returned = False
            try:
                from cufep.prep.ligand import prefetched

                with prefetched(message.get("charge_cache")):
                    failed += RUN_COMPOUND(protocol, name, config[name], out_dir, experiment_values, log,
                                           planned=planned)
                returned = True
            except RootRecordError:
                # the record at the root of the directory stops the set: no other compound runs and nothing of the set
                # is combined or written; the compound stays in the record of the units not run, where it was written
                # ahead of its run (review of a75d8a3: the set went on to the next and wrote its summary)
                raise
            except Exception as exc:  # noqa: BLE001  one compound does not stop the others
                failed.append(f"{name}: {type(exc).__name__}: {exc}")
                # the legs of its run that did not end well, as the run settled them before it raised: the combination
                # of the set leaves them out whatever their directories hold (review of 499b243)
                failed += list(getattr(exc, "failed_legs", None) or [])
                # a run that raised before its jobs ended did not run: what its directory holds is not of this run
                # (review of cba59d4); one that raised after them ran, and its legs are combined as they are (the run
                # marks such an error: jobs_ended; review of 180eaec and an independent review of 4bdb3df); a unit
                # whose legs its run could not all look at, or whose failure no record could hold, stays not run
                # (reviews of 537b7a5 and 7d6831a); kept at once, under the lock of the set (review of d32b816)
                kept = dict(getattr(exc, "kept_not_run", None) or {})
                ended = settled(exc)
                if not ended:
                    kept.setdefault(name, left_out.get(name) or
                                    f"its run ended with {type(exc).__name__}: {str(exc)[:300]}")
                not_run.update(kept)
                keep([name] if ended else [], kept, getattr(exc, "kept_legs", None))
                if ended:
                    ran.append(name)
                log(f"benchmark {index['benchmark']}: {name} FAILED: {type(exc).__name__}: {exc}")
            except BaseException as exc:
                # an interruption: what its run handed over to be kept not run, and the compound itself where its run
                # did not end, is kept before it goes on; one whose run ended is taken out (reviews of d32b816 and
                # 3a6c3ed, independent reviews of d9d4dc2 and 7963da0)
                kept = dict(getattr(exc, "kept_not_run", None) or {})
                ended = settled(exc)
                if not ended:
                    kept.setdefault(name, left_out.get(name) or
                                    f"its run was interrupted ({type(exc).__name__}) before it ended")
                keep([name] if ended else [], kept, getattr(exc, "kept_legs", None))
                raise
            if returned:
                # a compound leaves the record of the units not run only where its run ended, its legs not run kept
                # out leg by leg (review of 7d6831a); at once, under the lock of the set (review of 3a6c3ed); the set
                # knows it returned (an independent review of d9d4dc2)
                ran.append(name)
                keep([name], {})
            row["run_seconds"] = time.time() - t_run
            row["run"] = as_diagnostic(lambda here=timing_here: json.loads(here().read_text())
                                       if here().exists() else None,
                                       f"the timing of {name}", log)
    finally:
        ahead.stop()
    summary = combine_set(out_dir, index, failed, not_run, ran=ran, record=record)
    as_diagnostic(lambda: write_set_timing(out_dir, t0, timings), "the timing of the set", log)
    return summary, failed


def write_set_timing(out_dir: Path, t0: float, timings: list[dict]) -> None:
    """``timing.json`` of the set, of this run alone: its wall time from the first preparation to the last result,
    and of every compound the time it was prepared ahead (on the processor, while the compound before it ran), the
    time of its run and the timing of its run (that of `cufep run`; none where it did not run)."""
    from cufep.files import publish_text

    publish_text(out_dir / "timing.json", json.dumps(
        {"kind": "benchmark set", "wall_seconds": time.time() - t0,
         "prepared_ahead_seconds": sum(t["prepared_ahead_seconds"] or 0.0 for t in timings),
         "runs_seconds": sum(t["run_seconds"] or 0.0 for t in timings), "compounds": timings}, indent=1))


def combine_set(out_dir, index: dict, failed: list[str], not_run: dict[str, str] | None = None, ran=None,
                record=None):
    """The results of the set from the results its compounds have, written as a run of the whole set writes them.
    A ligand of this run that did not run (its file could not be read, its preparation failed: ``not_run``) or has no
    directory is a row with the reason and without a binding free energy: a result its directory holds from an earlier
    run is of conditions this run did not check, and the statistics of the set are of this run's conditions (review of
    36d0dcc). So is a compound that a run before did not run and this run did not run either (``ran``: the compounds
    of this run): the record of the directory carries it until a run runs it (:func:`cufep.workflow.units_not_run`;
    reviews of 498d0eb and d78e2a8: a run of other compounds gave its earlier result again)."""
    from cufep.workflow import record_units_not_run

    out_dir = Path(out_dir)
    not_run = record_units_not_run(out_dir, ran or [], not_run, record=record)
    if index["protocol"] == "abfe":
        from cufep.config.schema import load_config
        from cufep.run import write_summary
        from cufep.workflow import (
            combine_ligand,
            failed_in_this_run,
            is_there,
            legs_with_a_result,
            ligand_directories,
            ligands_of_run,
            unit_directory_problem,
        )

        cfg = load_config(config_dir(out_dir) / index["set"])
        cfg.output.dir = out_dir
        ligands = ligands_of_run(cfg)
        names = [lig.name for lig in ligands]
        dirs = ligand_directories(out_dir, names)
        repeats = cfg.sampling.repeats
        summary = []
        for n in names:
            reasons = [f for f in failed if f.startswith(f"{n}:")]
            # a ligand whose directory is a link (or no directory, or cannot be looked at) is neither combined nor
            # written to, and its legs are not looked at: what it holds is not its own (review of 5c7d93b: the result of
            # the set wrote where it led, or showed the dG of the ligand it led to)
            problem = unit_directory_problem(out_dir, dirs[n], repeats)
            if n in not_run:
                earlier = "; its directory holds an earlier result, not used here" if is_there(dirs[n]) else ""
                s = {"ligand": n, "n_repeats": 0, "warnings": [],
                     "failed_legs": [f"not run in this run: {not_run[n]}{earlier}"]}
            elif problem is not None:
                s = {"ligand": n, "n_repeats": 0, "warnings": [], "failed_legs": [*reasons, problem],
                     "not_combined": problem}
            elif is_there(dirs[n]):                     # (looked at as every record: review of 499b243)
                # the legs that failed in this run are failed whatever their directories hold (review of 7703a82)
                s = combine_ligand(dirs[n], n, repeats, cfg, failed_now=failed_in_this_run(failed, n))
            else:
                s = {"ligand": n, "n_repeats": 0, "warnings": [],
                     "failed_legs": reasons or ["no directory: the ligand was not run"]}
            s["failed_in_this_run"] = reasons
            # (the legs that confine the receptor too, where a repeat has them: cufep.receptor_cycle)
            s["selected_legs"] = [] if problem is not None else sorted(
                [r, leg] for r in range(repeats) for leg in legs_with_a_result(dirs[n], r))
            s["n_repeats_planned"] = repeats
            summary.append(s)
        write_summary(out_dir, summary, ligands)
        return summary
    from cufep.rbfe.run import analyse_directory, write_results

    summary = analyse_directory(out_dir, failed, not_run)
    summary["failed_in_this_run"] = list(failed)
    write_results(out_dir, summary)
    return summary
