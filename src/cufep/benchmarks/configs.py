"""A benchmark set as configuration files, run one compound after another.

Every compound of the set (an absolute benchmark: a ligand; a relative benchmark: an edge of its network) gets a
configuration file of its own, an ordinary configuration of ``cufep run`` or ``cufep rbfe run``: the inputs of the set,
that ligand (``system.ligand_names``) or that edge (``network.edges`` and its two ligands), the output directory of
the set, and the settings of the set's example with the settings of a settings file on top (``--settings``: what a
benchmark is run with, e.g. ``forcefield: {ligand: gaff-2.11}``). The files are written first (``cufep benchmark
configs``), so that they can be read before anything runs, and are run as they are.

``cufep benchmark run`` runs them in the order of the set, one at a time, each from its preparation to its results
as a run of that compound alone (owner, 2026-12-08: a compound of a set runs as it runs alone). All write into the
directory of the set: a ligand into ``<dir>/<ligand>/``, an edge into ``<dir>/edges/<edge>/``. Then the results of the
set are put together from the results of its compounds (``summary.json``; of a relative set also ``network.json``)
and the report is written.
"""
from __future__ import annotations

import copy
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

        names = [lig.name for lig in ligands_of_run(Config.model_validate(data))]
        out = []
        for ligand in names:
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


def write_files(name: str, protocol: str, tier: str, out_dir, settings_file=None, settings: dict | None = None,
                log=None) -> Path:
    """Write the configuration files of the set into ``<out_dir>/configs/`` and return that directory. Refused if it
    holds the files of a benchmark already: those are run as they are."""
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

    def dump(path: Path, values: dict) -> None:
        path.write_text(yaml.safe_dump(values, sort_keys=False, default_flow_style=False))

    dump(folder / SET_FILE, data)
    for compound, values in compounds:
        dump(folder / f"{compound}.yaml", values)
    index = {"benchmark": name, "protocol": protocol, "tier": tier,
             "settings_file": None if settings_file is None else str(settings_file), "settings": given,
             "compounds_from": how, "set": SET_FILE,
             "compounds": [{"name": compound, "file": f"{compound}.yaml"} for compound, _values in compounds]}
    dump(folder / INDEX, index)
    return folder


def read_index(out_dir) -> dict:
    path = config_dir(out_dir) / INDEX
    if not path.exists():
        raise BenchmarkFilesError(f"{path} is not there: write the configuration files first (cufep benchmark "
                                  "configs)")
    return yaml.safe_load(path.read_text())


def run_files(out_dir, only=None, log=print) -> tuple[object, list[str]]:
    """Run the configuration files of the set in ``out_dir`` one after another (``only``: these compounds), then put
    the results of the set together. Returns (the summary of the set, what failed). A compound that fails or is
    refused does not stop the others."""
    index = read_index(out_dir)
    folder = config_dir(out_dir)
    compounds = index["compounds"]
    unknown = sorted(set(only or []) - {c["name"] for c in compounds})
    if unknown:
        raise BenchmarkFilesError(f"not compounds of the benchmark in {folder}: {', '.join(unknown)}")
    chosen = [c for c in compounds if not only or c["name"] in only]
    failed: list[str] = []
    for k, compound in enumerate(chosen, 1):
        path = folder / compound["file"]
        log(f"benchmark {index['benchmark']}: {compound['name']} ({k} of {len(chosen)}), {path}")
        try:
            failed += _run_one(index, path)
        except Exception as exc:  # noqa: BLE001  one compound does not stop the others
            failed.append(f"{compound['name']}: {type(exc).__name__}: {exc}")
            log(f"benchmark {index['benchmark']}: {compound['name']} FAILED: {type(exc).__name__}: {exc}")
    return combine_set(out_dir, index, failed), failed


def _run_one(index: dict, path: Path) -> list[str]:
    if index["protocol"] == "abfe":
        from cufep import run as driver
        from cufep.config.schema import load_config

        return driver.failed_legs(driver.run(load_config(path)))
    from cufep.benchmarks.relative import experiment
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.run import run_rbfe

    summary = run_rbfe(load_rbfe_config(path), experiment=experiment(index["benchmark"]))
    return list(summary.get("failed_in_this_run") or [])


def _set_record(out_dir: Path, set_data: dict) -> dict:
    """The record of the configuration of the set: that of the last compound that ran (its ``auto`` settings
    resolved), for all compounds of the set; the set's own where no compound ran."""
    path = Path(out_dir) / "resolved_config.yaml"
    record = yaml.safe_load(path.read_text()) if path.exists() else None
    if not isinstance(record, dict):
        return copy.deepcopy(set_data)
    record = copy.deepcopy(record)
    record["system"]["ligand_names"] = set_data["system"].get("ligand_names")
    if "network" in set_data:
        record["network"]["edges"] = set_data["network"]["edges"]
    return record


def combine_set(out_dir, index: dict, failed: list[str]):
    """The results of the set from the results its compounds have, written as a run of the whole set writes them."""
    from cufep.files import publish_text

    out_dir = Path(out_dir)
    set_data = yaml.safe_load((config_dir(out_dir) / index["set"]).read_text())
    record = _set_record(out_dir, set_data)
    publish_text(out_dir / "resolved_config.yaml", yaml.safe_dump(record, sort_keys=False))
    if index["protocol"] == "abfe":
        from cufep.config.schema import Config
        from cufep.run import write_summary
        from cufep.workflow import combine_ligand, ligand_directories, ligands_of_run

        cfg = Config.model_validate(record)
        ligands = ligands_of_run(cfg)
        names = [lig.name for lig in ligands]
        dirs = ligand_directories(out_dir, names)
        repeats = cfg.sampling.repeats
        summary = [combine_ligand(dirs[n], n, repeats, cfg) for n in names]
        for s in summary:
            s["failed_in_this_run"] = [f for f in failed if f.startswith(f"{s['ligand']}:")]
            s["selected_legs"] = sorted([r, leg] for r in range(repeats) for leg in ("complex", "solvent"))
            s["n_repeats_planned"] = repeats
        write_summary(out_dir, summary, ligands)
        return summary
    import json

    from cufep.benchmarks.relative import experiment
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.run import analyse_directory, ligands_of, write_results

    rcfg = RbfeConfig.model_validate(record)
    names = [lig.name for lig in ligands_of(rcfg)]
    publish_text(out_dir / "network.json", json.dumps(
        {"ligands": names, "edges": record["network"]["edges"], "edges_from": index["compounds_from"],
         "experiment_kcal_mol": experiment(index["benchmark"])}, indent=1))
    summary = analyse_directory(out_dir)
    summary["failed_in_this_run"] = list(failed)
    write_results(out_dir, summary)
    return summary
