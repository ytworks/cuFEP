"""Run the pre-registered screen and confirmation in docs/plans/2026-12-29-rbfe-grandfep-accuracy.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from rbfe_grand_prepare import ROOT, SETS, digests

from cufep.benchmarks import configs
from cufep.benchmarks.relative import experiment
from cufep.benchmarks.runner import benchmark_entry, data_root
from cufep.files import publish_text
from cufep.jsonio import dumps
from cufep.rbfe.prep import edge_name
from cufep.run import lock_output_directory

SCREEN = ("tyk2", "a2a")
SEEDS = {"screen": 20261118, "confirm": 20261229, "smoke": 20261228}


@dataclass(frozen=True)
class Arm:
    water: str = "gcmc"
    placement: str = "overlap"
    boundary: bool = False
    correction: str = "none"

    @property
    def name(self):
        return f"{self.water}-{self.placement}" + ("-boundary" if self.boundary else "") + f"-{self.correction}"

    def settings(self, stage):
        live = self.correction == "hamiltonian"
        sampling = {"seed": SEEDS[stage], "record_lrc": not live, "rest2": {"boundary_torsions": self.boundary},
                    "gcmc": {"enabled": self.water in ("gcmc", "gcncmc")}}
        if self.water == "gcncmc":
            sampling["gcmc"].update(interval_ps=25.6, attempts=1, batch_size=1, ncmc={"switching_timestep_fs": 1})
        if self.water == "swap":
            sampling["water_swap"] = {"enabled": True, "switching_timestep_fs": 1}
        if stage == "smoke":
            sampling["trajectory_interval_ps"] = 100.0
        return {"sampling": sampling, "lambda_schedule": {"adaptive": {"placement": self.placement}},
                "alchemy": {"ligand_lj_lrc": live},
                "analysis": {"lrc": "reweight" if self.correction == "reweight" else "none"}}


CONTROL = Arm()
FACTORIAL = [Arm(water, placement) for water in ("gcmc", "npt", "swap", "gcncmc")
             for placement in ("overlap", "bar")]
SMOKE = {"a2a": Arm("swap", "bar", True, "reweight"), "tyk2": Arm("gcncmc", "bar", True, "hamiltonian"),
         "hsp90_kung": CONTROL, "brd41_ash106": CONTROL}


def smoke(target):
    out = ROOT / "smoke" / target
    _, failed, _ = configs.run_benchmark(target, "rbfe", "smoke", out, settings=SMOKE[target].settings("smoke"))
    if failed:
        raise RuntimeError(f"{target}: {failed}")
    check_smoke(target)
    print(f"{target}: smoke complete")


def check_smoke(target):
    """Check success, including both actual legs, without using any smoke prediction to rank arms."""
    from cufep.rbfe.run import finished_leg_result
    from cufep.sampling.trajectory import export_trajectory

    out = ROOT / "smoke" / target
    with lock_output_directory(out):
        index = configs.read_index(out)
        expected = SMOKE[target]
        summary = read(out / "summary.json")
        if (index["benchmark"] != target or index["protocol"] != "rbfe" or index["tier"] != "smoke"
                or index["settings"] != expected.settings("smoke") or not summary.get("dg")
                or len(summary["edges"]) != 1 or "ddg" not in summary["edges"][0]
                or not (out / "rbfe_report.json").is_file()):
            raise ValueError(f"{target}: smoke incomplete or wrong protocol")
        for name in ("solvent", "complex"):
            leg = out / "edges" / summary["edges"][0]["edge"] / "repeat_0" / name
            result = finished_leg_result(leg)
            if not result or result["lrc_method"] != expected.correction:
                raise ValueError(f"{leg}: missing result or unexpected dispersion correction")
            if name == "complex" and expected.water in ("swap", "gcncmc"):
                if not sum(result["ncmc"]["switching_steps"]):
                    raise ValueError(f"{leg}: no switching steps recorded")
            with TemporaryDirectory(dir=out) as tmp:
                frames, windows = export_trajectory(leg, Path(tmp) / "windows")
                if not frames or windows != result["n_states"]:
                    raise ValueError(f"{leg}: incomplete all-window trajectory")


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    publish_text(path, dumps(value, indent=2))


def pin(path, value):
    """Under the study lock, only a byte-equivalent decision can be reused."""
    if path.exists():
        if read(path) != value:
            raise ValueError(f"{path}: study decision or evidence changed")
    else:
        save(path, value)


def pinned_inputs(target):
    manifest = ROOT / "inputs" / target / "inputs.json"
    rows = read(manifest)
    if len(rows) != SETS[target][1] or any(set(r["minima"]) != {"complex", "solvent"} for r in rows.values()):
        raise ValueError(f"{target}: incomplete preparation")
    return rows


def copy_inputs(target, out, rows):
    """No links or independently parameterised copies between the arms."""
    for name, record in rows.items():
        src = ROOT / "inputs" / target / "edges" / name / "prep"
        dst = out / "edges" / name / "prep"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dst.parent) as tmp:
                copy = shutil.copytree(src, Path(tmp) / "prep")
                if digests(copy) != record["inputs"]:
                    raise ValueError(f"{src}: prepared systems changed")
                copy.rename(dst)
        if digests(dst) != record["inputs"]:
            raise ValueError(f"{dst}: prepared systems changed")


def full_config(target, out, settings, rows):
    """Refuse an edited configuration or map, even on a continuation."""
    from cufep.rbfe.config import RbfeConfig

    if not (configs.config_dir(out) / configs.INDEX).exists():
        configs.write_files(target, "rbfe", "full", out, settings=settings)
    index = configs.read_index(out)
    cfg, edges, errors = configs.load_files(out, index)
    expected = configs.set_configuration(target, "rbfe", "full", out, settings)
    # LOMAP edges were planned once during preparation.
    if expected["network"]["edges"] is None:
        expected["network"]["edges"] = cfg.network.edges
    if (errors or {name for name, _ in edges} != set(rows) or
            cfg.model_dump(mode="json") != RbfeConfig.model_validate(expected).model_dump(mode="json")):
        raise ValueError(f"{out}: configuration differs from the pre-registered full set ({errors})")
    return cfg


def reweight(source, out, cfg):
    """Analyse existing samples in a separate result tree. No second MD or edit of the original."""
    from cufep.benchmarks.relative import report
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.leg import hybrid_leg_result
    from cufep.rbfe.run import combine_network, finished_leg_result, write_results, write_run_files

    network = read(source / "network.json")
    pairs = [tuple(pair) for pair in network["edges"]]
    target = configs.read_index(out)["benchmark"]
    if pairs != cfg.network.edges or network["experiment_kcal_mol"] != experiment(target):
        raise ValueError(f"{source}: unexpected map")
    ligands, exp = network["ligands"], network["experiment_kcal_mol"]
    resolved = load_rbfe_config(source / "resolved_config.yaml")
    resolved.analysis, resolved.output.dir = cfg.analysis, out
    write_run_files(out, resolved, ligands, pairs, network["edges_from"], exp)
    for a, b in pairs:
        for leg in ("solvent", "complex"):
            part = f"edges/{edge_name(a, b)}/repeat_0/{leg}"
            old = finished_leg_result(source / part)
            if not old or old["lrc_method"] != "none":
                raise ValueError(f"{source / part}: need uncorrected results")
            new = hybrid_leg_result(source / part, cfg, old["run"])
            if (old["n_iterations_stored"] != new["n_iterations_stored"]
                    or not math.isclose(old["delta_g_mbar"], new["delta_g_mbar"], abs_tol=1e-8)):
                raise ValueError(f"{source / part}: samples no longer match the uncorrected estimate")
            if "hybrid" in old:
                new["hybrid"] = old["hybrid"]
            (out / part).mkdir(parents=True, exist_ok=True)
            save(out / part / "result.json", new)
    summary = combine_network(out, ligands, pairs, 1, exp)
    write_results(out, summary)
    report(target, out)
    return summary


def solvent_source(stage, arm):
    """Only the complex changes with the water protocol. A new seed is a different simulation."""
    correction = "hamiltonian" if arm.correction == "hamiltonian" else "none"
    source = replace(arm, water="gcmc", correction=correction)
    if source == arm or (stage == "confirm" and source != CONTROL):
        return None
    return source


def reuse_solvent(stage, arm, target, out, rows):
    """Copy a complete compatible leg as a normal restart, preserving separate analyses."""
    from cufep.rbfe.run import finished_leg_result

    def samples(leg):
        files = digests(leg / "hrex")
        if "manifest.json" not in files or not any(name.endswith(".h5") for name in files):
            raise ValueError(f"{leg}: missing solvent samples")
        return {k: v for k, v in files.items() if k == "manifest.json" or k.endswith(".h5")}

    original = solvent_source(stage, arm)
    if original is None:
        return
    source = ROOT / stage / original.name / target
    if not (source / "summary.json").exists():
        # For example the selected BAR method may be the only BAR arm with boundary scaling.
        return
    with lock_output_directory(source):
        full_config(target, source, original.settings(stage), rows)
        for edge, record in rows.items():
            path = Path("edges") / edge
            leg = path / "repeat_0" / "solvent"
            if digests(source / path / "prep") != record["inputs"] or not finished_leg_result(source / leg):
                raise ValueError(f"{source / leg}: cannot reuse an incomplete leg or changed systems")
            dst = out / leg
            src = source / leg
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=dst.parent) as tmp:
                    shutil.copytree(src, Path(tmp) / "solvent").rename(dst)
            for filename in ("equil.npz", "start_configs.npz", "schedule.yaml"):
                if (dst / filename).read_bytes() != (src / filename).read_bytes():
                    raise ValueError(f"{dst}: different starts, refusing to pool solvent legs")
            if samples(dst) != samples(src):
                raise ValueError(f"{dst}: different samples, refusing to pool solvent legs")
        pin(out / "solvent_source.json", {"arm": original.name, "stage": stage, "seed": SEEDS[stage]})


def full_run(stage, arm, target):
    out = ROOT / stage / arm.name / target
    settings = arm.settings(stage)
    rows = pinned_inputs(target)
    cfg = full_config(target, out, settings, rows)
    offline = stage == "screen" and arm.correction == "reweight"
    with lock_output_directory(out):
        copy_inputs(target, out, rows)
        if not offline:
            reuse_solvent(stage, arm, target, out, rows)
    if offline:
        source = ROOT / stage / replace(arm, correction="none").name / target
        with lock_output_directory(source), lock_output_directory(out):
            result = reweight(source, out, cfg)
            pin(out / "reweighted_from.json", {"arm": source.parent.name, "stage": stage})
    else:
        result, failed, _ = configs.run_benchmark(target, "rbfe", "full", out, settings=settings)
        if failed:
            raise RuntimeError(f"{out}: failed edges {failed}")
    if (not result["dg"] or len(result["ligands"]) != SETS[target][0]
            or result["experiment_kcal_mol"] != experiment(target)
            or {e["edge"] for e in result["edges"] if "ddg" in e} != set(rows)):
        raise ValueError(f"{out}: incomplete network")
    return result


def choose(scores):
    def key(arm):
        changes = sum(value != asdict(CONTROL)[k] for k, value in asdict(arm).items())
        return -scores[arm]["tau"], scores[arm]["edge_rmse"], changes, arm.name

    return min((arm for arm in scores if arm != CONTROL), key=key)


def eligible(screen, confirmation, candidate):
    """Statistical conditions only. Physical checks and a separate review still apply."""
    a, b = confirmation[CONTROL], confirmation[candidate]
    return (screen[candidate]["tau"] > screen[CONTROL]["tau"] and b["tau"] > a["tau"]
            and all(b["targets"][name]["tau"] >= a["targets"][name]["tau"] for name in SETS if name != "tyk2")
            and b["warnings"] <= a["warnings"])


def table(stage, scores):
    """Report differences from the control with paired intervals and per-target counts."""
    header = "| Protocol | Mean τ-b | Δτ-b [95%] | Mean edge RMSE (kcal/mol) | Flagged edges |"
    lines = [f"# RBFE {stage}", "", header, "|---|---:|---:|---:|---:|"]
    for arm, row in scores.items():
        interval = row["paired_bootstrap"]["delta_tau_ci95"]
        ci = f"[{interval[0]:+.4f}, {interval[1]:+.4f}]" if interval else "undefined"
        lines.append(f'| {arm.name} | {row["tau"]:.4f} | {row["delta_tau"]:+.4f} {ci} | '
                     f'{row["edge_rmse"]:.3f} | {row["warnings"]} |')
    stream = io.StringIO()
    writer = csv.writer(stream)
    columns = ["edges", "tau", "delta_tau", "edge_rmse", "centered_dg_rmse", "spearman", "warnings"]
    writer.writerow(["protocol", "target", *columns, "delta_tau_low", "delta_tau_high", "new_md_ps",
                     "new_switching_steps", "solvent_source"])
    lines += ["", "| Protocol | Target | Edges | τ-b | Edge RMSE | Centred dG RMSE | Spearman ρ | Flagged |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm, row in scores.items():
        for target, t in row["targets"].items():
            out = ROOT / stage / arm.name / target
            offline = (out / "reweighted_from.json").exists()
            shared = out / "solvent_source.json"
            origin = read(shared)["arm"] if shared.exists() else ""
            d = t["diagnostics"]
            md = d["md_ps_by_leg"]["complex"] if origin else d["md_ps"]
            steps = [d["switching_steps"], d["switching_steps_before_production"]]
            n = 0 if offline or arm.water not in ("swap", "gcncmc") else None if None in steps else sum(steps)
            interval = t["paired_bootstrap"]["delta_tau_ci95"] or [None, None]
            writer.writerow([arm.name, target, *(t[c] for c in columns), *interval,
                             0 if offline else md["total"], n, "reanalysis" if offline else origin])
            lines.append(f'| {arm.name} | {target} | {t["edges"]} | {t["tau"]:.4f} | {t["edge_rmse"]:.3f} | '
                         f'{t["centered_dg_rmse"]:.3f} | {t["spearman"]:.4f} | {t["warnings"]} |')
    lines += ["", "Errors are in kcal/mol. One run per edge and a single membrane target limit generalization.",
              "The paired intervals resample compounds within targets. They do not measure seed variability."]
    publish_text(ROOT / f"{stage}.csv", stream.getvalue())
    publish_text(ROOT / f"{stage}.md", "\n".join(lines) + "\n")
    save(ROOT / f"{stage}.json", {arm.name: s for arm, s in scores.items()})


def evaluate(stage, arms, scores):
    from rbfe_grand_scores import score

    targets = SCREEN if stage == "screen" else tuple(SETS)
    for arm in arms:
        summaries = {target: full_run(stage, arm, target) for target in targets}
        baseline = {t: read(ROOT / stage / CONTROL.name / t / "summary.json") for t in targets}
        scores[arm] = score(summaries, baseline)
        table(stage, scores)


def evidence():
    """Inputs and experimental references are fixed before screening."""
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {t: {"inputs": sha(ROOT / "inputs" / t / "inputs.json"),
                "reference": sha(data_root() / benchmark_entry(t, "rbfe")["reference"])} for t in SETS}


def followups(best):
    new = [replace(a, boundary=True) for a in (CONTROL, best)]
    yield new
    for correction in ("reweight", "hamiltonian"):
        yield [replace(a, correction=correction) for a in (CONTROL, best, *new)]


def screen():
    if any((ROOT / name).exists() for name in ("candidate.json", "confirm", "decision.json")):
        raise ValueError("candidate already frozen, use confirm")
    for target in SETS:
        pinned_inputs(target)
        check_smoke(target)
    pin(ROOT / "preparation.json", evidence())
    scores = {}
    evaluate("screen", FACTORIAL, scores)
    best = choose(scores)
    pin(ROOT / "factorial.json", {"winner": asdict(best), "scores": {a.name: s for a, s in scores.items()}})
    for arms in followups(best):
        evaluate("screen", arms, scores)
    candidate = choose(scores)
    pin(ROOT / "preparation.json", evidence())
    pin(ROOT / "candidate.json", {"arm": asdict(candidate), "inputs": evidence(),
                                  "screen": {a.name: s for a, s in scores.items()}})
    print(f"Frozen for confirmation: {candidate.name}")


def frozen_candidate():
    frozen = read(ROOT / "candidate.json")
    scores = read(ROOT / "screen.json")
    first = {a: scores[a.name] for a in FACTORIAL}
    best = choose(first)
    all_arms = [*FACTORIAL, *(a for phase in followups(best) for a in phase)]
    candidate = choose({a: scores[a.name] for a in all_arms})
    if (frozen["arm"] != asdict(candidate) or frozen["inputs"] != evidence() or frozen["screen"] != scores
            or set(scores) != {a.name for a in all_arms}):
        raise ValueError("screen or inputs changed after selection")
    return candidate, {a: scores[a.name] for a in (CONTROL, candidate)}


def confirm():
    if (ROOT / "decision.json").exists():
        raise ValueError("confirmation already completed")
    candidate, screening = frozen_candidate()
    confirmation = {}
    evaluate("confirm", [CONTROL, candidate], confirmation)
    if frozen_candidate() != (candidate, screening):
        raise ValueError("selection changed during confirmation")
    passed = eligible(screening, confirmation, candidate)
    save(ROOT / "decision.json", {"candidate": candidate.name, "accuracy_criteria_met": passed,
                                 "requires_physical_review": True, "defaults_changed": False})
    print(f"Accuracy criteria met: {passed}. Physical validation and separate review required.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "screen", "confirm"])
    parser.add_argument("target", nargs="?", choices=SETS)
    args = parser.parse_args()
    if (args.stage == "smoke") != bool(args.target):
        parser.error("only smoke takes a target, and requires it")
    if args.stage == "smoke":
        smoke(args.target)
        return
    with lock_output_directory(ROOT):
        (screen if args.stage == "screen" else confirm)()


if __name__ == "__main__":
    main()
