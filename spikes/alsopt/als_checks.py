"""Per-leg audits for ALS followed by BAR, legacy BAR and w12, based on stage1b/checks.py."""

import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import yaml

from cufep.alchemy.schedule import Schedule
from cufep.rbfe.config import load_rbfe_config
from cufep.rbfe.leg import check_bar_placement, check_hybrid_path, check_rest2_windows, hybrid_settings
from cufep.sampling.storage import stored_attributes
from cufep.workflow import (
    KCAL,
    equil_made_with,
    leg_seed,
    leg_state,
    record_digest,
    start_record_of,
    units_not_run,
    water_moves_of,
)

S0 = Path("/work/runs/stage0")
ROOT = S0.parent / "alsopt"
COMMIT = os.environ.get("CUFEP_AUDIT_COMMIT") or (ROOT / "commit.txt").read_text().strip()
CONTROLS = ("w12",)
ARMS = ("als_then_bar", "grandfep_boundary_als_then_bar")
TARGETS = ("tyk2", "a2a")
LEGS = ("complex", "solvent")
# These messages mean an actual recovery, not a configured retry limit or
# the allowed stock minimisation / static reference.
FAULT = re.compile(
    r"(?<!as after a )fatal GPU (?:error|fault)|CUDA_ERROR_(?:ILLEGAL_ADDRESS|LAUNCH_FAILED|ASSERT)|"
    r"illegal memory access|GPU has fallen off|worker \d+ restarted as worker|restarting worker \d+|"
    r"started again in a new process|new process \(start \d+ of at most|restarting it and running its window|"
    r"(?:fell back|falling back|switched|switching) to (?:stock )?OpenMM|"
    r"(?:lowered|reduced|halved) (?:the )?time ?step|warming, NVT, NPT and any subsequent MD on openmm",
    re.I,
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def need(ok, what):
    if not ok:
        raise ValueError(str(what))


def equal(actual, expected, where):
    if actual == expected:
        return
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in sorted(set(actual) | set(expected)):
            need(key in actual and key in expected, f"{where}: mismatched key {key}")
            equal(actual[key], expected[key], f"{where}.{key}")
    elif (
        isinstance(expected, float)
        and isinstance(actual, (float, int))
        and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0)
    ):
        return
    else:
        raise ValueError(f"{where}: expected {str(expected)[:150]}, got {str(actual)[:150]}")


def fields(record, where, **expected):
    for k, v in expected.items():
        need(k in record, f"{where}: missing {k}")
        equal(record[k], v, f"{where}.{k}")


def clean(text, where):
    bad = FAULT.search(text)
    if bad:
        raise ValueError(f"{where}: review recovery or MD fault ({bad.group()})")


def log_check(path):
    # A warning about context ownership, not a report that a GPU fault occurred.
    caution = ": under MPS it would keep the GPU from new clients after a fatal GPU error there (issue #37)"
    with path.open(errors="replace") as stream:
        for i, line in enumerate(stream, 1):
            clean(line.rstrip().removesuffix(caution), f"{path}:{i}")


def equilibration(path, cfg, leg, membrane):
    with np.load(path, allow_pickle=False) as eq:
        made = json.loads(str(eq["made_with"]))
        equal(made, equil_made_with(cfg, leg, membrane, leg_seed(cfg, 0, leg)), path)
        fields(made, path, backend="cupotential", initial_md_backend="cupotential", fallback="none", timestep_fs=4.0)
        equal((str(eq["backend"]), float(eq["timestep_fs"])), ("cupotential", 4.0), path)
        notes = json.loads(str(eq["notes"]))
        clean(str(notes), path)
        for key in ("positions", "velocities", "box"):
            need(np.isfinite(eq[key]).all(), f"{path}: {key} nonfinite")
        box = eq["box"]
        volume = float(np.linalg.det(box))
        area = float(np.linalg.norm(np.cross(box[0], box[1])))
        need(volume > 0 and area > 0, f"{path}: invalid box")
        return dict(
            made_with=made,
            backend=str(eq["backend"]),
            timestep_fs=float(eq["timestep_fs"]),
            simulated_ns=float(eq["simulated_ns"]),
            notes=notes,
            volume_nm3=volume,
            xy_area_nm2=area,
            z_nm=volume / area,
            membrane_drift=json.loads(str(eq["membrane_drift"])),
        )


def water_report(r, conditions, start, prepared, spec, arm, membrane):
    site, protocol = ("water_swap_site", "water_swap") if arm == "swap" else ("gcmc_site", "ncmc")
    expected = prepared["centre"]["expected_result_fields"][site]
    equal(r[site], expected, site)
    equal(conditions[site], r[site], site)
    equal(r["water_moves"][protocol]["protocol"], "lfmiddle-blocks-v1", protocol)
    equal(spec["water_protocol"], "lfmiddle-blocks-v1", protocol)
    npt = r["grandfep_npt"]
    equal(start["grandfep_npt"], npt, "restrained starts")
    fields(
        npt,
        "grandfep_npt",
        integrator="lfmiddle",
        backend="cupotential",
        ps_per_window=200.0,
        restraints_released=True,
        barostat="membrane" if membrane else "isotropic",
    )
    boxes = np.asarray(npt["npt_boxes_nm"])
    need(
        boxes.shape == (r["n_states"], 3, 3) and np.isfinite(boxes).all() and (np.linalg.det(boxes) > 0).all(),
        "NPT boxes",
    )
    if arm == "gcncmc":
        equal(npt["box_scale"], 0.996, "GCNCMC cell scale")
        need(np.allclose(0.996 * boxes.mean(axis=0), npt["common_cell_nm"], atol=1e-12, rtol=0), "GCNCMC common cell")
    ncmc = r["ncmc"]
    phases = {}
    for phase, per_state in spec["trials_per_window"].items():
        counts = ncmc["by_phase"][phase]
        totals = {k: sum(d[k] for d in counts) for k in ("attempts", "accepted", "complete")}
        equal(totals["attempts"], r["n_states"] * per_state, phase)
        steps = ncmc["switching_steps" + ("_before_production" if phase == "equilibration" else "")]
        equal(len(steps), r["n_states"], phase)
        need(totals["complete"] * 3160 <= sum(steps) <= totals["attempts"] * 3160, f"{phase}: step totals")
        phases[phase] = dict(
            **totals,
            acceptance=totals["accepted"] / totals["attempts"],
            switching_steps=sum(steps),
            by_window_steps=steps,
            breakdown=counts,
        )
    return dict(site=r[site], grandfep_npt=npt, reason_codes=ncmc["reason_codes"], phases=phases)


def leg_report(folder, cfg, c, e, prepared):
    leg, arm = folder.name, c["arm"]
    spec = c["legs"][leg]
    wet = "water_protocol" in spec
    membrane = leg == "complex" and c["target"] == "a2a"
    gc = leg == "complex" and arm != "swap"
    state, r = leg_state(folder)
    equal(state, "finished", folder)
    for glob in ("*.fatal_gpu_error.json", "failures/*", "hrex_failed_cupotential*", "started.json", "error.json"):
        need(not any(folder.glob(glob)), f"{folder}: inspect {glob}")
    log_check(folder / "log.txt")
    clean(str(r["notes"]), folder)
    pre = equilibration(folder / "equil.npz", cfg, leg, membrane)
    fields(
        r,
        folder,
        edge=e["edge"],
        repeat=0,
        leg=leg,
        units="kJ/mol",
        backend="cupotential",
        prepared_systems_sha256=prepared["prepared_systems_sha256"],
        timestep_fs=4.0,
        n_iterations_stored=2400,
        n_equilibration_iterations=400,
        production_ns=5.0,
        lrc_method="hamiltonian" if arm == "lrc_hamiltonian" else "none",
        dummy_bonded_terms="separated",
    )
    fields(r["analysis_record"], folder, version=10, min_overlap=0.03, min_effective_samples=50.0)
    equal(r["analysis"]["n_iterations_used"], 2000, folder)
    equal(bool(r.get("gcmc")), gc, folder)
    equal(bool(r.get("ncmc")), wet, folder)
    sfile = folder / "schedule.yaml"
    schedule = Schedule.load(sfile)
    origin = yaml.safe_load(sfile.read_text())
    fields(
        origin,
        sfile,
        leg=leg,
        edge=e["edge"],
        repeat=0,
        seed=leg_seed(cfg, 0, leg),
        mode="adaptive",
        backend="cupotential",
        rest2_scale=1.5,
    )
    check_hybrid_path(cfg, schedule, sfile)
    check_rest2_windows(schedule, sfile)
    check_bar_placement(cfg, schedule, sfile, leg)
    prov = schedule.provenance
    placement = cfg.lambda_schedule.adaptive.placement
    n = len(schedule.states)
    als = prov.get("als")
    if placement == "als_then_bar":
        fields(prov, sfile, placement=placement, initial_windows={"morph": n})
        need(isinstance(als, dict) and 12 <= n <= 100, sfile)
        ps, eq = (500.0, 500.0) if leg == "complex" else (50.0, 0.0)
        fields(
            als,
            sfile,
            method="adaptive lambda scheduling",
            initial_windows={"morph": 12},
            overlap_threshold=0.04,
            overlap_matrix="stage",
            start_configurations="walk",
            walk_ps=5.0,
            max_windows=100,
            candidates=101,
            window_ps=ps,
            equilibration_ps=eq,
            timestep_fs=4.0,
            window_ps_integrated=ps,
            equilibration_ps_integrated=eq,
            sample_interval_ps=0.5,
        )
        equal(als["final_lambda"], prov["initial_lambda"], sfile)
        grid = als["final_lambda"]["morph"]
        need(
            len(grid) == n and grid[0] == 0.0 and grid[-1] == 1.0 and all(a < b for a, b in zip(grid, grid[1:])), sfile
        )
        equal(r["lambda_windows_added"], {"morph": n - 12}, folder)
    else:
        need(als is None, sfile)
        equal(prov["initial_windows"], {"morph": 12}, sfile)
    equal(r["n_states"], n, folder)
    states = [s.to_dict() for s in schedule.states]
    scales = [s.rest2_scale for s in schedule.states]
    fields(r["rest2"], folder, scale=1.5, scale_of_window=scales)
    if not cfg.sampling.rest2.boundary_torsions:
        equal(r["rest2"]["boundary_torsions_scaled"], 0, folder)
    start = start_record_of(folder / "start_configs.npz")
    settings = hybrid_settings(cfg, leg)
    fields(start, folder, windows="chosen by this precalculation", states=states, settings=settings)
    bar = None
    if placement in ("bar", "als_then_bar"):
        fields(
            prov,
            sfile,
            method="bar",
            bar_start_backend="cupotential",
            bar_timestep_fs=4.0,
            bar_start_ps=10.0,
            bar_iterations=5,
            bar_source_leg=leg,
            bar_exchange_ps=0.8,
            bar_window_ps=1000.0,
        )
        fields(start, folder, start_backend="cupotential", start_md_ps=10.0)
        history = prov["bar_history"]
        if als is not None:
            need(1 <= len(history) <= 5, sfile)
            fields(
                prov,
                sfile,
                windows_simulated=n * len(history),
                window_ps_integrated=1000.0,
                equilibration_ps_integrated=0.0,
            )
            pilot = 12 * 5.0 + als["windows_simulated"] * (ps + eq)
            optimization = n * (10.0 + len(history) * 1000.0)
            duration = pilot + optimization + 10.0 * n
            fields(r["md_ps"], folder, lambda_windows=duration, total=duration + n * 6000.0)
        bar = dict(
            status=prov["status"],
            rounds=len(history),
            history=history,
            last_ratio=history[-1]["max_over_mean"],
            final_lambda=schedule.stage_lambda,
            final_measured=history[-1]["lambda"] == schedule.stage_lambda,
        )
    else:
        fields(
            prov,
            sfile,
            method="adaptive lambda scheduling",
            overlap_threshold=0.04,
            overlap_matrix="stage",
            start_configurations="walk",
            walk_ps=5.0,
        )
    rows, attrs = stored_attributes(folder / "hrex")
    equal((rows, attrs["iteration_ps"]), (2400, 2.5), folder)
    manifest = folder / "hrex/manifest.json"
    parts = read(manifest)["parts"]
    need(parts and all((manifest.parent / p["file"]).is_file() for p in parts), f"{folder}: HREX parts")
    cond = attrs["conditions"]
    fields(
        cond,
        folder,
        states=states,
        backend="cupotential",
        integrator="nv",
        timestep_fs=4.0,
        steps_per_iteration=625,
        barostat_frequency=25,
        exchange="hrex",
        barostat="none" if gc else "membrane" if membrane else "isotropic",
        pressure_bar=None if gc else 1.0,
        lrc=None,
    )
    equal(cond.get("grandfep_equilibration_steps"), 250000 if wet else None, folder)
    equal({k: v for k, v in cond["settings"].items() if k != "terminal_flip"}, settings, folder)
    equal(r["water_moves"], water_moves_of(cond), folder)
    equal(r["md_ps"]["replica_exchange"], n * 6000.0, folder)
    need(r["md_ps"]["total"] is not None, f"{folder}: unknown MD lengths")
    dbg = r["analysis"]
    gap = dbg.get("forward_reverse_gap")
    neighbours = dbg["swap_acceptance_neighbour"]
    dg, se = r["delta_g"] / KCAL, r["delta_g_error"] / KCAL
    repeat = e["repeats"][0]
    equal(repeat[leg + "_dg"], dg, folder)
    equal(repeat[leg + "_se"], se, folder)
    quality = r["quality"]
    equal(leg in e["not_reliable"], not quality["overlap"]["ok"], folder)
    equal(leg in e["few_samples"], quality["samples"]["ok"] is False, folder)
    equal(e["lowest_overlap"][leg], quality["overlap"]["lowest"], folder)
    equal(e["fewest_independent_samples"][leg], quality["samples"]["counted"], folder)
    return dict(
        result_sha256=sha(folder / "result.json"),
        manifest_sha256=sha(manifest),
        schedule_sha256=sha(sfile),
        system_sha256=cond["system_sha256"],
        equil=pre,
        backend=r["backend"],
        timestep_fs=r["timestep_fs"],
        integrator=cond["integrator"],
        boundary_torsions_scaled=r["rest2"]["boundary_torsions_scaled"],
        lrc_method=r["lrc_method"],
        barostat=cond["barostat"],
        barostat_frequency=cond["barostat_frequency"],
        md_ps=r["md_ps"],
        steps_per_iteration=cond["steps_per_iteration"],
        rows=rows,
        n_states=n,
        start={
            k: start[k]
            for k in ("windows", "start_configurations", "walk_ps", "start_backend", "start_md_ps")
            if k in start
        },
        final_lambda=schedule.stage_lambda,
        rest2_scale=scales,
        bar=bar,
        als=als,
        dg=dg,
        se=se,
        min_overlap=e["lowest_overlap"][leg],
        min_overlap_used=e["lowest_overlap_used"][leg],
        independent_samples=e["fewest_independent_samples"][leg],
        round_trips=dbg["round_trips"],
        swap_acceptance_neighbour=neighbours,
        minimum_swap=min((x for x in neighbours or [] if x is not None), default=None),
        forward_reverse_gap=None if gap is None else gap / KCAL,
        notes=r["notes"],
        schedule_notes=schedule.notes,
        bilayer=r.get("bilayer"),
        water_moves=r["water_moves"],
        water=water_report(r, cond, start, prepared, spec, arm, membrane) if wet else None,
    )


def edge_report(root, cfg, c, e, prepared, old):
    target, name = c["target"], e["edge"]
    edge = root / "edges" / name
    prep = edge / "prep"
    need(not any(p.is_symlink() for p in (root.parent, root, edge.parent, edge, *edge.rglob("*"))), edge)
    base = old["w12", target, name]
    equal({p.name: sha(p) for p in prep.iterdir()}, base["prep_files"], prep)
    digest = record_digest(read(prep / "prep.json")["made_from"])
    equal(digest, base["prepared_systems_sha256"], prep)
    equal(digest, prepared["prepared_systems_sha256"], prep)
    equal(len(e["repeats"]), 1, edge)
    fields(e["repeats"][0], edge, repeat=0, ddg=e["ddg"], se=e["se"])
    equal(name, e["ligand_a"] + "~" + e["ligand_b"], edge)
    legs = {leg: leg_report(edge / "repeat_0" / leg, cfg, c, e, prepared) for leg in LEGS}
    equal(e["ddg"], legs["complex"]["dg"] - legs["solvent"]["dg"], edge)
    equal(e["se"], math.hypot(*(legs[leg]["se"] for leg in LEGS)), edge)
    err = e["ddg"] - e["exp_ddg"]
    controls = {}
    for arm in CONTROLS:
        ref = old[arm, target, name]
        equal(e["exp_ddg"], ref["exp_ddg"], edge)
        equal(digest, ref["prepared_systems_sha256"], edge)
        controls[arm] = {
            k: ref[k]
            for k in ("ddg", "se", "error", "absolute_error", "not_reliable", "few_samples", "warned", "source_commit")
        }
        controls[arm]["delta_absolute_error"] = abs(err) - ref["absolute_error"]
        controls[arm]["pre_equilibration"] = {leg: ref["legs"][leg]["equil"] for leg in LEGS}
    return dict(
        arm=c["arm"],
        target=target,
        edge=name,
        prepared_systems_sha256=digest,
        exp_ddg=e["exp_ddg"],
        ddg=e["ddg"],
        se=e["se"],
        error=err,
        absolute_error=abs(err),
        delta_absolute_error=controls["w12"]["delta_absolute_error"],
        not_reliable=e["not_reliable"],
        few_samples=e["few_samples"],
        warned=bool(e["not_reliable"] or e["few_samples"]),
        legs=legs,
        controls=controls,
    )


def batch_report(c, net, prepared, old, batch):
    target, arm = c["target"], c["arm"]
    root = ROOT / arm / target
    equal(c["output_dir"], str(root), root)
    equal(sorted(sum(c["edge_batches"], [])), sorted(net["selected"]), root)
    if batch is not None:
        need(1 <= batch <= len(c["edge_batches"]), f"{root}: unknown batch {batch}")
    status = dict(arm=arm, target=target, selected=net["selected"], published=[], pending=[], rows=[])
    summary_path = root / "summary.json"
    if not summary_path.is_file() and batch is None:
        return dict(status, status="no_summary")
    summary = read(summary_path)
    for k in ("inconsistent_edges", "failed_in_this_run", "not_run"):
        need(not summary.get(k), f"{root}: inspect {k}")
    pending = units_not_run(root, summary)
    if batch is not None:
        need(not pending, f"{root}: not_run {list(pending)}")
    need(set(pending) <= set(net["selected"]), f"{root}: unexpected pending edges")
    status["pending"] = sorted(pending)
    path = S0 / c["yaml"]
    equal(sha(path), c["sha256"], path)
    cfg = load_rbfe_config(path)
    resolved = root / "resolved_config.yaml"
    actual = yaml.safe_load(resolved.read_text())
    equal(Path(actual["output"]["dir"]).resolve(), root, resolved)
    actual["output"]["dir"] = str(root)
    equal(actual, cfg.model_dump(mode="json"), resolved)
    exp_path = S0 / net["experiment_csv"]
    equal(sha(exp_path), net["experiment_sha256"], exp_path)
    with exp_path.open(newline="") as f:
        experiment = {row["ligand"]: float(row["dg"]) for row in csv.DictReader(f)}
    network = read(root / "network.json")
    for source in (network, summary):
        fields(source, root, ligands=net["ligands"], experiment_kcal_mol=experiment)
    equal(["~".join(edge) for edge in network["edges"]], net["edges"], root)
    equal([e["edge"] for e in summary["edges"]], net["edges"], summary_path)
    complete = {e["edge"]: e for e in summary["edges"] if e.get("ddg") is not None}
    need(set(complete) <= set(net["selected"]), f"{root}: results outside approved selection")
    if batch is not None:
        equal(sorted(complete), sorted(sum(c["edge_batches"][:batch], [])), summary_path)
        selected = c["edge_batches"][batch - 1]
    else:
        selected = [n for n in net["selected"] if n in complete and n not in pending]
    log_check(root / "cufep.log")
    mps = [p for p in (root / "mps_log").rglob("*") if p.is_file()]
    for log in mps:
        log_check(log)
    status.update(
        status="published" if selected else "no_complete_pairs",
        published=sorted(set(complete) - set(pending)),
        mps_files_checked=len(mps),
        summary_sha256=sha(summary_path),
        resolved_config_sha256=sha(resolved),
    )
    for name in selected:
        status["rows"].append(edge_report(root, cfg, c, complete[name], prepared[target, name], old))
    return status
