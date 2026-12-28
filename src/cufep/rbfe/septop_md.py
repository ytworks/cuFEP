"""Choose and resume the two SepTop restraints in the physical complexes.

The hybrid at lambda 0 contains a restrained ghost of B. Neither that ghost nor
an alchemical interpolation is a source of frames for the restraint of B.
Each endpoint has its own plain System, equilibration, seed and trajectories.
Only the reference geometry, springs and anchors enter the hybrid calculation.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from cufep import workflow
from cufep.alchemy.restraints import BoreschRestraint
from cufep.config.schema import CommonConfig, RestraintConfig
from cufep.files import publish_text
from cufep.sampling.restraint_md import trajectory_file
from cufep.workflow import WorkflowError


class _EndpointSettings(CommonConfig):
    """The settings shared with the ABFE interaction search, without a hybrid Hamiltonian."""

    restraints: RestraintConfig
    anchor_filters: dict

    def holds_solute(self, leg: str) -> bool:
        return leg == "complex" and self.restraints.selection == "interactions"


def _settings(cfg, side="a"):
    rc = cfg.alchemy.septop_restraints
    anchors = getattr(rc, side)
    filters = rc.model_dump(include={"host_min_distance_nm", "host_max_distance_nm", "dssp_filter"})
    restraint = RestraintConfig(selection=rc.selection, interactions=rc.interactions,
                                force_constants=rc.force_constants, k_r_kcal_per_A2=rc.k_r_kcal_per_A2,
                                k_angle_kcal_per_rad2=rc.k_angle_kcal_per_rad2,
                                **(anchors.model_dump() if anchors else {}), **filters)
    return _EndpointSettings(restraints=restraint, anchor_filters=filters,
                             **{k: getattr(cfg, k) for k in CommonConfig.model_fields})


def enabled(cfg, leg: str) -> bool:
    return (leg == "complex" and cfg.alchemy.topology == "septop"
            and cfg.alchemy.septop_restraints.selection in ("interactions", "manual"))


def check_interaction_ligands(cfg, ligands) -> None:
    """Input-only check, also in a dry run. The configuration is that of the specific edge."""
    if enabled(cfg, "complex") and cfg.alchemy.septop_restraints.selection == "interactions":
        workflow.check_interaction_inputs(_settings(cfg), ligands, septop=True)


def _digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _origin(cfg, edge_dir: Path, repeat: int, side: str) -> dict:
    # Keep distinct seeds even for two edges with the same ligand. Reserve room for MD offsets.
    key = f"{workflow.leg_seed(cfg, repeat, 'complex')}:{edge_dir.name}:{side}"
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1_000_000_000 + 1
    names = ["prep.json", f"ligand_{side}.json", f"complex_{side}.npz", f"complex_{side}_system.xml",
             f"complex_{side}_topology.json"]
    return {"edge": edge_dir.name, "repeat": repeat, "side": side, "seed": seed,
            "inputs": {name: _digest(edge_dir / "prep" / name) for name in names},
            **({"anchor_filters": cfg.anchor_filters} if cfg.anchor_filters else {}),
            "settings": cfg.restraints.model_dump(mode="json")}


def _verify_digest(eq, digest: str | None, path: Path) -> None:
    if (str(eq["septop_digest"]) if "septop_digest" in eq.files else None) != digest:
        raise WorkflowError(f"{path} was made with different SepTop inputs or restraints. Use a new output.dir")


def _endpoint(cfg, edge_dir, repeat, side, folder, end, run) -> dict | None:
    """Check every existing file even if the process stopped before choosing a restraint.

    A check (run=None) never writes. A job resumes at the first missing stage;
    restraint_from_interactions checks and reuses individual trajectories.
    """
    eq_file, done = folder / "equil.npz", folder / "restraint.json"
    rc = cfg.restraints
    manual = rc.selection == "manual"
    files = [] if manual else [trajectory_file(folder, i) for i in range(rc.interactions.trajectories)]
    origin = _origin(cfg, edge_dir, repeat, side)
    digest, seed = workflow.record_digest(origin), origin["seed"]
    prep = dict(end[side], septop_digest=digest)
    info = end["info"]["legs"]["complex"]
    membrane = info["barostat"] == "membrane"
    log = run.log if run is not None else lambda _line: None
    if not eq_file.exists():
        if done.exists() or any(file.exists() for file in files):
            raise WorkflowError(f"SepTop endpoint MD has no pre-equilibration in {eq_file}")
        if run is None:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        workflow.run_pre_equilibration(cfg, "complex", prep, None, info["barostat"], info.get("membrane_info") or {},
                                       seed, eq_file, run.device0, log, what=f"SepTop {side.upper()} pre-equilibration")
    with np.load(eq_file) as eq:
        _verify_digest(eq, digest, eq_file)
        if not workflow.check_equil_file(eq, eq_file, cfg, "complex", membrane, seed, log):
            raise WorkflowError(f"SepTop pre-equilibration in {eq_file} lacks its settings")
        if manual:
            origin["equil_sha256"] = _digest(eq_file)
        else:
            made_with = workflow.restraint_md_made_with(cfg, seed, membrane, eq)
        for i, file in enumerate(files):
            if file.exists():
                workflow.check_restraint_md_file(file, i, made_with, log)
            elif done.exists():
                raise WorkflowError(f"{done} lacks the SepTop MD in {file}")
        if done.exists():
            record = json.loads(done.read_text())
            body = {k: v for k, v in record.items() if k != "digest"}
            if (record.get("origin") != origin or record.get("digest") != workflow.record_digest(body)
                    or record["trajectories"] != [_digest(file) for file in files]):
                raise WorkflowError(f"{done} differs from the SepTop settings or MD. Use a new output.dir")
            workflow.check_restraint_start(record, done, eq)
            restraint = BoreschRestraint.from_dict(record["restraint"])
            log(f"SepTop {side.upper()}: using {done}")
        elif run is not None and manual:
            restraint, fluctuations = workflow.manual_boresch_restraint(
                rc.host_atoms, rc.guest_atoms, prep["ligand"], eq, len(prep["positions"]),
                rc.k_r_kcal_per_A2 * workflow.KCAL * 100, rc.k_angle_kcal_per_rad2 * workflow.KCAL,
                where=eq_file, force_constants=rc.force_constants, temperature_K=cfg.thermodynamics.temperature_K,
                input_pose=prep["positions"], input_box=prep["box"])
            record = {"origin": origin, "restraint": restraint.to_dict(), "trajectories": [],
                      "info": {"selection": "manual", "force_constants": rc.force_constants,
                               "fluctuations": fluctuations}}
            record["digest"] = workflow.record_digest(record)
        elif run is not None:
            from cufep.rbfe.leg import edge_ligands

            mol = edge_ligands(edge_dir, "complex")[0 if side == "a" else 1]
            log(f"SepTop {side.upper()}: selecting anchors from the physical complex")
            restraint, details, _ = workflow.restraint_from_interactions(
                cfg, run.job, folder, prep, mol, eq, membrane, seed, len(prep["positions"]), log,
                start=(prep["positions"], prep["box"]))
            record = {"origin": origin, "restraint": restraint.to_dict(), "info": details,
                      "trajectories": [_digest(file) for file in files]}
            record["digest"] = workflow.record_digest(record)
        else:
            return None
        problems = workflow.restraint_anchor_problems(restraint.host_atoms, restraint.guest_atoms, prep)
        if problems:
            raise WorkflowError(f"SepTop {side.upper()}: " + ", ".join(problems))
        if not done.exists():
            publish_text(done, json.dumps(record, indent=1))
        return record


def _endpoints(cfg, edge_dir: Path, repeat: int, run=None) -> dict | None:
    from cufep.rbfe.prep import load_end_states
    from cufep.rbfe.septop import pose_options

    leg = edge_dir / f"repeat_{repeat}" / "complex"
    folders = {s: leg / f"septop_{s}" for s in ("a", "b")}
    workflow.refuse_links_on_the_way(edge_dir, folders.values())
    eq_file = leg / "equil.npz"
    if not enabled(cfg, "complex"):
        if any(folder.exists() for folder in folders.values()):
            raise WorkflowError(f"{leg} already holds SepTop interaction MD. Use a new output.dir")
        if eq_file.exists() and cfg.alchemy.topology == "septop":
            with np.load(eq_file) as eq:
                _verify_digest(eq, workflow.record_digest(pose_options(cfg, "complex")), eq_file)
        return None
    downstream = eq_file.exists() or any((leg / p).exists() for p in ("schedule.yaml", "start_configs.npz", "hrex"))
    if downstream and (not eq_file.exists() or any(not (f / "restraint.json").exists() for f in folders.values())):
        raise WorkflowError(f"{leg} lacks SepTop restraints or the hybrid pre-equilibration. Use a new output.dir")
    manual = cfg.alchemy.septop_restraints.selection == "manual"
    if run is None and not manual and not any(folder.exists() for folder in folders.values()):
        return None
    end = load_end_states(edge_dir, "complex")
    settings = {s: _settings(cfg, s) for s in folders}
    if manual:
        # Check both index sets against the actual physical systems before either endpoint starts.
        for side, config in settings.items():
            rc = config.restraints
            problems = workflow.restraint_anchor_problems(rc.host_atoms, rc.guest_atoms, end[side])
            if problems:
                raise WorkflowError(f"SepTop {side.upper()} manual anchors: " + ", ".join(problems))
            try:
                workflow.check_manual_pose(config, end[side])
            except WorkflowError as exc:
                raise WorkflowError(f"SepTop {side.upper()} manual anchors: {exc}") from exc
    pair = {s: _endpoint(settings[s], edge_dir, repeat, s, f, end, run) for s, f in folders.items()}
    if eq_file.exists():
        with np.load(eq_file) as eq:
            _verify_digest(eq, workflow.record_digest(pair), eq_file)
    return pair if all(pair.values()) else None


def check_endpoints(cfg, edge_dir: Path, repeat: int) -> dict | None:
    """Check reuse before any write, even where the hybrid has no windows yet."""
    try:
        return _endpoints(cfg, Path(edge_dir), repeat)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, EOFError, BadZipFile) as exc:
        raise WorkflowError(f"cannot verify SepTop restraints in {edge_dir}, repeat {repeat}: {exc}") from exc


def run_endpoints(cfg, edge_dir: Path, repeat: int, run) -> dict:
    """Run the two independent searches on the devices of this job."""
    t0 = time.perf_counter()
    pair = _endpoints(cfg, Path(edge_dir), repeat, run)
    run.timed("septop_restraints", t0)
    return pair
