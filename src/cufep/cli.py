"""Command line interface."""
from __future__ import annotations

import sys
from pathlib import Path

import click

from cufep import __version__


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__)
def main() -> None:
    """cuFEP: absolute binding free energies on OpenMM (cuPotential backend by default).

    The only required inputs are a protein PDB and a ligand SDF with the ligand placed in
    the pocket:

    \b
        cufep init protein.pdb ligand.sdf -o config.yaml
        cufep plan config.yaml      # show what will be done, without simulating
        cufep run config.yaml       # run (or resume) everything
    """


@main.command()
@click.argument("protein", type=click.Path(exists=True, dir_okay=False))
@click.argument("ligand", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", default="config.yaml", show_default=True, help="YAML file to write.")
@click.option("--full", is_flag=True, help="Write every setting with its default instead of the minimal file.")
def init(protein: str, ligand: str, output: str, full: bool) -> None:
    """Write a configuration for PROTEIN (PDB) and LIGAND (SDF)."""
    _init_input(protein, ligand, output, full, relative=False)


def _init_input(protein: str, ligand: str, output: str, full: bool, *, relative: bool) -> None:
    import yaml

    from cufep.files import publish_text

    out = Path(output)

    def rel(p):
        if Path(p).resolve().is_relative_to(out.resolve().parent):
            return str(Path(p).resolve().relative_to(out.resolve().parent))
        return str(Path(p).resolve())

    command = "cufep rbfe init" if relative else "cufep init"
    key = "ligands" if relative else "ligand"
    prefix = "rbfe_" if relative else ""
    data = {"system": {"protein": rel(protein), key: rel(ligand)},
            "output": {"dir": f"runs/{prefix}{Path(ligand).stem}"}}
    if full:
        from cufep.config.schema import Config
        from cufep.config.template import full_template
        from cufep.rbfe.config import RbfeConfig

        text = full_template((RbfeConfig if relative else Config).model_validate(data))
    else:
        text = ("# cuFEP configuration. Everything not listed here uses its default or is chosen\n"
                f"# automatically. `{command} --full` writes all settings.\n" + yaml.safe_dump(data, sort_keys=False))

    publish_text(out, text)
    click.echo(f"wrote {out}")


def _load(config: str):
    from cufep.config.schema import load_config_with_notices
    try:
        cfg, notices = load_config_with_notices(config)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(f"{config}: {exc}") from exc
    for notice in notices:
        click.echo(f"note: {config}: {notice}", err=True)
    return cfg


def _apply_overrides(cfg, repeats, production_ns, gpus, output, backend):
    if repeats is not None:
        cfg.sampling.repeats = repeats
    if production_ns is not None:
        cfg.sampling.production_ns = float(production_ns)
    if gpus:
        cfg.resources.gpus = "auto" if gpus == "auto" else [int(x) for x in gpus.split(",")]
    if output:
        cfg.output.dir = Path(output)
    if backend:
        cfg.backend.name = backend
    return cfg


def lambda_window_table(cfg) -> str:
    """The lambda windows a run with this configuration uses, per leg and stage."""
    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.schedule import stage_values
    from cufep.config.schema import WindowsConfig

    def runs(leg: str) -> tuple[str, ...]:
        """The stages the leg runs: a complex leg on a path other than `sequential` has no restrain stage, and the
        table gives the windows it runs (the owner's review of 063b8b5)."""
        return LegPath(leg, cfg.alchemy.restraint_schedule, cfg.alchemy.torsion_softening).stages

    def of_leg(windows, leg: str) -> dict:
        return {name: spec for name, spec in windows.for_leg(leg).items() if name in runs(leg)}

    ls = cfg.lambda_schedule
    lines = ["# lambda windows"]
    if ls.file is not None:
        return "\n".join(lines + [f"taken from {ls.file}"])
    adaptive = ls.precalculated_legs()
    if adaptive:
        a = ls.adaptive
        fixed = [leg for leg in ("complex", "solvent") if ls.mode_of(leg) == "fixed"]

        def per_leg(text) -> str:
            """What ``text`` says of a leg: once if the legs agree, else leg by leg."""
            texts = {leg: text(leg) for leg in adaptive}
            if len(set(texts.values())) == 1:
                return texts[adaptive[0]]
            return "; ".join(f"{leg} leg {t}" for leg, t in texts.items())

        def threshold(leg: str) -> str:
            alone = " (the overlap of the two windows alone)" if a.matrix(leg) == "pair" else ""
            return f"at or below {a.threshold(leg):g}{alone}"

        lines += [
            "mode adaptive" + (f" in the {adaptive[0]} leg" if fixed else "")
            + ": adaptive lambda scheduling decides the windows in a precalculation.",
            ("  BAR only, with a fixed number of windows in each stage."
             if a.placement_method == "bar" else
             f"  a window is added where the overlap of neighbouring windows is {per_leg(threshold)};"),
            f"  {per_leg(lambda leg: str(a.candidates_of(leg)))} candidate lambda values per stage; "
            "MD per new window: "
            + "; ".join(
                f"{leg} leg {a.window(leg):g} ps"
                + (f" after {a.equilibration(leg):g} ps of equilibration" if a.equilibration(leg) > 0 else "")
                for leg in adaptive
            )
            + ";",
            "  start: "
            + "; ".join(
                f"{leg} leg " + ", ".join(
                    # a number of evenly spaced windows, or the lambda values that were given
                    f"{k} {v}" if isinstance(v, int) else f"{k} {len(v)} ({' '.join(f'{x:g}' for x in v)})"
                    for k, v in of_leg(a.initial_windows, leg).items())
                for leg in adaptive
            )
            + "; at most " + " / ".join(f"{getattr(a.max_windows, leg)} ({leg})" for leg in adaptive) + " windows.",
            (f"mode fixed in the {fixed[0]} leg: its windows below are used (those of the {adaptive[0]} leg are "
             "for reference)." if fixed else "The windows of mode fixed, for reference:"),
        ]
    elif len(ls.placed_legs()) < 2 and any(ls.mode_of(leg) == "fixed" for leg in ("complex", "solvent")):
        lines.append("mode fixed" + ("" if all(ls.mode_of(leg) == "fixed" for leg in ("complex", "solvent")) else
                                     " in the " + " and the ".join(leg for leg in ("complex", "solvent")
                                                                   if ls.mode_of(leg) == "fixed") + " leg")
                     + ": the windows below are used.")
    placed = ls.placed_legs()
    if placed:
        lines.append(f"mode thermodynamic_length in the {' and the '.join(placed)} leg: the windows below are its "
                     "first placement; as many per stage are then placed at equal steps of the thermodynamic "
                     "length that placement measures.")
    table = [leg for leg in ("complex", "solvent") if ls.mode_of(leg) == "reference_table"]
    if table:
        lines.append(f"mode reference_table in the {' and the '.join(table)} leg: the rows of the reference table of "
                     "its path are its windows (shown below for that leg).")
    recommended = WindowsConfig()
    for leg in ("complex", "solvent"):
        # the windows the leg really gets: the rows of its reference table where that is its mode, else the given
        # ones, in both cases only of the stages it runs (the owner's reviews of 063b8b5 and cf59499)
        given = (LegPath(leg, cfg.alchemy.restraint_schedule,
                         cfg.alchemy.torsion_softening).reference_windows() if leg in table
                 else of_leg(ls.windows, leg))
        total, stages = 0, given
        for stage, spec in stages.items():
            values = stage_values(spec, recommended.for_leg(leg)[stage])
            total += len(values)
            lines.append(f"  {leg:8s} {stage:10s} {len(values):2d}: " + " ".join(f"{v:g}" for v in values))
        lines.append(
            f"  {leg:8s} {'total':10s} {total - (len(stages) - 1):2d} (stage boundaries are shared)"
        )
    r2 = cfg.sampling.rest2
    if r2.scale > 1.0:
        region = (
            "the ligand"
            if r2.region == "ligand" and not r2.residues
            else (
                "the ligand and protein residues"
                + (f" within {r2.pocket_cutoff_nm:g} nm of it" if r2.region == "pocket" else "")
                + (f" ({', '.join(r2.residues)})" if r2.residues else "")
            )
        )
        if r2.region == "protein":
            region = "the ligand and the entire protein"
        if r2.region == "sidechains":
            region = f"the ligand and side chains within {r2.pocket_cutoff_nm:g} nm of it"
            if r2.residues:
                region += f" plus side chains of {', '.join(r2.residues)}"
        if r2.atoms:
            region += f" plus atoms {', '.join(r2.atoms)}"
        lines += ["# REST2", f"hot region: {region}; {r2.scale:g} times the temperature in the middle of each leg, "
                             "unscaled in the first and the last lambda window."]
    else:
        lines += ["# REST2", "off (sampling.rest2.scale is 1)."]
    return "\n".join(lines)


def restraint_selection_lines(cfg) -> str:
    """How a run with this configuration chooses the Boresch restraint of the complex leg."""
    from cufep.config.schema import analysed_frames, frames_needed

    rc = cfg.restraints
    lines = ["# restraint"]
    if rc.selection == "interactions":
        ri = rc.interactions
        n = analysed_frames(cfg)
        lines += [
            "selection interactions: the anchors are chosen from the protein-ligand interactions of unrestrained MD.",
            f"  {ri.trajectories} trajectories of {ri.length_ns:g} ns from the pose that was given (held while the "
            "solvent settles), a frame "
            f"every {ri.frame_interval_ps:g} ps, the first {ri.discard_ns:g} ns of each left out: {n} frames;",
            f"  on the backend of the leg ({cfg.backend.name}, fallback {cfg.backend.fallback});",
            *(["  of the complex in the bilayer; the alchemical run is made on the complex in water "
               "(membrane.complex_leg: water);"] if cfg.membrane.for_restraint_only else []),
            f"  an interaction is kept in {frames_needed(n, ri.min_frame_fraction)} frames or more "
            f"({ri.min_frame_fraction:g}), anchor angles within {ri.angle_range_deg[0]:g} to "
            f"{ri.angle_range_deg[1]:g} degrees;",
            f"  without one: the backbone within {ri.fallback_cutoff_nm:g} nm of the ligand in "
            f"{frames_needed(n, ri.fallback_frame_fraction)} frames or more ({ri.fallback_frame_fraction:g}).",
        ]
    elif rc.selection == "manual":
        lines.append(f"selection manual: host atoms {rc.host_atoms}, guest atoms {rc.guest_atoms}.")
    else:
        lines.append("selection auto: the anchors with the smallest fluctuations over the frames of the "
                     "pre-equilibration.")
    return "\n".join(lines)


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
def plan(config: str) -> None:
    """Resolve automatic settings and check the inputs, without simulating."""
    from cufep import run as driver
    from cufep.config.schema import dump_config

    cfg = _load(config)
    try:
        resolved, report, _protein, ligands = driver.plan(cfg, click.echo)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    click.echo("")
    click.echo(report.to_markdown())
    click.echo(f"ligands ({len(ligands)}): " + ", ".join(f"{lig.name} [{lig.formal_charge:+d}]" for lig in ligands))
    _optional_sampling(resolved)
    click.echo("\n" + lambda_window_table(resolved))
    click.echo("\n" + restraint_selection_lines(resolved))
    click.echo("\n# resolved configuration\n" + dump_config(resolved))


def _optional_sampling(cfg):
    if cfg.analysis.compound_experiment is not None:
        click.echo(f"Compound experiment from {cfg.analysis.compound_experiment}")
    if cfg.system.experiment is not None:
        click.echo(f"Ligand experiment from {cfg.system.experiment}")
    if cfg.analysis.state_populations:
        groups = cfg.analysis.state_populations
        click.echo(f"Solution populations at pH {cfg.thermodynamics.ph:g} for "
                   + ", ".join(f"{g.compound} ({', '.join(g.states())})" for g in groups))
    a, g = cfg.lambda_schedule.adaptive, cfg.sampling.gcmc
    if a.bar_rounds:
        how = "BAR only" if a.placement_method == "bar" else "BAR then overlap"
        click.echo(f"{how}, up to {a.bar_rounds} BAR placement iterations per stage")
    if g.ncmc:
        ps = g.ncmc.stages * g.ncmc.steps_per_stage * cfg.dynamics.timestep_fs / 1000
        click.echo(f"complex GCNCMC every {g.interval_ps:g} ps, {g.attempts} trial(s) of {ps:g} ps each")


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--repeats", type=int, help="Override sampling.repeats.")
@click.option("--production-ns", type=float, help="Override sampling.production_ns (both legs).")
@click.option("--gpus", help="Override resources.gpus: 'auto' or a comma separated list of CUDA device numbers "
                             "(as CUDA_VISIBLE_DEVICES leaves them).")
@click.option("--backend", type=click.Choice(["cupotential", "openmm"]), help="Override backend.name.")
@click.option("-o", "--output", help="Override output.dir.")
@click.option("--ligand", "ligands", multiple=True,
              help="Run only this ligand (may be given more than once). The other ligands keep their results.")
@click.option("--leg", "legs", multiple=True, type=click.Choice(["complex", "solvent"]),
              help="Run only this leg (may be given more than once). The other leg keeps its result.")
@click.option("--reschedule", is_flag=True,
              help="Determine the lambda windows again and start the legs anew; the windows and samples a leg "
                   "already has are moved to previous_<n>/ in its directory.")
def run(config: str, repeats, production_ns, gpus, backend, output, ligands, legs, reschedule: bool) -> None:
    """Run (or resume) the calculation described by CONFIG.

    Run again in the same output directory, a leg goes on from where it stopped: an unfinished
    leg resumes, and a finished leg runs on if the production is now longer
    (sampling.production_ns or --production-ns). To run one flagged leg again, combine --ligand
    and --leg with --production-ns (longer) or --reschedule (lambda windows determined again).
    """
    from cufep import run as driver

    cfg = _apply_overrides(_load(config), repeats, production_ns, gpus, output, backend)
    try:
        summary = driver.run(cfg, reschedule=reschedule, only_ligands=ligands, only_legs=legs)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    for note in driver.waiting_for_partner(summary):
        click.echo(f"note: {note}")
    failed = driver.failed_legs(summary)
    if failed:
        click.echo("failed: " + "; ".join(failed), err=True)
        sys.exit(1)


@main.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--config", "config", type=click.Path(exists=True, dir_okay=False),
              help="Take the settings of the analysis from this configuration instead of those the leg was "
                   "analysed with (its analysis section and the levels for the notes on the bilayer and the pose; "
                   "nothing else of it is used).")
@click.option("--equilibration-ns", type=float,
              help="Length of the equilibration per lambda window. Needed only for a run of an earlier version "
                   "that was interrupted: it did not record where its production begins.")
@click.option("--equilibration-iterations", type=click.IntRange(min=0),
              help="The same as a number of iterations, exactly (where the length of an iteration that run asked "
                   "for is not recorded and the one it had differs from it by a fraction of a step).")
def analyze(directory: str, config, equilibration_ns, equilibration_iterations) -> None:
    """Analyse a finished, running or interrupted leg directory (the one containing hrex/).

    The analysis uses the settings of the leg's own run (overlap level, numbers of points and
    blocks, tail correction ...), so that it says what the run said: those its result records,
    for a leg without a result those its run stored with the samples before it began, else
    those of the result it had before. --config gives others. Temperature and the length of an
    iteration are always those of the samples. Only prints; no result file is written or changed.
    """
    from cufep import jsonio
    from cufep.workflow import WorkflowError, analyse_leg_directory

    root = Path(directory)
    if (root / "resolved_config.yaml").is_file() and not (root / "hrex").exists():
        from cufep.analysis.populations import analyse_absolute_directory

        if any(v is not None for v in (config, equilibration_ns, equilibration_iterations)):
            raise click.ClickException("the compound analysis uses the recorded settings. Use a leg for overrides")
        try:
            click.echo(jsonio.dumps(analyse_absolute_directory(root), indent=2))
        except (KeyError, ValueError, OSError, WorkflowError) as exc:
            raise click.ClickException(str(exc)) from exc
        return
    try:
        done = analyse_leg_directory(directory, _load(config) if config is not None else None, equilibration_ns,
                                     equilibration_iterations)
    except WorkflowError as exc:
        raise click.ClickException(str(exc)) from exc
    result, samples, n_equilibration = done["result"], done["samples"], done["n_equilibration"]
    attrs = samples["attrs"]
    source = f"--config {config}" if config is not None else done["source"]
    out = {
        k: v
        for k, v in result["analysis"].items()
        if k not in ("f_k", "df_k", "overlap_matrix", "overlap_used_matrix", "overlap_used_weighted_by_number")
    }
    out.update(n_equilibration_iterations=n_equilibration, n_iterations_stored=int(samples["u"].shape[0]))
    if result.get("equilibration_detected") is not None:
        # analysis.detect_equilibration: what the detection left out after the equilibration of the run
        out["equilibration_detected"] = result["equilibration_detected"]
    if "n_planned_iterations" in attrs:
        out["n_planned_iterations"] = int(attrs["n_planned_iterations"])
    # the radii of the tail correction that were really used: the outer one the samples recorded
    # their tail energies to, the inner one their interactions were cut off at
    out.update(lrc_long_cutoff_nm=result.get("lrc_long_cutoff_nm"), lrc_cutoff_nm=attrs.get("lrc_cutoff_nm"))
    # (the free energy along the path of the leg: of decoupling in a leg of the ABFE, of switching the restraint on
    # the receptor on in a leg that confines it)
    free_energy = "delta_g_decouple" if "delta_g_decouple" in result else "delta_g"
    out.update({free_energy: result[free_energy]}, lrc=result["lrc"], lrc_method=result["lrc_method"],
               quality=result["quality"], notes=result["notes"], analysis_record=result["analysis_record"],
               analysis_settings_from=source)
    if result.get("restraint_choice") is not None:
        # what a restraint chosen from interactions rests on, as the result of the leg has it
        out["restraint_choice"] = result["restraint_choice"]
    click.echo(jsonio.dumps(out, indent=1))


@main.command()
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--ligand", help="Ligand name (default: the first one in the SDF).")
@click.option("--device", type=int, default=0, show_default=True)
@click.option("-o", "--output", help="Override output.dir.")
def validate(config: str, ligand, device: int, output) -> None:
    """Compare the two backends' alchemical energies for the system in CONFIG.

    Prints the differences between the states as numbers, without a verdict; ends with an error
    if a leg could not be compared."""
    from cufep.validate import validate as run_validation

    cfg = _apply_overrides(_load(config), None, None, None, output, None)
    try:
        ok = run_validation(cfg, ligand, device, click.echo)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    sys.exit(0 if ok else 1)


@main.group()
def rbfe() -> None:
    """Relative binding free energies of a network of ligands (its own YAML; docs/rbfe.md).

    \b
        cufep rbfe init protein.pdb ligands.sdf --full
        cufep rbfe plan config.yaml     # ligands, edges and mappings, without simulating
        cufep rbfe validate config.yaml # compare the backends on both hybrid legs
        cufep rbfe run config.yaml      # run (or resume) every edge
        cufep rbfe analyze OUTPUT_DIR   # the ddG and dG from the results the legs have
    """


@rbfe.command("init")
@click.argument("protein", type=click.Path(exists=True, dir_okay=False))
@click.argument("ligands", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", default="config.yaml", show_default=True, help="YAML file to write.")
@click.option("--full", is_flag=True, help="Include defaults and the optional controls for relative runs.")
def rbfe_init(protein: str, ligands: str, output: str, full: bool) -> None:
    """Write an input for PROTEIN (PDB) and LIGANDS (SDF with two or more poses)."""
    _init_input(protein, ligands, output, full, relative=True)


def _load_rbfe(config: str):
    from cufep.rbfe.config import load_rbfe_config

    try:
        return load_rbfe_config(config)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(f"{config}: {exc}") from exc


def _suggest_flip_axes(cfg, ligands, edges):
    """Append a pasteable YAML document. A recommendation never changes this plan."""
    import yaml

    from cufep.rbfe.mapping import edge_mapping
    from cufep.sampling.terminal_flip import suggested_axes

    by_name = {lig.name: lig for lig in ligands}
    entries = []
    for a, b in edges:
        first, second = by_name[a], by_name[b]
        mapping, _ = edge_mapping(cfg, first, second)
        choices = suggested_axes(first.to_rdkit(), second.to_rdkit(), mapping)
        if not choices:
            continue
        for (end, anchor, pivot), degrees in choices:
            click.echo(f"{a} -> {b}  {end}[{anchor} -> {pivot}]  ±{degrees}°")
        entries.append({"edge": [a, b], "axes": [list(axis) for axis, _ in choices]})
    if not entries:
        click.echo("No eligible nonaromatic flip axes.")
        return
    axes = {"axes": entries[0]["axes"]} if len(edges) == 1 else {"axes_by_edge": entries}
    click.echo("Suggested axes (zero-based SDF indices). Explicit axes replace automatic aromatic flips on that edge.")
    click.echo(yaml.safe_dump({"sampling": {"terminal_flip": {"enabled": True, **axes}}},
                              sort_keys=False, explicit_start=True, default_flow_style=None), nl=False)


@rbfe.command("plan")
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--suggest-flip-axes", is_flag=True, help="Print candidate nonaromatic terminal flip axes as YAML.")
def rbfe_plan(config: str, suggest_flip_axes: bool) -> None:
    """Show the ligands, the edges and their atom mappings of CONFIG, without simulating."""
    from cufep.rbfe.run import edges_of, experiment_of, ligands_of, mapped_edges, resolve_single_edge

    rcfg = _load_rbfe(config)
    try:
        rcfg = resolve_single_edge(rcfg, click.echo)
        ligands = ligands_of(rcfg)
        experiment = experiment_of(rcfg, ligands)
        edges, _how = edges_of(rcfg, ligands, click.echo)
        rows = mapped_edges(rcfg, ligands, edges)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    for lig in ligands:
        exp = experiment.get(lig.name)
        click.echo(f"ligand {lig.name}: {lig.n_atoms} atoms"
                   + (f", experiment {exp:.2f} kcal/mol" if exp is not None else ""))
    click.echo("Each edge keeps its topology throughout both legs. No switching during simulation.")
    for r in rows:
        if r["lomap_score"] is None:
            click.echo(f"edge {r['ligand_a']} -> {r['ligand_b']}: SepTop, no shared ligand atoms")
            anchors = rcfg.alchemy.septop_restraints
            if anchors.selection == "interactions":
                md = anchors.interactions
                click.echo(f"SepTop Boresch selection from MD of each physical endpoint: "
                           f"2 × {md.trajectories} × {md.length_ns:g} ns per repeat "
                           f"(discard {md.discard_ns:g} ns per trajectory), plus pre-equilibration")
            elif anchors.selection == "manual":
                click.echo("SepTop manual Boresch anchors, measured from each physical endpoint's pre-equilibration")
            else:
                click.echo("SepTop Boresch selection from the two prepared poses")
            continue
        click.echo(f"edge {r['ligand_a']} -> {r['ligand_b']}: hybrid, {r['mapped']} atoms mapped, "
                   f"{r['unique_a']} unique to "
                   f"{r['ligand_a']}, {r['unique_b']} unique to {r['ligand_b']}; LOMAP score {r['lomap_score']:.2f}")
    if len(edges) == 1:
        a, b = edges[0]
        charges = {lig.name: lig.formal_charge for lig in ligands}
        click.echo(f"ddG = dG({b}) - dG({a}), complex and solvent, {rcfg.sampling.repeats} repeat(s). "
                   f"Charge {charges[a]:+d} -> {charges[b]:+d} e")
    if rcfg.alchemy.charge_change != "reject":
        click.echo(f"charge-changing edges use {rcfg.alchemy.charge_change} in both legs")
    _optional_sampling(rcfg)
    swap = rcfg.sampling.water_swap
    if swap.enabled:
        click.echo(f"complex Water-Swap every {swap.interval_ps:g} ps, centre {swap.center_atom}, "
                   f"prepared radius {swap.radius_nm:g} nm")
    if rcfg.sampling.terminal_flip.axes:
        click.echo(f"terminal flip axes in both legs: {rcfg.sampling.terminal_flip.axes}")
    for item in rcfg.sampling.terminal_flip.axes_by_edge:
        click.echo(f"terminal flip axes in both legs of {item.edge[0]} -> {item.edge[1]}: {item.axes}")
    ls = rcfg.lambda_schedule
    if ls.file is not None:
        from cufep.rbfe.leg import external_windows
        from cufep.rbfe.prep import edge_name

        click.echo(f"lambda windows: given by {ls.file}")
        for a, b in edges:
            name = edge_name(a, b)
            for r in range(rcfg.sampling.repeats):
                for leg in ("complex", "solvent"):
                    windows = external_windows(rcfg, name, leg, r)
                    click.echo(f"  {name} repeat {r} {leg}: {windows.stage_lambda}")
    elif ls.mode == "thermodynamic_length":
        click.echo("lambda windows: thermodynamic_length, two placements per leg from these candidates")
        for leg in ls.placed_legs():
            click.echo(f"  {leg}: {ls.length_start(leg)}")
    elif ls.mode == "adaptive":
        a = ls.adaptive
        threshold = "" if a.placement_method == "bar" else f", overlap threshold {a.overlap_threshold:g}"
        click.echo(f"lambda windows: adaptive from {a.initial_windows}{threshold} ({a.legs} leg decides)")
    else:
        click.echo(f"lambda windows: {ls.mode}, {ls.windows_text()}")
    click.echo(f"per window {rcfg.sampling.equilibration('complex'):g} ns equilibration and "
               f"{rcfg.sampling.production_text()} ns production; dG of every ligand from the edges, relative to the "
               + ("mean of the experimental values of " + ", ".join(experiment) if experiment
                  else "mean of the network"))
    if rcfg.analysis.compound_experiment is not None:
        click.echo("Compound estimates will be aligned to the experimental mean after state integration.")
    if rcfg.sampling.terminal_flip.axes == "auto":
        click.echo("Automatic nonaromatic flips supplement the aromatic moves. "
                   "Only eligible distinct bonds are used after preparation.")
    if suggest_flip_axes:
        _suggest_flip_axes(rcfg, ligands, edges)


@rbfe.command("validate")
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--edge", help="Directed A~B label. The default is the first planned edge.")
@click.option("--device", type=click.IntRange(min=0), default=0, show_default=True)
@click.option("--stock-only", is_flag=True, help="Compare direct and fast energies on stock OpenMM only.")
@click.option("-o", "--output", help="Parent directory for a new validation directory.")
def rbfe_validate(config: str, edge, device: int, stock_only: bool, output) -> None:
    """Compare direct energies, forces and fast energy evaluations on both legs of an edge."""
    from cufep.validate import validate_rbfe

    cfg = _load_rbfe(config)
    if output is not None:
        cfg.output.dir = Path(output)
    try:
        ok = validate_rbfe(cfg, edge, device, click.echo, stock_only=stock_only)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    sys.exit(0 if ok else 1)


@rbfe.command("run")
@click.argument("config", type=click.Path(exists=True, dir_okay=False))
@click.option("--production-ns", type=float, help="Override sampling.production_ns.")
@click.option("--gpus", help="Override resources.gpus: 'auto' or a comma separated list of CUDA device numbers.")
@click.option("--backend", type=click.Choice(["cupotential", "openmm"]), help="Override backend.name.")
@click.option("-o", "--output", help="Override output.dir.")
@click.option("--edge", "edges", multiple=True, help="Run only this edge (A~B); repeat for several.")
@click.option("--leg", "legs", multiple=True, type=click.Choice(["complex", "solvent"]),
              help="Run only this leg of the edges; the other keeps the result it has.")
@click.option("--reschedule", is_flag=True, help="Determine the lambda windows of the legs that run again.")
def rbfe_run(config: str, production_ns, gpus, backend, output, edges, legs, reschedule: bool) -> None:
    """Run (or resume) the relative calculation described by CONFIG."""
    from cufep.rbfe.run import failed_edges, run_rbfe

    rcfg = _load_rbfe(config)
    if production_ns is not None:
        rcfg.sampling.production_ns = float(production_ns)
    if gpus:
        rcfg.resources.gpus = "auto" if gpus == "auto" else [int(x) for x in gpus.split(",")]
    if output:
        rcfg.output.dir = Path(output)
    if backend:
        rcfg.backend.name = backend
    try:
        summary = run_rbfe(rcfg, reschedule=reschedule, only_edges=list(edges) or None, only_legs=list(legs) or None)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    missing = failed_edges(summary)
    if missing:
        click.echo("no ddG: " + ", ".join(missing), err=True)
    # the exit code is that of the jobs of this run: a run of some legs that all succeeded is not a failure, a
    # failed repeat next to one that gave the ddG is (review of PR #17)
    failed = summary.get("failed_in_this_run") or []
    if failed:
        click.echo("failed in this run: " + ", ".join(failed), err=True)
        sys.exit(1)


@rbfe.command("analyze")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--write", is_flag=True,
              help="Also write edges.csv, ligands.csv and summary.json of DIRECTORY again, as a run writes them.")
def rbfe_analyze(directory: str, write: bool) -> None:
    """Print the ddG of the edges and the dG of the ligands of the output DIRECTORY of a relative run, from the
    results its legs have. Writes nothing unless --write is given: then the tables and the summary of the run are
    made again by this version (what it records of an edge beyond an earlier one: the LOMAP score, the windows
    with few independent samples, the grand canonical moves of water), under the lock of the directory; refused
    where the directory holds results whose legs are not in it."""
    from cufep.rbfe.run import analyse_directory, result_lines, rewrite_results

    try:
        summary = rewrite_results(Path(directory)) if write else analyse_directory(Path(directory))
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    for line in result_lines(summary):
        click.echo(line)


@main.group()
def benchmark() -> None:
    """Run and compare the built-in binding benchmarks."""


@benchmark.command("reuse-solvent")
@click.argument("source", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("target", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Validate all source legs without copying them.")
def benchmark_reuse_solvent(source: Path, target: Path, dry_run: bool) -> None:
    """Seed fresh full RBFE configs with a matching control's solvent samples."""
    from cufep.benchmarks.reuse import reuse_solvent
    try:
        records = reuse_solvent(source, target, dry_run=dry_run)
        click.echo(f"{'Validated' if dry_run else 'Copied'} {len(records)} solvent legs.")
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc


@benchmark.command("audit")
@click.argument("root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path),
              help="Write the per-state, per-edge and residue inventory as JSON.")
def benchmark_audit(root: Path, output) -> None:
    """Inspect a public benchmark checkout or its structure_inputs directory without MD."""
    from cufep.benchmarks.audit import audit_report
    try:
        click.echo(audit_report(root, output))
    except (ValueError, OSError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc


@benchmark.command("list")
def benchmark_list() -> None:
    """Show the benchmark sets."""
    from cufep.benchmarks.runner import load_registry, read_reference
    for name, entry in load_registry().items():
        if "states" in entry:
            from cufep.benchmarks.published import files
            ready = all(p.is_file() for p in files(entry).values())
            count = f"{entry['states']} states"
            if "edges" in entry:
                count += f", {entry['edges']} directed edges"
            click.echo(f"{name}: {entry['title']} ({count})" + ("" if ready else " [inputs not imported]"))
            continue
        click.echo(
            f"{name}: {entry['title']} ({len(read_reference(name))} ligands; subset: {', '.join(entry['subset'])})"
        )


_PROTOCOL = click.option("--protocol", type=click.Choice(["abfe", "rbfe"]), default="abfe", show_default=True,
                         help="abfe: absolute binding free energies of every ligand (`cufep run`); rbfe: relative "
                              "binding free energies on the published or LOMAP network (`cufep rbfe`).")


_SETTINGS = click.option("--settings", "settings_file", type=click.Path(exists=True, dir_okay=False),
                         help="A YAML of settings put on top of those of the set's example, e.g. "
                              "'forcefield: {ligand: openff-2.3.0}' (not system or output: the benchmark gives them).")


@benchmark.command("plan")
@click.argument("name")
@click.option("--tier", type=click.Choice(["smoke", "subset", "full"]), default="full", show_default=True)
@click.option("--protocol", type=click.Choice(["rbfe", "abfe"]), default="rbfe", show_default=True)
@_SETTINGS
def benchmark_plan(name: str, tier: str, protocol: str, settings_file) -> None:
    """Check the benchmark selections and settings without writing files or running MD."""
    from cufep.benchmarks.configs import _given, check_full_absolute, set_configuration
    from cufep.benchmarks.relative import plan_lines
    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig
    from cufep.run import check_protein_selectors
    from cufep.workflow import check_ligand, ligands_of_run

    if protocol == "rbfe" and tier == "subset":
        raise click.ClickException("a relative benchmark has the tiers smoke and full")
    try:
        data = set_configuration(name, protocol, tier, None, _given(protocol, settings_file, None))
        if protocol == "abfe":
            cfg = Config.model_validate(data)
            check_protein_selectors(cfg)
            ligands = ligands_of_run(cfg)
            for ligand in ligands:
                check_ligand(ligand, cfg)
            if tier == "full":
                check_full_absolute(name, [lig.name for lig in ligands], cfg.sampling.repeats)
            lines = [f"benchmark {name}, tier {tier}, absolute: {len(ligands)} ligand(s)",
                     *(f"{lig.name} [{lig.formal_charge:+d}]" for lig in ligands)]
        else:
            cfg = RbfeConfig.model_validate(data)
            lines = plan_lines(name, tier, cfg)
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    for line in lines:
        click.echo(line)
    sampling = cfg.sampling
    click.echo(f"{sampling.repeats} repeat(s), production per window: "
               f"complex {sampling.production('complex'):g} ns, solvent {sampling.production('solvent'):g} ns")
    click.echo(f"charge change: {cfg.alchemy.charge_change}, REST2 region: {sampling.rest2.region}, "
               f"GCMC: {sampling.gcmc.enabled}, Water-Swap: {sampling.water_swap.enabled}")
    _optional_sampling(cfg)


_TIER = click.option("--tier", type=click.Choice(["smoke", "subset", "full"]), default=None,
                     help="smoke: one ligand (rbfe: one edge), very short; subset: five ligands (abfe only); full: "
                          "every ligand. Default: smoke, or that of the files in the directory.")
_SET_PROTOCOL = click.option("--protocol", type=click.Choice(["abfe", "rbfe"]), default=None,
                             help="abfe: absolute binding free energies of every ligand (`cufep run`); rbfe: relative "
                                  "binding free energies on the published or LOMAP network (`cufep rbfe`). Default: "
                                  "abfe, or that of the files in the directory.")
_OUTPUT = click.option("-o", "--output", help="Directory of the set (default: runs/benchmark_<name>_<tier>, "
                                              "runs/benchmark_rbfe_<name>_<tier> with --protocol rbfe); its "
                                              "configuration files are in <directory>/configs.")
_GPUS = click.option("--gpus", help="'auto' or a comma separated list of CUDA device numbers.")
_REPEATS = click.option("--repeats", type=int, help="The number of repeats (abfe).")


def _benchmark_set(name: str, tier, protocol, output) -> tuple[str, str, Path]:
    """(tier, protocol, directory). Where the directory holds the files of a set, the tier and the protocol are theirs
    (the process of the set checks them again inside its lock; review of 4b40bcb: `run --tier full` ran the files of a
    smoke tier)."""
    import yaml

    from cufep.benchmarks.configs import INDEX, config_dir

    out = Path(output) if output else Path("runs") / (
        f"benchmark_rbfe_{name}_{tier or 'smoke'}" if protocol == "rbfe" else f"benchmark_{name}_{tier or 'smoke'}")
    path = config_dir(out) / INDEX
    if not path.exists():
        return tier or "smoke", protocol or "abfe", out
    index = yaml.safe_load(path.read_text())
    return tier or index["tier"], protocol or index["protocol"], out


def _benchmark_settings(name: str, tier: str, repeats, gpus, protocol: str) -> dict:
    """The settings of ``--repeats`` and ``--gpus``, for the files of the set; the notices of the set's example."""
    if protocol == "rbfe":
        if repeats is not None:
            raise click.ClickException("--repeats is a setting of the absolute benchmark; a relative benchmark runs "
                                       "the repeats of its example")
        if tier == "subset":
            raise click.ClickException("a relative benchmark has the tiers smoke and full")
    if protocol == "abfe":
        from cufep.benchmarks.runner import example_notices

        try:
            example, notices = example_notices(name)
        except (ValueError, KeyError) as exc:
            raise click.ClickException(str(exc)) from exc
        for notice in notices:
            click.echo(f"note: {example}: {notice}", err=True)
    settings: dict = {}
    if repeats is not None:
        settings["sampling"] = {"repeats": int(repeats)}
    if gpus:
        settings["resources"] = {"gpus": "auto" if gpus == "auto" else [int(x) for x in gpus.split(",")]}
    return settings


@benchmark.command("configs")
@click.argument("name")
@_TIER
@_OUTPUT
@_SETTINGS
@_GPUS
@_REPEATS
@_SET_PROTOCOL
def benchmark_configs(name: str, tier, output, settings_file, gpus, repeats, protocol) -> None:
    """Write the configuration files of benchmark NAME, one for each compound of the set (a ligand; with --protocol
    rbfe an edge of its network), without running anything. `cufep benchmark run` runs them as they are."""
    from cufep.benchmarks.configs import write_files

    try:
        tier, protocol, out = _benchmark_set(name, tier, protocol, output)
        settings = _benchmark_settings(name, tier, repeats, gpus, protocol)
        folder = write_files(name, protocol, tier, out, settings_file, settings,
                             log=lambda line: click.echo(line, err=True))
    except click.ClickException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    click.echo(f"configuration files written to {folder}")


@benchmark.command("run")
@click.argument("name")
@_TIER
@_OUTPUT
@_SETTINGS
@_GPUS
@_REPEATS
@click.option("--edge", "edges", multiple=True,
              help="rbfe: run only the configuration file of this edge (A~B); repeat for several. The results of the "
                   "other edges in the directory are combined with it.")
@_SET_PROTOCOL
def benchmark_run(name: str, tier, output, settings_file, gpus, repeats, edges, protocol) -> None:
    """Run benchmark NAME (resumable): the configuration files of its compounds one after another, each as a run of
    that compound alone, the next one prepared while one runs, then the results and the report of the set, all inside
    the lock of its directory. The files are written first if the directory has none (as `cufep benchmark configs`
    writes them); files that are there are run as they are."""
    from cufep.benchmarks.configs import run_benchmark

    try:
        tier, protocol, out = _benchmark_set(name, tier, protocol, output)
        if edges and protocol != "rbfe":
            raise click.ClickException("--edge is an option of a relative benchmark (--protocol rbfe)")
        settings = _benchmark_settings(name, tier, repeats, gpus, protocol)
        summary, failed, text = run_benchmark(name, protocol, tier, out, settings_file, settings,
                                              only=list(edges) or None)
        click.echo(text)
    except click.ClickException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc
    if protocol == "rbfe":
        from cufep.rbfe.run import failed_edges

        missing = failed_edges(summary)
        if missing:
            click.echo("no ddG: " + ", ".join(missing), err=True)
    else:
        from cufep import run as driver

        for note in driver.waiting_for_partner(summary):
            click.echo(f"note: {note}")
    if failed:
        click.echo("failed: " + "; ".join(failed), err=True)
        sys.exit(1)


@benchmark.command("report")
@click.argument("name")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@_PROTOCOL
def benchmark_report(name: str, directory: str, protocol: str) -> None:
    """Compare a benchmark run in DIRECTORY with experiment and FEP+ (and, for a relative run, OpenFE)."""
    from cufep.benchmarks.relative import report as relative_report
    from cufep.benchmarks.runner import report
    try:
        click.echo(relative_report(name, directory) if protocol == "rbfe" else report(name, directory))
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc


@benchmark.command("freeze")
@click.argument("name")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--dest", help="Where to write the schedules (default: DIRECTORY/frozen_schedules).")
def benchmark_freeze(name: str, directory: str, dest) -> None:
    """Save the lambda schedules of a finished benchmark run for exact re-runs."""
    from cufep.benchmarks.runner import freeze_schedules
    try:
        click.echo(f"schedules written to {freeze_schedules(name, directory, dest)}")
    except Exception as exc:  # noqa: BLE001
        raise click.ClickException(str(exc)) from exc


@main.command("check-env")
@click.option("--device", type=int, default=0, show_default=True)
def check_env(device: int) -> None:
    """Report the software environment and test both backends on a small water box."""
    from cufep.envcheck import check_environment

    ok = check_environment(device, click.echo)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
