"""Compare the historical split network with new runs, using synthetic predictions."""
import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import gamd_report
    import rbfe_window_report as module

    # The run validator has its own tests. Here the checked legs are supplied without any MD.
    def diagnostics(unit, repeat, leg, config):
        n = config["initial"]
        count = n + (n == 12)
        return dict(n_states=count, production_ns=5, gamd=None, min_overlap=0.1, min_overlap_used=0.1,
                    fewest_independent_samples=60, swap_acceptance_neighbour=[0.4, 0.2], round_trips=2,
                    md_ns=dict(production=5 * count, hrex_including_production=6 * count,
                               adaptive=count, setup=1, total=7 * count + 1))

    def validated(directory, edge, n):
        initial = [round(i / (n - 1), 2) for i in range(n)]
        production = sorted([*initial, 0.5]) if n == 12 else initial
        schedule = {"provenance": {"initial_lambda": {"morph": initial}, "windows_simulated": len(production)},
                    "windows": {"morph": production}, "rest2_scale": 1.5}
        result = {"run": {"rest2": {"scale_of_window": [1.5 - abs(x - 0.5) for x in production]}},
                  "analysis": {"forward_reverse_gap": 4.184}}
        return {leg: (schedule, result) for leg in ("complex", "solvent")}

    monkeypatch.setattr(module, "check_origin", lambda root: None)
    monkeypatch.setattr(module, "check_config", lambda cfg, target, n: None)
    monkeypatch.setattr(module, "validate_legs", validated)
    monkeypatch.setattr(gamd_report, "diagnostics", diagnostics)
    root = tmp_path / module.ROOT.name
    pilot, full = module.baseline_dirs(root)
    for target in module.PILOT:
        exp = module.reference("rbfe", target, "full")
        old = module.PILOT[target][0]
        for path, arm, n, sign in [(pilot, "rest2", 9, 1), (full, "rest2", 9, 1), (root, "w12", 12, 0),
                                   (root, "w16", 16, -1)]:
            directory = path / "rbfe" / target / arm
            directory.mkdir(parents=True)
            config = {"initial": n, "sampling": {"production_ns": 5, "repeats": 1, "rest2": {"scale": 1.5}}}
            (directory / "resolved_config.yaml").write_text(json.dumps(config))
            edges = []
            for i, (key, y) in enumerate(exp.items()):
                if n == 9 and (key == old) != (path == pilot):
                    continue
                a, b = key.split("~")
                pred = y + sign * i
                edges.append(dict(edge=key, ligand_a=a, ligand_b=b, ddg=pred, se=0.2,
                                  repeats=[dict(repeat=0, ddg=pred)],
                                  exp_ddg=-0.7169 if key == "4o~4e" and path == pilot else y,
                                  not_reliable=["complex"] if n == 16 and i == 1 else [],
                                  few_samples=["solvent"] if n == 9 and i == 2 else []))
            (directory / "summary.json").write_text(json.dumps({"edges": edges[::-1] if n == 16 else edges}))
    return module, root


def test_pilot_after_full_and_stopped_edge_do_not_leak_into_the_comparison(report):
    module, root = report
    stopped = root / "rbfe/a2a/w12/not_run.json"
    stopped.write_text(json.dumps({"units": {"4a~4o": "stopped"}}))
    pilot = module.report(root)
    a2a = next(g for g in pilot["groups"] if g["target"] == "a2a")
    assert a2a["common"] == ["4o~4e"] and not a2a["dg"]
    assert set(a2a["fepplus"]["edges"]) == {"4a~4o", "4o~4e"}
    assert all(r["experiment"] == pytest.approx(-0.717) for r in a2a["rows"] if r["id"] == "4o~4e")
    with (root / "pilot.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert [r["prediction"] for r in rows if r["failures"] == "stopped"] == [""]
    assert "stopped" in (root / "pilot.md").read_text()
    full = module.compare(root, "a2a", "full")
    assert "4a~4o" not in full["fepplus"]["common"]
    assert not full["dg"]["w12"]["rows"] and full["dg"]["w9"]["rows"]
    assert "w12 - w9" not in full["dg_differences"] and "dg" not in full["sensitivity"]["eight_gpus"]
    assert set(full["complete_arms"]["scores"]) == {"w9", "w16"}
    assert full["complete_arms"]["scores"]["w9"]["n"] == 21 and full["scores"]["w9"]["n"] == 20


def test_directed_paired_scores_and_network_estimates_are_on_their_own_sets(report):
    module, root = report
    groups = {g["target"]: g for g in module.report(root, "full")["groups"]}
    a2a = groups["a2a"]
    # Opposite errors have identical RMSE on every paired resample, including the flagged rows.
    assert a2a["differences"]["w16 - w9"]["rmse_ci95"] == pytest.approx([0, 0])
    assert a2a["scores"]["w9"]["rmse"] == pytest.approx((sum(x * x for x in range(21)) / 21) ** 0.5)
    assert len(a2a["sensitivity"]["without_flags"]["common"]) == 19
    assert set(a2a["common"]) - set(a2a["sensitivity"]["eight_gpus"]["common"]) == {"4o~4e"}
    assert a2a["dg"]["w12"]["scores"]["rmse"] == pytest.approx(0)
    assert a2a["dg_differences"]["w16 - w9"]["rmse_ci95"] == pytest.approx([0, 0], abs=1e-10)
    delta = a2a["dg_differences"]["w12 - w9"]
    assert sum(x < 0 for x in delta["absolute_error_change"].values()) == 17
    assert delta["rmse_ci95"] == pytest.approx([-x for x in reversed(a2a["dg"]["w9"]["scores"]["rmse_ci95"])])
    reduced = a2a["sensitivity"]["eight_gpus"]["dg"]
    assert reduced["w12"]["scores"]["rmse"] == pytest.approx(0)
    assert reduced["w9"]["scores"]["rmse"] != pytest.approx(a2a["dg"]["w9"]["scores"]["rmse"])
    assert a2a["dg"]["fepplus"]["scores"]["mean_signed_error"] == pytest.approx(0)
    assert a2a["fepplus"]["scores"]["w12"]["n"] == 10
    assert groups["tyk2"]["fepplus"]["scores"]["bennett"]["n"] == 11
    assert a2a["fepplus"]["edges"]["4a~4o"]["bennett"] == pytest.approx(-1.369197845)
    assert a2a["fepplus"]["edges"]["4o~4e"]["ccc"] == pytest.approx(-2.79)
    with (root / "full_legs.csv").open() as stream:
        first = next(row for row in csv.DictReader(stream) if row["arm"] == "w12")
    assert (first["n_states"], first["net_added"]) == ("13", "1")
    assert float(first["initial_peak"]) == pytest.approx(1.45)
    assert float(first["production_peak"]) == pytest.approx(1.5)
    assert a2a["totals"]["w12"]["md_ns"]["production"] == 21 * 2 * 13 * 5


def test_historical_pilot_edge_cannot_be_counted_again_in_the_remainder(report):
    module, root = report
    pilot, full = module.baseline_dirs(root)
    name = "rbfe/tyk2/rest2/summary.json"
    (full / name).write_bytes((pilot / name).read_bytes())
    with pytest.raises(ValueError, match="ejm_55~ejm_54"):
        module.report(root, "full")
    assert not (root / "full.json").exists()
