# ruff: noqa  (the reviewer's code, kept as it was written)
"""The reproductions of the independent review of bec134b, as the reviewer wrote them: the complex legs of a relative
run run again with a corrected value of the water, their results recording it, and the summary not yet written again:
the analysis and a later run of another leg were refused as if a record had been replaced under a leg."""
import json

import pytest


def _complex_legs_run_again_with_new_water(tmp_path):
    from test_rbfe_network import _moves, _run_directory, _with_moves

    from cufep.rbfe.run import rewrite_results

    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    first = rewrite_results(tmp_path)          # the summary of run 1: the water of mu -6.09
    assert first["edges"][0]["conditions"]["water_moves"]["excess_chemical_potential_kcal_per_mol"] == -6.09
    # run 2: sampling.gcmc.excess_chemical_potential_kcal_per_mol corrected to -5.0, `cufep rbfe run --leg complex`:
    # both complex legs finish and record the new water in their results; the run is stopped (Ctrl-C, SIGTERM, an
    # error in combine_network) after its jobs ended and before write_results: the summary is still that of run 1
    for edge, dg in (("a~b", -11.0), ("b~c", -7.5)):
        (tmp_path / "edges" / edge / "repeat_0" / "complex" / "result.json").write_text(
            json.dumps(_with_moves(dg, _moves(mu=-5.0))))


def test_analyze_write_after_the_complex_legs_ran_again_with_new_water(tmp_path):
    from cufep.rbfe.run import rewrite_results

    _complex_legs_run_again_with_new_water(tmp_path)
    after = rewrite_results(tmp_path)          # `cufep rbfe analyze DIR --write`
    assert {e["edge"]: e["ddg"] for e in after["edges"]} == pytest.approx({"a~b": -0.5, "b~c": 1.5})
    assert after["edges"][0]["conditions"]["water_moves"]["excess_chemical_potential_kcal_per_mol"] == -5.0


def test_a_solvent_run_after_the_complex_legs_ran_again_with_new_water(tmp_path):
    from cufep.rbfe.run import check_results_combined

    _complex_legs_run_again_with_new_water(tmp_path)
    # run 3: `cufep rbfe run --edge a~b --leg solvent`, the complex legs reused as they are
    check_results_combined(tmp_path, [("a", "b"), ("b", "c")], [("a", "b")], ["solvent"], 1, left_out={})
