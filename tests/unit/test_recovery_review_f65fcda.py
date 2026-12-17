"""The reproductions of an independent review of f65fcda: the grand canonical moves of water of a complex leg switched
on or off by a record of its samples replaced under it (F1); a summary that holds the water of an edge alone, not of
its repeats, against which a repeat without a ddG was held (F2) and which the analysis that writes the summary again
(`cufep rbfe analyze --write`) and the check before a run that combines the legs held otherwise (F3)."""
import json
from pathlib import Path

import pytest
import yaml
from test_rbfe_network import NO_MOVES, _moves, _run_directory, _with_moves, _write_legs

from cufep import workflow
from cufep.rbfe import run

EDGES = [("a", "b"), ("b", "c")]
TABLES = ("summary.json", "edges.csv", "ligands.csv")


def _manifest(leg, gcmc) -> None:
    """The record of the samples of a complex leg, made with the moves of ``gcmc`` (None: without them)."""
    (leg / "hrex").mkdir(exist_ok=True)
    (leg / "hrex" / "manifest.json").write_text(json.dumps({"parts": [], "attrs": {"conditions": {
        "settings": {} if gcmc is None else {"gcmc": gcmc}}}}))


def _counts_only(dg: float) -> dict:
    """The result of a complex leg of a version before results recorded the moves: their counts alone."""
    return _with_moves(dg, None) | {"gcmc": {"insertions_accepted": [1]}}


def _edge_alone(directory) -> None:
    """The summary of a directory as one that holds the water of each edge alone, not of its repeats."""
    summary = json.loads((directory / "summary.json").read_text())
    for edge in summary["edges"]:
        for repeat in edge["repeats"]:
            repeat.pop("water_moves", None)
    (directory / "summary.json").write_text(json.dumps(summary))


def _attempt(directory, action: str, repeats: int = 1):
    """``write``: `cufep rbfe analyze DIR --write`; ``reuse``: the check before a run of the solvent leg of a~b, which
    combines every other leg as it is."""
    if action == "write":
        return run.rewrite_results(directory)
    return run.check_results_combined(directory, EDGES, [("a", "b")], ["solvent"], repeats, left_out={})


def _tables(directory) -> dict:
    return {name: (directory / name).read_bytes() for name in TABLES}


def test_a_result_with_the_counts_of_the_moves_made_them_whatever_its_samples_say(tmp_path):
    """F1, the reader: the counts of the moves in a result are the leg's own record that it made them; the record of
    its samples gives the values of the water and the rule of the mover alone, and one without the moves gives
    none. A result without the counts made none, whatever its samples say."""
    leg = tmp_path / "complex"
    leg.mkdir()
    _manifest(leg, None)
    assert workflow.water_moves_of_leg(_counts_only(-12.0), leg) == {"enabled": True}
    _manifest(leg, _moves(mu=-5.0))
    assert workflow.water_moves_of_leg(_counts_only(-12.0), leg) == _moves(mu=-5.0)
    assert workflow.water_moves_of_leg(_with_moves(-12.0, None), leg) == NO_MOVES


@pytest.mark.parametrize("action", ["write", "reuse"])
@pytest.mark.parametrize("switched", ["both", "one"])
def test_moves_switched_off_by_the_samples_alone_are_refused(tmp_path, action, switched):
    """F1: the complex legs record the counts of the moves and not the moves, and their samples two values of the
    water (-5.0 and -6.09 kcal/mol): no network. Records of samples without the moves put in the place of both (or
    of one) made the legs legs without them: f65fcda wrote the network of one water (c = +0.167 kcal/mol) in place
    of the summary, and the check before a run accepted them. Nothing is written."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    legs = {edge: tmp_path / "edges" / edge / "repeat_0" / "complex" for edge in ("a~b", "b~c")}
    for edge, dg, mu in (("a~b", -12.0, -5.0), ("b~c", -8.0, -6.09)):
        (legs[edge] / "result.json").write_text(json.dumps(_counts_only(dg)))
        _manifest(legs[edge], _moves(mu=mu))
    assert run.rewrite_results(tmp_path)["dg"] is None
    saved = _tables(tmp_path)
    for edge in ("a~b", "b~c") if switched == "both" else ("a~b",):
        _manifest(legs[edge], None)
    with pytest.raises(workflow.WorkflowError, match="a~b: repeat_0/complex/hrex"):
        _attempt(tmp_path, action)
    assert _tables(tmp_path) == saved


@pytest.mark.parametrize("other", ["missing", "failed", "begun"])
def test_a_repeat_without_a_ddg_is_not_held_to_the_water_of_the_edge(tmp_path, other):
    """F2: a summary that holds the water of each edge alone; the complex legs of repeat 0 run again with a new value
    of the water (-5.0 kcal/mol), which their results record; the complex leg of repeat 1 of a~b, which has no ddG,
    missing, failed or begun. f65fcda asked that leg where the water of the edge came from and refused the
    analysis (`the leg is missing`); the values of repeat 0 are its own record, and are taken."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump({"sampling": {"repeats": 2}}))
    run.rewrite_results(tmp_path)
    _edge_alone(tmp_path)
    leg = tmp_path / "edges" / "a~b" / "repeat_1" / "complex"
    if other == "failed":
        leg.mkdir(parents=True)
        (leg / "error.json").write_text(json.dumps({"error": "boom"}))
    elif other == "begun":
        leg.mkdir(parents=True)
        workflow.begin_leg(leg)
    for edge, dg in (("a~b", -11.0), ("b~c", -7.5)):
        (tmp_path / "edges" / edge / "repeat_0" / "complex" / "result.json").write_text(
            json.dumps(_with_moves(dg, _moves(mu=-5.0))))
    summary = run.rewrite_results(tmp_path)
    assert [e["conditions"]["water_moves"]["excess_chemical_potential_kcal_per_mol"]
            for e in summary["edges"]] == [-5.0, -5.0]
    assert [e["ddg"] for e in summary["edges"]] == pytest.approx([-0.5, 1.5])


@pytest.mark.parametrize("action", ["write", "reuse"])
def test_the_water_of_an_edge_alone_is_held_alike_by_both_entry_points(tmp_path, action):
    """F3: a summary that holds the water of each edge alone, and the complex leg of b~c read from its samples (its
    result records the counts of the moves alone); its record of the samples replaced by one of another value
    (-6.09 to -5.0 kcal/mol). The analysis that writes the summary again refused; the check before a run accepted
    it. Both refuse, and nothing is written."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    leg = tmp_path / "edges" / "b~c" / "repeat_0" / "complex"
    (leg / "result.json").write_text(json.dumps(_counts_only(-8.0)))
    _manifest(leg, _moves(mu=-6.09))
    assert run.rewrite_results(tmp_path)["dg"] is not None
    _edge_alone(tmp_path)
    saved = _tables(tmp_path)
    _manifest(leg, _moves(mu=-5.0))
    with pytest.raises(workflow.WorkflowError, match="b~c: repeat_0/complex/hrex"):
        _attempt(tmp_path, action)
    assert _tables(tmp_path) == saved


@pytest.mark.parametrize("action", ["write", "reuse"])
def test_a_repeat_whose_water_was_not_recorded_is_not_held_to_the_values_of_its_edge(tmp_path, action):
    """A summary that holds the water of each edge alone, of an edge whose repeat 0 gave the values of its water and
    repeat 1 none (its result records the counts of the moves alone, its samples are not there): the edge names
    repeat 1 among those that did not record them. Nothing changed, and both entry points take the directory as it
    is: repeat 1 is not held to the values of repeat 0."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump({"sampling": {"repeats": 2}}))
    _write_legs(tmp_path, "a~b", 1, _counts_only(-11.8), _with_moves(-10.5, NO_MOVES))
    _write_legs(tmp_path, "b~c", 1, _with_moves(-7.9, _moves()), _with_moves(-9.0, NO_MOVES))
    before = run.rewrite_results(tmp_path)
    assert before["edges"][0]["water_values_not_recorded"] == [1] and before["dg"] is not None
    _edge_alone(tmp_path)
    after = _attempt(tmp_path, action, repeats=2)
    if action == "write":
        assert after["dg"] == before["dg"]


def _begun_solvent(tmp_path, edge: str = "a~b"):
    """The solvent leg of repeat 0 of an edge, begun by a run that was stopped."""
    solvent = tmp_path / "edges" / edge / "repeat_0" / "solvent"
    workflow.begin_leg(solvent)
    return solvent


def _counts_with_samples(tmp_path, mu: float = -6.09) -> None:
    """The complex legs of both edges: results with the counts of the moves alone, their samples recording ``mu``."""
    for edge, dg in (("a~b", -12.0), ("b~c", -8.0)):
        leg = tmp_path / "edges" / edge / "repeat_0" / "complex"
        (leg / "result.json").write_text(json.dumps(_counts_only(dg)))
        _manifest(leg, _moves(mu=mu))


@pytest.mark.parametrize("other", ["begun", "failed"])
def test_a_repeat_whose_solvent_leg_has_no_result_is_still_held_to_its_water(tmp_path, other):
    """An independent review of 22e8bc0: the analysis read what the edge made again holds of each repeat, which holds
    the water only while the repeat has a ddG. With the record of the samples of the complex leg of repeat 0
    replaced (-6.09 to -5.0 kcal/mol) and the solvent leg of that repeat begun by a stopped run (or failed), the
    repeat had no ddG: the run refused, the analysis wrote a summary without the water of the repeat, and once the
    solvent leg had finished again the next analysis took the replaced value. Both refuse, and nothing is written."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    _counts_with_samples(tmp_path)
    assert run.rewrite_results(tmp_path)["dg"] is not None
    saved = _tables(tmp_path)
    _manifest(tmp_path / "edges" / "a~b" / "repeat_0" / "complex", _moves(mu=-5.0))
    solvent = tmp_path / "edges" / "a~b" / "repeat_0" / "solvent"
    if other == "begun":
        workflow.begin_leg(solvent)
    else:
        (solvent / "error.json").write_text(json.dumps({"error": "boom"}))
    for action in ("write", "reuse"):
        with pytest.raises(workflow.WorkflowError, match="a~b: repeat_0/complex/hrex"):
            _attempt(tmp_path, action)
    assert _tables(tmp_path) == saved


def test_a_summary_whose_conditions_are_not_a_record_is_refused_and_does_not_crash(tmp_path):
    """An independent review of 22e8bc0: a summary of an edge without the water of its repeats whose ``conditions``
    are not a record (a string) made both entry points raise AttributeError. Such a summary cannot be read."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    _counts_with_samples(tmp_path)
    run.rewrite_results(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    for edge in summary["edges"]:
        for repeat in edge["repeats"]:
            repeat.pop("water_moves", None)
        edge["conditions"] = "x"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    for action in ("write", "reuse"):
        try:
            _attempt(tmp_path, action)
        except workflow.WorkflowError:
            pass


def test_a_repeat_named_true_among_those_without_the_values_is_not_repeat_one(tmp_path):
    """An independent review of 22e8bc0: ``water_values_not_recorded: [true]`` counted as repeat 1 (True is an int in
    Python), so the values the summary holds of the edge were not compared for repeat 1 and a record of its samples
    replaced under its complex leg was taken. The repeats of a summary are numbers; nothing is written."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump({"sampling": {"repeats": 2}}))
    for edge, dg in (("a~b", -12.0), ("b~c", -8.0)):
        _write_legs(tmp_path, edge, 1, _counts_only(dg), _with_moves(-10.5 if edge == "a~b" else -9.0, NO_MOVES))
        _manifest(tmp_path / "edges" / edge / "repeat_1" / "complex", _moves(mu=-6.09))
    run.rewrite_results(tmp_path)
    summary = json.loads((tmp_path / "summary.json").read_text())
    for edge in summary["edges"]:
        for repeat in edge["repeats"]:
            repeat.pop("water_moves", None)
        edge["water_values_not_recorded"] = [True]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    saved = _tables(tmp_path)
    _manifest(tmp_path / "edges" / "a~b" / "repeat_1" / "complex", _moves(mu=-5.0))
    for action in ("write", "reuse"):
        with pytest.raises(workflow.WorkflowError, match="a~b: repeat_1/complex/hrex"):
            _attempt(tmp_path, action, repeats=2)
    assert _tables(tmp_path) == saved


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_a_read_of_the_record_of_the_samples_that_fails_writes_nothing(tmp_path, monkeypatch, fail_at):
    """The owner's review of 1d54b9a (P1): the complex leg of a~b records the counts of the moves alone and its
    samples -5.0 kcal/mol, those of b~c -6.09, so the summary gives no network. With the record of the samples of
    a~b read more than once by the analysis, a read that failed made the values unknown for one reader and not for
    the next: the first read failing wrote the network of one water (a +0.667, b -0.833, c +0.167 kcal/mol) from
    values read as unknown while the checks read them again and found nothing lost or changed; the third failing
    saved a record replaced under the leg (-6.09). The record is read once, and a read that fails makes the values
    unknown for the summary and its checks alike, which refuse."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    leg = tmp_path / "edges" / "a~b" / "repeat_0" / "complex"
    (leg / "result.json").write_text(json.dumps(_counts_only(-12.0)))
    _manifest(leg, _moves(mu=-5.0))
    for p in tmp_path.glob("edges/*/repeat_0/*/result.json"):   # (the bonded terms of the dummies recorded,
        p.write_text(json.dumps(dict(json.loads(p.read_text()), dummy_bonded_terms="separated")))  # so that the
    before = run.rewrite_results(tmp_path)                        # record of the samples is read for the water)
    assert before["dg"] is None and all("ddg" in e for e in before["edges"])
    saved = _tables(tmp_path)
    if fail_at != 1:
        _manifest(leg, _moves(mu=-6.09))                     # the record of the samples alone replaced
    read, reads = Path.read_text, []

    def failing(path, *args, **kw):
        if path == leg / "hrex" / "manifest.json":
            reads.append(1)
            if len(reads) == fail_at:
                raise OSError(5, "I/O error")
        return read(path, *args, **kw)

    monkeypatch.setattr(Path, "read_text", failing)
    with pytest.raises(workflow.WorkflowError, match="a~b: repeat_0/complex/hrex"):
        run.rewrite_results(tmp_path)
    assert _tables(tmp_path) == saved and reads                      # (the failure was reached)


@pytest.mark.parametrize("case", ["missing", "changed"])
def test_a_repeat_the_directory_no_longer_combines_is_held_to_nothing(tmp_path, case):
    """The owner's review of 1d54b9a (P2): a summary of two repeats, then `sampling.repeats` lowered to 1. The
    record of the samples of the complex leg of repeat 1, which the directory no longer combines, moved away or
    replaced (-6.09 to -5.0 kcal/mol): the run combined the directory and the analysis refused it. The repeats
    that are left out are read by neither, as the check of the results that are gone has it."""
    _run_directory(tmp_path, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    config = tmp_path / "resolved_config.yaml"
    config.write_text(yaml.safe_dump({"sampling": {"repeats": 2}}))
    _write_legs(tmp_path, "a~b", 1, _counts_only(-12.4), _with_moves(-10.5, NO_MOVES))
    leg = tmp_path / "edges" / "a~b" / "repeat_1" / "complex"
    _manifest(leg, _moves(mu=-6.09))
    assert run.rewrite_results(tmp_path)["edges"][0]["ddg"] == pytest.approx(-1.7)
    config.write_text(yaml.safe_dump({"sampling": {"repeats": 1}}))
    if case == "missing":
        (leg / "hrex" / "manifest.json").rename(tmp_path / "aside")
    else:
        _manifest(leg, _moves(mu=-5.0))
    _attempt(tmp_path, "reuse")
    assert run.rewrite_results(tmp_path)["edges"][0]["ddg"] == pytest.approx(-1.5)
