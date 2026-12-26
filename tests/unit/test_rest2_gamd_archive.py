"""The separate 5 ns reference is a transcription of the published report."""

import hashlib

import pytest


@pytest.fixture
def archive(repo, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    import rest2_gamd_archive as old

    reference = {"a": {"exp": -1, "fepplus": -1.2}, "b": {"exp": -2, "fepplus": -1.8}}
    monkeypatch.setattr(old, "read_reference", lambda _: reference)
    rows = ("ligand,exp,n_repeats,cufep,cufep_error,cufep_std,fepplus\n"
            "b,-2,3,-2.7,0.2,0.5,-1.8\na,-1,3,-1.1,0.1,0.3,-1.2\n")
    # Deliberately unrelated to the synthetic predictions. Recomputing would give different scores.
    table = "## Agreement with experiment\n" + "".join(
        f"| {label} | {0.62 if key == 'kendall_tau' else 0.81} [0.19, 0.90] | 0.92 [0.10, 1.00] |\n"
        for key, label in old.STATISTICS)
    for name, text in zip(old.FILES, ("sampling: {production_ns: 5}", rows, table), strict=True):
        (tmp_path / name).write_text(text)
    monkeypatch.setitem(old.ARCHIVE, "synthetic", tuple(hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                                                        for name in old.FILES))
    return old, reference


def test_preserves_published_scores_and_aligns_values_and_errors(archive, tmp_path):
    old, reference = archive
    data = old.load_5ns(tmp_path, "synthetic")
    assert data["values"] == [-1.1, -2.7] and data["se"] == [0.1, 0.2] and data["sd"] == [0.3, 0.5]
    assert data["metrics"]["rmse"] == 0.81 and data["metrics"]["kendall_tau"] == 0.62
    assert data["metrics"]["tau_ci95"] == [0.19, 0.90]
    assert data["published"]["centred_rmse"] == 0.92
    reference["b"]["exp"] = -1.9
    with pytest.raises(ValueError, match="experiment"):
        old.load_5ns(tmp_path, "synthetic")
    del reference["b"]
    with pytest.raises(ValueError, match="compounds"):
        old.load_5ns(tmp_path, "synthetic")


@pytest.mark.parametrize("file", ["resolved_config.yaml", "benchmark_report.csv", "benchmark_report.md"])
def test_mixing_reports_or_settings_is_refused(archive, tmp_path, file):
    old, _ = archive
    (tmp_path / file).write_text("another calculation")
    with pytest.raises(ValueError, match="differs"):
        old.load_5ns(tmp_path, "synthetic")
