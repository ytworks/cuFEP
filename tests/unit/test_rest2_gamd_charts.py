"""A chart uses the exact predictions and available scores of its comparison set."""
import numpy as np
import pytest


def test_chart_keeps_direction_offsets_and_missing_archive_values(repo, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    from rest2_gamd_charts import _figure, write_chart

    panel = dict(title="TYK2 / RBFE", subtitle="Directed edges", quantity="ΔΔG",
                 ids=["a → b", "c → b"], experiment=[-2, 1],
                 series=[dict(role="past", label="Saved", values=[-1, 2], metrics={}, se=[None, 0.25]),
                         dict(role="combined", label="Combined", values=[-5, 0], metrics={"kendall_tau": 1})])
    scatter, errors = _figure(panel).axes
    np.testing.assert_array_equal(scatter.lines[-1].get_xydata(), [[-2, -5], [1, 0]])
    assert scatter.get_xlim() == scatter.get_ylim()
    np.testing.assert_array_equal(errors.lines[-2].get_xdata(), [1, 1])
    np.testing.assert_array_equal(errors.lines[-1].get_xdata(), [-3, -1])
    segment, = errors.collections[0].get_segments()
    np.testing.assert_allclose(segment[:, 0], [0.75, 1.25])
    write_chart(panel, tmp_path / "edges")
    svg = (tmp_path / "edges.svg").read_text()
    assert all(text in svg for text in ["a → b", "Kendall τ", "1.000", "—", "Saved", "Combined"])
    assert (tmp_path / "edges.png").read_bytes().startswith(b"\x89PNG")
    panel["series"][0]["values"][1] = None
    with pytest.raises(ValueError, match="complete"):
        write_chart(panel, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete.svg").exists()
