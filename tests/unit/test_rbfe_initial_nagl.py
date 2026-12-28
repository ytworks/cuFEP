"""The two NAGL jobs never include an extra edge or repeat, even on restart."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def nagl(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_initial_nagl
    return rbfe_initial_nagl


def test_only_missing_legs_of_requested_edges_can_be_submitted(nagl, tmp_path, monkeypatch):
    finished = set()
    monkeypatch.setattr(nagl, "finished_leg_result", lambda path: {} if path in finished else None)
    pending = []
    for target, edge in nagl.JOBS.items():
        directory = tmp_path / target
        unit = directory / "edges" / edge
        repeat = unit / "repeat_0"
        repeat.mkdir(parents=True)
        cmd = nagl.command(directory, edge)
        assert cmd[4:] == ["--edge", edge, "--leg", "complex", "--leg", "solvent"]
        pending.append((target, cmd[5]))
        finished.add(repeat / "complex")
        assert nagl.command(directory, edge)[4:] == ["--edge", edge, "--leg", "solvent"]
        finished.add(repeat / "solvent")
        assert nagl.command(directory, edge) == []
        (unit / "repeat_1").mkdir()
        with pytest.raises(ValueError, match="unexpected repeat"):
            nagl.command(directory, edge)
    assert pending == [("tyk2", "ejm_55~ejm_54"), ("a2a", "4o~4e")]


def test_changed_model_or_cache_cannot_silently_replace_diagnostic(nagl, tmp_path, monkeypatch):
    monkeypatch.setattr(nagl, "BASE", tmp_path)
    ligand = SimpleNamespace(name="4e", n_atoms=2, digest=lambda: "abcd", formal_charge=0,
                             offmol=SimpleNamespace(to_smiles=lambda mapped: "mapped"),
                             positions_nm=lambda: np.zeros((2, 3)))
    folder = tmp_path / "charges" / "a2a"
    (folder / "cache").mkdir(parents=True)
    cache = folder / "cache" / "charges_am1bcc-nagl_abcd.json"
    source = folder / "4e.json"
    saved = {"charges": [0.1, -0.1], "digest": "abcd", "method": "am1bcc-nagl"}
    record = dict(target="a2a", ligand="4e", digest="abcd", nagl=nagl.NAGL_DEFAULT_MODEL,
                  mapped_smiles="mapped", pose_nm=ligand.positions_nm().tolist(), formal_charge=0,
                  methods={"am1bcc-nagl": saved["charges"]}, errors={})
    cache.write_text(json.dumps(saved))
    source.write_text(json.dumps(record))
    assert nagl.charges("a2a", ligand)[0].tolist() == saved["charges"]
    source.write_text(json.dumps(dict(record, nagl="other.pt")))
    with pytest.raises(ValueError, match="NAGL"):
        nagl.charges("a2a", ligand)
    source.write_text(json.dumps(record))
    cache.write_text(json.dumps(dict(saved, charges=[-0.1, 0.1])))
    with pytest.raises(ValueError, match="NAGL"):
        nagl.charges("a2a", ligand)


def test_validate_both_preparations_before_launch_and_pin_inputs(nagl, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(nagl, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(max_workers=1))
    prepared, submitted = [], []
    monkeypatch.setattr(nagl, "prepare", lambda target, *_: prepared.append(target))
    monkeypatch.setattr(nagl, "run", lambda _, edge, cfg: submitted.append((edge, list(prepared))))
    origin = dict(configs={target: {} for target in nagl.JOBS}, sha256={"input": "old"})
    nagl.execute(tmp_path, origin, False)
    assert not submitted
    prepared.clear()
    with pytest.raises(ValueError):
        nagl.execute(tmp_path, dict(origin, sha256={"input": "changed"}), True)
    assert not submitted and not prepared
    nagl.execute(tmp_path, origin, True)
    assert submitted == [(edge, list(nagl.JOBS)) for edge in nagl.JOBS.values()]
    assert nagl.read(tmp_path / "state.json") == {"phase": "review"}
