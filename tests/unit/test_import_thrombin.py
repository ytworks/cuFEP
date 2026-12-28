"""Synthetic source files keep the imports testable without network access or data redistribution."""
import csv
import hashlib
import io
import json
import os
import subprocess
from zipfile import ZipFile

import pytest
from rdkit import Chem

from cufep.benchmarks import import_thrombin as importer


def test_frozen_image_can_read_imported_maps_without_mounting_live_code(repo, tmp_path):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "IMAGE": "cufep:pinned", "GPUS": "0"}
    args = ["benchmark", "plan", "thrombin_grandfep", "--protocol", "rbfe", "--tier", "full"]
    for extra in ([], ["--work-data"]):
        command = ["bash", str(repo / "spikes/run_frozen.sh"), *extra, *args]
        launch = subprocess.check_output(command, env=env, text=True).splitlines()
        before = launch[:launch.index(env["IMAGE"])]
        assert ("CUFEP_DATA=/work" in before) == bool(extra)
        assert not any("PYTHONPATH" in arg for arg in before)
        assert launch[len(before) + 1:] == args


def _archive(contents):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name, text in contents.items():
            archive.writestr(name, text)
    return data.getvalue()


def _mol(name):
    mol = Chem.AddHs(Chem.MolFromSmiles("C[NH3+]"))
    mol.SetProp("_Name", name)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()))
    return mol


def _grand_inputs():
    nodes = ["system,ligand,dG_experiment,dG_GCMC_15ns,dG_WaterSwap_15ns,"
             "dG_GCMC_15ns_uncertainty,dG_WaterSwap_15ns_uncertainty"]
    edges = ["system,ligand_A,ligand_B,ddG_experiment,solvent_rep0,solvent_rep1,solvent_rep2,"
             "protein_GCMC_15ns,protein_WaterSwap_15ns"]
    sdf = []
    for i in range(21):
        nodes.append(f"Thrombin,L{i} pose 2,{-i},0.7,0.8,0.1,0.2")
        nxt = (i + 1) % 21
        edges.append(f"Thrombin,L{i} pose 2,L{nxt} pose 2,{i - nxt + 0.000002},0,1,5,9,10")
        sdf.append(Chem.MolToMolBlock(_mol(f"L{i} pose 2")) + f"> <r_exp_dg>\n{-i}\n\n$$$$\n")
    return {
        "ct6c00593_si_001.zip": _archive({
            "ddG_dG_data/dG_8_systems_A14Tip3p_kcal.csv": "\n".join(nodes),
            "ddG_dG_data/ddG_8_systems_A14Tip3p_kcal.csv": "\n".join(edges),
        }),
        "ct6c00593_si_003.zip": _archive({
            "structures/thro/pro_prep/protein.pdb": "REMARK prepared receptor\n",
            "structures/thro/lig_prep/ligands.sdf": "".join(reversed(sdf)),
        }),
    }


def test_grandfep_import_retains_poses_direction_and_shared_solvent(tmp_path, monkeypatch):
    inputs = _grand_inputs()
    pinned = {}
    for name, data in inputs.items():
        (tmp_path / name).write_bytes(data)
        pinned[name] = ("offline", hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(importer._SOURCES, "thrombin_grandfep", pinned)
    out = tmp_path / "set"
    importer.import_thrombin("thrombin_grandfep", out, source_dir=tmp_path)
    with (out / "ligands.csv").open() as fh:
        ligand = next(csv.DictReader(fh))
    assert ligand["compound"] == "L20 pose 2" and ligand["exp_dg_kcal_mol"] == "-20"
    assert ligand["fepplus_dg_kcal_mol"] == ""
    with (out / "edges.csv").open() as fh:
        last = list(csv.reader(fh))[-1]
    assert last == ["L20 pose 2", "L0 pose 2", "20.000002"]
    with (out / "edge_references.csv").open() as fh:
        assert list(csv.reader(fh))[-1] == last[:2] + ["7.0", "8.0"]
    hashes = json.loads((out / "origin.json").read_text())["outputs"]
    assert hashes["ligands.sdf"] == hashlib.sha256((out / "ligands.sdf").read_bytes()).hexdigest()
    importer.import_thrombin("thrombin_grandfep", out, source_dir=tmp_path)
    (out / "edges.csv").write_text("local changes")
    with pytest.raises(ValueError, match="edges.csv"):
        importer.import_thrombin("thrombin_grandfep", out, source_dir=tmp_path)
    assert (out / "edges.csv").read_text() == "local changes"


def test_holo_reference_is_raw_holo_average_matched_by_label():
    mae = io.StringIO()
    with Chem.MaeWriter(mae) as writer:
        writer.write(_mol("receptor"))
        for i in reversed(range(11)):
            writer.write(_mol(f"L{i}"))
    strings = "".join(f"<si><t>L{i}</t></si>" for i in range(11))
    cells = "".join(f'<c r="B{i+2}" t="s"><v>{i}</v></c><c r="C{i+2}"><v>{-i}</v></c>'
                    f'<c r="H{i+2}"><v>{i+5}</v></c><c r="M{i+2}"><v>100</v></c>' for i in range(11))
    outputs = importer._abfep({
        "thrombin_holo_pv.mae": mae.getvalue().encode(),
        "Congeneric_8proteins_ABFEP.xlsx": _archive({
            "xl/sharedStrings.xml": f"<sst>{strings}</sst>",
            "xl/worksheets/sheet13.xml": f"<sheet>{cells}</sheet>",
        }),
    })
    assert "receptor" in outputs["protein.pdb"]
    assert outputs["ligands.sdf"].splitlines()[0] == "L10"
    rows = list(csv.reader(io.StringIO(outputs["ligands.csv"])))
    assert rows[1][:5] == ["L10", "L10", "1", "-10.0", "15.0"]


def test_unpinned_source_stops_before_publication(tmp_path):
    (tmp_path / "ct6c00593_si_001.zip").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="SHA-256"):
        importer.import_thrombin("thrombin_grandfep", tmp_path / "set", source_dir=tmp_path)
    assert not (tmp_path / "set").exists()


def test_interrupt_does_not_expose_incomplete_set(tmp_path, monkeypatch):
    publish = importer.publish_text

    def interrupt(path, text):
        publish(path, text)
        if path.name == "b":
            raise KeyboardInterrupt

    monkeypatch.setattr(importer, "publish_text", interrupt)
    with pytest.raises(KeyboardInterrupt):
        importer._publish_set(tmp_path / "set", {"a": "first", "b": "second"})
    assert list(tmp_path.iterdir()) == []
