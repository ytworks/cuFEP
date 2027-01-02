"""Build one complete, versioned thrombin input set in the user's checkout.

Run ``python -m cufep.benchmarks.import_thrombin NAME [--source-dir DIR]``. See
``benchmarks/THIRD_PARTY/thrombin.md`` for the sources and their different licences.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

from cufep.files import fsync_path, publish_text

_ABFEP_URL = ("https://raw.githubusercontent.com/schrodinger/public_ABFEP_data/"
              "b20ed06609a9e7947b1609c5f45fb80cc6fc4895/")
_SOURCES = {
    "thrombin_grandfep": {
        "ct6c00593_si_001.zip": ("https://ndownloader.figshare.com/files/65550392",
                               "3d3b3e4d99fb73592e734b0e39a4114f31cf758931bb327d5637d2adf10a7878"),
        "ct6c00593_si_003.zip": ("https://ndownloader.figshare.com/files/65550398",
                               "4d080bb198090c1535a6d6cea170cee3b238c37b2c1fe4a1b5c81ffefc703f50"),
    },
    "thrombin_abfep_holo": {
        "thrombin_holo_pv.mae": (_ABFEP_URL + "InputFiles_ABFEP/Congeneric_8proteins_ABFEP/thrombin_holo_pv.mae",
                                 "e2ef7aeb3e29d8d8fb615db63142fbbb6b4621f457fafbe0e094afbab959455e"),
        "Congeneric_8proteins_ABFEP.xlsx": (_ABFEP_URL + "Results_ABFEP/Congeneric_8proteins_ABFEP.xlsx",
                                           "8525948587ece8f4b74ee54c66b1fac9bb38121755b7479846606649fce4c53a"),
    },
}
_LIGAND_HEADER = ("compound", "sdf_record", "formal_charge", "exp_dg_kcal_mol",
                  "fepplus_dg_kcal_mol", "selection_rule")


def _source(filename: str, url: str, expected: str, source_dir: Path | None) -> bytes:
    if source_dir is None:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    else:
        data = (source_dir / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{filename}: SHA-256 differs from the published input pinned by cuFEP")
    return data


def _csv(header, rows) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return out.getvalue()


def _grandfep_tables(data: bytes) -> tuple[dict[str, str], dict[str, str]]:
    """Use the eight-system tables. Per-system subdirectories include different thrombin protocols."""
    import networkx as nx

    with ZipFile(io.BytesIO(data)) as archive:
        def rows(quantity):
            raw = archive.read(f"ddG_dG_data/{quantity}_8_systems_A14Tip3p_kcal.csv")
            return [r for r in csv.DictReader(io.StringIO(raw.decode())) if r["system"] == "Thrombin"]

        nodes, edges = rows("dG"), rows("ddG")
    exp = {row["ligand"]: row["dG_experiment"] for row in nodes}
    if len(nodes) != 21 or len(exp) != 21:
        raise ValueError("expected 21 unique thrombin ligands")
    graph = nx.Graph()
    targets, predictions = [], []
    for edge in edges:
        a, b = edge["ligand_A"], edge["ligand_B"]
        graph.add_edge(a, b)
        # Source nodes are rounded to 5 decimal places. Keep full precision and direction of each edge.
        dg = float(exp[b]) - float(exp[a])
        if a == b or not math.isclose(dg, float(edge["ddG_experiment"]), abs_tol=1e-5, rel_tol=0):
            raise ValueError(f"experiment disagrees with edge {a} -> {b}")
        targets.append((a, b, edge["ddG_experiment"]))
        solvent = statistics.mean(float(edge[f"solvent_rep{i}"]) for i in range(3))
        predictions.append((a, b, float(edge["protein_GCMC_15ns"]) - solvent,
                            float(edge["protein_WaterSwap_15ns"]) - solvent))
    if len(edges) != 21 or graph.number_of_edges() != 21 or set(graph) != set(exp) or not nx.is_connected(graph):
        raise ValueError("expected one connected thrombin map of 21 ligands and 21 unique edges")
    columns = ("dG_GCMC_15ns", "dG_WaterSwap_15ns", "dG_GCMC_15ns_uncertainty", "dG_WaterSwap_15ns_uncertainty")
    endpoints = ("Ligand 1", "Ligand 2")
    return exp, {
        "edges.csv": _csv((*endpoints, "ddG (kcal/mol)"), targets),
        "references.csv": _csv(("compound", *columns), ([r["ligand"], *(r[c] for c in columns)] for r in nodes)),
        "edge_references.csv": _csv((*endpoints, "ddG_GCMC_15ns", "ddG_WaterSwap_15ns"), predictions),
    }


def _grandfep(sources: dict[str, bytes]) -> dict[str, str]:
    from rdkit import Chem

    exp, files = _grandfep_tables(sources["ct6c00593_si_001.zip"])
    with ZipFile(io.BytesIO(sources["ct6c00593_si_003.zip"])) as archive:
        protein = archive.read("structures/thro/pro_prep/protein.pdb")
        sdf = archive.read("structures/thro/lig_prep/ligands.sdf")
    rows = []
    for mol in Chem.ForwardSDMolSupplier(io.BytesIO(sdf), removeHs=False):
        if mol is None:
            raise ValueError("unreadable thrombin ligand in the source SDF")
        name = mol.GetProp("_Name")
        charge = Chem.GetFormalCharge(mol)
        if name not in exp or charge != 1 or float(mol.GetProp("r_exp_dg")) != float(exp[name]):
            raise ValueError(f"inconsistent GrandFEP pose, charge or reference for {name}")
        rows.append((name, name, charge, exp.pop(name), "", "published GrandFEP pose"))
    if exp:
        raise ValueError(f"missing GrandFEP poses: {', '.join(exp)}")
    files.update({"protein.pdb": protein.decode(), "ligands.sdf": sdf.decode(),
                  "ligands.csv": _csv(_LIGAND_HEADER, rows)})
    return files


def _abfep_values(workbook: bytes) -> dict[str, tuple[float, float]]:
    """The pinned workbook's unshifted 'thrombin' sheet, rows 2-12. H averages E-G (holo)."""
    with ZipFile(io.BytesIO(workbook)) as archive:
        strings = ["".join(s.itertext()) for s in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet13.xml"))
    cells = {}
    for cell in sheet.iterfind(".//{*}c"):
        value = cell.findtext("{*}v")
        if value is not None:
            cells[cell.get("r")] = strings[int(value)] if cell.get("t") == "s" else value
    data = {}
    for row in range(2, 13):
        name = cells[f"B{row}"]
        exp, pred = float(cells[f"C{row}"]), float(cells[f"H{row}"])
        data[name] = exp, pred
    return data


def _abfep(sources: dict[str, bytes]) -> dict[str, str]:
    from rdkit import Chem

    values = _abfep_values(sources["Congeneric_8proteins_ABFEP.xlsx"])
    # MAE entry 1 is the full prepared receptor, including the sulfated tyrosine.
    supplier = Chem.MaeMolSupplier(io.BytesIO(sources["thrombin_holo_pv.mae"]), sanitize=False, removeHs=False)
    receptor = next(supplier)
    protein = Chem.MolToPDBBlock(receptor)
    rows, sdf = [], []
    for mol in supplier:
        Chem.SanitizeMol(mol)
        name = mol.GetProp("_Name")
        if name not in values:
            raise ValueError(f"unexpected or duplicate holo ligand {name}")
        exp, pred = values.pop(name)
        charge = Chem.GetFormalCharge(mol)
        if charge != 1 or not math.isfinite(exp) or not math.isfinite(pred):
            raise ValueError(f"invalid holo charge or reference for {name}")
        rows.append((name, name, charge, exp, pred, "all holo ligands, raw mean of three holo predictions"))
        sdf.append(Chem.MolToMolBlock(mol) + f"> <r_exp_dg>\n{exp}\n\n$$$$\n")
    if values or len(rows) != 11:
        raise ValueError("expected all 11 holo ligands in the structure and the workbook")
    return {"protein.pdb": protein, "ligands.sdf": "".join(sdf), "ligands.csv": _csv(_LIGAND_HEADER, rows)}


def _publish_set(directory: Path, files: dict[str, str]) -> None:
    """Expose the set in one rename. A rerun leaves the imported set and any local edits alone."""
    if directory.is_symlink():
        raise ValueError(f"refusing a symlink as import directory: {directory}")
    if directory.exists() and any(directory.iterdir()):
        for name, content in files.items():
            path = directory / name
            if path.is_symlink() or not path.is_file() or path.read_bytes() != content.encode():
                raise ValueError(f"existing directory differs at {path}, choose an empty directory")
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}.") as tmp:
        for name, content in files.items():
            publish_text(Path(tmp) / name, content)
        Path(tmp).rename(directory)
        fsync_path(directory.parent)


def import_thrombin(name: str, directory: Path, *, source_dir: Path | None = None) -> Path:
    """Download or read both originals locally and verify their digests before conversion."""
    if name not in _SOURCES:
        raise ValueError(f"unknown thrombin benchmark {name!r}")
    sources = {filename: _source(filename, url, digest, source_dir)
               for filename, (url, digest) in _SOURCES[name].items()}
    files = _grandfep(sources) if name == "thrombin_grandfep" else _abfep(sources)
    origin = {
        "set": name,
        "sources": {key: {"url": url, "sha256": digest} for key, (url, digest) in _SOURCES[name].items()},
        "outputs": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in files.items()},
    }
    files["origin.json"] = json.dumps(origin, indent=2, sort_keys=True) + "\n"
    _publish_set(directory, files)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=tuple(_SOURCES))
    parser.add_argument("--source-dir", type=Path, help="read originals from this directory without network access")
    parser.add_argument("--output", type=Path, help="set directory (default runs/benchmark_inputs/NAME)")
    args = parser.parse_args()
    try:
        directory = args.output or Path("runs/benchmark_inputs") / args.name
        path = import_thrombin(args.name, directory, source_dir=args.source_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(path)


if __name__ == "__main__":
    main()
