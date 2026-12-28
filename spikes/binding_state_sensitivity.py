"""Reweight the eight JNK1 edges and replay co-alchemical water selection without MD."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import softmax

from cufep.analysis.mbar import KCAL, R_GAS
from cufep.analysis.populations import population_model
from cufep.benchmarks.populations import compounds, log_populations
from cufep.benchmarks.published import directed_map, files, inputs, state_table
from cufep.config.schema import FixedPopulations, ProtonationPair
from cufep.rbfe.config import load_rbfe_config
from cufep.rbfe.network import Edge, mle
from cufep.rbfe.run import ligands_of

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/rbfe_jnk1/state_populations.yaml"


def read_edges(path, published, pairs):
    fields = (["Lig 1", "Lig 2", "Bennett ddG (kcal/mol)", "Bennett std. error (kcal/mol)"] if published
              else ["ligand_a", "ligand_b", "ddg_kcal_mol", "standard_error"])
    edges = {}
    with path.open(newline="") as fp:
        for row in csv.DictReader(fp):
            a, b, value, se = (row[key] for key in fields)
            e = Edge(a, b, float(value), float(se))
            if (a, b) in edges or not math.isfinite(e.ddg) or not 0 < e.se < math.inf:
                raise ValueError(f"invalid or duplicate edge {e.name}")
            edges[a, b] = e
    if set(edges) != set(pairs):
        raise ValueError("need all eight JNK1 edges with the published directions")
    return [edges[pair] for pair in pairs]


def reweight(cfg, ligands, table, logs, edges):
    """Contrasts to 6a avoid artifacts from moving the mean of the three compounds."""
    states = list(table)
    f, cov = mle(states, edges)
    temp = cfg.thermodynamics.temperature_K
    kt = R_GAS * temp / KCAL
    parents, base, _ = compounds(states, f, cov, table, logs, temp, reference="network")
    contrast = np.eye(len(parents)) - np.eye(len(parents))[parents.index("6a")]
    groups = {p: [i for i, s in enumerate(states) if table[s]["parent"] == p] for p in parents}

    def jacobian(weights):
        jac = np.zeros((len(parents), len(states)))
        for i, indices in enumerate(groups.values()):
            jac[i, indices] = softmax([weights[states[k]] - f[k] / kt for k in indices])
        return contrast @ jac

    def series(v):
        return {p: float(x) for p, x in zip(parents, v, strict=True) if p != "6a"}

    def se(jac):
        return series(np.sqrt(np.maximum(0, np.diag(jac @ cov @ jac.T))))

    jac = jacobian(logs)
    step = math.log10(2)
    pairs = [g for g in cfg.analysis.state_populations if isinstance(g, ProtonationPair)]
    rows = {}
    for target in ["baseline", "pH", *(g.compound for g in pairs), "joint"]:
        for shift in ([0] if target == "baseline" else [-step, step]):
            trial = cfg.model_copy(deep=True)
            if target in ("pH", "joint"):
                trial.thermodynamics.ph += shift
            fixed = []
            for g in trial.analysis.state_populations:
                if isinstance(g, FixedPopulations):
                    fixed.append(g)
                    continue
                base_id, acid_id = g.states()
                # Independently perturb the solution odds and renormalize explicit fractions.
                if target in (g.compound, "joint"):
                    g.pka += shift
                factor = 2 if shift > 0 else 0.5
                ratio = math.exp(logs[acid_id] - logs[base_id])
                if target == g.compound:
                    ratio *= factor
                if target == "pH":
                    ratio /= factor
                fixed.append(FixedPopulations(compound=g.compound,
                                              fractions={base_id: 1 / (1 + ratio), acid_id: ratio / (1 + ratio)}))
            _, via_pka = population_model(trial, ligands)
            trial.analysis.state_populations = fixed
            _, via_fractions = population_model(trial, ligands)
            _, y, c = compounds(states, f, cov, table, via_pka, temp, reference="network")
            _, z, d = compounds(states, f, cov, table, via_fractions, temp, reference="network")
            # Numerical identities only, no accuracy criterion.
            np.testing.assert_allclose([via_pka[s] for s in states], [via_fractions[s] for s in states],
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(c, d, atol=1e-12, rtol=0)
            np.testing.assert_allclose(y, z, atol=1e-12, rtol=0)
            if target in ("baseline", "joint"):
                np.testing.assert_allclose(y, base, atol=1e-12, rtol=0)
            rows[f"{target} {shift:+.8f}"] = {
                "solution_fractions": {s: math.exp(via_pka[s]) for s in states},
                "delta_vs_baseline": series(contrast @ (y - base)),
                "paired_se": se(jacobian(via_pka) - jac),
                "max_fraction_route_residual": float(np.max(np.abs(y - z))),
            }
    return {"temperature_K": temp, "pH": cfg.thermodynamics.ph, "pKa": {p.compound: p.pka for p in pairs},
            "units": "kcal/mol", "baseline_relative_to_6a": series(contrast @ base),
            "baseline_se": se(jac), "scenarios": rows}


def clearances(end, waters):
    """Independent minimum distances to both solutes and every previously selected water."""
    from cufep.alchemy.lrc import nearest_image

    a, b = end["a"], end["b"]
    xyz = a["positions"]
    candidates = [xyz[:max(a["ligand"]) + 1], b["positions"][b["ligand"]]]
    distances = []
    for water in waters:
        delta = xyz[water, None, :] - np.vstack(candidates)
        images = nearest_image(delta.reshape(-1, 3), a["box"])
        distances.append(float(np.linalg.norm(images, axis=1).min()))
        candidates.append(xyz[water])
    return distances


def water_selection(root, cfg, ligands, pairs):
    """Hold coordinates, topology, box and atom order fixed. Verify the original choice first."""
    import openmm.unit as unit

    from cufep.rbfe.charge import _bulk_waters
    from cufep.rbfe.prep import edge_made_from, load_end_states
    from cufep.workflow import WorkflowError, settings_differences

    by_name = {lig.name: lig for lig in ligands}
    result = {}
    backend = None
    for a, b in pairs:
        name = f"{a}~{b}"
        directory = root / "edges" / name
        info = json.loads((directory / "prep/prep.json").read_text())
        current = cfg.model_copy(deep=True)
        if backend is None:
            backend = info["made_from"]["backend"]
        current.backend.name = backend  # validated and held fixed across all eight preparations
        current.solvation.box_shape = info["box_shape"]
        differences = settings_differences(info["made_from"],
                                           edge_made_from(current, by_name[a], by_name[b], info["box_shape"]))
        if (info["ligand_a"], info["ligand_b"]) != (a, b) or differences:
            raise ValueError(f"{directory}: unexpected preparation {differences}")
        charges = [by_name[k].formal_charge for k in (a, b)]
        n = abs(charges[1] - charges[0])
        row = result[name] = {"charge_change_e": charges[1] - charges[0]}
        for leg in ("complex", "solvent"):
            record = info["legs"][leg]
            if not n:
                if record.get("alchemical_waters"):
                    raise ValueError(f"{directory}/{leg}: unexpected waters on an equal-charge edge")
                row[leg] = {"status": "inactive"}
                continue
            end = load_end_states(directory, leg)
            args = []
            for side in ("a", "b"):
                prep = end[side]
                args.extend([SimpleNamespace(topology=prep["topology"], positions=prep["positions"] * unit.nanometer),
                             prep["ligand"]])
            original = _bulk_waters(*args, n, ion_min_distance_nm=0.8)
            if original != record["alchemical_waters"] or record["formal_charges_e"] != charges:
                raise ValueError(f"{directory}/{leg}: 0.8 nm does not reproduce the saved selection")
            try:
                alternate = _bulk_waters(*args, n, ion_min_distance_nm=1.0)
            except WorkflowError as exc:
                row[leg] = {"status": "unavailable", "0.8_nm": original, "reason": str(exc)}
                continue
            before, after = clearances(end, original), clearances(end, alternate)
            if min(before) < 0.8 or min(after) < 1.0:
                raise ValueError(f"{directory}/{leg}: independent periodic distances disagree with selection")
            row[leg] = {"status": "same" if original == alternate else "changed",
                        "0.8_nm": original, "1.0_nm": alternate, "min_nm_before": before, "min_nm_after": after}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preps", type=Path, help="directory containing edges/<A>~<B>/prep for all eight edges")
    parser.add_argument("--edges", type=Path, help="complete cuFEP edges.csv instead of published Bennett values")
    args = parser.parse_args()
    entry = inputs("jnk1_charge", "rbfe")
    paths, pairs, table = files(entry), list(directed_map(entry)), state_table(entry)
    path = args.edges or next(p for p in paths.values() if p.name == "jnk1_out.csv")
    cfg = load_rbfe_config(EXAMPLE)
    ligands = ligands_of(cfg)
    logs = log_populations(table, paths["pka"], ph=cfg.thermodynamics.ph)
    if (pairs != cfg.network.edges or population_model(cfg, ligands)[1] != logs
            or {s.name: s.formal_charge for s in ligands} != {s: int(r["formal_charge"]) for s, r in table.items()}):
        raise ValueError("JNK1 example differs from the published map, charges or population model")
    edges = read_edges(path, args.edges is None, pairs)
    report = {"source": "user-supplied edge estimates" if args.edges else "published Bennett estimates",
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "edges": len(edges),
              "reweighting": reweight(cfg, ligands, table, logs, edges),
              "water_selection": water_selection(args.preps, cfg, ligands, pairs) if args.preps else None}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
