"""Solution populations and propagation of the full covariance to centred compound affinities."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from cufep.analysis.mbar import KCAL, R_GAS


def pair_populations(ph: float, pka: float) -> tuple[float, float]:
    """Log fractions of the deprotonated and protonated states, without exponentiating pKa."""
    log_ratio = math.log(10) * (ph - pka)
    if not math.isfinite(log_ratio):
        raise ValueError("invalid pH or pKa")
    return -float(np.logaddexp(0, -log_ratio)), -float(np.logaddexp(0, log_ratio))


def log_populations(table: dict[str, dict], path: Path | None, *, ph: float | None = None) -> dict[str, float]:
    """Read the public two-state pKa file (deprotonated, protonated, pKa).

    Independent two-state acid/base equilibria only. A multi-state group with no
    population model cannot be interpreted as an equal mixture.
    """
    result = {}
    parents = {s: row.get("parent", s) for s, row in table.items()}
    if path is not None:
        lines = [line.split() for line in path.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if not lines or lines[0][0] != "pH" or len(lines[0]) != 2:
            raise ValueError(f"{path}: expected pH on the first line")
        reference_ph = float(lines[0][1])
        if not math.isfinite(reference_ph) or ph is not None and ph != reference_ph:
            raise ValueError(f"{path}: reference pH {reference_ph} conflicts with run pH {ph}")
        ph = reference_ph
        for base, acid, pka in lines[1:]:
            if (base not in table or acid not in table or parents[base] != parents[acid]
                    or base in result or acid in result
                    or int(table[acid]["formal_charge"]) != int(table[base]["formal_charge"]) + 1):
                raise ValueError(f"{path}: invalid deprotonated/protonated pair {base}, {acid}")
            result[base], result[acid] = pair_populations(ph, float(pka))
    for state, parent in parents.items():
        if state not in result:
            if list(parents.values()).count(parent) != 1:
                raise ValueError(f"missing population for {state} in {parent}")
            result[state] = 0.0
    return result


def compounds(states: list[str], dg, covariance, table: dict[str, dict], log_p: dict[str, float],
              temperature_K: float, *, reference: str = "experiment") -> tuple[list[str], np.ndarray, np.ndarray]:
    """Sum disjoint bound states, then apply the compound reference and transform uncertainty.

    log_p contains log solution fractions. pKa and experimental inputs are fixed.
    """
    from scipy.special import logsumexp

    f = np.asarray(dg, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    n = len(states)
    if (len(set(states)) != n or not n or set(states) != set(table) or set(log_p) != set(table)
            or f.shape != (n,) or covariance.shape != (n, n)
            or not np.isfinite(f).all() or not np.isfinite(covariance).all()
            or not math.isfinite(temperature_K) or temperature_K <= 0):
        raise ValueError("need exactly one finite estimate per state, full covariance and positive temperature")
    kt = temperature_K * R_GAS / KCAL
    groups = defaultdict(list)
    for i, state in enumerate(states):
        groups[table[state].get("parent", state)].append(i)
    m = len(groups)
    jac = np.zeros((m, n))
    values, target = np.empty(m), np.zeros(m)
    if reference not in ("absolute", "network", "experiment"):
        raise ValueError("invalid reference for compound free energies")
    for j, indices in enumerate(groups.values()):
        if reference == "experiment":
            exp = {float(table[states[i]]["exp_dg_kcal_mol"]) for i in indices}
            if len(exp) != 1:
                raise ValueError("inconsistent experimental values for states of one compound")
            target[j] = exp.pop()
        weights = np.array([log_p[states[i]] for i in indices])
        if not np.isfinite(weights).all() or not math.isclose(float(logsumexp(weights)), 0, abs_tol=1e-12):
            raise ValueError("solution populations must sum to one per compound")
        log_k = weights - f[indices] / kt
        total = logsumexp(log_k)
        values[j] = -kt * total
        jac[j, indices] = np.exp(log_k - total)
    if reference != "absolute":
        values += target.mean() - values.mean()
        jac -= jac.mean(axis=0)
    return list(groups), values, jac @ covariance @ jac.T
