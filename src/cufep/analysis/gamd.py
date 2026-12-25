"""Production diagnostics for the comparison of GaMD and REST2. No estimator reads them."""
from __future__ import annotations

import numpy as np


def _distribution(series) -> dict:
    """Boost actually applied in a window. Count missing rows separately on partial records."""
    values = series[np.isfinite(series)]
    result = {"count": len(values), "missing": len(series) - len(values)}
    if values.size:
        result.update(mean=float(values.mean()), sd=float(values.std()), min=float(values.min()),
                      max=float(values.max()), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                      fraction_positive=float(np.mean(values > 0)))
    return result


def boost_summary(production) -> dict:
    """Distributions per window and per region, including zero boosts at the two ends."""
    values = np.asarray(production, dtype=float)
    regions = ("ligand", "pocket")[:values.shape[2]]
    rows = []
    for i, window in enumerate(values.transpose(1, 0, 2)):
        row = {"window": i, **{region: _distribution(v) for region, v in zip(regions, window.T, strict=True)}}
        if len(regions) > 1:
            row["total"] = _distribution(window.sum(axis=1))
        rows.append(row)
    return {"units": "kJ/mol", "windows": rows}


def pocket_chi1(samples: dict, first: int, record: dict) -> dict | None:
    """Follow side chains of the recorded site by replica, retaining their distances in the prepared pose.

    Use the same sectors for all arms: chi1 modulo 360 degrees, centred on +60, 180 and -60.
    Transitions and occupancy use the existing core-of-a-well rule of exchange_tracking.
    """
    from cufep.analysis.exchange_tracking import track_torsions

    distances = record.get("chi1_nearest_ligand_nm")
    if distances is None or "replica_states" in samples:
        return None
    columns = record["columns"]
    indices = [i for i, label in enumerate(columns) if label.startswith("chi1_rad ")]
    site = np.asarray(samples["site"])
    if site.ndim != 3 or site.shape[2] != len(columns) or len(indices) != len(distances):
        return None
    angles = site[first:][:, :, indices]
    if not np.isfinite(angles).all():
        return None  # a partial record cannot establish a continuous path for each replica
    centres, borders = [60, 180, 300], [0, 120, 240]
    wells = {"period": 2 * np.pi, "centres": np.radians(centres), "borders": np.radians(borders)}
    numbers = track_torsions(angles, np.asarray(samples["states"])[first:], [wells] * len(indices))
    return {"pocket_nm": record["pocket_nm"], "centres_deg": centres, "borders_deg": borders,
            "residues": [{"residue": columns[i].removeprefix("chi1_rad "), "nearest_ligand_nm": distance, **row}
                         for i, distance, row in zip(indices, distances, numbers, strict=True)]}
