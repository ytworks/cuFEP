"""Resolve a Water-Swap site from the prepared complex, independently of the restart box."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaterSwapSpec:
    waters: np.ndarray
    centre: int
    radius_nm: float
    interval_ps: float
    reference_volume_nm3: float


def grandfep_centre(prep, ligand, *, core, ligand_atom=None) -> int:
    """Select an atom present at both endpoints, using only A's prepared pose."""
    from cufep.alchemy.lrc import nearest_image
    from cufep.workflow import WorkflowError

    atoms = list(prep["topology"].atoms())
    heavy = [int(i) for i in ligand if atoms[i].element and atoms[i].element.atomic_number > 1]
    shared = sorted(set(heavy).intersection(core))
    if not shared:
        raise WorkflowError("grandfep requires a common ligand heavy atom")
    if ligand_atom is not None:
        if not 0 <= ligand_atom < len(ligand) or ligand[ligand_atom] not in shared:
            raise WorkflowError("ligand_atom must index a common heavy atom in ligand A (zero based)")
        return int(ligand[ligand_atom])
    x, box = np.asarray(prep["positions"]), np.asarray(prep["box"])
    first = x[heavy[0]]
    centre = first + nearest_image(x[heavy] - first, box).mean(axis=0)
    return int(shared[np.argmin(np.linalg.norm(nearest_image(x[shared] - centre, box), axis=1))])


def water_swap_spec(config, prep, *, ligand, core) -> WaterSwapSpec:
    """Use the pose of A for the hybrid, excluding dummy atoms of B."""
    from cufep.workflow import WorkflowError

    topology = prep["topology"]
    centre = grandfep_centre(prep, ligand, core=core, ligand_atom=config.ligand_atom)
    waters = []
    for r in topology.residues():
        if r.name == "HOH":
            sites = sorted(r.atoms(), key=lambda a: a.element.atomic_number if a.element else 0)
            if [a.element.symbol if a.element else None for a in sites] != ["H", "H", "O"]:
                raise WorkflowError("sampling.water_swap requires rigid three-site waters")
            waters.append([sites[2].index, sites[0].index, sites[1].index])
    if not waters:
        raise WorkflowError("sampling.water_swap needs waters in the complex")
    volume = float(np.linalg.det(prep["box"]))
    return WaterSwapSpec(np.array(waters, dtype=int), centre, config.radius_nm, 25.6, volume)


class SwapAdapter:
    """Use the same per-replica scheduling and in/out count storage as relocation MC."""

    engine = "stock OpenMM (NCMC Water-Swap)"

    def __init__(self, spec, context, seed):
        import openmm as mm
        import openmm.unit as u

        from cufep.backends.openmm_stock import StockBackend
        from cufep.sampling.water_swap import WaterSwapMover

        swap = spec.relocation
        # Both production backends supply their own endpoint energies, including tails.
        source = mm.XmlSerializer.deserialize(spec.system_xml)
        # LegSpec carries a barostat-free stock System. Match the live worker's
        # pressure law even on cuPotential, using a dedicated seed in the trial.
        if not spec.has_barostat:
            raise ValueError("Water-Swap requires an NPT leg")
        stock = StockBackend()
        barostat = (stock.make_membrane_barostat if spec.barostat == "membrane"
                    else stock.make_isotropic_barostat)
        source.addForce(barostat(spec.pressure_bar * u.bar, spec.temperature_K * u.kelvin, spec.barostat_frequency))
        self.engine = f"stock OpenMM NCMC with {spec.backend} endpoint energies"
        self.mover = WaterSwapMover(context, swap.waters, swap.centre, spec.temperature_K, seed,
                                    radius_nm=swap.radius_nm, timestep_fs=spec.timestep_fs,
                                    friction_per_ps=spec.friction_per_ps, trial_source=source,
                                    reference_volume_nm3=swap.reference_volume_nm3)

    def attempt(self, state, *, equilibration=False):
        import math

        import openmm.unit as u

        result = self.mover.attempt()
        now = self.mover.context.getState(getPositions=True)
        x = now.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = now.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        radius = self.mover.radius * np.cbrt(np.linalg.det(box) / self.mover.volume)
        count = int(self.mover._inside(x, box, radius).sum())
        p = math.exp(min(0.0, result.log_ratio)) if result.log_ratio is not None else 0.0
        trial = (int(result.into_site), int(result.accepted), result.work_kj_mol, p, count, result.steps)
        from cufep.sampling.water_swap import REASONS

        trial += (0, REASONS.index(result.reason))
        return {"direction": "in" if result.into_site else "out", "accepted": result.accepted,
                "trial": trial}


def trial_row(spec, results):
    """All trials of one iteration, by state and in order. NaN direction means unused slot."""
    from cufep.steps import md_steps

    if isinstance(spec.relocation, WaterSwapSpec):
        interval = 1.6
    elif spec.gcmc is not None and spec.gcmc.ncmc is not None:
        interval = 3.2
    else:
        return None
    period = md_steps(interval, spec.timestep_fs)
    slots = (spec.steps_per_iteration + period - 1) // period
    row = np.full((spec.n_states, slots, 8), np.nan)
    index = [0] * spec.n_states
    for result in results:
        for state, trial in (result or {}).get("ncmc", ()):
            row[state, index[state]] = trial
            index[state] += 1
    return row


def trial_summary(samples, start):
    """Mean over the recorded trials in each state, omitting work of aborted paths."""
    trials = samples["ncmc"][start:]
    out = {"switching_steps": np.nansum(trials[..., 5], axis=(0, 2)).astype(int).tolist(),
           "switching_steps_before_production": np.nansum(samples["ncmc"][:start, ..., 5],
                                                         axis=(0, 2)).astype(int).tolist()}
    if trials.shape[-1] == 8:
        from cufep.sampling.water_swap import REASONS

        # ad9b6c4 recorded two half-blocks and one extra reason index. Retain
        # the historical definitions when reading its saved samples only.
        conditions = (samples.get("attrs") or {}).get("conditions") or {}
        settings = conditions.get("settings") or {}
        switch = settings.get("water_swap") or (settings.get("gcmc") or {}).get("ncmc") or {}
        legacy = switch.get("grandfep") is True
        complete_steps = 3200 if legacy else 3160
        reasons = (*REASONS, "no ghost") if legacy else REASONS
        out["reason_codes"] = list(reasons)
        out["by_phase"] = {}
        for phase, data in (("equilibration", samples["ncmc"][:start]), ("production", trials)):
            rows = data[np.isfinite(data[..., 0])]
            counts = []
            for full_box, region in enumerate(("sphere", "box")):
                for direction in (0, 1):
                    selected = rows[(rows[:, 6] == full_box) & (rows[:, 0] == direction)]
                    if not len(selected):
                        continue
                    outcomes = np.bincount(selected[:, 7].astype(int), minlength=len(reasons))
                    counts.append(dict(region=region, inward=bool(direction), attempts=len(selected),
                                       accepted=int(selected[:, 1].sum()),
                                       complete=int((selected[:, 5] == complete_steps).sum()),
                                       outcomes=dict(zip(reasons, outcomes.tolist(), strict=True))))
            out["by_phase"][phase] = counts
    for k, column in enumerate(("work_kj_mol", "acceptance_probability", "waters_in_the_sphere"), start=2):
        values = []
        for window in trials[..., k].transpose(1, 0, 2):
            valid = window[np.isfinite(window)]
            values.append(float(valid.mean()) if valid.size else None)
        out[column] = values
    return out
