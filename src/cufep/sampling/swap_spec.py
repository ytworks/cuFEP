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
    stages: int = 80
    steps_per_stage: int | None = None


def water_swap_spec(config, prep, *, ligand=None) -> WaterSwapSpec:
    """Use the pose of A for the hybrid, excluding dummy atoms of B."""
    from cufep.workflow import WorkflowError, named_protein_atom

    topology = prep["topology"]
    atoms = list(topology.atoms())
    protein = [atoms[i] for i in prep["protein"]]
    if config.center_atom == "auto":
        positions = np.asarray(prep["positions"])
        heavy = [i for i in (prep["ligand"] if ligand is None else ligand)
                 if atoms[i].element is not None and atoms[i].element.atomic_number > 1]
        alpha = [a.index for a in protein if a.name == "CA" and a.element and a.element.symbol == "C"]
        if not heavy or not alpha:
            raise WorkflowError("sampling.water_swap.center_atom: auto needs a ligand heavy atom and a protein CA")
        distances = np.linalg.norm(positions[alpha] - positions[heavy].mean(axis=0), axis=1)
        centre = alpha[int(np.argmin(distances))]
    else:
        centre = named_protein_atom(config.center_atom, atoms, prep["protein"], prep.get("input_chains"),
                                    "sampling.water_swap.center_atom")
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
    return WaterSwapSpec(np.array(waters, dtype=int), centre, config.radius_nm, config.interval_ps, volume,
                         config.stages, config.steps_per_stage)


class SwapAdapter:
    """Use the same per-replica scheduling and in/out count storage as relocation MC."""

    engine = "stock OpenMM (NCMC Water-Swap)"

    def __init__(self, spec, context, seed):
        import openmm as mm

        from cufep.sampling.water_swap import WaterSwapMover

        swap = spec.relocation
        source = None
        if spec.backend in ("cupotential", "cupo"):
            source = mm.XmlSerializer.deserialize(spec.system_xml)
            self.engine = "stock OpenMM NCMC with cuPotential endpoint energies"
        self.mover = WaterSwapMover(context, swap.waters, swap.centre, spec.temperature_K, seed,
                                    radius_nm=swap.radius_nm, timestep_fs=spec.timestep_fs,
                                    stages=swap.stages, steps_per_stage=swap.steps_per_stage,
                                    reference_volume_nm3=swap.reference_volume_nm3, trial_source=source)

    def attempt(self, state):
        # The worker has already set this replica's state on the live Context.
        result = self.mover.attempt()
        return {"direction": "in" if result.into_site else "out", "accepted": result.accepted}
