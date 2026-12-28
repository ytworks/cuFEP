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


def water_swap_spec(config, prep, *, ligand=None) -> WaterSwapSpec:
    """Use the pose of A for the hybrid, excluding dummy atoms of B."""
    from cufep.workflow import WorkflowError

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
        chains = prep.get("input_chains") or {}
        selected = []
        for atom in protein:
            r = atom.residue
            chain = str(chains.get(r.chain.id, r.chain.id) or "").strip()
            resid = str(r.id) + (r.insertionCode or "").strip()
            if f"{chain}:{resid}:{atom.name}" == config.center_atom:
                selected.append(atom.index)
        if len(selected) != 1:
            raise WorkflowError(f"sampling.water_swap.center_atom {config.center_atom} matches "
                                f"{len(selected)} protein atoms, expected one")
        centre = selected[0]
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
    return WaterSwapSpec(np.array(waters, dtype=int), centre, config.radius_nm, config.interval_ps, volume)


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
                                    reference_volume_nm3=swap.reference_volume_nm3, trial_source=source)

    def attempt(self, state):
        # The worker has already set this replica's state on the live Context.
        result = self.mover.attempt()
        return {"direction": "in" if result.into_site else "out", "accepted": result.accepted}
