"""Grand canonical NCMC of water (Melling et al., doi:10.1021/acs.jctc.2c00823).

For insertion the reverse selection is one of the N_final waters in the sphere.
For deletion the forward selection is one of the N_initial. In both directions
the switching oxygen must lie inside at both endpoints. Other waters may diffuse.
The proposal uses the same constrained, time-symmetric path as Water-Swap. Its
kinetic energy change plus the change of the live potential includes shadow
work and the change in the dispersion correction. The optional GrandFEP protocol
alternates local and whole-cell proposals, accumulating perturbation work with
the corresponding region volume and water counts (Hui and de Groot, section 2.1).
Only the endpoints reach the production Context and only accepted states enter
the trajectory.
"""
from __future__ import annotations

import math

import numpy as np
import openmm as mm
import openmm.unit as u

from cufep.alchemy.lrc import nearest_image
from cufep.sampling.gcmc import COUNTS, GcmcError, GcmcMover, WaterSwitch, every_water_on
from cufep.sampling.grandfep import GC_PATH
from cufep.sampling.relocation_mc import check_cell, random_rotations
from cufep.sampling.water_swap import REASONS, WaterSwapMover, endpoint_difference


class _WaterPath(WaterSwapMover):
    """The first water is the switching slot. No auxiliary molecule is added."""

    def _switch(self, stage):
        index = stage if self.into_site else self.stages - stage
        if self.grandfep:
            lj, q = GC_PATH[index]
        else:
            fraction = index / self.stages
            lj, q = min(1.0, 2 * fraction), max(0.0, 2 * fraction - 1.0)
        self.trial.setParameter("ws_old_lj", lj)
        self.trial.setParameter("ws_old_q", q)


class GrandCanonicalMover(GcmcMover):
    def __init__(self, spec, context, seed, system_xml, timestep_fs):
        # No approximate screening potential is used in the nonequilibrium path.
        super().__init__(spec, None, seed)
        if spec.attempts != 1 or spec.batch_size != 1:
            raise GcmcError("sampling.gcmc.ncmc requires a single trial at each interval")
        self.context = context
        self.switch = WaterSwitch(context, spec)
        self.engine = "NCMC with live endpoint energies"
        source = mm.XmlSerializer.deserialize(system_xml)
        every_water_on(source, spec)
        settings = dict(spec.ncmc)
        settings.pop("ligand_atom", None)  # resolved on the hybrid before starting the worker
        centre = spec.centre if settings.get("grandfep") else int(spec.ligand_heavy[0])
        self.path = _WaterPath(context, spec.waters, centre, spec.temperature_K,
                               int(self.rng.integers(1, 2**31)), radius_nm=spec.radius_nm,
                               timestep_fs=timestep_fs, trial_source=source, grand=True, **settings)
        self.trial_switch = WaterSwitch(self.path.trial, spec, on=np.ones(len(spec.waters), dtype=bool))

    def _proposal(self, x, box, water, insert, *, full_box=False):
        # Relabel the switching water into the slot. The other waters keep their
        # identities and masks, including the original occupant of the slot.
        indices = np.arange(len(self.waters))
        indices[[0, water]] = indices[[water, 0]]
        trial_on = self.on[indices]
        trial_on[0] = True  # controlled by the continuous parameters only
        order = np.arange(len(x))
        order[self.waters] = self.waters[indices]
        coords = x[order]
        slot = self.waters[0]
        relative = nearest_image(coords[slot] - coords[slot[0]], box)
        if insert:
            if full_box:
                anchor = self.rng.random(3) @ box
            else:
                direction = self.rng.normal(size=3)
                offset = self.spec.radius_nm * np.cbrt(self.rng.random()) * direction / np.linalg.norm(direction)
                anchor = self.centre(x, box) + offset
            coords[slot] = anchor + relative @ random_rotations(self.rng, 1)[0]
        else:
            coords[slot] = coords[slot[0]] + relative
        if full_box:
            self.path._start(box, coords, self.spec.radius_nm, insert, full_box=True)
        else:
            self.path._start(box, coords, self.spec.radius_nm, insert)
        # CUDA may inspect coordinates while uploading parameters. Install the new
        # proposal first: the last rejected trial can have nonfinite positions.
        self.trial_switch.apply(trial_on)
        self.trial_steps, path_work = self.path._propagate()
        if path_work is None:
            self.reason = "region crossing"
            return None
        if not math.isfinite(path_work):
            self.reason = "nonfinite work"
            return None
        endpoint = self.path.trial.getState(getPositions=True).getPositions(asNumpy=True)
        y = endpoint.value_in_unit(u.nanometer)[order]
        if not np.isfinite(y).all():
            self.reason = "nonfinite work"
            return None
        proposed = self.on
        proposed[water] = insert
        active = proposed.copy()
        active[water] = True
        final = np.flatnonzero(active) if full_box else self.in_sphere(y, box, active)
        if water not in final:
            self.reason = "region crossing"
            return None
        work = path_work + endpoint_difference(self.context, x, y, switch=self.switch, proposed=proposed)
        if not math.isfinite(work):
            self.reason = "nonfinite work"
            return None
        return y, proposed, work, len(final)

    def attempt(self, state, *, equilibration=False):
        # Both Contexts use the replica's current parameters (including REST2).
        snapshot = self.context.getState(getPositions=True, getVelocities=True)
        x = snapshot.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = snapshot.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        check_cell(box, self.spec.radius_nm, self.spec.cutoff_nm)
        counts = dict.fromkeys(COUNTS, 0)
        initial_on = self.on
        # The whole cell includes the sphere. Its B and the selection counts must use the same volume.
        full_box = self.path.grandfep and self.rng.random() >= (0.5 if equilibration else 0.2)
        b = self.b
        if full_box:
            b = self.beta * self.spec.excess_chemical_potential_kj_per_mol + math.log(
                float(np.linalg.det(box)) / self.spec.standard_volume_nm3)
        insert = bool(self.rng.integers(2))
        direction = "insertions" if insert else "deletions"
        counts[direction + "_attempted"] = 1
        if insert:
            choices = np.flatnonzero(~self._on)
        else:
            choices = np.flatnonzero(self._on) if full_box else self.in_sphere(x, box)
        if not len(choices) and insert:
            raise GcmcError("no ghost water is left; increase sampling.gcmc.ghost_waters")
        work, probability = None, 0.0
        self.trial_steps = 0
        self.reason = "empty source"
        try:
            result = None
            if len(choices):
                result = self._proposal(x, box, int(self.rng.choice(choices)), insert, full_box=full_box)
            if result is not None:
                y, proposed, work, count = result
                log_p = (b - math.log(count) if insert else math.log(len(choices)) - b)
                probability = math.exp(min(0.0, log_p - self.beta * work))
                self.reason = "Metropolis"
                if self.rng.random() < probability:
                    self.set_on(proposed)
                    self.context.setPositions(y)
                    self.context.setVelocitiesToTemperature(self.spec.temperature_K, int(self.rng.integers(1, 2**31)))
                    x = y
                    counts[direction + "_accepted"] += 1
                    self.reason = "accepted"
        except Exception:
            self.set_on(initial_on)
            self.context.setPositions(snapshot.getPositions())
            self.context.setVelocities(snapshot.getVelocities())
            raise
        counts["waters_in_the_sphere"] = len(self.in_sphere(x, box))
        counts["trial"] = (int(insert), counts[direction + "_accepted"], work, probability,
                           counts["waters_in_the_sphere"], self.trial_steps)
        if self.path.grandfep:
            counts["trial"] += (int(full_box), REASONS.index(self.reason))
        return counts
