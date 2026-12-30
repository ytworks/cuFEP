# Review of the LFMiddle water and equilibration paths
Status: Done (PR #102, implementation)
Refs: PR #102 comment 8221509267, 2026-12-30-cupotential-lfmiddle.md, docs/rbfe-water.md

## Context

The review of 6221ef9 found that each change of the water Hamiltonian changes the
acceleration used to interpret a leapfrog velocity. The initial cell can also cease
to meet the backend limits during NPT. Several restart paths could lose the origin
of their initial MD or combine water protocols with different propagation rules.

## Approach

- Convert between full and half-step velocities at both ends of each of the 79
  propagation blocks, project the velocities and reject non-finite states. Record
  this protocol in Water-Swap and GCNCMC settings, including in the leg result.
- Prepare membrane contexts with the same margin as the leg, recheck the final
  NPT cell, validate the terminal state and suppress COM removal under restraints.
- Account for minimisation in worker allocation. Release inline CUDA contexts
  before starting workers. Use one pass for stock starts and the requested seed.
- Check retained preparation, restraints, schedules, receptor and water starts
  before reuse. Report backend and GCMC mismatches separately. Compare the two
  backends at the same coordinates after the diagnostic MD.

## Invariants

Keep the work, acceptance, lambda path, lengths, estimator and analysis version.
Preserve independent analysis of old results and unchanged records for legs with
no switching. Honour the configured fallback and record any use of it.

## Verification

Reproduce the findings with regression tests, including an interacting, frictionless
forward and reverse path. Run the CPU and GPU suites in Docker, including a membrane
pre-equilibration and the static stock comparison. Check lint, the four harness
checks, an independent diff review and PR CI. No new accuracy runs in this change.

## Scope of the accuracy comparison

The 30 checks against d2fe912 construct no Context and run no MD. The proposed
Stage 2 network would use completed 0b0cbec edges with stock pre-equilibration
alongside new edges with cuPotential pre-equilibration. Record that difference
when interpreting the combined estimates. Reuse completed estimates only,
never the old equilibration, starts or checkpoints for a new cuPotential run.
This comparison does not permit mixing different water switching protocols.

## Results

All 1,958 CPU and 160 GPU test IDs passed in the official image. Two CPU groups
ran together to keep the MBAR solve before the test that imports PyMBAR directly.
The GPU suite covered a POPC bilayer and a frictionless interacting round trip.
The [water audit](../rbfe-grandfep-audit.md) records the displacement, work and
ideal-site measurements. The short series do not establish stationarity.

All 30 synthetic checks and 48 CLI plans matched. The CLI read the previous
Water-Swap and GCNCMC results separately. The independent review found a stale
device after a new grant. The inline leg now follows the scheduler's first GPU
and releases runtime contexts after restrained NPT too.
