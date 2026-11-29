# Progress

Cross-session memory. Rules: `.claude/rules/progress-log.md`.
Older Change Log entries: `docs/progress/archive/change-log.md`.

## Product

**Goal** (plan `docs/plans/2026-11-18-abfe-engine.md`): absolute binding free energies (ABFE) on
OpenMM, on all GPUs of a machine, from two files.

- Inputs: a protein PDB and a ligand SDF with the ligand placed in the pocket. Every other
  setting has a recommended default with its basis and can be set in YAML.
- Backends: NVIDIA's cuPotential plugin for OpenMM by default, stock OpenMM as the second
  backend and the fallback. cuPotential is a compute backend, not a force field; the force
  fields are ff14SB, TIP3P, Lipid21 and OpenFF 2.2.1 with AM1-BCC charges.
- Soluble proteins in water; membrane proteins in a POPC bilayer when `membrane.enabled` is set
  (never detected).
- Protocol: double decoupling with Boresch restraints chosen from the protein-ligand
  interactions of unrestrained MD of the complex (Ding et al., arXiv:2603.22274; as OpenFE
  chooses them with `restraints.selection: auto`), Hamiltonian replica exchange with REST2 on
  the ligand and its pocket, adaptive lambda scheduling (Midgley et al. 2025), MBAR with the
  checks of the literature. Defaults and terms follow the literature and published open methods
  (`docs/configuration.md`); one calculation per ligand.
- Speed is a requirement: replicas spread over all GPUs in proportion to the work, several
  workers per GPU through NVIDIA MPS.
- Benchmarks against experiment and the FEP+ predictions of the Schrödinger public binding free
  energy benchmark (MIT licence): TYK2 (kinase) and A2A (GPCR in a bilayer).
- Version 0.1: neutral ligands only, no cofactors.
- Distribution: a Docker image built from `docker/Dockerfile`; an image with the plugin is not
  published before the licence question is settled (`docs/LICENSING.md`).

## Current Status

Snapshot date: 2026-11-25. `main` holds PR #1 (the engine of plan
`docs/plans/2026-11-18-abfe-engine.md`), PR #2 (the README and the harness), PR #3 (wording fixes
and ruff), PR #4 (plan `docs/plans/2026-11-20-full-benchmarks-and-accuracy-wiki.md`: benchmarks
with the settings of the examples, the full sets, an accuracy wiki), PR #6 (plan
`docs/plans/2026-11-21-restraints-from-md-interactions.md`, done: the Boresch restraint from the
protein-ligand interactions of unrestrained MD, the default `restraints.selection`) and PR #7,
merged on the owner's order of 2026-11-22 (plan
`docs/plans/2026-11-21-als-initial-window-design.md`, done: adaptive lambda scheduling of the
complex leg starts from 30 windows and reads the overlap of a pair alone, window settings per
leg, `max_windows` 100). Analysis version 10. The whole diff of PR #7 was reviewed by readers
who did not write it (two independent reviews and six passes of Codex, the last without a
finding): their findings are fixed, each after it was reproduced, or answered on PR #7. Both
examples ran once with the image of commit 720cdb1, in which the MD for the restraint starts
from the pose that was given, and the TYK2 example three times with the present defaults of the
complex leg (below). PR #8, merged on the owner's order of 2026-11-22, added one run of both full
benchmark sets with the present defaults and the accuracy pages written from it (the row "Benchmarks").
PR #9, merged on the owner's order of 2026-11-23 (the accuracy plan, done): the windows of a leg
start from the walk whatever number of workers it has; three settings that stay off by default. PR #15, merged on the owner's order of 2026-11-25 (the plans of 2026-11-24, done): a bilayer with a 4-site water, `membrane.complex_leg` and `membrane.water`, water relocation moves and grand canonical moves of water, all off by default; no default changed.

| item | status |
|---|---|
| Unit tests (CPU) | 774 passed (2026-11-25, branch `feat/rbfe`, image `cufep:dev` with the RBFE packages, `scripts/in_docker.sh python -m pytest`; the last one, the reserved names of the output root, passed again after its fix with the RBFE tests) |
| GPU tests | 65 passed (2026-11-25, two GPUs, branch `feat/rbfe`, `scripts/in_docker.sh --gpus 0,1 python -m pytest tests/gpu`): the 55 of before (REST2, water relocation and grand canonical moves with TIP3P and OPC) and 10 of hybrid legs (each state against a tight Ewald sum on both backends, with and without REST2; the evaluation of all states; replica exchange); none builds a bilayer |
| CI | `unit` (CPU tests in the conda environment of `docker/environment.yml`); `harness` (PROGRESS.md budget, README pair, names of commercial products, ruff) |
| TYK2 example (ejm_31, experiment -9.54 kcal/mol) | `config.yaml` sets 5 ns of production per window (PR #4; the default stays 10 ns). With `selection: auto` in the full TYK2 run: -9.84 ± 0.33 kcal/mol; one earlier calculation: -8.94 ± 0.77. With the default `interactions` and the MD for the restraint from the pose that was given, four calculations of the same YAML and seed (4 GPUs each, PR #6): -12.16 ± 0.32 (image of 720cdb1), -12.23 ± 0.64, -8.84 ± 0.91 and -8.33 ± 0.74 (image of 1b770da, the same code of the sampling); mean -10.39, standard deviation 2.09 kcal/mol. Complex leg 42.95, 42.91, 40.19, 39.34 (standard deviation 1.86); solvent leg 20.23, 20.13, 20.77, 20.44 (0.29); release of the restraint -10.55 to -10.57. The four chose the same six anchors (backbone of VAL 981, its hydrogen bond in 764 to 771 of 800 frames) with the same reference angles. Overlap criterion met in every leg (lowest 0.131); a window with fewer than 50 independent samples in five of the eight legs (fewest 6, a solvent leg). The 1 ns blocks of one complex leg range from 38.1 to 43.2 kcal/mol. The first version of the selection (MD for the restraint after 5 ns of free MD), four runs: -10.85, -11.99, -5.83, -9.77, standard deviation 2.7. In the full TYK2 run with the present defaults (e77a6c5, PR #8): -10.08 ± 0.37 (complex leg 40.43, solvent leg 19.79; 33 and 18 windows; lowest overlap 0.154 and 0.189; a window with fewer than 50 independent samples in the complex leg) |
| Starts of the complex leg (plan `docs/plans/2026-11-21-als-initial-window-design.md`, PR #7) | A is the default since 2026-11-22 (the owner's choice), so its three runs are runs of the TYK2 example as it is now. TYK2 example, three starts of the complex leg, three calculations each with the same YAML and seed (image of 5e2cf33, 4 GPUs each; the overlap of a pair alone, threshold 0.30; solvent leg as the default), kcal/mol. A (30 windows, those of mode fixed): -9.36 ± 0.56, -9.63 ± 0.37, -9.33 ± 0.51; mean -9.44, standard deviation 0.17. B (30 windows, denser at vanish 0.7 to 0.9): -10.01 ± 0.34, -9.64 ± 0.52, -11.71 ± 0.53; -10.45, 1.11. C (59 windows placed as B): -11.43 ± 0.46, -6.41 ± 0.59, -7.64 ± 0.43; -8.50, 2.62. The four runs of the row above: -10.39, 2.09. Complex leg, standard deviation: 0.20, 1.23, 2.20 (1.86). Lowest overlap 0.141 to 0.153 (A), 0.128 to 0.129 (B), 0.081 to 0.085 (C); a window with fewer than 50 independent samples in the complex leg of 2, 1 and 1 of the three runs; 0 or 1 round trip in the complex leg of every run. Three runs give a standard deviation only roughly. Tables: the plan (`spikes/m19_window_runs.py`) |
| A2A example (4e, experiment -12.07 kcal/mol) | in the full A2A run: -18.91 ± 0.52 kcal/mol (complex leg 44.68); one earlier calculation with the same settings: -11.95 ± 0.73 (complex leg 37.61). With the default `interactions` (one calculation, image of commit 0f3aa32, 4 GPUs, PR #6): -12.14 ± 0.49 kcal/mol (complex leg 38.71); lowest overlap 0.102 and 0.178; a window with fewer than 50 independent samples in the complex leg; restraint from the hydrogen bond with ALA 59 (773 of 800 frames), all four trajectories on the plugin. A second calculation (fce6929): -16.85 ± 0.64 kcal/mol (complex leg 43.04), with the restraint on ASN 253 where the first had it on ALA 59. Both started the MD for the restraint after 10 ns of free MD. From the pose that was given, held through those 10 ns (one calculation, 720cdb1, 4 GPUs): -15.47 ± 1.00 kcal/mol (complex leg 41.83 ± 0.99, solvent leg 16.57 ± 0.14, release -9.80); lowest overlap 0.163 and 0.170; fewest independent samples 15 (complex leg, a window of the vanish stage, below 50) and 280; restraint from the hydrogen bond with GLU 169 (795 of 800 frames), the first of 54 ranked candidates; the hydrogen bonds with ASN 253 of the input pose are in 648 and 462 frames, the one with ALA 59 in 234; ligand RMSD 0.81 A; all four trajectories on the plugin; the same command again computed nothing again. In the full A2A run with the present defaults (e77a6c5, PR #8): -13.50 ± 0.34 (complex leg 39.76, solvent leg 16.54; 30 and 17 windows; lowest overlap 0.169 and 0.178; fewest independent samples 5, complex leg; restraint from the stacking with PHE 168, 785 of 800 frames) |
| Benchmarks | both full sets once with the present defaults, image of e77a6c5 on eight GPUs, 2026-11-22 (PR #8; `benchmarks/results/`, `docs/wiki/Accuracy.md`), both exit 0, one calculation per ligand, kcal/mol with 95 % bootstrap intervals over ligands. TYK2 16/16: mean signed error -1.20 [-1.83, -0.60], RMSE after removing the mean error 1.25 [0.75, 1.62], Kendall tau 0.47 [0.12, 0.75] (FEP+ 0.00, 0.47, 0.81). A2A 17/17: -4.14 [-5.36, -2.85], 2.68 [1.76, 3.24], 0.34 [-0.03, 0.67] (FEP+ -0.16, 1.08, 0.59). By the definitions of the Felis paper (R^2, offset, RMSE after offset, MAE, correct order ratio): TYK2 0.35, 1.20, 1.25, 0.94, 0.91; A2A 0.19, 4.14, 2.68, 2.16, 0.81 (Felis, arXiv:2603.22274 v3, three calculations averaged: 0.69, 0.04, 0.82, 0.56, 0.97 and 0.55, 2.74, 1.16, 0.88, 1.00; issue #5). No result NOT RELIABLE (lowest overlap 0.140 to 0.172 and 0.105 to 0.169); a window with fewer than 50 independent samples in 12/16 and 14/17 ligands (fewest 11 for TYK2; 4 and 5 in the complex legs of 4q and 4e). From the files of the runs: every restraint by `interactions` (TYK2: the hydrogen bond with VAL 981 in all 16; A2A: ASN 253 in 11, stacking with PHE 168 in 5, GLU 169 in 1; 736 to 797 of 800 frames); the 33 complex legs adaptive by the overlap of a pair alone with 0.30, 31 to 36 and 30 to 32 windows from 30 (7 A2A legs kept 30); the 33 solvent legs by the matrix of the stage with 0.18, 16 to 21 windows; all 66 legs on the plugin, no fallback; `cufep benchmark report` on the summaries gives the recorded reports again. The run of 3b45bfe (PR #4; `selection: auto`, the complex legs from 3, 5 and 9 windows by 0.18 of the stage matrix; record in the tree of cda6965): TYK2 -0.62, 1.74, 0.12; A2A -4.12, 2.26, 0.38; ligand by ligand the two runs differ by -3.76 to +2.27 (TYK2) and -4.78 to +5.41 (A2A). The subset tier is not run apart: its ligands are in the full sets with the same settings |
| Accuracy cross-check against OpenFE | stopped (plan of 2026-11-18, step 11) |
| Official image | built locally from `docker/Dockerfile`; not published |
| Development harness | PR #2; ruff 0.17.5 with the rules of fmeta (`scripts/lint.sh`) by PR #3 |

Open items:
- Plan `docs/plans/2026-11-28-rbfe-accuracy.md` (in progress, issue #27; the owner's request of 2026-11-28): four changes of the relative calculations, each a setting whose default stays the present behaviour: the start of given lambda windows as a precalculation makes it (with a control of 11 fixed windows), terminal flip Monte Carlo, the bonded terms of dummy atoms by the rule of Fleck et al. 2021, REST2 on the atoms a transformation changes. Verification: control and change on one image with the windows of the record of 957a9cf, two calculations each, one edge at a time on six GPUs; 16 runs without a condition; the held-out target is decided when a change is a candidate for a default. Implemented (CPU tests; GPU tests of item 1): item 1 (f80b132: `lambda_schedule.start_configurations`, windows and `sampling.production_ns` per leg, `md_ps`; this tree builds the Systems and conditions of all 86 legs of the two records) and item 2 (3367749: `sampling.terminal_flip`, off by default). From the records, without experimental values: no TYK2 edge and 13 of the 21 A2A edges have a terminal group the moves turn, and in all 13 the stored frames of the complex leg at lambda 0 never show the other orientation (the solvent leg: 6.7 to 44.2 %). Item 3 (fcd3fc7, 97cd298: `alchemy.dummy_bonded_terms: separated`, the rule of Fleck et al. 2021 at terminal junctions; at dual and triple junctions each dummy on the bridge keeps its bond, one angle and one added dihedral, which makes its contribution a constant to 1e-9 in the quadrature of the tests, where the two angles of 90 degrees of the paper leave -ln(sin) of the physical angle; the 43 recorded edges have 94 junctions, none left as it is). Its check in place of a solvation cycle (`spikes/m47`, solvent leg, six MD runs of 1 ns per set, the ligand alone against itself as what nothing gives): on TYK2 ejm_55~ejm_54 the default `all` gives the physical atoms at the junctions another distribution than the ligand alone at both ends (16 to 26 numbers beyond 3 standard errors, angles off by 0.4 to 1.0 degrees, shares of a dihedral by 0.04 to 0.20), and `separated` gives that of the ligand alone (0 beyond 3 standard errors, as the ligand alone against itself) after two changes the check led to: a dihedral between dummies on two bonded bridges is deleted (it was kept: a wrong term in four TYK2 edges), and a dummy is anchored to the pair whose far atom has the most bonds, not to a hydrogen of a group that turns; edge runs with `separated`: none yet. Item 4 (`sampling.rest2.region: perturbed`, a region of a relative run alone, not the default: REST2 on the unique atoms and the core atoms that are in a bonded term with a unique atom, in a core term the ligands do not share, or change their Lennard-Jones; no residue of the protein; the rule is cuFEP's own, the sources give none; in the 43 recorded edges 6 to 51 % (TYK2) and 24 to 81 % (A2A) of the atoms of the hybrid ligand are hot and the largest charge difference of a cold atom is 0.043 e; runs: none yet). Verification runs started on the owner's word of 2026-11-28 (GPUs 0-5, one at a time). Item 1, TYK2 ejm_55~ejm_54 (experiment -1.32 kcal/mol; image f80b132, two calculations each, the same MD per leg): the windows of the record (9 and 9) +0.72 ± 0.28 and +0.68 ± 0.23, 11 evenly spaced windows +0.54 ± 0.34 and +0.49 ± 0.30 (lowest overlap 0.086 to 0.089 against 0.119 to 0.139 in the complex leg); the record of 957a9cf +0.99 ± 0.28. Item 2, A2A 4m~4n (experiment -1.00; image 518e50e, one calculation each, the windows of the record): without the moves -1.74 ± 0.23 from the orientation of the input and -4.14 ± 0.04 from the other one (the ring stays as it started in the complex leg: 100 % and 0 % of the frames at lambda 0 in the orientation of the input); with the moves -2.31 ± 0.12 and -1.98 ± 0.09 (96.8 % and 97.7 %); the record of 957a9cf -1.87 ± 0.09. Item 2 on all 13 A2A edges with a group the moves turn (image 518e50e, one calculation each, without and with the moves from the same windows and start configurations): root mean square difference from experiment over the 13 edges 1.53 (record of 957a9cf), 1.53 (without) and 1.38 (with), over the 21 A2A edges with the other 8 as recorded 1.66, 1.66 and 1.57; two calculations that differ only in their start and random numbers (record and without) differ by 0.27 in the root mean square; the three edges with the ring of 4e accept 0 to 2 moves in the complex leg (the half turn breaks the hydrogen bond of its hydroxyl group; a second move that leaves the hydroxyl hydrogen where it is, `sampling.terminal_flip.opposite_substituent_stays`, is implemented and not run yet), and two edges that end in 4l disagree on the orientation of its ring (complex leg -0.90 and +0.16 with the moves). Unit 899 passed (97cd298) and CI passes on f77635d; unit 911 and GPU 87 passed on 4ddcddc (official image) and CI passes on it; an independent review of 72f9e0e found no wrong number and one P3, fixed in 615ac51 with a test that failed before; the GPU tests have a case of the perturbed region on both backends ( the plugin takes the lambda of the cold core charges and gives the energy differences of a tight Ewald sum). Two GPU tests minimised in a Context of the plugin, which ends in an error where OpenMM's minimiser moves to the CPU platform (with the perturbed region it did); they now minimise on stock OpenMM, as every leg does.
- Plan `docs/plans/2026-11-27-rbfe-benchmarks.md` (done: PR #21 merged into main on the owner's order of 2026-11-28; eight reviews answered, every thread resolved; head of the code 957a9cf: unit 860 and GPU 70 passed): `cufep benchmark run|plan|report NAME --protocol rbfe` on the LOMAP network (TYK2 22 edges, those of the OpenFE benchmark; A2A 21, 17 neutral compounds), reported against experiment, FEP+ and OpenFE (published for TYK2 only); legs the plugin's integrator cannot constrain run on stock OpenMM (the owner's decision of 2026-11-27); grand canonical moves of water are on by default in the RBFE complex leg (the owner's decision of 2026-11-28). Both full sets run with the image of 957a9cf, one calculation per edge (the owner's decision of 2026-11-28 to run them again: the records before were sampled before the fix of the velocities of an inserted water). TYK2 (`benchmarks/results/tyk2_rbfe/`): 22/22 edges, dG RMSE after centring each method on the 16 compounds 0.72 [0.42, 0.89] kcal/mol (FEP+ 0.47, OpenFE 0.59), Kendall tau 0.65 (0.81, 0.68), edge RMSE 0.89 (OpenFE on the same 22 edges 0.61); no leg NOT RELIABLE, two edges with a window below 50 independent samples, 5 edges on stock OpenMM. A2A (`benchmarks/results/a2a_rbfe/`): 21/21 edges, dG RMSE after centring on the 17 compounds 1.51 [0.79, 1.98] (FEP+ 1.08), Kendall tau 0.69 (0.59), edge RMSE 1.66, on the 10 edges of the published map 2.16 (FEP+ 1.42); no leg NOT RELIABLE, two edges below 50 independent samples, one edge on stock OpenMM. Against the runs before the fix (TYK2 faa65e0: dG RMSE 0.65, edge RMSE 0.82; A2A cd15025: 1.59, 1.57) the ddG of the edges differ by 0.44 RMS (at most 1.08) and 0.59 RMS (at most 1.70), one calculation each. There is no A2A relative run without the moves (stopped).
- Plan `docs/plans/2026-11-25-rbfe.md` (done: PR #17 with PR #18 merged into main on 2026-11-26): `cufep rbfe` (`docs/rbfe.md`). TYK2 example (image f6ac3b4): ddG -1.86 ± 0.29, +0.56 ± 0.32, +2.39 ± 0.32 kcal/mol (experiment -1.77, +1.79, +3.56), cycle closure -0.03 ± 0.54, dG RMSE 0.57 against experiment. A2A example in the bilayer (image f6ac3b4): ddG +0.91 ± 0.30, +3.26 ± 0.12, +1.38 ± 0.26 (experiment +2.12, +0.72, -1.40), cycle closure -0.97 ± 0.41, dG RMSE 1.35 (FEP+ 0.83); both in the plan's record. No long-range correction of the ligand LJ in RBFE (OpenFE's default), where the plan had one at both ends. Plan `docs/plans/2026-11-25-leg-engine.md` (done, PR #18): one engine of a leg for both (`src/cufep/engine/`), steps 1-6 done; ABFE fingerprint and analysis of a stored run unchanged; the TYK2 relative example on its image agrees with image f6ac3b4 within the errors (the plan's record).
- Plans `docs/plans/2026-11-24-opc-water-model.md` and `docs/plans/2026-11-24-gcmc-water.md` (done; PR #15, merged on the owner's order of 2026-11-25): TYK2 with OPC (16 ligands); A2A stopped after 4k and 4e in each variant (OPC in the bilayer, the complex leg in water, water relocation moves, grand canonical moves with TIP3P and OPC: Change Log). The owner's decision of 2026-11-25: stop, and no default changes for now (water TIP3P; `sampling.gcmc`, `sampling.relocation_mc` off; `membrane.complex_leg: bilayer`).
  With `sampling.gcmc`: the error of the excess chemical potential of water enters the complex leg times the waters the sphere gains (0.05 kcal/mol and 7 waters: 0.35 kcal/mol). One short run under MPS ended with a CUDA launch failure on one GPU; the same run again and the four full runs did not (not explained). Open: with REST2 the backends differ in the dispersion correction (up to 0.55 kT between windows, 0 at both ends; the plan); `spikes/m36` (2026-11-25): stock OpenMM does not update it when an epsilon offset changes (3.50 kT at s = 0.6 on a TYK2 complex), the plugin gives the energy of the System with the scaled parameters written in.
- The wiki pages (`docs/wiki/`, PR #8) are not on the GitHub Wiki yet (no page, checked 2026-11-22; the owner creates the first). Issue #5: the differences from Felis, measurements to separate causes.
- Plan `docs/plans/2026-11-22-accuracy-causes-and-fixes.md` (done, PR #9). Adopted: the walk as the one way of starting the windows (below). Not adopted, defaults unchanged: longer production, `alchemy.annihilate_electrostatics`, `alchemy.softcore_b` 2, `analysis.detect_equilibration`, REST2 off, a longer bilayer equilibration, water relocation moves (PR #10 closed; in the branch of PR #15, off). One calculation varies by a standard deviation of 1.57 kcal/mol (ejm_49) and 1.72 (4k). Not remedied: the decoupled-side windows of ejm_49 give 5.65 less from a relaxed decoupled end (4k: +0.47 ± 0.63).
- The complex leg differs between runs of one protocol by more than its standard error (TYK2,
  four runs with the same anchors: standard deviation 2.1 kcal/mol where a run reports 0.3 to
  0.9; the restraint does not explain it and no cause is established). Plan
  `docs/plans/2026-11-21-als-initial-window-design.md` (done, PR #7) tested the
  owner's hypothesis, more initial windows of adaptive lambda scheduling, placed by design (the
  row "Starts of the complex leg"). Start A is the default of the complex leg since 2026-11-22:
  its three runs differ by 0.30 kcal/mol at most; B and C, with as many and more windows, by
  2.07 and 5.02, and that is not explained (C is not investigated, the owner's order).
- Plan `docs/plans/2026-11-22-full-benchmarks-with-the-present-defaults.md` (done, PR #8): by the owner's order no unit tests, GPU tests or reviews were run for it (no file of `src/` changed).
- Workers during the precalculation of adaptive lambda scheduling (both runs of PR #8; no fix yet):
  a leg asks once for one worker per window of its start and keeps them through all iterations
  (`request_devices(..., pinned=True)` in `src/cufep/workflow.py`). With a start of 30 windows two
  complex legs hold 59 of the 64 workers of eight GPUs, and a leg that starts meanwhile makes its
  precalculation with what is left: 6 of the 16 complex legs of TYK2 and 11 of the 17 of A2A began
  it with one or two workers. A leg with one worker started every window from the end of the one
  before it, a leg with more from a 5 ps walk: 4 complex legs of TYK2 and 7 of A2A in the runs of
  e77a6c5. PR #9 made the way a setting (default: the walk): five such A2A ligands come 0.2 to
  5.6 kcal/mol nearer experiment (mean 2.6; the plan). The full sets are not run again with it.
- Windows much closer than they need to be read low in the overlap matrix of a leg, which the
  analysis checks: 81 unit-width harmonic windows 0.05 widths apart overlap by 0.50 as pairs and
  read 0.016, below the level of 0.03, so such a result is `NOT RELIABLE` although its free
  energy is right, and the message advises more windows. Reachable with a start of many windows
  (`max_windows` 100). The owner's decision (2026-11-21): this may happen, what counts is the
  accuracy. The level, the verdict and its message are unchanged; such a result is reported and
  compared, not left out (`docs/protocol.md`, "Why the threshold cannot go much higher").
- The two runs of each set (3b45bfe and e77a6c5) are one calculation per ligand each and differ
  in two defaults at once (`restraints.selection`, the start of the complex leg): their
  difference does not by itself show the effect of either. How much one calculation varies is
  measured for ejm_31 (the item on the complex leg above), ejm_49 and 4k (the item on the plan).
- `membrane.orientation: auto` stops unless two of its three methods agree within 15 degrees and
  5 A: a stop of cuFEP's own without a published basis. Kept as it is; waits for the owner's
  decision (`.claude/rules/fep-invariants.md`).
- The conda environment is not locked (`docker/environment.yml` pins OpenMM 8.4, CUDA 13.4,
  ProLIF 2.2.3 and MDAnalysis 2.11 only); a rebuild of the image can change other packages.

## Change Log

### 2026-11-29 — [progress] RBFE: a second terminal flip move, in which the substituent opposite the pivot stays
- What: `sampling.terminal_flip.opposite_substituent_stays` (off by default): a group whose pivot is in one ring of
  six atoms and whose ring atom opposite the pivot carries an atom with atoms beyond it gets a second move: after
  the half turn of the group, that atom's velocity and the atoms beyond it are turned back by half a turn about its
  bond, so a hydroxyl hydrogen stays where it is while the ring turns. In the records: the three A2A edges with
  the ring of 4e. cuFEP's own (not in SOMD2's implementation).
- Why: the plain move was accepted 0 to 2 times of 3880 on those edges (item 2); the owner's word of 2026-11-29.
- Verified: CPU tests (the rule, the two rigid turns and their velocities, a held hydrogen, a leg). Runs: none yet.
- Refs: `docs/rbfe.md` ("Sampling"); `src/cufep/sampling/terminal_flip.py`; the plan's record

### 2026-11-29 — [amendment] RBFE: separated terms of dummies, two changes after the distribution check (issue #27)
- What: with `alchemy.dummy_bonded_terms: separated` (1) a force-field dihedral between dummies of two groups on two
  bridge atoms bonded to each other is deleted (the code kept it, taking it for dummies bonded to more than one core
  atom); (2) the added dihedral anchors a dummy to the pair R, Q whose Q has the most bonds (before: through the core
  atom with the most bonds, which on ejm_55~ejm_54 tied a hydrogen on the nitrogen to a methyl hydrogen).
- Why: the check of item 3 (MD of the solvent leg at each end against the ligand alone): on TYK2 ejm_55~ejm_54
  `separated` differed from the ligand alone at one end as much as `all` does; after the changes it does not.
- Verified: two graph tests that failed before; six runs of 1 ns per set, errors from their spread, the ligand alone
  against itself beside them. No edge run has used `separated`; the default (`all`) builds what it built.
- Refs: 009244a and the commit of this entry; the plan's record (table); `docs/rbfe.md` ("Hybrid topology")

### 2026-11-29 — [progress] Terminal flip moves on the 13 A2A edges that have a group they turn (issue #27)
- What: each edge without and with the moves (the prepared edge, charges and 9 windows of the record of 957a9cf;
  the same windows and start configurations in both). Root mean square difference from experiment over the 13
  edges: record 1.53, without 1.53, with 1.38 kcal/mol; over the 21 A2A edges with the other 8 as recorded: 1.66,
  1.66, 1.57. In 7 of the 8 edges with a symmetric ring at an end and accepted moves the complex leg moves by the
  sign of kT ln 2 (0.16 to 0.63); 4g~4l moves by -0.90 the other way, and 4h~4l, with the same end, by +0.16.
  The three edges with the ring of 4e accept 0 to 2 moves. Record against without (same settings): 0.27 rms.
- Verified: image 518e50e, GPUs 0-5, 26 runs exit 0, no recovery; one calculation per arm, so the spread between
  calculations is known only from record against without.
- Refs: the plan's record (table of the 13 edges); `spikes/m46_flip_edges_table.py`, `spikes/m49_flip_edges_summary.py`

### 2026-11-29 — [amendment] RBFE: review of the perturbed region of REST2, one finding fixed (P3)
- What: with `alchemy.dummy_bonded_terms: separated` the dihedral added to anchor a dummy is a bonded term with a
  unique atom; the rule of `sampling.rest2.region: perturbed` did not read it, so its core atom two bonds from the
  bridge stayed cold where the force field has no torsion through it and the dummy. Its atoms now go to the rule.
- Why: an independent review of 72f9e0e (15 minutes); no input with a wrong number was found, and the defaults
  build the Systems of the parent commit in the ten cases the reviewer compared.
- Verified: a test that failed before the fix; unit 908 passed on 72f9e0e, CI passes. GPU tests: not run yet.
- Refs: 615ac51; `docs/rbfe.md` ("Sampling"); the plan's record

### 2026-11-29 — [progress] RBFE: REST2 on the atoms a transformation changes; dummies at dual and triple junctions (issue #27)
- What: `sampling.rest2.region: perturbed` (a relative run; not the default): hot are the unique atoms and the
  core atoms in a bonded term with a unique atom, in a core term the ligands do not share, or with other
  Lennard-Jones parameters; no protein. A pair carries s, sqrt(s) or 1 by its hot atoms, a proper torsion s if its
  four atoms are hot. Also: 97cd298 anchors a dummy of a dual or triple junction by bond, angle and one dihedral.
- Why: items 4 and 3 of the plan; the sources of item 4 give no rule for the atoms, so the rule is cuFEP's own, and
  the charge, which differs a little in nearly every core atom, does not decide.
- Verified: every state against the System without REST2 taken apart by hot atoms (2e-3 kJ/mol; five mutants each
  fail a test); defaults build the Systems of 3 recorded edges. Whole unit suite and GPU tests: not run yet.
- Refs: `docs/rbfe.md` ("Sampling", "Hybrid topology"); the plan's record; `spikes/m48_perturbed_region_of_a_run.py`

### 2026-11-29 — [amendment] RBFE: what the test of the start of given windows holds
- What: the entry of 2026-11-28 on the start of given lambda windows says the two starts are equal to the bit. The
  walk configurations the windows are handed are, with their states and their number of MD steps; the
  configurations after the MD of the windows are so in the image and not on the CI runner, where the test failed
  (1 of 899). The test no longer compares them between a precalculation and given windows.
- Why: a precalculation records energies between its MD steps, which on some machines changes the last digits of
  the MD; a verdict must not depend on the machine.
- Refs: `tests/unit/test_schedule.py`; `docs/rbfe.md` ("Lambda windows"); the plan's record

### 2026-11-29 — [progress] First verification runs of the relative accuracy plan (issue #27)
- What: TYK2 ejm_55~ejm_54 (experiment -1.32 kcal/mol), the same MD per leg, two calculations each: the windows of
  the record +0.72 ± 0.28 and +0.68 ± 0.23, 11 evenly spaced windows +0.54 ± 0.34 and +0.49 ± 0.30. A2A 4m~4n
  (-1.00), one calculation each: without terminal flip moves -1.74 ± 0.23 from the orientation of the input and
  -4.14 ± 0.04 from the other one; with them -2.31 ± 0.12 and -1.98 ± 0.09, and from either start 97 % of the
  frames of the complex leg at lambda 0 in the orientation of the input (without: 100 % and 0 %).
- Verified: images f80b132 and 518e50e, GPUs 0-5, all six runs exit 0; inputs, windows and checks in the record.
- Refs: `docs/plans/2026-11-28-rbfe-accuracy.md` (record); `runs/rbfe_acc_item1_*`, `runs/rbfe_acc_item2_4m_4n/`

### 2026-11-28 — [progress] RBFE: terminal flip Monte Carlo, and the start of given lambda windows (issue #27)
- What: `sampling.terminal_flip` (off by default): half a turn of a terminal aromatic group of the hybrid ligand
  whose two orientations differ, accepted with the potential energy of the replica's state; the rule is narrower
  than SOMD2's and cuFEP's own where it differs. `lambda_schedule.start_configurations: precalculation` starts given
  windows as the first iteration of adaptive lambda scheduling starts them; windows and production per leg.
- Verified: unit tests against known answers (the two starts equal to the bit; flips alone give exp(-1)/(1+exp(-1)));
  GPU tests 70 passed on f80b132; the Systems of all 86 recorded legs are built again. No verification run yet.
- Refs: `docs/plans/2026-11-28-rbfe-accuracy.md` (record); `docs/rbfe.md` ("Lambda windows", "Sampling")

### 2026-11-28 — [design] Plan: accuracy of the relative calculations (issue #27)
- What: four changes, each a setting whose default stays the present behaviour: given lambda windows started as a
  precalculation starts them (and a control of 11 fixed windows), terminal flip Monte Carlo, the bonded terms of
  dummy atoms by the rule of Fleck et al. 2021, REST2 on the atoms a transformation changes. Verification: control
  and change on one image with the windows of the record, two calculations each, one edge at a time (GPUs 0-5).
- Why: the owner's request of 2026-11-28 (issue #27): a lower error of the raw ddG of an edge without a longer
  calculation; a default changes only on the owner's decision, the held-out target is chosen then.
- Refs: `docs/plans/2026-11-28-rbfe-accuracy.md`; issue #27
