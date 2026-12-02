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
- Plan `docs/plans/2026-11-30-abfe-accuracy.md` (in progress, issue #26, branch `feat/abfe-accuracy`): the items of the issue as settings whose default is the present behaviour: (0) given windows of an absolute leg started as a precalculation starts them; (1) the windows of the complex leg started from the last configuration of trajectory 0 of the MD for the restraint; (2) the decoupled-side windows started from MD at the decoupled end, and a record of every window; (3) a fixed number of windows placed by thermodynamic length. All are implemented (PR #30): (0) `lambda_schedule.start_configurations: walk | precalculation`; (1) `lambda_schedule.start_from: pre_equilibration | restraint_md` (every trajectory file of the MD for the restraint holds the last configuration of the whole system from now on); (2) `lambda_schedule.decoupled_end_start` and the record `sampling.record_every_window` (numbers of the binding site of every window); (3) `lambda_schedule.mode: thermodynamic_length`. Verification on ejm_49 and 4k (GPUs 0 to 5; every arm with the lambda windows of a recorded run, started as a precalculation starts them, 5 ns per window; three calculations of each arm, an arm made from the files of its control, so per repeat the same pre-equilibration and restraint; kcal/mol; experiment -7.75 and -11.54; dG bind as mean (standard deviation) of the control -> the arm, then the difference of the complex leg per repeat). (1) from the end of MD 0: ejm_49 (image 62f18a0) -8.26 (0.87) -> -7.79 (0.85), -0.16, -0.83, -0.43; 4k (image 32f4217) -14.44 (0.04) -> -15.54 (1.28), +1.65, +1.97, -0.33; the spread between repeats and the difference of the halves of the complex leg do not fall, and rise on 4k. (2) the decoupled-side windows from 20 ns at the decoupled end, with 4.4 and 4.39 ns of production in the complex leg (the owner's decision of 2026-12-01; image 32f4217): ejm_49 -10.81 (0.80) -> -8.10 (0.29), -3.45, -2.81, -1.89; 4k -14.44 (0.04) -> -12.91 (0.69), -2.30, -1.04, -1.24; the vanish stage is lower in all six repeats, by 0.8 to 2.6; the record of every window shows the waters and the atoms of the pocket at the ligand's place alike in both arms. (3) windows placed by thermodynamic length: ejm_49 -10.81 (0.80) -> -10.46 (0.52), -1.44, -0.40, +0.80, lowest overlap 0.166 to 0.172 for 0.154 to 0.158; 4k -14.44 (0.04) -> -14.84 (0.54), +0.75, +0.65, -0.18, overlap unchanged; no round trip in any leg. No leg NOT RELIABLE; most complex legs have a window below 50 independent samples. The two controls of ejm_49 (images 62f18a0 and 32f4217, samples whose conditions agree in every state and setting) have complex legs of 39.55 and 42.07 in the mean of three: not explained and, by the owner's decision of 2026-12-01, not investigated; an arm is compared with the control it shares its files with, and the shift of (2) on ejm_49 is of the size of that difference. On the owner's order of 2026-12-01 (2) is taken further: it also works where a precalculation chooses the windows (the default mode): the decoupled-side windows of its first iteration start from the decoupled end (unit tests; a short GPU run ended without error); with 3 ns at the decoupled end instead of 20 (same control and image): ejm_49 -8.95 (1.10) for -10.81 (0.80), complex leg per repeat -2.28, -3.43, +0.12; 4k -14.48 (0.29) for -14.44 (0.04), +0.33, +0.03, -0.23. TYK2 full set, control and the arm (20 ns at the end, 4.33 ns of production in the complex leg, made from the control's files; image bbad9a1): RMSE after the offset 1.45 and 2.25, Kendall tau 0.17 and 0.07, the owner's verdict: worse; item 2 is not a default candidate; A2A not run; no full set and no held-out target is run. No default is changed. Checks: with the settings off this tree builds the System and conditions of the two recorded runs whose windows the arms are given (`spikes/m52`); GPU tests 87 passed on 7d9b4eb (one GPU); short runs of (1), (2) with the record, and (3) on GPUs ended without error; the `unit` and `harness` jobs of CI passed on 2ea1e8e (the limit of the unit job is 60 minutes since 4285e73; it took 47).
- Plan `docs/plans/2026-11-28-rbfe-accuracy.md` (done: PR #28, in main as 8465a80 on 2026-11-30; issue #27): four settings of the relative calculations. The owner's decisions of 2026-11-30: `sampling.rest2.region: perturbed` and the terminal flip moves with the second move and, after its rework, `alchemy.dummy_bonded_terms: separated` are the defaults of a relative run (production unchanged, 5 ns; the recorded benchmark results of 957a9cf are of the former defaults, and none is recorded with the new ones). Standing on 2026-11-30 (kcal/mol; the prepared edges and charges of the records of 957a9cf; numbers and conditions in the plan's record). Both sets run again with `sampling.rest2.region: perturbed` and `sampling.terminal_flip` (with `opposite_substituent_stays`), image 2151e81, one calculation per edge, A2A complex production 4.825 ns: RMSE against experiment TYK2 22 edges 0.89 (record) and 0.78 (OpenFE 0.61; the 11 edges of the published map 0.97 and 0.82, FEP+ 0.58), A2A 21 edges 1.66 and 1.52 (the 10 edges of the published map 2.16 and 2.09, FEP+ 1.42); median of the round trips of the complex leg 8 and 58 (TYK2), 38 and 123 (A2A), of the standard error of the ddG 0.28 and 0.14, 0.17 and 0.11; 12 of 22 and 12 of 21 edges nearer experiment; no error, no recovery, no edge NOT RELIABLE. Two calculations of one setting differ by 0.1 to 0.6 on an edge, so one calculation per edge does not separate the change of the RMSE from that spread. (1) REST2 hot region, `sampling.rest2.region: perturbed` (the unique atoms and the core atoms whose terms change, no protein; the rule is cuFEP's own): on five edges, two calculations each, the complex leg makes more round trips than with the pocket hot (TYK2 15 to 82 against 0 to 15, A2A 74 to 562 against 22 to 248) and the mean ddG moves by -0.35 to +0.21; on two TYK2 edges the arms `region: ligand` and REST2 off make as many round trips as `perturbed` (15 to 64), so what raises them is that the pocket is not heated. (2) Terminal flip moves, `sampling.terminal_flip` with cuFEP's own second move `opposite_substituent_stays` for a ring with a hydroxyl group opposite the pivot: RMSE against experiment over the 21 A2A edges 1.66 (record), 1.66 (without), 1.56 (with), one calculation each; 4o~4e moves by +0.42 in the complex leg (kT ln 2 is 0.41); two calculations with the moves on an edge that ends in an asymmetric ring differ by 0.5 to 0.6, twice what two without them do; no TYK2 edge has a group. (3) `alchemy.dummy_bonded_terms: separated` (Fleck et al. 2021): the default `all` gives the physical atoms at the junctions of ejm_55~ejm_54 another distribution than the ligand alone and `separated` that of the ligand alone (`spikes/m47`, after two changes the check led to), but its ddG spread from -0.17 to +1.55 over four calculations (controls +0.48 to +0.72). Reworked on 2026-11-30: the dihedral that anchors a dummy of a dual or triple junction is counted from the second core atom on its bridge and no longer ties the dummy across the bond beyond the bridge. With it (image 4eaee31, REST2 region perturbed, two calculations): the physical atoms at both ends of ejm_55~ejm_54 have the distribution of the ligand alone (0 of 59 and 0 of 75 numbers beyond 3 standard errors; `all` 30 of 56 and 17 of 75), ddG -0.11 and -0.03 (the control `all` on the same image +0.65 and -0.33; five calculations of `all` with that region +0.33 in the mean, standard deviation 0.39; experiment -1.32), overlap and round trips as the control, no window added. On the six TYK2 edges with a triple junction (two calculations each; the controls: `all` in the set run again, one calculation each): root mean square difference from experiment 0.57 (the means of two) against 0.91, mean absolute 0.38 against 0.73; four edges 0.3 to 0.6 nearer, two unmoved; two calculations differ by 0.05 to 0.60 (0.29 RMS); 9 windows in every leg. Both sets with it (image 4eaee31, one calculation per edge; the controls: `all` in the sets run again on 2026-11-29, the same settings otherwise): RMSE against experiment TYK2 0.74 for 0.78, A2A 1.47 for 1.52; by the junctions of an edge: with a triple junction (TYK2, 6 edges) 0.59 for 0.91, with dual junctions 0.79 for 0.73 (TYK2, 12) and 1.61 for 1.68 (A2A, 16), where the two differ by 0.35 and 0.22 RMS, the size of the spread between two calculations; round trips, overlap and windows as the controls; no edge NOT RELIABLE. It is the default since 2026-11-30 (the owner's decision). The owner's review of f3559f6 (ten findings, all fixed): legs, repeats and edges of other bonded terms of the dummies give no ddG / no network; a pre-equilibration records its terms; the perturbed region does not depend on the order of the atoms of a torsion (11 A2A edges have 1 to 3 hot atoms fewer; the A2A runs above were made with the larger regions, and the runs of 2026-11-29/30 cannot be continued by this head); the turns of a flip are made in the coordinates of the Context as they are (second review: a constrained pair was split across the cell by the nearest image). The second review of 72015ff (four findings, all fixed): a pre-equilibration names the treatment of the dummies, and a file that does not is told by the records made from it (windows, samples; in the directory of its leg and wherever a set-aside put them, read by one rule before a run and before a leg sets anything aside, nothing handed to the leg: fourth review), or not used (third review: the configuration kept in the directory, that of the last run, is no evidence for a leg); the recorded rule of the flip names the move, so samples of the move as it was are not continued; the MD of a window is held to the barostat only in a leg that has one (not the complex leg with the water moves); an edge without dummies differs from no other in the terms of dummies. (4) 11 fixed windows: +0.54 and +0.49 against +0.72 and +0.68 on ejm_55~ejm_54 (experiment -1.32): no change proposed. The largest differences from experiment stay: A2A 4o~4e -3.52 (record -4.03), 4a~4q -2.74, 4g~4d +2.44, 4d~4f -2.42; TYK2 ejm_55~ejm_54 +1.85 (+2.31), ejm_50~ejm_48 +1.43. Beside the published predictions of the same edges (`spikes/m50`, on the records): the differences of TYK2 go with those of OpenFE (correlation 0.85); in A2A the three edges that create a phenol hydroxyl are 2.1 to 3.0 below FEP+, 4o~4e 1.76, and the other six common edges differ from it by 0.36 RMS. Four edges without the water moves (record settings, two calculations each): the large differences stay, so the moves are not what the edges that create a hydroxyl group have in common (the plan's record). Tests (2026-11-30, head a4b5f4d): the `unit` and `harness` jobs of CI passed, GPU 87 passed (one GPU); with the settings of the records this head builds the Systems and conditions of all 86 legs of the two records of 957a9cf (`spikes/m39`). Open, found by `spikes/m51` after the review and not changed (the owner reviews it first): on the A2A edges the hot region still holds atoms of the rings that are named only because the two ligands list one improper in two senses, six different quadruples of one energy (4a~4o: 14 of its 21 hot core atoms, 24 hot atoms of 33 where 10 would be left; 13 of the 21 A2A edges, no TYK2 edge); a change for it (465c681) was taken back; it is issue #29 (not started). The benchmark records are not made again with the three new defaults.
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

### 2026-12-02 — [progress] ABFE accuracy: the representative frame of MD 0 (hypothesis A)
- What: `lambda_schedule.start_from: representative_frame` (off): the complex leg starts from the frame of MD 0 for
  the restraint whose ligand torsions are nearest their means, and the solvent leg with the ligand of that frame
  (Chen et al., J. Chem. Inf. Model. 2023, 63, 3171); `sampling.record_whole_system_frames` stores the whole system
  at the analysed frames of MD 0 (the MD is the same). The rule's open points are cuFEP's own.
- Why: hypothesis A of the owner's order of 2026-12-01; the paper as the owner gave it (ChemRxiv v3).
- Refs: the plan's record of 2026-12-02; `docs/configuration.md` (start_from), `src/cufep/alchemy/representative.py`.

### 2026-12-01 — [progress] ABFE accuracy: boosted end replicas (B) on ejm_49 and 4k: not a candidate
- What: image 4aae3d8, three repeats, 4 boosted replicas per end, the production shortened: ejm_49 -9.20 (SD 1.46) ->
  -9.75 (0.64), 4k -15.18 (0.19) -> -14.27 (0.58) (experiment -7.75, -11.54); complex leg per repeat +1.23, -1.76,
  +2.21 and -0.78, -0.36, -1.59; no round trip in any leg. Opposite directions on the two ligands.
- Why: hypothesis B of the owner's order of 2026-12-01; not a default candidate; A follows.
- Refs: the plan's record of 2026-12-01; `runs/abfe_acc_b_{ejm_49,4k}_4aae3d8_*`.

### 2026-12-01 — [progress] ABFE accuracy: boosted replicas at the end states (hypothesis B)
- What: `sampling.boosted_end_replicas` (0, off): replicas at the lambda of each end of the complex leg with the REST2
  hot region scaled more outwards, up to `sampling.rest2.scale`, exchanging with the windows; the free energy of the
  windows alone (reduced FEP/(lambda,H)-REMD, Jiang et al. 2018). Diagnosis first: on the TYK2 set the start
  dependence sat at lambda_sterics <= 0.25 (up to 2.8 kcal/mol), where REST2 is 1.08 to 1.0.
- Why: the owner's order of 2026-12-01 to test the remaining hypotheses in the recommended order (B, A, C, D).
- Refs: the plan's record of 2026-12-01; `docs/configuration.md`, `docs/protocol.md` (REST2); `spikes/m55`.

### 2026-12-01 — [progress] ABFE accuracy: the decoupled-end start on the whole TYK2 set is worse; A2A not run
- What: TYK2, 16 compounds, image bbad9a1, control and the arm (20 ns at the decoupled end, 4.33 ns of production),
  one calculation each: mean signed error -0.72 / +0.34, RMSE after the offset 1.45 / 2.25, R^2 0.10 / 0.00, Kendall
  tau 0.17 / 0.07 (OpenFE 0.59, 0.80, 0.68; FEP+ 0.47, 0.86, 0.81). The arm moved compounds by up to +4.03 (jmc_23).
- Why: the owner's verdict "clearly worse"; item 2 is not a default candidate and the A2A runs were stopped.
- Refs: the plan's record of 2026-12-01; `runs/acc26_tyk2_full_{control,decoupled_end}_bbad9a1`.

### 2026-12-01 — [progress] ABFE accuracy: 3 ns does not move 4k; the MD at the decoupled end before the workers
- What: 4k with 3 ns at the decoupled end: dG -14.48 (SD 0.29) for -14.44 (0.04), complex leg per repeat +0.33,
  +0.03, -0.23 (20 ns: -2.30, -1.04, -1.24). The walks and the MD at the decoupled end now run in the process of the
  leg before workers are taken for the windows (they waited for it on a worker); where the windows start is the
  same. The full sets were stopped and are run again: 20 ns at the end, 4.33 ns of production in the complex leg.
- Why: the owner's order to take item 2 further with the wall-clock at or below the present one.
- Refs: the plan's record of 2026-12-01; `docs/configuration.md`, `docs/protocol.md`; PR #30.

### 2026-12-01 — [progress] ABFE accuracy: 3 ns at the decoupled end (ejm_49), and the review of 7d9b4eb
- What: decoupled-side windows from 3 ns at the decoupled end (image 32f4217, three repeats, the shared control):
  dG -8.95 (SD 1.10) for -10.81 (0.80), complex leg per repeat -2.28, -3.43, +0.12. Review: with grand canonical
  moves and workers, the walk back ran with the ghosts of the start (reproduced: 245 -> 247 waters at the end, a
  window given none of them); the Context of the leg now keeps its waters, and a Context that cannot is refused.
- Why: the owner's order to take item 2 further. Refs: the plan's record of 2026-12-01; PR #30.

### 2026-12-01 — [progress] ABFE accuracy: the decoupled-end start where a precalculation chooses the windows
- What: `lambda_schedule.decoupled_end_start` also in the default mode (adaptive lambda scheduling): the windows of
  the first iteration of the complex leg that are on the decoupled side (six of the default start) start from MD at
  the decoupled end and a walk back, by the one routine of given windows, and record their energies after that; a
  window the rule adds starts from the nearest window run before, as always. The schedule, the record of the start
  configurations and the result say which windows started so. Refused: a first iteration without a walk or with
  fewer than two windows there, windows placed by thermodynamic length, kept windows that a walk would start.
- Why: the owner's order of 2026-12-01 to take item 2 further; before, the setting worked for given windows only.
- Refs: `docs/configuration.md`, `docs/protocol.md` (Fixed windows); the plan's record of 2026-12-01; PR #30.
  Verified: unit tests of the schedule, the configuration, the workflow and one complex leg end to end (CPU).

### 2026-12-01 — [progress] ABFE accuracy: the three items on 4k, and the two ligands together (issue #26)
- What: 4k (image 32f4217, GPUs 0 to 5, three calculations each, one control for the three arms; kcal/mol,
  experiment -11.54). Control -14.44 (standard deviation 0.04; complex leg 38.83). From the end of MD 0: -15.54
  (1.28), complex leg per repeat +1.65, +1.97, -0.33. Decoupled-side windows from 20 ns at the decoupled end, 4.39 ns
  of production: -12.91 (0.69), -2.30, -1.04, -1.24. Placed by thermodynamic length: -14.84 (0.54), +0.75, +0.65,
  -0.18, overlap unchanged. With ejm_49: the start from MD 0 lowers neither spread nor drift; the decoupled-end start
  lowers the vanish stage in all six repeats (0.8 to 2.6); the placement by length has no common direction.
- Why: the plan. The owner's decision of 2026-12-01: the difference between the two controls of ejm_49 is not
  investigated. No default is changed; the decoupled-end start works for given windows only.
- Refs: the plan's record of 2026-12-01 (tables of 4k, the two ligands together); `runs/abfe_acc_4k_32f4217_*`

### 2026-12-01 — [progress] ABFE accuracy: the decoupled-end start and the placement by length, ejm_49 (items 2, 3)
- What: three calculations each (image 32f4217, GPUs 0 to 5; kcal/mol, experiment -7.75). A new control (record of
  every window, the 35 and 20 windows as values): -11.31, -11.23, -9.88, mean -10.81, standard deviation 0.80
  (complex leg 42.07, 0.93). Decoupled-side windows from 20 ns at the decoupled end, 4.4 ns of production: -7.87,
  -8.42, -8.00, mean -8.10, 0.29 (39.36, 0.18); complex leg per repeat -3.45, -2.81, -1.89. Windows placed by
  thermodynamic length: -9.87, -10.83, -10.69, mean -10.46, 0.52 (41.73, 0.27); per repeat -1.44, -0.40, +0.80.
- Why: the plan and the owner's decision of 2026-12-01. The control of item 1 (image 62f18a0, the same conditions
  by the records of the samples) has a complex leg of 39.55 where this one has 42.07: not explained, and the shift
  of the decoupled-end start is of that size. One ligand; 4k is running.
- Refs: the plan's record of 2026-12-01 (tables, the record of the binding site); `runs/abfe_acc_ejm_49_32f4217_*`

### 2026-12-01 — [progress] ABFE accuracy: the complex leg started from the end of MD 0, ejm_49 (item 1)
- What: three calculations of each arm (image 62f18a0, GPUs 0 to 5; the 35 and 20 windows of a recorded run given to
  both arms and started as a precalculation starts them; per repeat the same restraint in both; 5 ns per window;
  kcal/mol, experiment -7.75). From the end of the pre-equilibration: -8.65, -8.87, -7.27, mean -8.26, standard
  deviation 0.87 (complex leg 39.55, 1.09). From the end of MD 0 for the restraint: -8.49, -8.05, -6.84, mean -7.79,
  0.85 (39.08, 1.01). The complex leg of each repeat differs by -0.16, -0.83, -0.43. Restrain stage, standard
  deviation 0.28 and 0.96; second half minus first half of the complex leg +0.63, -0.86, +0.93 and +1.95, -0.77,
  +1.83; fewest independent samples of a window 103, 48, 83 and 30, 38, 34. No leg NOT RELIABLE.
- Why: the plan (the hypothesis: the spread between repeats and the drift fall). One ligand; 4k is not run.
- Refs: the plan's record of 2026-12-01 (tables); `runs/abfe_acc_item1_ejm_49_62f18a0_{control,restraint_md}`
