# Change Log archive

Change Log entries moved here from `PROGRESS.md` by `docs/progress/archiving.md`, newest first.
Frozen history: entries are inserted at the marker and never edited or deleted.

<!-- ARCHIVE-INSERT-POINT -->

### 2026-12-30 — [amendment] Convert water velocities at each change of force
- What: Convert and constrain velocities around all 79 propagation blocks. Identify the switching
  protocol in samples and results. Recheck the cell after NPT and verify the origin of retained starts.
  Use the granted GPU for inline work and release it before the next pass. Compare forces after MD.
- Why: The endpoint conversions of 6221ef9 left an impulse at interior perturbations. A compressed
  membrane cell could bypass fallback, and older water results could enter a new network.
- Refs: PR #102 comment 8221509267, docs/plans/2026-12-30-lfmiddle-review.md, docs/rbfe-grandfep-audit.md

### 2026-12-30 — [amendment] Run LFMiddle on the selected backend from warming through water trials
- What: Supersede “Use BAOAB throughout the RBFE water protocols”. Convert half-step velocities at switching
  boundaries, split minimisation from MD in window starts and run diagnostic MD on the selected backend.
  Keep completed runs readable. A new cuPotential run needs a record covering the initial MD.
- Why: Stock MD in warming, NPT, BAR and water moves bypassed the chosen backend. The two integrators also
  stored velocities at different times. Keep the original work, acceptance and exchange rules.
- Verified in Docker with 1,934 CPU tests, 158 GPU tests, 48 CLI plans and short two-leg TYK2 runs.
- Refs: PR #102 comment 8219427595, docs/plans/2026-12-30-cupotential-lfmiddle.md, docs/rbfe-water.md

### 2026-12-30 — [amendment] Check RBFE states and export stored frames consistently
- What: Guard REST2 settings, saved states and frame times. Keep virtual sites with legacy four-site waters.
  Check protein boundary torsions with the fixed-cell ligand correction on CPU and cuPotential.
- Why: Invalid windows could reach analysis, and legacy images and nearly half-cell tilts could corrupt a DCD.
- Refs: PR #102 comment 8217466921, docs/rbfe-grandfep-audit.md, tests/unit/test_rbfe_trajectory.py.

### 2026-12-30 — [amendment] Use BAOAB throughout the RBFE water protocols
- What: Use BAOAB for restrained NPT, ordinary sampling and switching in Water-Swap and GCNCMC.
  Keep bulk dispersion in the trial and verify endpoints. Separate old velocities and results on restart and analysis.
- Why: Leapfrog velocities are half a step behind. Pressure moves need the bulk correction at the trial volume.
  The owner retained both Water-Swap reversals from the public code. Stationarity remains unverified.
- Refs: PR #102 comment 8217466921, docs/rbfe-water.md, tests/unit/test_grandfep_switching.py.

### 2026-12-30 — [amendment] Preserve BAR recovery across NPT restarts
- What: Keep the wet preparation record and worker diagnostics outside the temporary directories.
  Check the effective step against both exchange and barostat intervals. Use eligible pairs for the BAR median.
- Why: A restart could lose the reduced step. Missing overlaps could end redistribution early.
- Refs: PR #102 comment 8217466921, docs/plans/2026-12-30-rbfe-review-8217466921.md, docs/rbfe-windows.md.

### 2026-12-30 — [amendment] Export wrapped RBFE trajectories and retain water diagnostics
- What: Record molecule images, MD timing, coupling terms and site details. Reject inconsistent restarts.
- Why: Trajectory timing and the GCNCMC common cell must match the simulation that generated the samples.
- Refs: PR #102 comment 8215859773, docs/rbfe-grandfep-audit.md, docs/rbfe-windows.md.

### 2026-12-30 — [amendment] Apply REST2 boundary scaling to protein regions
- What: Scale proper torsions at the hot boundary and check for missing NCMC starts before cell reuse.
- Why: The same fractional exponent applies to protein and ligand. The preparation cell cannot replace the GC cell.
- Refs: PR #102 comment 8215859773, docs/rbfe.md, tests/unit/test_rbfe_hybrid.py, tests/unit/test_rbfe_gcmc.py.

### 2026-12-30 — [amendment] Run continuous BAR placement in RBFE
- What: Sample each placement anew in wet NPT with alternating exchanges and decorrelated BAR errors.
- Why: The final redistribution can be used without another round. A saved history must reproduce the same path.
- Refs: PR #102 comment 8215859773, docs/rbfe-windows.md, tests/unit/test_bar_method.py.

### 2026-12-30 — [amendment] Align water moves and starts with GrandFEP
- What: Use 79 interior propagation intervals, endpoint checks, NPT Swap and fixed-cell GCNCMC.
- Why: Both switching methods need the specified velocities, volumes, water clock and restart conditions.
- Refs: PR #102 comment 8215859773, docs/rbfe-water.md, tests/unit/test_grandfep_switching.py.

### 2026-12-30 — [amendment] Separate the RBFE path from the temperature ladder
- What: Add independent three-stage couplings and index-based REST2. Keep the original defaults.
- Why: An inserted window changes the index ladder, including states at unchanged lambda.
- Refs: PR #102 comment 8215859773, docs/rbfe.md, tests/unit/test_grandfep_path.py.

### 2026-12-30 — [amendment] Limit RBFE dispersion corrections to sampling
- What: Remove endpoint collection, estimation, old study drivers and their packaging. Keep ABFE,
  in-run LRC, the score calculation and the product CLI. Read old hybrid legs without a tail.
- Why: The owner restricted PR #102 to the agreed GrandFEP features. Separate arms run both legs.
- Refs: docs/plans/2026-12-30-rbfe-grandfep-revision.md, PR #102 comment 8215859773.

### 2026-12-30 — [progress] Run the six Stage 1a edges with each water method
- What: Checked all 43 archived w12 controls. After Stage 1a on 0b0cbec, ran both water methods
  on six edges each using the product CLI, fresh legs, common ligand centres and 4 fs switches.
  Only the original uncorrected estimates count. These runs predate the revised water protocol.
- Why: The owner authorised the remaining four edges for each method after two initial edges.
- Refs: ad9b6c4, runs/stage1a_water/reports_main/, docs/plans/2026-12-30-rbfe-grandfep-water-bar5.md.

### 2026-12-29 — [amendment] Check RBFE restarts and water moves before sampling
- What: Validate retained cells, Water-Swap centres and trial steps, including recovery at 2 fs.
  Keep trajectory metadata in the controller and check the equilibration boundary on export.
  Validate parallel edges, describe BAR placement and retain periodicity when scaling torsions.
  The four-edge proposal in “Compare water moves and alchemical paths in RBFE” was withdrawn.
- Why: Refuse inconsistent restarts before replacing results and preserve endpoint energies.
  The owner will decide each stage of accuracy testing. No new accuracy runs or default changes.
- Checks: 38 focused CPU regressions passed on the final code, including the seven review findings.
- Refs: PR #102, docs/rbfe.md, docs/rbfe-water.md, docs/rbfe-windows.md, docs/configuration.md

### 2026-12-29 — [progress] Compare water moves and alchemical paths in RBFE
- What: Added two fixed benchmark maps, Water-Swap, GCNCMC, fixed-count BAR placement,
  boundary proper torsions, paired and in-run dispersion corrections and all-window trajectories.
  The proposed pilot reuses four historical controls and keeps full simulation lengths. No pilot jobs started.
- Why: Compare compound ranking under identical preparation and keep the new targets out of selection.
- Refs: docs/plans/2026-12-29-rbfe-grandfep-accuracy.md, docs/rbfe.md, docs/rbfe-water.md, docs/rbfe-windows.md

### 2026-12-26 — [amendment] Resolve RBFE lambda defaults for both legs after overrides
- What: use 12 windows in both modes. An implicit adaptive start respects the candidate count
  and maximum. Benchmark files record the count. REST2 requires a heated window and a nonempty region.
- Why: an omitted start failed with smaller grids, and fixed mode still produced 11 windows.
  Endpoints alone leave REST2 inactive. New default lambda values and scales matched all 86 legs
  of the adaptive 12-window runs. Fixed grids tested on CPU only. ABFE and REST2 defaults unchanged.
- Refs: PR #43, docs/rbfe.md, docs/configuration.md, docs/plans/2026-12-25-rbfe-initial-windows.md

### 2026-12-26 — [amendment] Stop the comparison and start adaptive RBFE from 12 windows
- What: retained 67 completed calculations. A2A at 16 stopped during 4a → 4q, leaving 19 edges
  incomplete. At 5 ns/window, one run, A2A ΔG RMSE over 17 ligands was 1.551 (9) and 1.521 (12)
  kcal/mol, paired change −0.030 [−0.119, +0.067] (95% bootstrap). All 163 focused CPU tests passed.
- Why: the owner selected 12 for RBFE only. The paired intervals include zero for both targets.
  ABFE, REST2, explicit grids and saved schedules are unchanged.
- Refs: PR #43, docs/rbfe.md, docs/plans/2026-12-25-rbfe-initial-windows.md,
  runs/rbfe_initial_3c78d37f317e/full_dg.csv

### 2026-12-26 — [progress] TYK2 at all three initial window counts
- What: 22 paired edges, each 5 ns/window, one run each. ΔΔG RMSE in kcal/mol at 9, 12 and
  16 initial windows was 0.746, 0.652 and 0.806. The paired difference (12 minus 9) was −0.093
  [−0.345, +0.121] (95% bootstrap). Excluding ejm_55 → ejm_54 changes the sign of the difference.
  One low-overlap edge at 9 and one edge with few samples at 12 were included. A2A is in progress.
- Refs: PR #43, docs/plans/2026-12-25-rbfe-initial-windows.md, runs/rbfe_initial_3c78d37f317e/full.json

### 2026-12-26 — [progress] Four directed RBFE edges at all three counts
- What: checked all 16 new legs at 5 ns/window. A2A 4o → 4e ΔΔG was −4.603 ± 0.079 (12)
  and −4.091 ± 0.056 (16) kcal/mol vs −0.717 experimental. One run each, errors are SE.
  The first two results were preserved at the transition to explicit GPU selection.
  All 78 remaining calculations were authorised and the first batch has started. CI passed.
- Refs: PR #43, docs/plans/2026-12-25-rbfe-initial-windows.md, runs/rbfe_initial_3c78d37f317e/pilot.json

### 2026-12-25 — [progress] REST2 window comparison started
- What: checked the 43 historical estimates against 86 legs. Started TYK2 at 12 initial windows
  on devices 0–7. Run the same devices for both targets and both new counts. No new results yet.
  The runner checks each batch. The report pairs directed edges and reconstructs ligand estimates
  only for complete networks. All 21 focused CPU tests passed in the stock image.
- Refs: PR #43, docs/plans/2026-12-25-rbfe-initial-windows.md, runs/rbfe_initial_3c78d37f317e/

### 2026-12-25 — [design] RBFE accuracy by initial window count
- What: compare nine (reuse), twelve and sixteen initial adaptive windows with REST2. The owner
  approved all 86 new calculations on eight GPUs, with output checks after the first eight.
  Keep the two historical seven-GPU results in the main analysis and check sensitivity to them.
- Why: measure the change in accuracy at the same 5 ns per window. No defaults change.
- Refs: docs/plans/2026-12-25-rbfe-initial-windows.md, PR #42

### 2026-12-25 — [amendment] Keep a GaMD calibration with its original starts
- What: refuse a saved GaMD schedule without start_configs.npz at preflight and at reuse.
  Both three-window cases (absolute and relative) failed the regression test before the fix.
  All 86 GaMD legs of the comparison matched their saved calibration and starts. No new runs.
- Why: a review found that new starts could receive a new checksum under the old calibration.
  With GaMD off, main 092d9ef and the PR gave identical reduced energies and restored parameters
  across nine states in each of three OpenMM Reference cases. GPU equivalence was not tested.
- Refs: PR #42, docs/configuration.md, tests/unit/test_gamd_sampling.py

### 2026-12-25 — [progress] RBFE complete and stopped before ABFE
- What: all 86 predictions checked against 172 legs, 5 ns/window, one calculation per edge per arm.
  A2A ΔΔG RMSE on 21 edges was 1.572 for REST2 and 1.439 for GaMD in kcal/mol. Paired difference
  −0.133 [−0.248, −0.001] (95% bootstrap). Three complex legs below 50 independent samples retained.
  Checked 33 ligand estimates per arm and 21 shared edges against published FEP+ predictions.
  All four RBFE commands exited 0. The launch guard stopped the driver (exit 1) before ABFE.
- Refs: PR #42, docs/plans/2026-12-23-gamd-accuracy.md, image cufep:3c78d37f317e,
  runs/gamd_full_3c78d37f317e/rbfe.json, rbfe.csv and rbfe_dg.csv

### 2026-12-25 — [progress] A2A REST2 comparison against experiment
- What: all 21 directed edges, one calculation of 5 ns/window. ΔΔG RMSE 1.572 [1.044, 2.033]
  kcal/mol. For 17 ligands with the mean set to the experimental mean, ΔG RMSE 1.551
  [0.681, 2.012] (95% bootstrap intervals). One complex leg below 50 independent samples.
  All 42 legs checked. The last set is A2A GaMD, with no ABFE afterwards.
- Refs: PR #42, docs/plans/2026-12-23-gamd-accuracy.md, image cufep:3c78d37f317e,
  runs/gamd_full_3c78d37f317e/rbfe_dg.csv and rbfe.json

### 2026-12-25 — [amendment] Stop after RBFE
- What: complete the 86 RBFE calculations including the four pilot cases. A stop marker at the first
  ABFE configuration prevents the running launcher from submitting any ABFE command. Tested the
  four-command boundary with a stand-in for the benchmark subprocess. Check each RBFE arm separately.
- Why: the owner requested a pause after RBFE. No new ABFE until the owner resumes it.
- Refs: PR #42, docs/plans/2026-12-23-gamd-accuracy.md, spikes/gamd_full.py

### 2026-12-24 — [progress] TYK2 RBFE comparison complete
- What: REST2 and GaMD on the same 22 edges, 5 ns/window. ΔΔG RMSE 0.746 and 0.839 kcal/mol.
  Paired difference (GaMD minus REST2) +0.093 [−0.080, +0.307], 95% bootstrap interval.
  Mean-aligned ΔG RMSE for 16 ligands 0.581 [0.383, 0.708] and 0.732 [0.424, 0.932].
  One REST2 leg flagged for low overlap, retained. The 88 legs and the ligand estimates were checked.
- Refs: PR #42, docs/plans/2026-12-23-gamd-accuracy.md, image cufep:3c78d37f317e,
  runs/gamd_full_3c78d37f317e/full_dg.csv and full.json

### 2026-12-24 — [progress] TYK2 RBFE REST2 results against experiment
- What: 22/22 directed edges, one calculation of 5 ns/window, including the pilot. ΔΔG RMSE
  0.746 [0.472, 1.050] kcal/mol. For 16 ligands with the mean fixed to the experimental mean,
  ΔG RMSE 0.581 [0.383, 0.708] (95% bootstrap intervals). One NOT RELIABLE complex leg,
  ejm_31 → ejm_48, included. No comparison with the running GaMD set yet.
- Refs: PR #42, docs/plans/2026-12-23-gamd-accuracy.md, image cufep:3c78d37f317e,
  runs/gamd_full_3c78d37f317e/ and runs/gamd_3c78d37f317e/

### 2026-12-24 — [amendment] Two arms per protocol, RBFE first
- What: the owner authorised the full comparisons on eight GPUs. Started TYK2 RBFE with REST2.
  Run 82 new RBFE calculations before 186 ABFE calculations, at 5 ns/window. Use the 16 matching
  pilot results once, with the same image and settings. The original pilot record stays intact.
- Why: the owner requested REST2 off vs current REST2 only for ABFE and current REST2 vs GaMD
  for RBFE, with priority for RBFE. The earlier 361 outstanding calculations no longer apply.
- Refs: PR #42, spikes/gamd_full.sh, docs/plans/2026-12-23-gamd-accuracy.md,
  runs/gamd_full_3c78d37f317e/

### 2026-12-24 — [progress] RBFE pilot complete, stopped for review
- What: one 5 ns/window calculation per edge and method. ΔΔG ± SE in kcal/mol, REST2 then GaMD:
  TYK2 ejm_55 → ejm_54 +1.026 ± 0.182 and +0.566 ± 0.119 (experiment −1.320).
  A2A 4o → 4e −4.363 ± 0.086 and −4.294 ± 0.081 (experiment −0.717).
  All 22 pilot estimates checked against the 44 legs. No missing estimates or NOT RELIABLE flags.
  The remaining 361 calculations have not been launched or scheduled. Explicit approval required.
- Refs: PR #42, image cufep:3c78d37f317e, runs/gamd_3c78d37f317e/pilot.json,
  docs/plans/2026-12-23-gamd-accuracy.md (diagnostics, MD estimates and review)

### 2026-12-24 — [progress] ABFE pilot on the two compounds
- What: 5 ns per window, three repeats each. Uncorrected mean errors ± repeat SD (kcal/mol) in
  order of REST2 off, default REST2, GaMD: TYK2 ejm_49 −2.22 ± 1.19, −2.63 ± 0.48, −2.59 ± 1.36.
  A2A 4k −5.05 ± 0.63, −3.28 ± 0.79, −5.56 ± 1.28. Nine of 36 legs had a window below 50
  independent samples. No round trips in 16 of 18 complex legs. No change to defaults.
- Refs: PR #42, image cufep:3c78d37f317e, runs/gamd_3c78d37f317e/pilot.json,
  docs/plans/2026-12-23-gamd-accuracy.md (predictions, checks, conformations and restraints)

### 2026-12-23 — [progress] Paired pilot runner and report for review
- What: restrict the frozen-image runner to the two ABFE ligands and two directed RBFE edges,
  with 22 calculations in total. Report paired errors, diagnostics, incomplete cases and MD estimates.
  All 31 new CPU tests and 138 GPU tests passed (including the two water tests run on two GPUs).
  The complete CPU suite is running. No pilot results yet. Full sets require explicit approval.
- Refs: PR #42, spikes/gamd_pilot.sh, spikes/gamd_report.py, docs/plans/2026-12-23-gamd-accuracy.md

### 2026-12-23 — [progress] Freeze the boost of each intermediate window
- What: calibrate on ordinary MD, include the target boost in adaptive placement, exchange and MBAR,
  check calibration and start arrays on reuse, report boost and side-chain distributions. Review found
  missing endpoint water masks with given windows. Preserve each mask and use fresh calibration streams.
  Short solvent legs with deterministic CPU forces ran through extension (adaptive ABFE, fixed RBFE).
  Synthetic two-configuration MBAR matched the endpoint truth and pymbar. Analysis version unchanged.
- Refs: PR #42, docs/protocol.md, tests/unit/test_gamd_{sampling,runs,diagnostics}.py

### 2026-12-23 — [progress] OpenMM GaMD force and cross energies
- What: local proper torsion energies at both torsion endpoints, the boost after interpolation
  and the same coefficients in the Context and both evaluators. Three CPU checks of forces,
  energies and region selection and four CUDA checks including MD passed on the two backends.
  Integration of the calibration into the lambda schedules follows. No accuracy results yet.
- Refs: PR #42, docs/protocol.md, test_gamd_force.py, test_gamd_force_gpu.py

### 2026-12-23 — [progress] Configuration of selective dihedral GaMD
- What: opt-in settings, preflight for conflicting sampling methods, placement and calibration,
  and the protocol of the intermediate windows. Defaults unchanged. 94 configuration tests passed
  with stock OpenMM. Force and sampling integration in progress, no accuracy results yet.
- Refs: PR #42, docs/configuration.md, docs/protocol.md, docs/rbfe.md

### 2026-12-23 — [design] Selective dihedral GaMD for the two binding free energy protocols
- What: compare the present REST2 defaults to GaMD and, for ABFE, also to REST2 off. Stop after
  the 22 pilot calculations for the owner's review and explicit permission before any full set.
- Why: test whether sampling local conformations reduces errors against experiment. Not run yet.
- Refs: docs/plans/2026-12-23-gamd-accuracy.md, main 092d9ef (includes PR #41).

### 2026-12-20 — [progress] 4b~4e, three calculations per image from the preparation (the owner's word after the second review)
- What: ddG of the A2A edge 4b~4e, default settings, kcal/mol (experiment -2.12). Old image (bb37263): -3.78 ± 0.13,
  -2.79 ± 0.29, -2.76 ± 0.23; mean -3.11, SD 0.58. New image (`cufep:omm86-9a7fbe9`): -3.10 ± 0.12, -2.81 ± 0.16,
  -2.98 ± 0.16; mean -2.96, SD 0.15. Difference of the means +0.14; the criterion written before the runs, 2 standard
  errors (0.69): inside. The first pair (0.67 for the plan's 0.6) stays outside as it was. All legs on cuPotential, no
  NOT RELIABLE; one old calculation with fewer than 50 independent samples in a window of its complex leg (18).
- Refs: plan (record of the repeats); PR #41; `runs/omm86_rbfe_a2a_{old,new}`, `runs/omm86_rbfe_a2a_4b4e_*`.

### 2026-12-20 — [amendment] Second review of PR #41 (e68de0d): the refusal by its type; the GPU of a leg from its job
- What: `check_system` raises `CcmaRefused` where the plugin answers that it does not solve constraints that need
  CCMA; a plugin that could not be asked stays a `BackendError` (the fallback takes both, as before); the process that
  asks tells the plugin's refusal by the whole sentence of NVIDIA's source. `LegRun.device0` is the first GPU the job
  holds now: an absolute leg changes GPU after the MD for the restraint, and the question went to the one it began on.
  The lock check reports every line of the dependencies and of the lock it does not read. `spikes/m75`: a question
  that failed is a failure (exit status 1); the records of A4 and C3 hold none (old image: 14 of 14 refusals are the
  refusal by its whole text; new image: 57 of 57 written).
- Why: the second review (a failed question counted as the refusal of the old plugin, a GPU test that leaned on
  nvidia-smi, quoted dependencies passed over) and an independent review of the first fixes (the stale GPU number).
- Refs: plan (record of the second review); PR #41 (7df6270, 8cbfce8, 11036e0, 20b1a3a, 02ba723). Open as before: C3 (1 leg), 4b~4e.

### 2026-12-20 — [amendment] Review of PR #41 (5ba5c8a): the plugin is asked on the GPU of the leg; A4 and C3 again
- What: the question whether the plugin solves CCMA makes its Context on the GPU of the one who asks (it was a GPU
  OpenMM chose); a GPU test that an image built with the plugin has it; the lock check fails on a version form it does
  not read. A4 again, energy and forces in every state (165 states of 5 legs), old image against new: plugin identical,
  stock within 2.0e-4 kT. C3 again, each backend against stock in double precision with Ewald 1e-6 (the levels of
  `tests/gpu`, 0.1 and 0.3 kT): 11 CCMA legs within 0.019 (plugin) and 0.027 kT (stock); ejm_31~ejm_45 solvent outside
  for both (0.89, 2.12 kT) in states 2.2e5 to 2.8e5 kT above the lowest; its configurations of states 7 and 8 within.
- Why: the review: the question could go to a GPU the run was not given; A4 held energies of one state; C3 measured
  the two backends against each other; the plan said more of 4b~4e and of a toy pre-equilibration than was measured.
- Refs: plan (record of the review, the corrected records); PR #41 (3e55904, e204bab, 96d3197, a2a033d, 02bf258).

### 2026-12-20 — [progress] OpenMM 8.6.1 and the plugin from the fork: the full calculations, old image against new
- What (new `cufep:omm86-9a7fbe9`, old bb37263, the same code; kcal/mol): RBFE ddG old / new, one calculation each:
  ejm_31~ejm_46 -1.32 ± 0.10 / -1.63 ± 0.09; ejm_31~ejm_45 (CCMA, new on the plugin) -0.40 ± 0.14 / -0.39 ± 0.18;
  4b~4e -3.78 ± 0.13 / -3.10 ± 0.12; 4d~4f (CCMA) -2.75 ± 0.33 / -3.19 ± 0.24: by the plan's 0.6 three inside, 4b~4e
  outside, cause not determined. ABFE, 3 x 5 ns, mean (SD of 3), old = record: ejm_31 -10.35 (0.92) / -10.68 (0.37),
  4k -15.36 (1.45) / -14.19 (0.77): inside the plan's 2 standard errors (1.14, 1.90). Non-CCMA legs from one start and
  seed: samples identical to the bit in 3/3, 3/3, 2/3 and 0/3 runs of four legs, and in 1/1 of two legs with the
  plugin's choice of its convolution by timing switched off. Speeds were measured; none is written here.
- Refs: plan `docs/plans/2026-12-20-openmm-8.6-fork-plugin.md` (records of 2026-12-20); PR #41; `runs/omm86_*`.

### 2026-12-20 — [progress] OpenMM 8.6.1 and the plugin from the fork: the checks without long runs
- What (image `cufep:omm86-wip`; old = image bb37263): the same System XML apart from the OpenMM version attribute for
  182 of 182 recorded legs compared (`spikes/m74`; the checksum itself differs by that attribute, so samples of the old
  image are not continued, as `docs/protocol.md` says); state energies and forces of 5 legs, old against new: plugin
  identical, stock OpenMM within 1.7e-4 kT between windows; GPU tests 125 passed, 2 skipped (45ebec1), 5 new ones of a
  CCMA hybrid passed; the 12 recorded CCMA legs on the plugin, 20 iterations each: no restart, finite, constraints
  within 5.2e-7 (tolerance 1e-6); plugin against stock on them: energy 7.2e-5, forces 8.2e-4 (relative).
- Refs: plan `docs/plans/2026-12-20-openmm-8.6-fork-plugin.md` (record of 2026-12-20); PR #41.

### 2026-12-20 — [design] The image: OpenMM 8.6.1, the plugin built from ytworks/cuPotential, conda packages locked
- What: `docker/Dockerfile` installs `docker/conda-linux-64.lock` (the packages of image bb37263 with OpenMM 8.6.1;
  rocm-core and librocm-core came with it) and builds the plugin from `ytworks/cuPotential` at 92c0a4f (NVIDIA's
  runtime v0.3.5, checksum pinned). `check_system` refuses constraints that need CCMA only where the installed plugin,
  asked once in a process of its own (`integrator_solves_ccma`), does not solve them.
- Why: the owner's order of 2026-12-19: the 12 legs of the RBFE records that run on stock OpenMM for CCMA on
  cuPotential, OpenMM at its latest; the lock because a new solve moved about 100 packages (ambertools, rdkit ...).
- Verified: the image builds; the plugin of the new image answers that it solves CCMA, that of bb37263 that it does
  not; `cufep check-env` passed; 17 unit tests of the check. Not yet: the whole unit suite, GPU tests, the comparisons.
- Refs: plan `docs/plans/2026-12-20-openmm-8.6-fork-plugin.md`; `docs/protocol.md` (if a worker fails).

### 2026-12-19 — [progress] Issue #37: both full benchmark sets on path staged v2, no fatal GPU error
- What: `cufep benchmark run <set> --tier full`, image bb37263, the defaults, 3 repeats, 8 GPUs; every ligand has a
  result, no failed leg. MPS teardowns, worker 719s, 807 waits, non-finite: 0 in both sets. Against the record of
  `benchmarks/results/` on the same ligands: TYK2 (16) RMSE 1.18 [0.95, 1.38] / 1.29, centred RMSE 0.95 / 0.89,
  Kendall tau 0.48 / 0.62; A2A (17) RMSE 4.18 [3.48, 4.82] / 4.09, centred 1.65 / 1.53, tau 0.32 / 0.35 (95%
  bootstrap, `cufep.benchmarks.stats`). Runs: `runs/benchmark_{tyk2,a2a}_full_i37-bb37263`. Not recorded in
  `benchmarks/results/` (the owner decides).
- Refs: plan `docs/plans/2026-12-17-plugin-fault.md`; PR #39.

### 2026-12-17 — [progress] Issue #37: control v2 of ejm_54, no fatal GPU error
- What: ejm_54, three repeats, from the pre-equilibration and restraint of `runs/i37_diag_ejm_54`, 8 GPUs, the
  configuration of the full TYK2 tier. Fatal GPU errors (MPS teardowns) / dG (SD of repeats): v1 (image 1115301)
  9 / -10.38 ± 1.07 kcal/mol over 2 repeats (one failed); v2 (image 7a87a94) 0 / -10.42 ± 1.01 over 3; the record
  (fefb683, v1) 9 / -10.20 ± 0.70. Experiment -10.53. Lowest overlap of the complex legs 0.105 (v1), 0.107-0.108 (v2).
  One ligand, one run per arm. Runs: `runs/i37_ctl_v1_ejm_54`, `runs/i37_ctl_v2_ejm_54`.
- Refs: plan `docs/plans/2026-12-17-plugin-fault.md` (P1-2); PR #39.

### 2026-12-17 — [progress] Issue #37: the fault replayed alone, control v1, the Context of a leg waits for MPS
- What: the replay (`runs/configs/i37_isolation.sh`, 168 tries) gave 719 twice, both of replica 17 in state 19 with
  one random stream (dihedrals 0.1585, angles 0; theta_B from 154.5 to 169.4 degrees, restraint force on G0 1207
  kJ/mol/nm 25 steps before). Control v1 (image of 1115301): 9 faults, the 6 in the exchange all (a) and (b) of
  `spikes/m73`; dG -10.38 ± 1.07 kcal/mol (SD, 2 repeats; repeat 1 complex failed with 807). Step 5b: the Context of
  a leg waits for the MPS server as a worker does (`context_taken`). Results in `runs/i37_ctl_v1_ejm_54`.
- Refs: plan `docs/plans/2026-12-17-plugin-fault.md`; PR #39; `docs/protocol.md` (if a worker fails).

### 2026-12-17 — [amendment] The owner's review of 39076f5: one comparison of the REST2 scale, one reader of schedules
- What: a schedule's REST2 scale is finite, at least 1 and on or off as in the run (`rest2_scale_differs`, every
  reader); windows of a scale-1 file exactly 1. Checks before a run read schedules by one reader that names the file
  and the remedy. `spikes/m73`, `m70` leave out repeats with precalculation failures only; m73 counts a record once.
- Why: the owner's review of 39076f5 and an independent review. Verified: tests fail on 39076f5. Refs: PR #39.

### 2026-12-17 — [amendment] The owner's review of 97bd6a7: windows a leg's System cannot take, the barrier corrected
- What: refused before a run writes or `--reschedule` sets a leg aside: a window with a REST2 scale in a schedule of
  scale 1 (REST2 off), and on the path of the first versions a window with a coefficient of its own for the angles or
  dihedrals of the restraint or softened torsions. `docs/configuration.md` corrected: the barrier on the side the angle
  was near is 12.7 to 92.4 kT (3 of the 9 near 180 degrees), not 16 to 89; below 10 kT in some windows only. `spikes/m73`
  compares the clients of one GPU and joins a record to its own start (still 9 of 9); `spikes/m70` replays a leg
  without samples; the retry line keeps the GPU error.
- Why: the owner's review of 97bd6a7. Verified: a unit test per fix (fails on 97bd6a7). Refs: PR #39; the plan.

### 2026-12-17 — [amendment] The owner's review of 2728474: the counts of the faults, the windows read safely
- What: corrects the entry below ("8 of 9"): in all 9 fatal GPU errors of the run of ejm_54 the first worker to report
  held the replica nearest a straight line, in a state with the dihedrals on and the angles off (`spikes/m73`, joined
  by the start of the MPS daemon and the process). The failing replica and the sequence to 719 remain unconfirmed.
  Windows checked for their arrays before they are read, a window's own REST2 scale kept; no release in a process
  without a Context of its own; a worker in a window of the precalculation says so.
- Why: the owner's review of 2728474. Verified: a unit test per fix (fails on 2728474). Refs: PR #39; the plan.

### 2026-12-17 — [amendment] The owner's review of 1e5f569: the cause is a hypothesis; the release limited
- What: corrects the entry "Path staged: the angles of the restraint come on with its dihedrals" below: the cause is
  the leading hypothesis (in 8 of 9 errors the first worker to report held the replica nearest a straight line; MPS
  names no source). The release only in job processes and for contexts made after their first Context; a schedule
  on a path holds the path's states alone; every failed worker kept first; workers tell where an error reached them.
- Why: the owner's review of 1e5f569 (3 P1, 6 P2).
- Verified: a unit test per fix; GPU tests 125 passed (ab9db8e). Refs: PR #39; the plan.

### 2026-12-17 — [design] Path staged: the angles of the restraint come on with its dihedrals
- What: the restraint in three parts (distance, angles, dihedrals); on `staged` the angles take the column dihedral of
  Table S1, the distance the column angle/bond (path version 2; legs of version 1 are not continued).
- Why: the owner's decision (option A) after the run of ejm_54: every fatal GPU error came from a replica whose angle
  was 2 to 23 degrees from a straight line in states 13-24 (dihedrals on, angles off); the plugin's kernel dies on a
  coordinate that ran away (`spikes/m70`, `spikes/m72`).
- Verified: whole unit suite 1581 passed, 0 failed (1e5f569); an independent review (1 finding, fixed). GPU: not run.
- Refs: issue #37; PR #39; `docs/configuration.md` (alchemy.restraint_schedule), `docs/protocol.md` (Paths).

### 2026-12-17 — [progress] The GPU faults of issues #37 and #38: where the records place them, and what a failure keeps
- What: plan `docs/plans/2026-12-17-plugin-fault.md`. From the records alone: every fault (719) and every non-finite
  replica is in a complex leg of the staged path (none in solvent legs, none in the 198 legs of the sequential path);
  the 7 non-finite replicas were in states 22-26. Step 1: each failure of a worker keeps its configurations, states,
  process and error in `failures/` of the leg; the MPS logs are kept in `mps_log/<n>/` of the output directory.
- Why: the owner's order of 2026-12-17: isolate the cause of the faults and plan the fixes of cuFEP.
- Verified: 4 new unit tests fail on the code before and pass after; 30 related tests pass. GPU tests not run.
- Then: the process of every leg held GPU 0 (stock OpenMM leaves the runtime's primary context there), which kept
  GPU 0 from new workers through 61 refused starts after a fault (4q); `release_runtime_contexts` resets it where no
  Context is alive (3 unit tests fail before and pass after; 1 GPU test passed, without MPS).
- Refs: issues #37, #38; PR #39; `docs/protocol.md` (if a worker fails).

### 2026-12-17 — [design] The settings of the benchmark runs are the defaults
- What: `alchemy.restraint_schedule` sequential -> staged, `alchemy.torsion_softening` off -> rotatable, and the
  complex leg of adaptive lambda scheduling starts from the rows of the bound leg of Table S1 of Wu, Koenig,
  Boresch and Cossins 2025 (21 discharge and 44 vanish values: 64 windows, from 30; `staged` has no restrain
  stage, and a leg on `sequential` starts with 69). The solvent leg is
  unchanged. The records of both full sets are those runs, and the wiki and both READMEs give their numbers.
- Why: the owner's decision of 2026-12-17 — what both benchmark sets were run with becomes the default.
- Results (mean of 3 calculations per ligand, the images of commits e9fc5fe, b5f706b and 502b183, the last of
  which put the sets together): TYK2 16 of 16, MUE 1.23, centred RMSE 0.89,
  Kendall tau 0.62; A2A 17 of 17, MUE 3.79, centred RMSE 1.53, tau 0.35. No result NOT RELIABLE in either set
  (before: centred RMSE 0.88 and 1.73, tau 0.43 and 0.37, one NOT RELIABLE).
- Refs: PR #36 (410d166, 33192f4, ce3f656); `docs/configuration.md`, `benchmarks/results/README.md`,
  `docs/wiki/Accuracy*.md`.

### 2026-12-16 — [amendment] The owner's review of 1d54b9a: one read of the record of the samples of a leg
- What: within `one_read_of_the_records` the record of the samples of a leg is read once by one analysis, so every
  value of it (the water, the bonded terms of the dummies, the rule of the mover) is one value in the summary and
  in its checks; the checks of the water take the repeats the directory combines now.
- Why: a read that failed left a value unknown for one reader and not for the next: the network of one water was
  written in place of a summary that gave none, and a record replaced under a leg was saved. A directory whose
  `sampling.repeats` was lowered was combined by a run and refused by the analysis.
- Verified: the reviewer's 5 cases (4 fail on 1d54b9a) and 74 tests of the water and the network pass on 39d414d;
  whole unit suite 1562 passed, 0 failed on 39d414d.
- Refs: PR #36 (39d414d); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] An independent review of f65fcda: the moves made known from the result alone
- What: whether a complex leg made the moves is read from its result alone (the counts of the moves); the record of
  its samples gives the values of the water and the rule only. The analysis and the run read what a summary holds
  of the water of each repeat with a ddG through one function (also of a summary that holds it of the edge alone).
- Why: records of samples without the moves put under legs with the counts wrote the network of one water in place
  of a summary without one; f65fcda refused the analysis after legs run again for a repeat without a ddG.
- Verified: the reviewer's cases and one guard (12; 9 fail on f65fcda) and 243 related tests pass on 22e8bc0;
  whole unit suite 1532 passed on d332327, 1541 on f65fcda, 1553 on 22e8bc0.
- Refs: PR #36 (22e8bc0); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] An independent review of 22e8bc0: the water read from the leg itself
- What: the analysis that writes the summary again and the check before a run both read what the complex leg of a
  repeat gives of the water from the leg itself (`water_read_now`), whatever that repeat has now; a result that
  cannot be read refuses. An edge whose `conditions` are not a record holds no water, and the repeats named among
  those that did not record the values are numbers.
- Why: the analysis read the repeats of the edge made again, which hold the water only while they have a ddG: a
  repeat whose solvent leg a stopped run had begun was not compared, and once that leg had finished again the next
  analysis took a record of the samples replaced under its complex leg.
- Verified: the reviewer's 3 reproductions (4 cases, all fail on 22e8bc0) and 16 of the module pass; 65 tests of
  the water and the network pass; whole unit suite 1557 passed, 0 failed on 72ef974.
- Refs: PR #36 (72ef974); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] The owner's review of d3f7278: where the water comes from, value by value
- What: where each value of the water that a summary holds comes from is told as it is read: every value where the
  result of the leg records none, the rule for the velocities of an inserted water alone where it records the values
  and not the rule; where a value is read as another and the result cannot be read, nothing is written.
- Why: three failed reads of a result wrote the network of another water (a +0.67, b -0.83, c +0.17 kcal/mol) with
  no leg run again; a rule changed in the record of the samples of such a result was taken.
- Verified: the reviewer's 9 cases (3 fail on d332327) and 83 tests of the water and the network pass on f65fcda;
  whole unit suite of f65fcda running.
- Refs: PR #36 (f65fcda); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] An independent review of bec134b: the water check refuses only values of the samples
- What: values of the water that a summary holds and that legs not run again give as others are refused only where
  they are read from the record of the samples (a result that does not record them); a result that records them is
  the leg's own record, and a leg run again writes a new one.
- Why: complex legs run again with a corrected value, the summary not yet written again, refused every analysis.
- Verified: the reviewer's 2 cases (fail on bec134b) and the 44 of 8913d6d pass on d332327; whole unit suite 1530
  passed on bec134b, d332327 running.
- Refs: PR #36 (d332327); `docs/protocol.md` (running again in the same output directory).


### 2026-12-16 — [amendment] The owner's review of 8913d6d: sets stopped between legs, solvent windows, reads
- What: a compound of a set stopped between its legs stays not run with the legs it did not settle; the windows of a
  solvent leg are looked at from the output directory down and its state read before a complex-only run sets
  anything aside; a unit whose recorded legs a run settles is checked and combined as not left out; archive_leg
  looks three times and keeps one archive; known read paths are looked at directly; changed water values refused;
  ABFE values from both tables; freeze checks a given destination from the root.
- Why: a set combined an old complex with a new solvent (-13); windows came through a link; partner legs unchecked.
- Verified: the reviewer's 44 cases (17 fail on 8913d6d) pass on bec134b; whole unit suite on bec134b: running.
- Refs: PR #36 (bec134b); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] An independent review of 830e8ff: one read set for links, a stop after keep-out
- What: a leg kept out (its failure recorded beside it) is read for its records alone by the checks and the
  combination alike; the ABFE summary is read as every record, every ligand counting as one with a value where it
  cannot be read, and the ABFE tables, like the RBFE ones, are not written without a ligand a link takes out;
  nothing is written in the legs of a ligand none of whose legs began; a stop settles the record with the units
  already kept out or kept in, and the record counts as settled only once written.
- Why: a run was refused after its job; one failed read lost a free energy; a stop kept a released edge out.
- Verified: the reviewer's 4 cases (2 fail on 830e8ff) and the earlier review modules pass on 6cda217; whole unit
  suite on 830e8ff: 1 failure (an empty schedule taken as windows, now refused); on 6cda217: running.
- Refs: PR #36 (6cda217); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] The owner's review of 098f16a: the record of a stopped run, links read, windows
- What: not_run.json keeps, of a unit a stopped run began, the legs it did not settle (a run of them brings it back);
  untouched units keep what they had, legs never begun are not changed; the record is kept in memory by the
  locked process and written whole, written back if the write ahead fails; SIGTERM/SIGHUP end a run as Ctrl-C.
  Links are looked for in what a combination reads; a run is refused before writing where a stored value would be
  lost. --reschedule windows are set aside before the leg's process starts (no file-time rule). freeze, charge cache.
- Why: a stop kept units it never touched out; re-run legs did not recover a unit; a link gave another water.
- Verified: the reviewer's 39 cases (24 fail on 098f16a; `miss` of test_windows_generations expects the windows
  there, see its module) pass on 830e8ff, with mine (release, killed run, signals, set-aside); whole suite: running.
- Refs: PR #36 (02327b6, b260f50, 381593e, 830e8ff); `docs/protocol.md` (running again in the same directory).

### 2026-12-16 — [amendment] The owner's review of 97b74b9 (36 items): links, stops, waits, archives, GPUs
- What: one rule refuses links in what a run writes or reads of a unit (repeats, legs, lock, logs, charge cache);
  a run of its own records the units it changes as not run ahead of its first job; one decision for a job's end;
  a complex leg reads its solvent leg before it takes windows of its current start, and ends on the CPU; a stop
  hands over what the scheduler decided; an interrupted archive is refused by both protocols and never mixed; no
  worker after the last iteration; a leg started again keeps its GPU.
- Why: legs of two runs were combined after a stop, Ctrl-C lost a finished leg, a complex leg waited for ever.
- Verified: the reviewer's cases (45 of items 1-27, 27 fail on 398e282; 14 of 28-36, 7 fail on ba20574) and 5 of
  mine pass on b260f50; whole unit suite 1413 passed on ba20574, b260f50 running; GPU tests not run.
- Refs: PR #36 (ba20574, 02327b6, b260f50); `docs/protocol.md` (running again in the same output directory).

### 2026-12-16 — [amendment] The owner's review of 5c7d93b: no write or read through a link; a stop's record
- What: a run refuses a link in all it writes or analyses again (legs analysed again, hrex/ among it), timing/ is not
  touched through one, and no unit whose directory is a link is combined or written; a stop writes its record from
  the copy read at the start; a stopped job counts only with exit 0 and a result; the RBFE checks read legs as the
  combination does; a set checks only compounds it can read. Also the independent review of 9a2e7aa (b02321d).
- Verified: the reviewer's 21 cases are a module of the suite (13 fail on 5c7d93b, all pass on 97b74b9); the modules
  of recovery, sets and the scheduler, 431 passed; the whole unit suite on 97b74b9: running.
- Refs: PR #36 (b02321d, 97b74b9); `docs/protocol.md` (failures during a run).

### 2026-12-16 — [amendment] The owner's review of f73730c: what the scheduler decided goes with a stop; no links
- What: the scheduler hands what it decided of each job over with a RootRecordError, so a stop keeps out only what
  began and is unsettled (a failure no record holds among it); a run refuses a link, no directory or an unknown kind
  on the way to anything it writes, before anything is prepared or set aside; a set keeps unreadable files right
  after its checks and writes its record with one retry on every path; an RBFE run holds no left-out edge it does not
  run to its checks; an earlier version's result is combined over the repeat numbers it names.
- Verified: 16 reproductions, all fail on f73730c and pass on 9a2e7aa; the modules of recovery, sets and the
  scheduler, 410 passed; the whole unit suite on 9a2e7aa: running.
- Refs: PR #36 (9a2e7aa); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The owner's review of a75d8a3: a stopped run keeps what it began out; the set's record
- What: a run stopped by the record at the root before its batches are recorded keeps each unit it began and did not
  settle not run, and a set stops there; only units left out before the run (a set: as it found its record) are kept
  out leg by leg; a set writes a compound ahead of its preparation and keeps unreadable files and a failed start of
  the next first; a start reads the root record once; a ligand is combined over the numbers of its repeats; a link
  above the legs keeps the unit out whole; the SIGTERM test no longer signals pytest.
- Verified: 18 reproductions, 17 fail on a75d8a3 (the 18th is the test fix); one for a withheld repeat (found by me
  and by the independent review of 3327a46) fails on 3327a46; the whole unit suite: 3327a46 1328, 4ad16a5 1329
  passed; two pins of the review's rules (2b6adfd): the modules of sets and recovery, 164 passed.
- Refs: PR #36 (3327a46, a49f2fc, 2b6adfd); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] An independent review of 7963da0: a set writes a compound not run ahead of its run
- What: a set writes each compound in `not_run.json` ahead of its run and takes it out as its run ends for the set
  (one rule for an error and an interruption: returned, an error after it, or jobs ended with the legs not run kept
  out); a set stopped anywhere, also by SIGTERM, leaves it not run.
- Verified: the whole unit suite on 7963da0, 1308 passed; the 3 reproductions fail on 7963da0 and pass on 5bf8154;
  the whole unit suite on 5bf8154: running.
- Refs: PR #36 (5bf8154); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] An independent review of d9d4dc2: a set knows that a compound's run returned
- What: an interruption after a compound's run had ended no longer records it as not run (the set takes it out by
  its own knowledge that the run returned, or the run marks an error raised after it ended).
- Verified: the whole unit suite on d9d4dc2, 1305 passed; the reproduction (two places) fails on d9d4dc2 and passes
  on 7963da0; the whole unit suite on 7963da0: running.
- Refs: PR #36 (7963da0); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The recovery after the owner's review of 3a6c3ed: a set keeps its record as it learns it
- What: a set keeps a compound not run before it prepares the next and before an interruption, and releases one as
  soon as its run ended; repeats come from several listings and the stored plan; a start reads the root record
  before touching its leg (RootRecordError stops the run); legs of a left-out ligand the run did not run are neither
  drawn nor held to the run; the legs that confine the receptor are held to the restraint of their complex leg.
- Why: the owner's review of 3a6c3ed (four P1, one P2).
- Verified: the whole unit suite on c793447, 1297 passed; 8 new tests fail on 3a6c3ed and pass on d9d4dc2; the whole
  unit suite on d9d4dc2: running.
- Refs: PR #36 (d9d4dc2); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The recovery after the owner's review of d32b816: repeats across gaps, the root read
- What: the release looks at every repeat run, planned or listed, across missing numbers; a record at the root that
  cannot be read stops every reader (also `cufep rbfe analyze`) and is never a failure of a leg, and the end of a job
  reads its own start alone; a set keeps a compound not run at once and before an interruption; one check of a free
  energy for every kind of leg, the legs that confine the receptor too; unrun legs of a left-out ligand are not
  analysed again.
- Why: the owner's review of d32b816 (five P1, one P2).
- Verified: 8 new tests fail on d32b816 and pass on c793447; the whole unit suite on c793447: running.
- Refs: PR #36 (c793447); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] An independent review of 9dca64f: a look at a leg tells absence as every record
- What: the looks of the release take a path as not there only where three looks find nothing, and as one that
  cannot be told only where three fail otherwise (one I/O error left a ligand that ran in full out).
- Verified: the whole unit suite on 9dca64f, 1287 passed; the reproduction fails on 9dca64f and passes on 59c47da;
  the whole unit suite on 59c47da: running.
- Refs: PR #36 (59c47da); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The recovery after the owner's review of 7d6831a: one root, a checked record, legs alone
- What: the record at the root is read and written in the one output directory of a leg (an edge under
  `edges/<a>~<b>`); it is checked as the lock of every command is taken (a damaged one stops the command, nothing
  changed); the release looks at the legs of a unit alone, each at its path, nothing there only where every look found
  nothing, else the unit stays out; an excluded ligand ends the run by the legs it ran, a leg without a free energy
  among them; a set releases a compound only where its run ended; `not_run.json` and `excluded_legs.json` are
  reserved names; the figure of a repeat draws finished legs only.
- Why: the owner's review of 7d6831a (five P1, two P2).
- Verified: 14 new tests fail on 7d6831a and pass on 9dca64f; the whole unit suite on 9dca64f: running.
- Refs: PR #36 (9dca64f); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] An independent review of 537b7a5: the record at the root, the release, both layouts
- What: a new start removes a leg's entry at the root (it could never end well again); the release lists and looks at
  the legs of a unit as every record, else the unit stays not run as a whole; the root record is looked for in both
  layouts (an ABFE directory named "edges" was read as a relative run).
- Verified: its 3 reproductions fail on 537b7a5 and pass on 802ff96; the whole unit suite on 802ff96: running.
- Refs: PR #36 (802ff96); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The recovery after the owner's review of 14d4095: exclusions leg by leg and at the root
- What: a unit a run takes out of `not_run.json` keeps every leg of its directory the run does not run excluded, beside
  it (the rule "a run of all its legs" of 40648db is gone; the exit code is that of the legs the run ran); a failure
  no record under its ligand or edge can hold goes to `excluded_legs.json` at the root, read by the one reader; an
  unbound name in `write_leg_error` (UnboundLocalError) fixed; the apo size is the prepared one, an unknown size gets
  the largest systems' share; a pipe close that fails and a start that raises after its process began stay that job's.
- Why: the owner's review of 14d4095 (three P1, two P2).
- Verified: 9 new tests fail on 14d4095 and pass on 537b7a5; the whole unit suite on 537b7a5: running.
- Refs: PR #36; `docs/protocol.md` (failures during a run, GPU pool).

### 2026-12-15 — [amendment] The recovery after the owner's review of 4b61933: batches settled from the records
- What: a batch that does not return, and a job whose runner raised on the CPU, are settled from the records of the
  start of each leg (finished in it counts, never begun is recorded not run); the error of a leg has a third copy, in
  the directory of its ligand or edge; every operation of a start and the start of a job's process are tried three
  times, one that fails ending that leg alone; a look that cannot tell ends the count of the repeats of a stored
  result; an unreadable size gets the GPU share of the largest systems; a unit a set did not run leaves that record
  only with a run of all its legs; no log line of the recovery raises; the timing is a diagnostic whatever it raises.
- Why: the owner's review of 4b61933 (four P1, two P2, two tests broken by 4b61933) and an independent review of it.
- Verified: the new tests pass on 40648db; whether they fail on 4b61933, and the whole unit suite: running.
- Refs: PR #36; `docs/protocol.md` (failures during a run, GPU pool); `docs/configuration.md` (oversubscription).

### 2026-12-15 — [amendment] The recovery after the owner's review of 499b243: no log or timing decides
- What: the legs a run was to run that did not end well (failed, or not run where a later batch, as the legs that
  confine the receptor, was not made or did not start) are settled as each batch returns, recorded failed beside
  them and handed to the set with a later error; a line of a log never raises; the scheduler decides a start again
  or a result before its log; the timing of a leg, a compound and a set is a diagnostic at every stage; the stored
  result of a ligand, the restraint of a complex leg and the directory of a leg are looked at as every record;
  the setting aside of a result is tried three times in all (it was nine).
- Why: the owner's review of 499b243 (two P1 of the run, two of the logs and timing, one P2) and an independent one.
- Verified: 14 tests fail on 499b243 and pass on the fix; the whole unit suite on this commit: not run yet.
- Refs: PR #36; `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The recovery after the owner's reviews of 16f5af5 to 4bdb3df
- What: one reader of the state of a leg (leg_state: direct reads, absence only in three looks) and one runner of
  every kind of leg (run_safely); every error is written with a copy beside the leg (`<leg>.excluded.json`), read
  first and removed only by a new start or a new result; one start id from the scheduler, kept by the job process
  and named by the result; the end of a job reads its own start only;
  the scheduler handles one failing start and one ended job per pass; units of a set that did not run are kept in
  `not_run.json` until a run runs them (ABFE and RBFE); the MD for a restraint keeps its attempts beside it.
- Why: nine reviews of the owner on PR #36 and two independent reviews (2026-12-15); the owner: fix the cause.
- Verified: each finding is a unit test that fails on the reviewed commit and passes on the fix; the whole unit
  suite: see Current Status. GPU tests not run.
- Refs: PR #36 (00ed004 to the fixes of the review of d78e2a8); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] The recovery on cuPotential after the owner's reviews of ed26a1b to 2f195c1
- What: a Context the MPS server refuses (807) is made again at the same time step, every 10 s, 61 times, then the leg
  goes on in a new process; a time step lowered after an unstable run is kept beside its MD as it is lowered (the
  pre-equilibration, each trajectory of the MD for the restraint); `error.json` says `new_process` and, where false,
  `not_started_again`; a record the scheduler cannot write stops no other leg; an unreadable `result.json` is read
  again and kept as `result.unreadable.json`; a worker that died with its window counts as a failure of it.
- Why: five reviews of the owner on PR #36 (2026-12-15), each finding reproduced in the code.
- Verified: each finding is a unit test that fails on the reviewed commit and passes on 16f5af5 (the seventh review:
  6 tests). GPU tests not run.
- Refs: PR #36 (ed26a1b, 7da8871, 502b183, a0b838d, 2f195c1, 16f5af5); `docs/protocol.md` (failures during a run).

### 2026-12-15 — [amendment] A failure during a calculation is recovered on cuPotential, never on stock OpenMM
- What: stock OpenMM runs only a System the plugin cannot run, found before the run (now also constraints that need
  CCMA). A failed worker's work is redone on new workers of its device (5 attempts, also in the ALS precalculation);
  a process that cannot use the GPU again (CUDA's sticky errors) is replaced: plain MD at 2 fs in a new process, the
  leg started again by the scheduler (3 starts, new random streams); refused workers are started for up to 600 s.
- Why: the owner, 2026-12-15 (issue #37): the plugin faults came with replicas that became non-finite (states 22-26
  of the staged path), stock OpenMM gave NaN on the same legs, and the default path (bench3, 198 legs) had neither.
- Verified: unit tests of the changed modules; two reviews of the owner on PR #36 (12 findings, each with a test).
  GPU tests not run. The cause of the non-finite configurations is open.
- Refs: issue #37; PR #36 (48f8fbc, b5f706b, 8309f92, 33ead77); `docs/protocol.md`.

### 2026-12-14 — [amendment] Issue #34: the benchmark on the fixed table windows was an error and is stopped
- What: corrects the entry "arm D goes to both full sets" below. Arm D changes more than the two settings the owner
  named: windows fixed to the table (no adaptive lambda scheduling), shorter production and equilibration per window,
  another start of the windows, two records, the start of the recorded run. Stopped after five TYK2 ligands (mean
  absolute error 0.74 against 1.03 of the default, mean spread 0.99 against 0.73). The verification is made again
  with only the two settings changed, on ejm_49 and 4k first; then design A (the initial windows of adaptive lambda
  scheduling on the rows of the table, rounded to 0.01), which the owner chose. No result of either yet.
- Why: the owner's orders of 2026-12-14: only what he names changes from the default; 5 ns and 1 ns per window stay;
  the settings of a run are declared before it; nothing runs without his word.
- Refs: the plan's record "2026-12-14(午後)"; PR #36.

### 2026-12-14 — [amendment] The workers of a leg on a device are replaced together when the MPS server refuses one
- What: adds to the entry below. When the replacement of a worker is refused, the other workers of the leg on that
  device are stopped and replaced with it, each with a new number; what they computed in the iteration stays.
- Why: review of f1e013f by a reader who did not write it: a worker of the leg on the device that had ended its
  part of the iteration stays alive and is given nothing while its leg waits, so the server went on refusing and
  the leg was repeated on stock OpenMM as before. Reproduced as a test that fails on f1e013f.
- Not covered (issue #37): the same refusal when a leg is given more workers or makes a Context of its own.
- Refs: issue #37; PR #36; `src/cufep/sampling/hrex.py` (`_restart_worker`); `docs/protocol.md`.

### 2026-12-14 — [progress] A worker the MPS server refuses is started again (issue #37, the first of its points)
- What: after a fatal GPU error on a device the NVIDIA MPS server takes no new client until every client of that
  device has left; a worker started in that time was refused (`CUDA_ERROR_MPS_SERVER_NOT_READY`), the start was not
  tried again, and the leg was repeated on stock OpenMM (two legs of ejm_43 of the full benchmark, most of their
  production done). Every start of a worker (start of a leg, more workers, replacement) now goes through
  `started_worker`: a refused worker is started again after 10 s, six starts at most, each written to the log.
- Why: the owner's order of 2026-12-14. The cause of the GPU error itself is open (issue #37).
- Verified: the new test fails on the code before the fix (the refusal ends the iteration) and passes after it; not
  yet met in a run.
- Refs: issue #37; PR #36; `src/cufep/sampling/hrex.py`; `docs/protocol.md` ("If a worker dies").

### 2026-12-14 — [amendment] Issue #34: arm D goes to both full sets by the owner's order
- What: the staged restraint with softened torsions (arm D) is run on TYK2 (16 ligands) and A2A (17), three repeats
  per ligand, each from the pre-equilibration and the restraint of the recorded three-repeat default run of that
  ligand, with the MD of its legs; the recorded runs are the control and are not run again. Image
  `cufep:i34-4ea6734`. Scored with the scorer of the issue's kit.
- Why: the owner's order of 2026-12-14, after the table of 5A (the entry below), where the issue's own rule keeps no
  path and stops.
- Refs: the plan's record "2026-12-14: D でのフルベンチマーク"; PR #36.

### 2026-12-14 — [progress] Issue #34: the water arms on D have their results; no path passes the rule of 5A
- What: difference from experiment, ejm_49 and 4k (kcal/mol, three repeats): default -2.71, -4.50; D -2.56, -3.51;
  D with relocation moves -3.86, -5.64; with grand canonical moves -5.07, -5.98; with OPC +0.28, -6.34; with OPC and
  relocation moves -1.37, -6.54. Nothing added to D is nearer to experiment on both compounds. Reverse minus normal
  start: default +2.36, +1.53; A +2.19, +3.23; D +2.41, +0.65, with a larger spread of D on ejm_49 (1.00 against
  0.31): no path passes the issue's rule on both. The issue stops there; the owner decides whether to go on.
- Verified: read from the summaries; no fault of the plugin and no coordinates that were not finite in these arms; a
  grand canonical arm from the control's files is refused by the run (its pre-equilibration holds other waters).
- Refs: the plan's record "2026-12-14"; PR #36; `runs/issue34/ledger/water-*-5a.md`.

### 2026-12-13 — [amendment] Issue #34: the receptor cycle is dropped (the owner's decision)
- What: no further calculation with `receptor_reorganization.mode: confine_release` (stage 4): W90 of ejm_49 was
  stopped without a result; W80 of 4k, the combination with a path and the 2x2 on the development sets are not run.
  The setting stays, off by default. Left to run: the water arms on D; 5A compares the default, A, D and them.
- Why: the owner, 2026-12-13, on the result of 4k: -16.05 (sd 1.04) against -16.04 (0.85) of the default (confined
  -16.68, correction +0.63).
- Refs: the plan's record "2026-12-13(夜): 受容体サイクルの打ち切り"; PR #36.

### 2026-12-13 — [amendment] Issue #34: LDDM is dropped (the owner's decision)
- What: no further calculation with `restraints.type: lddm`, neither between group centres (stage 3B) nor in the
  coordinates of the paper (stage 3A): Lsyn from the decoupled end of ejm_49 was stopped without a result; the arms in
  the coordinates of the paper, Lseq and Lfixed are not run. Both settings and their tests stay in the branch, off by
  default. 5A compares the default, A and D.
- Why: the owner, 2026-12-13. What the pilot gave for Lsyn: ejm_49 -9.81 (sd 1.84) against -10.46 (0.31) of the
  default, 4k -16.12 (0.98) against -16.04 (0.85), reverse minus normal +2.91 on 4k against +1.53; on ejm_49 it met
  coordinates that were not finite on stock OpenMM too (cause not found).
- Refs: the plan's record "2026-12-13(夜)"; PR #36.

### 2026-12-13 — [progress] Issue #34, pilot: 23 of 25 calculations have a result; water arms on D ordered by the owner
- What: 4k (experiment -11.54, kcal/mol, three repeats): D -15.05 (sd 1.07) against the recorded default -16.04
  (0.85); D from the decoupled end is +0.65 (se 0.74) above its normal start (default +1.53, A +3.23, Lsyn +2.91); A
  -17.40, B -16.16, C -17.20, Lsyn -16.12, W90 -16.05. ejm_49 (-7.75): D -10.31 (1.00) against -10.46 (0.31), reverse
  minus normal +2.41 (0.71) against +2.36 (1.44) of the default; Lsyn -9.81 (1.84), on stock OpenMM after faults of
  the plugin. Left of the pilot: Lsyn from the decoupled end and W90 of ejm_49. Nothing is chosen yet (5A follows).
- Why (water arms): the owner's order of 2026-12-13: do relocation moves, OPC or both add to D, and relocation against
  grand canonical moves. The issue's own water comparison is not triggered (Current Status).
- Verified: read from the summaries (`spikes/m69_start_dependence.py`); unit suite on 69dcb2b: 1137 passed.
- Refs: the plan's record "2026-12-13(続き)"; PR #36; `runs/issue34/ledger/pilot-*-5a.md`, `pilot-*-exchange.txt`.

### 2026-12-13 — [amendment] ABFE: repeats whose complex legs made other grand canonical moves of water are not combined
- What: the result of a leg records the moves of water it was run with (`water_moves`: on or off, the excess chemical
  potential, the standard volume; read from the conditions of its samples by the function the relative calculation
  uses). `combine_ligand` compares the complex legs of the repeats; legs that differ give no binding free energy, and
  a run is refused before it samples a repeat under other moves than a finished one. Earlier results: no counts of
  moves means no moves; counts without a record are read from the samples, or named as not compared.
- Why: issue #20 (repeats at two chemical potentials were averaged into one binding free energy); the owner's order of
  2026-12-13 to fix it with the water arms of issue #34. `sampling.gcmc` stays off by default for ABFE.
- Verified: the two new tests fail on the code before the fix; the whole unit suite 1139 passed (08e6970).
- Refs: issue #20; PR #36 (eb16d48, 08e6970); `src/cufep/workflow.py` (`water_moves_differences`); `docs/protocol.md`.

### 2026-12-13 — [progress] The scheduler gives a leg its share of the workers for a part it cannot give them back in
- What: a leg that starts its lambda windows, or the precalculation of adaptive lambda scheduling, keeps its workers
  until that part ends. It is now held to the slots of all GPUs divided by the running legs; before, the legs that
  asked first took every free slot and the complex legs that asked a moment later had one worker each for the whole
  part while GPUs stood idle. What a leg computes does not change.
- Why: found while the pilot of issue #34 ran (the plan's record of 2026-12-12 named it as an open point).
- Verified: unit test of six legs asking one after another (ten workers each, one each before); three complex legs of
  4k were given ten workers each in a run. The whole unit suite on 69dcb2b: running.
- Refs: PR #36 (69dcb2b); `src/cufep/scheduler.py` (`pinned_share`).

### 2026-12-12 — [amendment] LDDM in the coordinates of its paper is a force of stock OpenMM (`restraints.coordinates`)
- What: corrects the entry "A restraint between groups fitted to the complex" below, which said OpenMM has no force
  for the Euler angles of an optimal rotation. Ten `OrientationRestraintForce` per group against turned reference
  positions give the products of the quaternion components; with three `CustomCentroidBondForce` in one
  `CustomCVForce` they are the six coordinates of the paper and of its reference program (distance, polar angle,
  azimuth, three Euler angles). `restraints.coordinates: group_centres | spherical_euler`, default `group_centres`.
- Why: issue #34, stage 3A. What differs from the reference program is said in `docs/configuration.md`.
- Verified: unit tests on Reference and CPU (finite differences, invariances, the measure of the release, NVE);
  GPU tests on 14e50be 124 passed, 2 skipped (the force on both backends). Not verified: a calculation with it.
- Refs: PR #36 (dcc0f27, f8414ba, 14e50be); `src/cufep/alchemy/lddm.py`; `tests/unit/test_lddm_original.py`.

### 2026-12-12 — [design] Issue #34, what stages 1 to 4 still asked for: state IDs, the decoupled end, records, a start from a well
- What: every state has a persistent ID and its progress `t` (`schedule.yaml`, the samples; the parent of a boosted
  replica by ID); `path.json` holds every softened term, the end coefficients and the atom maps, and the legs of a
  ligand are combined only if they agree and every leg result is in kJ/mol; torsions are joined across periodic
  images by one function; a leg that records what replicas sample also stores the cell, the worker and the state
  after the exchange; a leg with `restraints.type: lddm` records its six coordinates in every window
  (`restraint_drift`); `lambda_schedule.start_well` (default null) starts the complex leg from one well of a torsion.
- Why: issue #34 (items 1.4, 1.5, 2.2, 2.3, 3B.4, 4.3 and the control from the other bound conformation).
- Verified: ae12006: unit 1108 passed, GPU 122 passed and 2 skipped, a short pass of the kit of the issue (seven
  arms) to the end. `start_well` has not run in a calculation.
- Refs: PR #36 (e68e1e7..ae12006); `docs/protocol.md`, `docs/configuration.md`.

### 2026-12-12 — [amendment] The plan of issue #34 is the rewritten issue itself
- What: the verification of the entry "Plan for issue #34" below (three stages of the plan's own, a gate by reverse
  starts on two compounds) is replaced by the issue as the owner rewrote it: stages 1 to 5 with its arms, repeats,
  budgets, criteria and kit; stage 3 is split into 3A (LDDM in the coordinates of the paper) and 3B (the centres of
  groups, in the branch); a machine-readable ledger and six completion conditions.
- Why: the owner's order of 2026-12-12 (the issue is the specification; nothing is added to it). The arms of ejm_49
  run before do not match the kit (budget rule, start of the windows, image) and are kept as history.
- Refs: issue #34 (body of 2026-12-12 13:49 UTC); `docs/plans/2026-12-12-abfe-paths-and-receptor-cycle.md` (the
  section of the revision and the record); PR #36.

### 2026-12-12 — [design] A restraint between groups fitted to the complex (`restraints.type: lddm`) and the receptor cycle (`receptor_reorganization`)
- What: `restraints.type: lddm`: Boresch's six coordinates between the centres of three groups of receptor atoms and
  three of ligand atoms, each spring fitted to the unrestrained MD of the complex (`force_constants: fitted`).
  `receptor_reorganization.mode: confine_release`: a flat-bottomed restraint on the residues at the ligand in every
  window of the complex leg, two legs per repeat that switch it on with and without the ligand (protocol `confine`),
  and `dg_bind = dg_bind_confined + c_apo - c_holo`. Defaults unchanged; a run without them records nothing of them.
- Why: issue #34, works 3 and 4. cuFEP's own (the group coordinates, the order of the groups, the region of the
  receptor and its numbers, the period of symmetric side-chain angles) is said in `docs/configuration.md`.
- Verified: unit tests; GPU tests on both backends (state energies, the force of collective variables on the plugin).
  Smoke runs of both (one repeat, short) ran to a binding free energy on the plugin; no accuracy result.
- Refs: PR #36 (e26ab7d, d08b790, 8266aef, 30789a2, 7862be2); `src/cufep/alchemy/lddm.py`, `receptor_restraint.py`, `src/cufep/receptor_cycle.py`.

### 2026-12-12 — [design] Paths of a leg: the restraint in two parts, softened torsions, windows from the reference table
- What: `alchemy.restraint_schedule` (`staged`: the 64 rows of the bound leg of Table S1 of Wu et al. 2025;
  `synchronous`: the restraint with the progress of the leg), `alchemy.torsion_softening: rotatable` (the proper
  torsions about the rotatable bonds of the ligand times 1 - t in both legs; 67 bonds in the TYK2 ligands, 37 in the
  A2A ligands), `lambda_schedule.mode: reference_table`. A state is still a lambda of a stage; the path maps it to
  the coefficients. The legs of a ligand must agree in `torsion_softening` (a condition of the cycle). Defaults unchanged.
- Why: issue #34, work 1; cuFEP's own where the table is silent is said in `docs/configuration.md`.
- Verified: unit tests (Reference): equal coefficients give the energy and forces of the one restraint force; the
  evaluator equals setting each state; the default path writes the force, states and schedules of before. No GPU run yet.
- Refs: PR #36; `docs/configuration.md` ("Paths", basis rows); `src/cufep/alchemy/paths.py`, `torsions.py`.

### 2026-12-12 — [design] Plan for issue #34: restraint paths, softened torsions, LDDM, receptor reorganization, and how each is judged
- What: the plan is approved: four settings (defaults unchanged) and an analysis of exchanged replicas. Verification in
  three stages, a later one only for what passes the one before: A, ejm_49 and 4k, each arm against a control of the
  same image (difference from a start at the decoupled end, spread between repeats, the published checks; the error to
  experiment is shown and not used there); B, both sets, paired with a control; C, unseen targets in a manifest the
  owner approves. What is adopted is the owner's decision.
- Why: the owner's request of 2026-12-12: a verification that lets each mechanism be adopted or not, with no more
  calculation than that needs. Two compounds cannot tell a shift from a gain (item 2 of issue #26 looked better on two
  compounds and was worse on the TYK2 set).
- Refs: `docs/plans/2026-12-12-abfe-paths-and-receptor-cycle.md`, issue #34, PR #36.

### 2026-12-10 — [progress] The latest full runs recorded; the accuracy of ABFE and RBFE on the GitHub Wiki
- What: `benchmarks/results/` holds the latest full runs with the present defaults (ABFE 8465a80, three calculations
  per ligand; RBFE TYK2 172ef9f, A2A 773cb0f); wiki pages `Accuracy` (overview), `Accuracy-ABFE`, `Accuracy-RBFE`,
  English and Japanese, tables put in by `spikes/wiki_tables.py`, published on the GitHub Wiki; README pair and
  documents brought up to date (`docs/rbfe.md` shows `sampling.repeats: 1`). RMSE after centring, Kendall tau: TYK2
  ABFE 0.88, 0.43, RBFE 0.59, 0.68 (FEP+ 0.47, 0.81; OpenFE 0.59, 0.68); A2A ABFE 1.73, 0.37, RBFE 1.58, 0.62 (FEP+ 1.08, 0.59).
- Why: the owner's order of 2026-12-10: the latest accuracy of both protocols on both sets, with figures, in the wiki.
- Verified: each record's configuration is the one 773cb0f writes for its set; 773cb0f remakes the ABFE reports and the
  RBFE tables of the runs; an independent review of every number of the pages (five findings, fixed); unit 990 passed.
- Refs: PR #32, `benchmarks/results/README.md`, `docs/wiki/`.

### 2026-12-09 — [design] Benchmark files: absolute inputs, the same command continues, the report names the settings
- What: every input path in the files of a set is absolute (a relative `CUFEP_DATA`, a relative path of a settings
  file read against that file; one rule, `cufep.config.schema.absolute_input_paths`, also in both loaders); the same
  `cufep benchmark run` again continues a set, other settings are refused with what differs; the RBFE report gives
  the settings put on top of the example and the ligand force field (the recorded reports differ in that line only).
- Why: the review of cd337cf (four P2, one P3 in `spikes/m59`: logs across midnight).
- Verified: each new test fails on cd337cf; the affected test files 241 passed.
- Refs: PR #31; README (benchmarks), `docs/rbfe.md`.

### 2026-12-09 — [amendment] PR #31 without GAFF: the benchmark run method and the GPU fix only
- What: the GAFF code is removed from the pull request (`forcefield.ligand: gaff-...`, the refusal of an unknown ligand
  force field, the AmberTools 26.0 environment, their tests and `spikes/m58`); the entries "The ligand can have GAFF"
  (2026-12-07), "GAFF2 2.30 for the ligand" and its amendment (2026-12-08) describe code that is not in main.
- Why: the owner's word of 2026-12-09 after RBFE TYK2: GAFF2 2.30 gave centred dG RMSE 0.76 against 0.59 of the control
  (edge RMSE 0.71 / 0.69, Kendall tau 0.60 / 0.68; 22 edges, image 172ef9f), and is not run further.
- Refs: plan `docs/plans/2026-12-07-gaff-ligand-benchmarks.md` (record of 2026-12-09), PR #31.

### 2026-12-08 — [amendment] GAFF2 2.30 with the programs of AmberTools 26.0 (corrects the entry below)
- What: `gaff-2.2.30` now runs antechamber and parmchk2 of AmberTools 26.0, installed as a conda environment of its own
  (`/opt/conda/envs/ambertools26`, also in CI), with its gaff2.dat; `scripts/install_gaff2_dat.py` is removed. Charges,
  OpenMM 8.4 and the cuPotential plugin are unchanged.
- Why: the independent review of e7fc6e3: given the same 2.30 file, the parmchk2 of AmberTools 24.8 matches some
  impropers to the general term X-X-cc-X (10.5 kcal/mol where 26.0 gives 1.1, e.g. c-ca-ca-ca); frcmod differed for all
  17 A2A ligands (TYK2 none). The entry "GAFF2 2.30 for the ligand" below described the 24.8 route.
- Verified: the System equals the one AmberTools 26.0 itself makes (its antechamber, parmchk2, tleap), and c-ca-ca-ca has
  1.1 kcal/mol (`tests/unit/test_forcefield.py`); the GPU tests and the runs are not run yet.
- Refs: plan `docs/plans/2026-12-07-gaff-ligand-benchmarks.md` (record of 2026-12-08), PR #31.

### 2026-12-08 — [design] GAFF2 2.30 for the ligand (`forcefield.ligand: gaff-2.2.30`)
- What: `gaff-2.2.30` builds the ligand with GAFF2 2.30 (October 2025): openmmforcefields' GAFF generator, with the
  gaff2.dat of AmberTools 26.0 given to parmchk2 (`cufep.prep.forcefield.gaff_generator`); the image and CI take the file
  from the conda-forge package, its sha256 pinned (`scripts/install_gaff2_dat.py`). Default unchanged.
- Why: the owner's question of 2026-12-08, whether the newest ligand force fields (GAFF2 2.30, OpenFF 2.3.0) are more
  accurate than the present default. AmberTools 26.0 cannot join the environment: its openmmforcefields needs OpenMM
  >= 8.5.1, the cuPotential package 0.3.5 is built for 8.4; antechamber's data of 24.8 and 26.0 are the same files.
- Verified: the System of a ligand equals, term by term, the one tleap makes from the same file (`tests/unit/test_forcefield.py`);
  the GPU tests and the runs are not run yet.
- Refs: plan `docs/plans/2026-12-07-gaff-ligand-benchmarks.md` (record of 2026-12-08), PR #31, `docs/configuration.md` (`forcefield.ligand`).

### 2026-12-08 — [design] A benchmark set prepares the next compound while one runs (review of 4b40bcb)
- What: `cufep benchmark run` holds the lock of the set's directory from the checks to the report, checks every
  compound (RBFE: the whole network) before anything is written, writes the set's records itself, and runs the
  compounds in order on the GPUs, each as its run alone (`_run(..., part_of_set=...)`); one CPU worker prepares the
  next meanwhile (in water completely; in a bilayer its charges, the bilayer at its turn: the relaxation in
  `addMembrane` stays on the GPU, the owner's choice). Files absolute, published whole, of one set (repeats,
  directory, compound, tier). The set's `timing.json` covers the whole set.
- Why: the owner's order (2026-12-08) to follow the review of 4b40bcb.
- Refs: `src/cufep/benchmarks/configs.py`; tests in `tests/unit/test_benchmarks.py` (the order by events).

### 2026-12-08 — [design] A benchmark is a configuration file per compound, run one after another
- What: `cufep benchmark configs` writes a configuration file for every compound of a set (a ligand; RBFE: an edge,
  its two ligands) into `<dir>/configs`, the set's example settings with `--settings FILE` on top; `cufep benchmark
  run` runs them in order, each as a run of that compound alone, then puts the set's results together. Before, a set
  was one run that prepared every compound before any leg ran (GPUs idle 10 to 37 min per run).
- Why: the owner's order of 2026-12-08 (a compound runs in a set as it runs alone; a benchmark is configuration files).
- Refs: `src/cufep/benchmarks/configs.py`, README "Benchmarks", `docs/rbfe.md`; `spikes/m61` (the set put together
  from the compounds gives the summary of a whole-set run: TYK2 ABFE 16 ligands, TYK2 RBFE 22 edges, the same).

### 2026-12-08 — [progress] Water moves on the GPU leave no CUDA context on GPU 0
- What: the CuPy stand-in of the water moves makes its device current and leaves it so; before, every worker of an RBFE
  complex leg (grand canonical moves) left a context on GPU 0, which reached the NVIDIA MPS limit of 60 contexts per
  device on eight GPUs (10 legs of the RBFE TYK2 run with GAFF failed to start; one leg on 2026-11-30 with six GPUs).
- Why: found in the MPS log of the run (GPU 0 at 60, the others at 11 to 16); a GPU test fails before the fix.
- Refs: plan `docs/plans/2026-12-07-gaff-ligand-benchmarks.md` (record of 2026-12-08), commit ae49535, `spikes/m59`, `spikes/m60`.

### 2026-12-07 — [design] The ligand can have GAFF (`forcefield.ligand: gaff-2.11`)
- What: a `forcefield.ligand` that begins with `gaff-` builds the ligand with openmmforcefields' `GAFFTemplateGenerator`
  (antechamber, parmchk2) and the AM1-BCC charges cuFEP computed; other names stay SMIRNOFF; a name that is neither is
  refused when the configuration is read (before, it stopped the preparation). Default unchanged (openff-2.2.1).
- Why: the owner's request of 2026-12-07, the benchmarks measured again with GAFF 2.11 for the ligand.
- Refs: plan `docs/plans/2026-12-07-gaff-ligand-benchmarks.md`, PR #31, `docs/configuration.md` (`forcefield.ligand`).

### 2026-12-05 — [design] Three calculations per ligand by default (`sampling.repeats: 3`)
- What: the default of `sampling.repeats` of the absolute calculation is 3 (was 1); a compound's binding free
  energy is the mean of its repeats and its uncertainty their standard deviation. Examples and benchmark sets run
  three (the smoke tier one); a relative calculation keeps one per edge.
- Why: the owner's decision after both full sets with three calculations of 5 ns (OpenFE's default is 3; the Felis
  paper averages three). RMSE after the mean error, mean of three against one alone: TYK2 0.88 against 1.00-1.43,
  A2A 1.73 against 1.65-2.12.
- Refs: `docs/configuration.md` (`sampling.repeats`), `docs/protocol.md`, `.claude/rules/fep-invariants.md`, the plan.

### 2026-12-04 — [progress] A2A full set, three calculations of 5 ns per ligand (the owner's order)
- What: image 8465a80 (main), GPUs 0-7, no failed leg: mean of three, by the definitions of the Felis paper, R^2 0.27,
  Kendall tau 0.37, offset 3.94, RMSE after offset 1.73, correct order ratio 0.94 (Felis 5 ns x 3: 0.55, 0.65, 2.74,
  1.16, 1.00; FEP+ 0.50, 0.59, 0.16, 1.08, 1.00); 4m NOT RELIABLE (overlap 0.019 in one complex leg), without it 0.37,
  0.47, 3.72, 1.55; 16 of 17 compounds 2.3 to 7.4 below experiment in the mean, 4a +0.21; no round trip in any of the
  51 complex legs. The records of `benchmarks/results/` are unchanged (one calculation per compound).
- Why: the owner's order of 2026-12-03. Both sets are run.
- Refs: the plan's record of 2026-12-04; `runs/bench3_a2a_full_8465a80`.

### 2026-12-03 — [progress] TYK2 full set, three calculations of 5 ns per ligand (the owner's order)
- What: image 8465a80 (main), GPUs 0-7, no failed leg: mean of three, by the definitions of the Felis paper, R^2 0.55,
  Kendall tau 0.43, offset 1.04, RMSE after offset 0.88, correct order ratio 0.94 (Felis 5 ns x 3: 0.69, 0.68, 0.04,
  0.82, 0.97; FEP+ 0.86, 0.81, 0.00, 0.47, 1.00; OpenFE 0.80, 0.68, 0.00, 0.59, 1.00); one calculation alone 1.00 to
  1.43 after offset; SD of three, median 0.83; 47 of 48 complex legs without a round trip. A2A runs.
- Why: the owner's order of 2026-12-03 (three calculations, as the Felis paper averages; a benchmark otherwise runs one).
- Refs: the plan's record of 2026-12-03; `spikes/m57_benchmark_repeats.py`; `runs/bench3_tyk2_full_8465a80`.

### 2026-12-02 — [progress] ABFE accuracy: 10 ns of complex production (D) moves away from experiment
- What: complex legs only, made from the files of the control of A (image f5ea0f0), three repeats: ejm_49 -8.94
  (SD 0.24) -> -10.24 (0.89), 4k -13.26 (0.61) -> -15.13 (1.47) (experiment -7.75, -11.54); the complex leg larger in
  5 of 6 repeats (+0.43 to +3.02), the restrain stage larger in all 6; windows below 50 independent samples in every
  10 ns leg of 4k (window 0: 7 in repeat 1).
- Why: measurement D of the owner's order of 2026-12-01 (not a candidate: twice the MD). B to D are all run.
- Refs: the plan's record of 2026-12-02; `runs/abfe_acc_d_{ejm_49,4k}_f5ea0f0_longer`.

### 2026-12-02 — [progress] ABFE accuracy: crystal waters near the ligand (C) on ejm_49 and 4k: not a candidate
- What: the input protein with the crystal waters of 4GIH / 5OLZ within 5 A of the ligand (4 and 12), image f5ea0f0,
  three repeats from the start: ejm_49 -8.94 (SD 0.24) -> -9.36 (1.13), 4k -13.26 (0.61) -> -16.74 (1.26)
  (experiment -7.75, -11.54); the complex leg of 4k larger by 2.4 to 4.6 in every repeat.
- Why: hypothesis C of the owner's order of 2026-12-01; not a default candidate. D (10 ns) runs.
- Refs: the plan's record of 2026-12-02; `spikes/m56_crystal_waters.py`; `runs/abfe_acc_c_{ejm_49,4k}_f5ea0f0_*`.

### 2026-12-02 — [progress] ABFE accuracy: the representative frame (A) on ejm_49 and 4k: not a candidate
- What: image f5ea0f0, three repeats: ejm_49 -8.94 (SD 0.24) -> -8.99 (0.71), 4k -13.26 (0.61) -> -15.08 (0.02)
  (experiment -7.75, -11.54); the solvent leg moved by 0.2 or less, the complex leg of 4k by +1.5 to +2.5.
- Why: hypothesis A of the owner's order of 2026-12-01; not a default candidate. C (crystal waters near the ligand,
  `spikes/m56_crystal_waters.py`) and D (10 ns of production, a measurement) run next on the same image.
- Refs: the plan's record of 2026-12-02; `runs/abfe_acc_a_{ejm_49,4k}_f5ea0f0_*`.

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

### 2026-12-01 — [progress] ABFE accuracy: windows placed by thermodynamic length, their number fixed (item 3)
- What: `lambda_schedule.mode: thermodynamic_length` (the default stays `adaptive`): the windows of
  `lambda_schedule.windows`, as many per stage, at equal steps of the thermodynamic length of the stage, by the rule
  of A3FE as its source has it (root variance of the gradient, trapezoidal integral, equally spaced values of it
  mapped back by linear interpolation, three decimals). A first placement at the given values measures it with half
  the MD of a window of a precalculation; every window runs the other half at its new value. No window is added.
- Why: the plan (the control of issue #26 with the number of windows fixed). It is not the method of PR #16, which
  added windows. cuFEP's own parts (finite difference at the candidates, all samples, the two placements) are named
  in `docs/configuration.md`.
- Refs: the commit of this entry; `src/cufep/alchemy/thermodynamic_length.py`; `docs/protocol.md` ("Windows placed
  by thermodynamic length"). Unit tests of the files touched passed. Not run on a GPU

### 2026-12-01 — [progress] ABFE accuracy: a record of the binding site in every lambda window (item 2' of the plan)
- What: `sampling.record_every_window` (off): every replica of the complex leg records, by the lambda window it is
  simulated in and in every iteration, the waters within 0.35 nm of the ligand, the heavy atoms of the pocket
  within 0.20 nm of it, and the C-alpha distances and chi1 angles of the pocket (residues within 0.8 nm in the
  prepared structure); the samples hold them (`site`), `site_record.json` names the columns. Not solute frames of
  every window, as the plan said: the numbers are made in the worker, which keeps the samples small.
- Why: the plan (the measurement of item 2: the production stores the coupled window alone). Numbers without a
  verdict; the three distances are cuFEP's own; not a condition of the samples; not in a relative calculation.
- Refs: the commit of this entry; `src/cufep/sampling/site.py`; `docs/configuration.md`. Unit tests of the files
  touched passed (a complex leg end to end on the CPU platform among them). Not run on a GPU

### 2026-12-01 — [progress] ABFE accuracy: windows started from the decoupled end (item 2 of the plan, issue #26)
- What: `lambda_schedule.decoupled_end_start` (off): of given windows of the complex leg that start as a
  precalculation starts them, those with the electrostatics off and `lambda_sterics` at most `sterics_at_most`
  (0.25) start from MD in the last window and a walk back from its end; `end_md_ps: pooled` is the
  `adaptive.equilibration_ps` those windows give up (the MD of the leg changes by the walk back alone), a number is
  that much. Refused where it would be on and do nothing. The record of every window (2') is not implemented.
- Why: the plan. All of it is cuFEP's own (`docs/configuration.md`). In the stored 50 ns at the decoupled end of
  ejm_49 nothing moves systematically in the first 3.5 ns: the budget is the owner's to confirm before a run.
- Refs: the commit of this entry; `docs/configuration.md`, `docs/protocol.md` ("Fixed windows"). Unit tests of the
  files touched: 88 passed. Not run on a GPU

### 2026-11-30 — [progress] ABFE accuracy: the two settings of the start (items 0 and 1 of the plan, issue #26)
- What: `lambda_schedule.start_configurations: walk | precalculation`: given windows of an absolute leg can start as
  the first iteration of adaptive lambda scheduling starts its windows (the start and its record are those of the
  engine, shared with the relative leg). `lambda_schedule.start_from: pre_equilibration | restraint_md`: the windows
  of the complex leg can start from the last configuration of MD 0 for the restraint, which every trajectory file
  holds from now on (the whole system, velocities, cell); the choice of the restraint and the System are unchanged;
  refused with another selection, `membrane.complex_leg: water`, `sampling.gcmc` and a trajectory file without it.
- Why: the plan. Both defaults are what a leg did before; the verification of item 1 compares the two starts.
- Refs: e70dcc5 and the commit of this entry; `docs/configuration.md`, `docs/protocol.md` ("Fixed windows", "Steps
  of one leg"). Unit tests of the files touched passed; whole suite, GPU tests, runs: not run yet

### 2026-11-30 — [design] ABFE accuracy (issue #26): the plan
- What: plan `docs/plans/2026-11-30-abfe-accuracy.md`, approved by the owner. Every item of the issue becomes a
  setting whose default is the present behaviour: given windows of an absolute leg started as a precalculation starts
  them; the windows of the complex leg started from the last configuration of trajectory 0 of the MD for the
  restraint (the whole system, stored from now on); the decoupled-side windows started from MD at the decoupled end
  within the MD of the precalculation, with a record of every window; a fixed number of windows placed by
  thermodynamic length. Atom groups vanished in turn: only under a condition, as a plan of its own. No new run for
  annihilated electrostatics and the water moves (measured) or for stronger restraints (no source).
- Why: issue #26. The complex leg does not use the system the MD for the restraint relaxed, and the decoupled-side
  windows depend on where they start (ejm_49: 5.65 kcal/mol, plan of 2026-11-22). Nothing implemented or run yet.
- Refs: issue #26; the plan (the owner's answers on ligands, repeats, GPUs and the held-out target)

### 2026-11-30 — [amendment] RBFE: the owner's fourth review (6241d2b), two findings fixed; the branch is in main
- What: P2: a leg interrupted after `--reschedule` had set its windows aside could not be run again (nothing was
  handed to a new start, and the check read the leg directory alone while the records were in `previous_<n>/`). P2:
  the run read the windows of every leg when it made its jobs, after it had replaced the configuration of the
  directory, so damaged windows stopped it. One read-only rule now (`check_equil_terms`), before a run and before a
  leg sets anything aside: the records are those of the leg directory and of every archive that holds an identical
  copy of the pre-equilibration; none, or records that disagree: refused. Nothing is handed to the leg, which
  corrects the entry below ("the run hands each leg what its records tell"). A fifth review found nothing further.
- Why: the review. This record was left out when the branch went into main (8465a80; PR #28 shows closed).
- Refs: a4b5f4d (CI `unit` and `harness` passed, GPU 87 passed); `docs/rbfe.md`; the plan's record of 2026-11-30

### 2026-11-30 — [amendment] RBFE: the owner's third review (a24f0ad), three findings fixed (issue #27)
- What: P2: how a pre-equilibration that does not name it treated the dummies is told by the records of its own
  leg alone (the entry below also took the configuration kept in the directory: edge A stopped with separated
  terms, `--edge B` with `all`, A again with `all` was taken by B's configuration; that evidence is removed). P2:
  the run hands each leg what its records tell when it begins, so a leg started anew with `--reschedule` is not
  refused after it has set its windows aside. P2: the rule recorded with the samples of a leg that makes flips
  names the move (in the coordinates of the Context), and samples of the move as it was are not continued.
- Why: the review; only its three findings were changed (the owner's instruction). Nothing for the impropers.
- Refs: 5ca2e8f, 1dc9aef; the plan's record of 2026-11-30 (table)

### 2026-11-30 — [amendment] RBFE: the owner's second review (72015ff), four findings fixed (issue #27)
- What: P2: a pre-equilibration names the treatment of the dummies, every term kept too; a file of a version that
  did not is told from the lambda windows or samples of its leg, else from the configuration the directory held
  before the run, or it is not used (one made with separated terms by f3559f6 was taken by a run with `all`). P2:
  the turns of a flip are made in the coordinates of the Context as they are (by nearest images a constrained C-H
  was split across the cell, 0.10 -> 2.90 nm, and accepted); the check of the first review is gone with its cause.
  P2: the MD of a window is held to the barostat only in a leg that has one. P3: an edge without dummies differs
  from no other in the terms of dummies.
- Why: the review. Also corrects the entry below: the hot region holds atoms named only by impropers in two senses
  on 13 of the 21 A2A edges, not 15 (15 differ from what the runs heated). No change for the impropers.
- Refs: 7c215ea, dbee01d, 275fc8a, b5f8471; the plan's record of 2026-11-30 (table)

### 2026-11-30 — [amendment] RBFE: the change of 465c681 taken back (corrects the entry below)
- What: the entry below says that the rule of the perturbed region now takes a torsion for one term in every order
  of its atoms that leaves its energy (`same_torsion`). That change is reverted: code, tests and `docs/rbfe.md` are
  those of 3a996e5 (the ten findings of the review fixed). What `spikes/m51` found stands and is open: on 15 of the
  21 A2A edges the hot region holds atoms named only by impropers listed in two senses (4a~4o: 24 hot atoms of 33,
  10 without them). The script is kept, with the comparison of the rule as it is.
- Why: the owner asked for the investigation, not for a change ("修正までは要求していない"): the change waits for
  the owner's review.
- Refs: the plan's record of 2026-11-30 (table of the three counts per edge); `spikes/m51_why_core_atoms_are_hot.py`

### 2026-11-30 — [amendment] RBFE: the perturbed region and impropers listed in two senses (issue #27)
- What: after the review (the entry below), `spikes/m51` gave every hot core atom the part of the rule that names it:
  on A2A 4a~4o 14 of 21 were named only by impropers of the rings that the two ligands list in the two senses, six
  different quadruples of one energy (2e-11 kJ/mol apart on 201 configurations). The rule now takes a torsion for
  one term in every order of its atoms in which it is the same function (`same_torsion`). 15 of the 21 A2A edges
  have 1 to 16 hot atoms fewer than the runs of 2026-11-29/30 heated; no TYK2 edge differs. Replies written on
  the ten review threads.
- Why: the owner's order to look into the large hot regions of A2A; the same class as finding 3 of the review. The
  A2A numbers with `perturbed` estimate what they did; their round trips are of the larger regions, and A2A with the
  region as it is now is not run. The benchmark records are not made again (the owner).
- Refs: 465c681; `spikes/m51_why_core_atoms_are_hot.py`; the plan's record of 2026-11-30 (table); `docs/rbfe.md`

### 2026-11-30 — [amendment] RBFE: the owner's review of f3559f6, ten findings fixed (issue #27)
- What: P1: the two legs of an edge are subtracted only if their samples treated the bonded terms of the dummies
  alike (the result of a leg records it; mixed legs gave a ddG, 2.5 kcal/mol in the reproduction); repeats and edges
  that differ give no ddG / no network. P2: the record of a pre-equilibration names separated terms; for the
  perturbed region a torsion is the same term either way round (11 A2A edges: 1 to 3 hot atoms fewer); a flip that
  the same move does not bring back is not made; given windows started as a precalculation are held to the barostat.
  P3: the start MD of given windows is counted as integrated. Three scripts of the comparisons corrected (`m47`
  rerun: no number without a standard error differs; the comparison of the entry of the rework stands).
- Why: the review. The runs of 2026-11-29/30 were made before it: what they estimate is unchanged (REST2 does not
  scale the ends), and this head cannot continue them. The Systems of the records of 957a9cf are built as before.
- Refs: 7766f85, e1ce861, 6bef288, 0db5eb2, 63a5a3f, 7f946b0, 17ba3a0; the plan's record of 2026-11-30 (table)

### 2026-11-30 — [design] RBFE default: separated bonded terms of dummies (issue #27)
- What: of a relative run, `alchemy.dummy_bonded_terms` `all` -> `separated` (the terms of Fleck, Wieder and Boresch
  2021; the dihedral that anchors a dummy of a dual or triple junction counted from an atom on its bridge, cuFEP's
  own). `all` (every term kept, as OpenFE's hybrid topology) can be asked for and is what the samples made before
  record; a directory made with it is refused with a YAML that does not name it.
- Why: the owner's decision of 2026-11-30 on the report of both sets (the entry below): with `separated` the ends are
  the physical ligands (distributions of ejm_55~ejm_54), the six TYK2 edges with a triple junction read 0.59 kcal/mol
  for 0.91 against experiment, the other edges and the sampling are as with `all`.
- Refs: `docs/rbfe.md` ("Hybrid topology", "Basis of the recommended values"); `src/cufep/rbfe/config.py`; the plan

### 2026-11-30 — [progress] RBFE: both sets with the reworked `separated` (issue #27)
- What: TYK2 22 edges and A2A 21 edges, image 4eaee31, one calculation per edge, the configuration of the controls
  (the sets run again on 2026-11-29 with `all`: REST2 region perturbed, flip moves, A2A complex 4.825 ns) plus
  `alchemy.dummy_bonded_terms: separated`. RMSE against experiment (kcal/mol): TYK2 0.78 (control) and 0.74, A2A 1.52
  and 1.47. Edges with a triple junction (TYK2, 6): 0.91 and 0.59; with dual junctions: 0.73 and 0.79 (TYK2, 12), 1.68
  and 1.61 (A2A, 16), the two differing by 0.35 and 0.22 RMS. Round trips (medians 58 and 53, 123 and 130), overlap
  and windows as the controls; no edge NOT RELIABLE. One TYK2 leg failed to start a worker on a GPU
  (`cudaErrorDevicesUnavailable`) and was run again by the same command; the cause is not established.
- Why: the owner's word of 2026-11-30. An effect is seen where the source reports errors (triple junctions); elsewhere
  the difference is of the size of the spread of one calculation. The default stays `all`; the owner decides.
- Refs: the plan's record of 2026-11-30 (tables of every edge); `runs/rbfe_acc_full_{tyk2,a2a}_separated_4eaee31`

### 2026-11-30 — [progress] RBFE: the reworked `separated` on the six TYK2 edges with a triple junction (issue #27)
- What: ejm_31~ejm_42, ejm_42~ejm_54, ejm_43~ejm_42, jmc_27~ejm_46, jmc_30~ejm_46 (image 4eaee31, REST2 region
  perturbed, adaptive, two calculations each) and ejm_55~ejm_54 of the entry below; controls: `all` in the set run
  again (2151e81), one calculation each. Root mean square difference from experiment over the six (kcal/mol): control
  0.91, `separated` 0.57 (means of two); mean absolute 0.73 and 0.38. Four edges 0.3 to 0.6 nearer experiment, two
  unmoved. Two calculations of `separated` differ by 0.05 to 0.60 (0.29 RMS). 9 windows in every leg, lowest overlap
  0.09 to 0.16; two edges on stock OpenMM, as in the record. With the six replaced, the 22 edges read 0.69 for 0.78.
- Why: the owner's word of 2026-11-30. One control per edge: no more than the common direction of four edges is said.
  Not run: the 16 other TYK2 edges, the 21 A2A edges. The default stays `all`; the owner decides.
- Refs: the plan's record of 2026-11-30 (table); `runs/rbfe_acc_item3r_*_separated_4eaee31`

### 2026-11-30 — [progress] RBFE: the reworked `separated` on ejm_55~ejm_54, and four edges without the water moves
- What: `separated` with the new anchor (image 4eaee31, REST2 region perturbed, adaptive, two calculations): ddG
  -0.11 and -0.03 kcal/mol (control `all` +0.65 and -0.33; experiment -1.32), lowest overlap 0.12 to 0.15 and 49 to 79
  round trips as the control, no window added (the form before: -0.17 to +1.55, overlap 0.02 to 0.08); at both ends
  the physical atoms have the distribution of the ligand alone (`spikes/m47`). One edge. Cause checks (record
  settings, `sampling.gcmc.enabled: false`, two calculations): the large differences stay (ejm_55~ejm_54 unmoved,
  4d~4f 0.9 farther, 4a~4o undecided, on ejm_47~ejm_50 the complex leg of the record is the value that stands apart).
- Why: the owner's orders of 2026-11-29 (causes) and 2026-11-30 (rework). Unit 926 passed on 4eaee31; the GPU tests were still running when this was written.
- Refs: the plan's record of 2026-11-30 (tables); `runs/rbfe_acc_item3r_*_4eaee31`, `runs/rbfe_acc_cause_*_2151e81`

### 2026-11-30 — [amendment] RBFE: the dihedral that anchors a dummy is counted from an atom on its bridge (issue #27)
- What: `alchemy.dummy_bonded_terms: separated` (not the default), dual and triple junctions: the added dihedral
  (periodicity 1, 100 kcal/mol) is that of the dummy D, the bridge X and two core atoms on X (R, R') instead of the
  consecutive D-X-R-Q; a bridge whose core atoms lie on a line with it is left and named. The 43 recorded edges have
  the junctions they had, none left. `tests/unit/test_junctions.py`: 21 passed; the new test failed on the code before
  (a dummy turned by 40 degrees with the atoms of its bridge paid 97.89 kJ/mol). No edge is run with it yet.
- Why: the owner's order of 2026-11-30 to rework it. D-X-R-Q held the dummy across the bond X-R at every lambda but
  the last (four calculations of ejm_55~ejm_54: ddG -0.17 to +1.55, controls +0.48 to +0.72). Not the form shown to
  the owner (one force-field dihedral kept): the source removes the periodicity "to prevent flapping".
- Refs: `docs/rbfe.md` ("Hybrid topology"); `src/cufep/rbfe/junctions.py`; the plan's record of 2026-11-30

### 2026-11-30 — [design] RBFE defaults: REST2 on the atoms a transformation changes, terminal flip moves on (issue #27)
- What: of a relative run, `sampling.rest2.region` `pocket` -> `perturbed`, `sampling.terminal_flip.enabled` false ->
  true, `sampling.terminal_flip.opposite_substituent_stays` false -> true; production unchanged (5 ns). A directory
  made with the former defaults is refused with a YAML that does not name them (settings and checksum of the samples).
  The recorded benchmark results (957a9cf) are of the former defaults and say so; none is recorded with the new ones.
- Why: the owner's decision of 2026-11-30 on the report of both sets run again (the entry below): medians of the round
  trips of the complex leg 8 -> 58 and 38 -> 123, of the standard error of a ddG 0.28 -> 0.14 and 0.17 -> 0.11.
- Refs: `docs/rbfe.md` ("Sampling", "Basis of the recommended values"); `src/cufep/rbfe/config.py`; the plan's record

### 2026-11-29 — [progress] RBFE accuracy: both sets run again with the perturbed region of REST2 and the flip moves (issue #27)
- What: TYK2 22 edges and A2A 21 edges, one calculation per edge, image 2151e81, the prepared edges and charges of
  the records of 957a9cf, `sampling.rest2.region: perturbed`, `sampling.terminal_flip` with
  `opposite_substituent_stays`, A2A complex production 4.825 ns; no error, no recovery, no edge NOT RELIABLE. RMSE
  against experiment (kcal/mol): TYK2 0.89 (record) and 0.78 (OpenFE 0.61), A2A 1.66 and 1.52; on the edges of the
  published map TYK2 0.97 and 0.82 (FEP+ 0.58), A2A 2.16 and 2.09 (FEP+ 1.42). Median round trips of the complex
  leg 8 and 58, 38 and 123; median standard error of the ddG 0.28 and 0.14, 0.17 and 0.11. The largest differences
  stay (4o~4e -3.52, ejm_55~ejm_54 +1.85). `region: ligand` and REST2 off make as many round trips as `perturbed`.
- Why: the owner's order of 2026-11-29. One calculation per edge does not separate the change of the RMSE from the
  spread between calculations (0.1 to 0.6 on an edge). Defaults unchanged; the owner decides.
- Refs: `docs/plans/2026-11-28-rbfe-accuracy.md` (record, every edge), `runs/rbfe_acc_full_{tyk2,a2a}_2151e81`, PR #28

### 2026-11-29 — [progress] RBFE accuracy: the runs of items 2, 3 and 4 and where each change stands (issue #27)
- What: on TYK2 ejm_55~ejm_54, jmc_23~jmc_27 and ejm_50~ejm_48 the perturbed region of REST2 gives the complex leg
  15 to 82 round trips against 0 to 15 and a standard error of 0.07 to 0.20 against 0.18 to 0.58; the mean ddG
  moves by -0.14 to -0.20. Separated terms of dummies spread from -0.17 to +1.55 over four calculations of
  ejm_55~ejm_54 (controls +0.48 to +0.72). The second flip move brings the term of a symmetric ring into 4o~4e
  (+0.42); the A2A set with the moves: 1.56 against 1.66. Two edges that end in 4l, with the moves twice: the
  two calculations differ by 0.52 and 0.60.
- Why: the owner asked which mechanisms and defaults should go in; candidates are the REST2 region and the flip
  moves, separated terms in their present form are not, 11 windows are not.
- Refs: the plan's record (tables of every run); `runs/rbfe_acc_item34_*`, `runs/rbfe_acc_item4_*`, `runs/rbfe_acc_item2_*`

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

### 2026-11-28 — [progress] Relative benchmarks of TYK2 and A2A merged (PR #21)
- What: `cufep benchmark run|plan|report NAME --protocol rbfe` with the tables against experiment, FEP+ and OpenFE,
  grand canonical moves of water in the RBFE complex leg (on by default), the REST2 fix of core proper torsions,
  and the checks of kept results (`rbfe analyze --write`, the results a run combines). The eight reviews (33
  findings) were each reproduced first, fixed with a test, pushed and answered; merged on the owner's order.
- Verified: head of the code 957a9cf: unit 860 passed (local and CI), GPU 70 passed; both full sets run with its
  image (the two entries below); the tests that read the records after they were replaced (61 passed).
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record of the reviews and the runs); `docs/rbfe.md`

### 2026-11-28 — [progress] RBFE benchmark of A2A run again with the image of 957a9cf
- What: the full A2A set by relative calculations again (as TYK2, the entry below): 21/21 edges, dG RMSE after
  centring on the 17 compounds 1.51 [0.79, 1.98] kcal/mol (FEP+ 1.08), Kendall tau 0.69 (0.59), edge RMSE 1.66, on
  the 10 edges of the published map 2.16 (FEP+ 1.42); no leg NOT RELIABLE, two edges with a window below 50
  independent samples (4c~4d, 4h~4r), one edge on stock OpenMM. Against the run of cd15025 the ddG differ by 0.59
  RMS and at most 1.70 kcal/mol, one calculation each. Both records are now runs of the fixed mover.
- Refs: `benchmarks/results/a2a_rbfe/`, `benchmarks/results/README.md`; `docs/plans/2026-11-27-rbfe-benchmarks.md`

### 2026-11-28 — [progress] RBFE benchmark of TYK2 run again with the image of 957a9cf
- What: the full TYK2 set by relative calculations again (the owner's decision: the record was sampled before the
  fix of the velocities of an inserted water): 22/22 edges, dG RMSE after centring 0.72 [0.42, 0.89] kcal/mol (FEP+
  0.47, OpenFE 0.59), Kendall tau 0.65, edge RMSE 0.89 (OpenFE 0.61); no leg NOT RELIABLE, two edges with a window
  below 50 independent samples, 5 edges on stock OpenMM. Against the run of faa65e0 the ddG differ by 0.44 RMS and
  at most 1.08 kcal/mol, one calculation each. The A2A set is running with the same image.
- Refs: `benchmarks/results/tyk2_rbfe/`, `benchmarks/results/README.md`; `docs/plans/2026-11-27-rbfe-benchmarks.md`

### 2026-11-28 — [amendment] RBFE: what the checks of kept results read is held to its shape
- What: after an independent review of the fixes of the seventh and eighth review of PR #21: without a readable
  summary a run holds every edge with a leg it does not sample to `edges.csv` (with --leg the edge it runs too);
  a leg result, the record of a prepared edge and the summary are read by one reader each, which names a file
  of another shape or counts the summary as not readable; a table that is not text is no record.
- Why: a complex result moved away passed with --leg solvent; records of another shape raised errors of their own.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`

### 2026-11-28 — [amendment] Seventh review of PR #21: one finding fixed (P2), one completed
- What: a run reads every leg result it will combine without sampling it before it writes (a truncated result of
  a solvent leg passed, and the run failed when it combined the results); a result that cannot be read is named.
  Where the summary cannot be read, the tables are held by their values (ddG, dG and standard errors), by
  `rbfe analyze --write` and by a run: a mean of two repeats was replaced by the value of one.
- Why: the owner's review 6095905516; each reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`

### 2026-11-28 — [amendment] Sixth review of PR #21: four findings fixed (one P1)
- What: the check of a run on the results it combines without sampling them holds each leg to the summary by
  itself (with --leg solvent a complex leg whose record was gone was combined once the solvent leg had finished),
  takes a leg as being run by its `started.json` or `error.json` (not by `result.previous.json`), and asks only
  for the repeats of `sampling.repeats`; `rbfe analyze --write` with a summary that cannot be read is refused
  where the legs do not give what the two tables hold.
- Why: the owner's review 6095856567; each reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`

### 2026-11-28 — [amendment] Fifth review of PR #21: one finding fixed (P1)
- What: `cufep rbfe analyze --write` holds an edge that the summary refused a ddG for its repeats (other values of
  the water) to the files of those repeats, like an edge with a ddG: with the record of the samples of one repeat
  set aside, the refusal was lifted and the mean of the two repeats went into the dG of the network. A run holds
  the results it combines without sampling them to the summary in the same way, before it writes.
- Why: the owner's review 6095731095; reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`

### 2026-11-28 — [amendment] Fourth review of PR #21: three findings fixed (all P2)
- What: a pre-equilibration made again for a leg whose samples (or start checkpoint) record 2 fs is made at 2 fs,
  and the check before a run takes that time step; what a result says of its samples (the rule of the mover) is
  read from their record alone, so results whose HDF5 parts were set aside are combined; an edge without a
  recorded rule is named as one of which the rule cannot be told, not as one of another rule.
- Why: the owner's review 6095477333; each reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`, `docs/protocol.md`

### 2026-11-28 — [amendment] Third review of PR #21: four findings fixed (all P2)
- What: a leg stopped at the checkpoint of its start is held to the run before the run writes (RBFE, and the ABFE
  alike); a report of an earlier summary takes the legs with few samples from the notes of its repeats; `rbfe
  analyze --write` needs both legs of every repeat of a stored ddG; the rule of the mover is in the result of a
  complex leg, of the repeat and of the edge, and a network of edges of two rules names them in a note.
- Why: the owner's review 6095212888; each reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`, `docs/protocol.md`

### 2026-11-28 — [amendment] Second review of PR #21: seven findings fixed (two P1)
- What: GCMC samples record the rule of the mover and samples of the earlier rule are not extended; whether a complex
  leg made the moves is compared for every edge, apart from the values of the water; a relative run checks the
  windows, samples and System checksum of its legs before it writes; a GCMC leg's cell is that of its checkpoint;
  reports of earlier summaries read the repeats; `rbfe analyze --write` holds the lock and refuses results without legs.
- Why: the owner's review 6095000582; each reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`, `docs/protocol.md`

### 2026-11-28 — [amendment] Review of PR #21: twelve findings fixed (two P1)
- What: complex legs of other water moves (mu', V°, with or without) are no longer combined among repeats and edges;
  an inserted water's velocities turn with it (one function with the relocation moves); `auto` water values only at
  298.15 K, 1 bar, cutoff 0.9 nm; old directories refused before writing; a GCMC leg that has run keeps its cell;
  start MD makes the moves on every path; report: centred resamples, OpenFE's ± named, samples and score, set check.
- Why: the owner's review 6094696180; each reproduced as a test that failed before the fix.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `docs/rbfe.md`, `docs/protocol.md`, `docs/configuration.md`

### 2026-11-28 — [design] RBFE: grand canonical moves of water in the complex leg, on by default
- What: `sampling.gcmc` in a relative leg (default on in the complex leg, off in the ABFE): ghosts off in the
  NonbondedForce and the hybrid ligand's Lennard-Jones, sphere on the heavy atoms of A and B, stand-in with each atom's
  state at the window's lambda, fixed mean cell after the pre-equilibration; shared configuration checks.
- Why: the owner's decision of 2026-11-28, to measure the effect on TYK2 and A2A.
- Refs: `docs/rbfe.md` ("Sampling"); `src/cufep/rbfe/leg.py`, `src/cufep/sampling/gcmc.py`; `test_rbfe_gcmc.py`

### 2026-11-28 — [amendment] RBFE: REST2 scales the whole core proper torsion (B term included)
- What: `(1+rest2_ds)` multiplied only the A term of a core proper torsion while the evaluator scales the whole group,
  so windows with s != 1 sampled another Hamiltonian than MBAR was given (d61c215; test fails before the fix).
  Affected: 4 of 22 TYK2 edges, 15 of 21 A2A edges (counted from the prepared edges); those are run again.
- Why: found from the record of the closed PR #19 (fixed there in 2ecbcd2, not in main) while comparing its TYK2 run.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md` (record); `src/cufep/rbfe/hybrid.py`; `test_rbfe_hybrid.py`

### 2026-11-27 — [design] Plan: relative benchmarks of TYK2 and A2A, compared with experiment, FEP+ and OpenFE
- What: `cufep benchmark run|plan|report NAME --protocol rbfe` (`src/cufep/benchmarks/relative.py`); the OpenFE results
  of TYK2 (IndustryBenchmarks2024 v1.0.0, MIT) in `benchmarks/tyk2/inputs/`; no change of the calculation.
- Why: the owner's request of 2026-11-27; the owner's decisions: stock OpenMM for legs the plugin cannot constrain, A2A
  with the 17 neutral compounds, no OpenFE column for A2A (nothing published). Fresh from main; PR #19 is not used.
- Refs: `docs/plans/2026-11-27-rbfe-benchmarks.md`; `docs/rbfe.md` ("Benchmarks"); `benchmarks/README.md`

### 2026-11-26 — [progress] RBFE and the engine of a leg merged (PR #17 with PR #18)
- What: the reviews of PR #17 (four rounds, 18 findings) and PR #18 (eight rounds, 20 findings) were each
  reproduced first, fixed with a test, pushed and answered; on the owner's order after no further findings,
  PR #18 was merged into `feat/rbfe` and PR #17 into main.
- Verified: unit suites of the heads before the last fixes (#17 a0b1b52: 795 passed; #18 2babdd8: 803
  passed), the tests of every later fix before and after it, CI of each PR; the ABFE fingerprint unchanged.
- Refs: `docs/plans/2026-11-25-rbfe.md`, `docs/plans/2026-11-25-leg-engine.md` (records of the reviews)

### 2026-11-26 — [amendment] RBFE: the nine findings of the review of PR #17
- What: each end state in a force field with its own ligand (one template served A and B of one bonded graph:
  System A had the charges of B in the test); the legs of an edge are checked as the ABFE checks them
  (temperature, pressure, prepared systems) and a leg without a standard error does not count, the other
  edges are combined; pH in the record of a prepared edge; the force field of the lipid patch for a 4-site
  water; prepared edges checked before a run writes anything; exit code from the jobs of the run; the legs in
  edges.csv from the repeats of the ddG; initial windows within max_windows. Each reproduced first, as a test.
- Why: the review of PR #17 (2026-11-25); the examples were not affected (no such inputs, no reruns).
- Refs: `docs/plans/2026-11-25-rbfe.md` (record); `docs/rbfe.md`

### 2026-11-25 — [progress] One engine of a leg: the ABFE and the RBFE as two protocols
- What: `src/cufep/engine/` (protocols, steps of a leg, analysis of a path, jobs); `CommonConfig`; the relative
  leg runs on the engine without `shared()`, renamed results or the ABFE job. Found on the way: the timing of a
  relative run read a ligand per leg (KeyError after all legs had finished), and the test of an edge was not
  repeatable (CPU platform without deterministic forces, hydrogens placed at random); both fixed with tests.
- Verified: ABFE fingerprint (`spikes/m38`, Reference platform) identical before and after; analysis of a stored
  TYK2 ligand identical; unit suite and GPU tests; TYK2 relative example (image 5cc23eb, resumed on c3665a3).
- Refs: `docs/plans/2026-11-25-leg-engine.md`; branch `refactor/leg-engine`

### 2026-11-25 — [design] Plan: one engine of a leg for the ABFE and the RBFE
- What: `src/cufep/engine/` (protocols of a leg, the steps of a leg, jobs); the ABFE and the RBFE become two
  protocols on it; `RbfeConfig.shared()`, the renaming of leg results, the job subclass and the dispatch on the
  keys of a state go. ABFE numbers, files and defaults unchanged, checked with `spikes/m38` before and after.
- Why: the owner's question (is the sharing forced, is it the right architecture?): the RBFE was fitted into the
  entrances of the ABFE (an ABFE configuration made from its settings, its pre-equilibration steered by the
  setting of the ABFE restraint, result keys renamed, command hints replaced as text).
- Refs: `docs/plans/2026-11-25-leg-engine.md`; branch `refactor/leg-engine`

### 2026-11-25 — [progress] RBFE: TYK2 example; the findings of the review of the diff
- What: TYK2 example on image f6ac3b4 (plan record; Current Status). Review of PR #17: a torsion that a System
  has twice counts twice (it became one, as in OpenFE; the end at lambda 0 was 16.6 kJ/mol off in the test);
  bonds and angles of the environment that differ between A and B are refused; `--leg complex` with
  `adaptive.legs: solvent` before the solvent leg has windows is refused (it waited for ever); the complex
  pre-equilibration is stated in `shared()`. One finding rejected: OpenFE also separates unique old and new atoms.
- Refs: `docs/rbfe.md` ("Hybrid topology", "Sampling"); `test_rbfe_hybrid.py`, `test_rbfe_config.py`

### 2026-11-25 — [design] RBFE: each leg chooses its own lambda windows (`lambda_schedule.adaptive.legs: each`)
- What: TYK2 example, image of 58bef64, 8 GPUs, kcal/mol (experiment; FEP+): ddG ejm_31->ejm_46 -1.43 ± 0.32
  (-1.77; -0.91), ejm_31->ejm_49 +0.74 ± 1.28 NOT RELIABLE (+1.79; +1.86), ejm_46->ejm_49 +2.10 ± 0.45 (+3.56);
  cycle closure -0.08 ± 1.40; dG (mean of the experimental values) -9.28, -10.71, -8.61 (-9.54, -11.31, -7.75).
  The windows of the solvent leg left a pair of the ejm_31->ejm_49 complex leg at 0.013 (λ 0.12, 0.25). The owner:
  each leg its own precalculation (complex 500 ps after 500 ps, as the ABFE); `cufep rbfe run --leg`.
- Why: the owner's choice of 2026-11-25 after that result.
- Refs: `docs/rbfe.md` ("Lambda windows"), `runs/rbfe_tyk2_58bef64` (untracked)

### 2026-11-25 — [amendment] RBFE: no ABFE; every window that a leg does not choose starts from its pre-equilibration
- What: the reference of the dG by an ABFE in the same run (`dg.references: abfe`, the entry below) is removed:
  the dG come from the edges alone (MLE), referenced to the mean of the experimental values, else to the mean
  of the network. The windows the complex leg takes from the solvent leg, and fixed windows, start all from the
  end of the pre-equilibration (OpenFE's start) instead of a walk on one GPU; `lambda_schedule.fixed_walk_ps`
  of RBFE is gone. The ABFE run driver is back as on main but for `execute_jobs`, shared with RBFE.
- Why: the owner's order of 2026-11-25 ("ABFE は不要", "RBFE だけで DG を出す方法をちゃんと実現せよ"; no
  serial step in the GPU parallelism).
- Refs: `docs/rbfe.md`, `docs/plans/2026-11-25-rbfe.md` ("記録")

### 2026-11-25 — [progress] `cufep rbfe`: relative binding free energies, implemented, not run yet
- What: hybrid topology by the rules of OpenFE's relative protocol with only charges on the plugin (`spikes/m36`:
  within 0.037 kT of the charges written in), Kartograf mapping, LOMAP networks, adaptive lambda scheduling of the
  paper (solvent leg decides), REST2, the bilayer; ddG, cycle closures, dG by cinnabar's MLE with the experimental
  mean or an ABFE in the same run. Shared code: one state dispatch, `sample_leg`, `prepare_run`/`finish_run`; the
  ABFE tests unchanged. RBFE has no long-range correction of the ligand LJ (OpenFE's default; the plan had both ends).
- Why: the owner's order (the plan).
- Refs: `docs/rbfe.md`, `docs/plans/2026-11-25-rbfe.md` ("記録"), PR #17

### 2026-11-25 — [design] Plan: relative binding free energies, `cufep rbfe`
- What: the owner's order. A second product in the same package and image: hybrid topology with the
  lambda functions and soft-core of OpenFE's protocol, Kartograf mapping, adaptive lambda scheduling
  as the paper sets it for relative transformations (9 windows, 0.04), 5 ns per window, REST2, the
  bilayer as the ABFE has it; ddG per edge, DG by the MLE of the network with the experimental mean
  (default) or a cuFEP ABFE of a reference ligand. Its own YAML. Shared code generalised so that the
  ABFE gives the same numbers. Examples: TYK2 and A2A in the bilayer, three compounds each.
- Why: the owner's order of 2026-11-25; the two choices (DG reference, place) are the owner's answers.
- Refs: `docs/plans/2026-11-25-rbfe.md`

### 2026-11-25 — [design] The owner's decision: the runs stop, no default changes for now
- What: after the four runs with grand canonical moves of water (the entry below) the owner stops the
  evaluation on A2A; the remaining 15 ligands are not run. No default changes for now: the water
  stays TIP3P, `sampling.gcmc` and `sampling.relocation_mc` stay off. The two plans are closed.
- Why: the owner's decision. In the four runs the binding stayed 5 to 8 kcal/mol too strong.
- Refs: `docs/plans/2026-11-24-gcmc-water.md`, `docs/plans/2026-11-24-opc-water-model.md` (`Status:`)

### 2026-11-25 — [progress] A2A with grand canonical moves of water: 4k and 4e, TIP3P and OPC
- What: image of 8252ccd, one calculation each on eight GPUs, the set's settings with
  `sampling.gcmc.enabled: true` (kcal/mol; experiment -11.54 and -12.07). 4k: TIP3P -17.32 ± 0.42
  (without the moves -20.32 ± 0.52 in the run of e77a6c5; three other runs -14.49, -13.07, -16.50),
  OPC -19.96 ± 0.29 (-19.15 ± 0.35). 4e: TIP3P -17.21 ± 0.36 with the restraint on ASN 253 (without,
  on ASN 253, -16.85 ± 0.64; on PHE 168, e77a6c5, -13.50 ± 0.34), OPC -18.26 ± 0.54 (-20.61 ± 0.47,
  both on PHE 168). The moves were made in every run (5 to 20 thousand insertions and as many
  deletions); the sphere holds 7 to 9 waters where the ligand is coupled and 16 to 21 where it is
  decoupled. No GPU error, no worker restarted. The rest of the set waits for the owner.
- Refs: `docs/plans/2026-11-24-gcmc-water.md` ("記録"), `runs/benchmark_a2a_full_gcmc_{tip3p,opc}_8252ccd`

### 2026-11-25 — [progress] Grand canonical moves of water in the complex leg (`sampling.gcmc`, default off)
- What: ghost waters switched in the live Context, the acceptance of Ross 2017 (eq 1, 2, 7), batches of
  trials with the stand-in energy and a second test with the energy of the simulation, every replica
  with the list of its waters, the alchemical run of the leg without a barostat in the mean cell of
  its pre-equilibration; TIP3P and OPC. The two numbers of the water: TIP3P -6.09 kcal/mol and 30.345
  A^3 (grand's; measured here -6.125 ± 0.053, 30.319 ± 0.009), OPC -8.05 and 30.000 (measured). A short
  run of 4k end to end: the sphere holds about 7 waters where the ligand is coupled and 14 where it is
  decoupled. Unit tests 750, GPU tests 55 passed; a short review: no P1, two P2 fixed.
- Why: the owner's order (plan `docs/plans/2026-11-24-gcmc-water.md`); no benchmark result with it yet.
- Refs: the plan ("記録"), `docs/configuration.md` (`sampling.gcmc`), `docs/protocol.md` ("Grand canonical moves of water")

### 2026-11-25 — [design] Plan: grand canonical Monte Carlo of water in the complex leg; the relocation run is stopped
- What: A2A in the bilayer with OPC and the water relocation moves (image of 9989cdb): 4k -19.16 ± 0.59
  kcal/mol, without the moves -19.15 ± 0.35 (experiment -11.54); moves accepted 117 of 19,247 into
  the sphere and 67 of 19,503 out of it. Stopped on the owner's order during 4e. New plan: GCMC with
  ghost waters (grand), batches of trials on the GPU and a second test with the energy of the
  simulation, the complex leg at constant volume, TIP3P and OPC; default off. Risk check passed
  (`spikes/m33`): waters switched off and on in a live Context give the energies of a System built
  so, on both backends. Found by it: with REST2 the two backends treat the dispersion correction
  differently, up to 0.55 kT between windows (TIP3P), 0 at both ends; the GPU tests have it off.
- Why: the owner's order of 2026-11-24, after the moves that keep the number of waters changed nothing.
- Refs: `docs/plans/2026-11-24-gcmc-water.md`, `docs/plans/2026-11-24-opc-water-model.md` ("記録")

### 2026-11-24 — [progress] A2A in water with OPC stopped after two; the water relocation moves are merged and take a 4-site water
- What: restraint from the bilayer in TIP3P, alchemical run in water with OPC (image of 02f3d7a): 4k
  -17.50 ± 0.73 and 4e -20.16 ± 0.57 kcal/mol (experiment -11.54, -12.07; in water with TIP3P -12.11,
  -16.17); stopped on the owner's order. `feat/relocation-mc` (PR #10) is merged into this branch
  (`sampling.relocation_mc`, default off). With a 4-site water an accepted move gave the virtual site a
  velocity: fixed, only the atoms with a mass are turned. The energy change of a moved water against a
  tight Ewald sum: the plugin within 0.035 kT, stock OpenMM 0.225 kT with OPC (GPU test, m32). A short
  review: no P1 or P2. Unit tests 738, GPU tests 43 passed. Next: A2A in the bilayer with OPC and the moves.
- Why: the owner's order of 2026-11-24: all of A2A back to the bilayer with OPC, with the moves.
- Refs: the plan ("記録"), `docs/protocol.md` ("Water relocation moves"), `tests/unit/test_relocation_mc.py`

### 2026-11-24 — [design] `membrane.water`: the restraint from the bilayer in TIP3P, the alchemical run in water with OPC
- What: the owner's order after A2A with OPC in the bilayer, stopped after two ligands: 4k
  -19.15 ± 0.35 and 4e -20.61 ± 0.47 kcal/mol (experiment -11.54 and -12.07; the TIP3P run of
  e77a6c5 -20.32 and -13.50), the box area 4 to 7 % larger than with TIP3P. `membrane.complex_leg`
  of the closed PR #14 is merged into this branch, and `membrane.water` (cuFEP's own, default null:
  `forcefield.water`) gives the system with the bilayer a water model of its own, accepted only
  with `complex_leg: water`. 4k is prepared so: complex in water 18,989 OPC waters, bilayer 14,729
  TIP3P waters. A short review: no P1. Unit tests 716 passed; GPU tests 35 passed before its fixes.
- Why: the owner: OPC may not go with the bilayer. Lipid21 is validated with TIP3P.
- Refs: the plan ("記録"), `docs/configuration.md` (`membrane.water`), `tests/unit/test_complex_leg_in_water.py`

### 2026-11-24 — [progress] TYK2 with OPC: 16 ligands, one calculation each
- What: image of 29fb9df, eight GPUs, one ligand at a time, the settings of the set with
  `forcefield.water: amber14/opc.xml`. All 32 legs on the plugin, none NOT RELIABLE (lowest
  overlap 0.099), a window below 50 independent samples in 15 of 16. Against experiment, OPC and
  the run of e77a6c5 (TIP3P), 95 % bootstrap intervals: mean signed error +1.33 [0.67, 2.01] and
  -1.20 [-1.83, -0.60]; RMSE 1.92 [1.27, 2.53] and 1.73 [1.10, 2.30]; after removing the mean
  1.38 [0.85, 1.72] and 1.25 [0.75, 1.62]; Kendall tau 0.33 [-0.10, 0.69] and 0.47 [0.12, 0.75].
  OPC binds 2.53 kcal/mol weaker on average: solvent leg +1.32 (all 16), complex leg -1.20.
- Why: the plan. The owner decides about A2A and the default; nothing is changed.
- Refs: the plan ("記録"), `runs/benchmark_tyk2_full_opc_29fb9df` (untracked)

### 2026-11-24 — [design] A bilayer takes a 4-site water; the plugin's MD with virtual sites checked; ejm_31
- What: `membrane.enabled` no longer refuses a 4-site water: the bilayer is built with 3-site waters
  and every water gets its extra site afterwards (cuFEP's own way; A2A 4k prepared with OPC, no MD
  of it yet). A review of 29fb9df asked what the plugin's own integrator and barostat do to a
  virtual site: in 39 stored configurations of ejm_31 the sites are within 5e-10 nm of their place,
  and the NPT volume is that of stock OpenMM (OPC -0.008 ± 0.053 of 25.8 nm3; test box +0.09 ± 0.08 %).
  A GPU test holds sites and constraints after NPT MD; the four tests of the backends share one
  function. ejm_31 with OPC: -9.30 ± 0.57 kcal/mol (TIP3P -10.08 ± 0.37; experiment -9.54).
- Why: the plan (A2A needs the bilayer); the reviews before the push.
- Refs: the plan ("記録"), `docs/configuration.md`, `docs/protocol.md` ("Systems"), `tests/unit/test_membrane.py`

### 2026-11-24 — [design] Plan: the water model OPC against TIP3P on the benchmark sets
- What: the owner's order. Only the water changes (`forcefield.water: amber14/opc.xml`, ff14SB
  kept); TYK2, then A2A, one ligand at a time against the run of e77a6c5; the default stays TIP3P
  until the owner decides. The GPU fixture `rest2_leg` is built with TIP3P and OPC, and
  `test_rest2_backends_agree` holds each backend to stock OpenMM with an Ewald tolerance of 1e-6
  (the plugin to 0.1 kT, stock at 5e-4 to 0.3 kT; the owner's decision): on 31 configurations the
  plugin is within 0.022 (TIP3P) and 0.044 kT (OPC) of it, stock within 0.118 and 0.156.
- Why: Li & Minkara 2024 (protein-glycan ABFE: RMSE 4.17 with TIP3P, 1.85 with OPC). The plugin
  against stock was 0.114 kT with OPC on the one configuration of the test: stock PME's error.
- Refs: `docs/plans/2026-11-24-opc-water-model.md`, `spikes/m31_water_models_on_the_backends.py`
### 2026-11-24 — [design] The plan of `membrane.complex_leg` is dropped: PR #14 closed without a merge
- What: the owner's decision after the two ligands of the entry below. The setting, its tests and
  its documents stay on the branch `feat/complex-leg-in-water` and are not in `main`.
- Why: the owner's decision.
- Refs: the plan (`Status:`), PR #14

### 2026-11-24 — [progress] The A2A runs with `membrane.complex_leg: water` were stopped after two ligands
- What: the owner's order, during the third ligand (4g, no result). In water against the bilayer
  run of e77a6c5, kcal/mol: 4k -12.11 ± 0.53 against -20.32 ± 0.52 (its windows there were started
  one from another; with the walk -14.49, -13.07, -16.50), 4e -16.17 ± 0.47 against -13.50 ± 0.34
  (experiment -11.54 and -12.07). No statistics of the set. The setting is in PR #14, off by
  default; nothing is merged, and what becomes of it waits for the owner's decision.
- Why: the owner's order.
- Refs: the plan ("記録"), `runs/benchmark_a2a_full_water_a34bbe2`, `runs/a2a_water_a34bbe2.log` (untracked)

### 2026-11-24 — [progress] `membrane.complex_leg: water` on A2A: the short run, and 4k
- What: image of a34bbe2, eight GPUs, the settings of the set (5 ns per window, one calculation).
  A short run of 4k passed the checks of the plan from its files (systems of 61,452 and 73,275
  atoms, the restraint from the bilayer, the same command again computes nothing). 4k (experiment
  -11.54): -12.11 ± 0.53 kcal/mol; complex leg 36.60 ± 0.50, solvent leg 14.90 ± 0.18; restraint
  ASN 253 (784 of 800 frames); lowest overlap 0.154 and 0.171; fewest independent samples 12
  (complex leg) and 193. In the bilayer: -20.32 ± 0.52 (e77a6c5, windows started one from another)
  and -14.49, -13.07, -16.50 (the walk; complex leg 38.78, 37.36, 40.90). The other 16 follow.
- Why: the plan (one ligand at a time, each reported).
- Refs: the plan ("記録"), `runs/benchmark_a2a_full_water_a34bbe2` (untracked), PR #14

### 2026-11-23 — [design] `membrane.complex_leg`: the restraint from the bilayer, the alchemical run in water
- What: a setting, default `bilayer` (no default, number of the analysis or stored result changes).
  With `water` the preparation writes two complexes of one pose (`prep/complex.*` in water,
  `prep/complex_bilayer.*`); the pre-equilibration of the bilayer (`restraint_equil.npz`) and the
  MD of the restraint run in the bilayer, the alchemical run on the complex in water; the anchors
  are the same atoms, held to the rules at the start of the alchemical run; only with
  `restraints.selection: interactions`. cuFEP's own, off by default. A review by a reader who
  did not write it: no wrong number found, five points, four fixed. Unit tests 714 passed, GPU
  tests 26 passed (the image `cufep:dev`). No run with the setting yet.
- Why: the plan of this day (the owner's order).
- Refs: PR #14, `docs/configuration.md`, `docs/protocol.md` ("Systems"), `tests/unit/test_complex_leg_in_water.py`

### 2026-11-23 — [design] Plan: the bilayer for the MD of the restraint only, the complex leg in water
- What: the owner's order. A setting `membrane.complex_leg: bilayer | water` (default `bilayer`,
  the behaviour of today): with `water` the MD from which the restraint is chosen runs in the
  bilayer and the alchemical run of the complex leg in water. To be run on the A2A set one ligand
  at a time and compared with the run of e77a6c5 (the owner's decision). Not implemented yet.
- Why: to see whether the bilayer in the alchemical run is behind the larger errors of A2A.
- Refs: `docs/plans/2026-11-23-complex-leg-without-the-bilayer.md`

### 2026-11-23 — [design] The accuracy plan is closed: the walk is the one way of starting the windows
- What: the owner's decision. Adopted: `lambda_schedule.adaptive.start_configurations`, default
  the walk (E1). The A2A ligands whose complex leg the run of e77a6c5 had started one window
  from another, with the walk, kcal/mol: 4k -20.32 to -14.69 (mean of three), 4n -19.17 to
  -17.38, 4c -18.75 to -15.19, 4q -14.11 to -12.52, 4r -16.17 to -15.95. Not adopted (off by
  default): annihilated electrostatics (16 TYK2 ligands: mean signed error -0.43, RMSE after
  removing it 1.77, tau 0.20), the squared soft-core, equilibration detection; water relocation
  moves stay in PR #10 (4k -16.61, ejm_49 -11.42 with them). No remedy for the relaxation of the
  pocket at the decoupled end. The full sets were not run again (stopped after one ligand).
- Why: only E1 changed results beyond the scatter of one calculation (1.57 and 1.72).
- Refs: the plan (steps 5 and 6, "結論"), PR #9, PR #10, `spikes/m27_paired_runs.py`, `spikes/m30_ligands_against_a_run.py`

### 2026-11-23 — [progress] E1 and E3 verified ligand by ligand; the full benchmarks run again with E1 alone
- What: E1 (the windows of a leg start from the walk): the complex legs of four A2A ligands
  that the run of e77a6c5 had started one window from another, made again, kcal/mol: 4k -20.32
  to -14.69 (mean of three), 4n -19.17 to -17.38, 4c -18.75 to -15.19, 4q -14.11 to -12.52; all
  towards experiment, by 3.1 on average. E3 (the decoupled-side windows from the relaxed
  decoupled end): the complex leg of ejm_49 changed by -5.65, that of 4k by +0.47 ± 0.63 (its
  pocket does not close). The owner stopped both verifications there and decided: no remedy for
  E3 in this plan; both full sets run again with E1 alone (image of 41760a1, the head of PR #9,
  A2A first), to be compared with the run of e77a6c5. No result yet.
- Why: the owner's order of 2026-11-23 (verify what had an effect, then end the session).
- Refs: the plan ("E1 の検証", "E3 の検証"), `runs/acc_e1_a2a`, `runs/acc_e3_a2a_4k`, `runs/configs/chain_full_benchmarks_e1.sh` (untracked)

### 2026-11-23 — [progress] Water relocation moves, one whole calculation per ligand; what is verified next
- What: with the moves (4096 trial poses, half of the anchors in the sphere), all eight GPUs,
  kcal/mol: 4k -16.61 ± 0.37 (without them -14.49, -13.07, -16.50; experiment -11.54), ejm_49
  -11.42 ± 0.52 (-11.84, -8.92, -9.40; -7.75). On ejm_49 the sections of the coupled side rise
  as moves are accepted, more into the sphere than out of it (the entry below said the reason
  was not established); checks on that leg found no bias (`spikes/m29_*`). A third ligand was
  stopped by the owner; the default stays off. The owner's order for the rest of the session:
  verify E1 (the walk for the legs the benchmark started one window from another) and E3 (the
  decoupled-side windows from the relaxed decoupled end), one ligand at a time on eight GPUs.
- Why: step 6 of the plan; the owner judges after every ligand.
- Refs: the plan ("評価 2"), PR #10, `runs/acc_reloc2_a2a_4k`, `runs/acc_moves_tyk2` (untracked)

### 2026-11-23 — [progress] Water relocation moves on ejm_49: the complex leg from two start constructions
- What: one run each, image of ecf0e0e, 4096 trial poses, half of the anchors in the sphere, the
  windows and start configurations of the runs they are compared with, kcal/mol. Started by the
  walk: 43.09 ± 0.75 (without the moves 40.91 ± 0.36); its 7 decoupled-side windows started from
  the relaxed decoupled end: 39.29 ± 0.35 (35.26 ± 0.48). The two differ by 3.80 (5.65), of which
  3.22 (4.55) between sterics 0.25 and 0, where at the end of the run the place of the ligand
  holds about 20 waters in the one and 8 to 10 protein atoms in the other. About 2 % of the
  moves were accepted (394 to 472 of 22 thousand each way). The sections up to the charges off
  are 2.1 to 2.8 larger with the moves in both; why is not established.
- Why: step 6 of the plan (the control of E3 again with the moves, the owner's order).
- Refs: the plan ("評価 1"), `spikes/m28_complex_leg_sections.py`, `runs/acc_reloc2_*` (untracked)

### 2026-11-23 — [amendment] Water relocation moves: the trial energies on the GPU; three corrections
- What: the stand-in energies of a proposal were computed by NumPy on a processor core, which
  made a leg with the moves several times slower; the three runs started with it were stopped
  (no result). They are now computed by kernels on the CUDA device of the Context (CuPy, added to
  the image; the same numbers to rounding; the NumPy function is the reference of the tests).
  Corrected, each with a test that fails before: with a pool, windows started one from another
  ran without moves; an interval shorter than an iteration gave one attempt per iteration; the
  cell was compared with the sphere only when the leg was built.
- Why: the owner's order of 2026-11-23 (an implementation that slows a leg is not usable).
- Refs: `docs/configuration.md`, `docs/protocol.md`, `tests/gpu/test_gpu.py`, the plan ("手順 6")

### 2026-11-23 — [progress] The TYK2 set with annihilated electrostatics: one calculation per ligand
- What: `alchemy.annihilate_electrostatics: true`, the rest as the full run of e77a6c5 (image of
  41760a1, eight GPUs, exit 0, 16 of 16 with a result, none NOT RELIABLE), kcal/mol, 95 %
  bootstrap intervals over ligands: mean signed error -0.43 [-1.31, 0.41] (e77a6c5: -1.20), RMSE
  after removing it 1.77 [1.16, 2.17] (1.25), Kendall tau 0.20 [-0.12, 0.48] (0.47). Ligand by
  ligand the two runs differ by +0.76 on average (standard deviation 2.03, standard error 0.51;
  -2.67 to +4.72). ejm_49: -9.33 ± 0.42 (the first run with this setting: -7.71). Both legs are
  about 197 larger. No default is changed. The runs with relocation moves have started.
- Why: the owner's order of 2026-11-23 (step 6 of the plan).
- Refs: the plan ("手順 6"), `spikes/m27_paired_runs.py`, `runs/acc_annihilate_tyk2_full` (untracked)

### 2026-11-23 — [design] Water relocation moves in the complex leg (`sampling.relocation_mc`), default off
- What: RelocationMC of Ding et al. (arXiv:2603.22274 v3), written from the paper: a whole water
  is moved between a sphere around the ligand and the rest of the cell; the move, its acceptance
  ratio and the velocities are the paper's. cuFEP's own: the energies of the trial poses and the
  scores are a stand-in (Lennard-Jones and reaction-field Coulomb on the processor) and the
  acceptance uses the potential energy of the Context in the state of the replica; the anchors
  can be drawn with a share in the sphere (`inner_fraction`; default the paper's uniform draw);
  any cell. Attempted in the replica exchange and in the precalculation; counted by window in the
  result. Unit tests 725 passed, the three GPU tests of the moves passed. No calculation yet.
- Why: step 4d of the plan; the owner's order of 2026-11-23 (implement it, then decide the rest).
- Refs: `docs/protocol.md` ("Water relocation moves"), `docs/configuration.md`, branch `feat/relocation-mc`

### 2026-11-23 — [progress] The owner's decisions after step 5; the TYK2 set with annihilated electrostatics started
- What: the owner (2026-11-23): implement RelocationMC first and decide the rest by its result;
  `membrane.equilibration_ns` stays 10 ns (100 ns is too long); no run with a softer distance
  restraint and none with crystal waters; run the 16 TYK2 ligands once with
  `alchemy.annihilate_electrostatics: true`; after RelocationMC, the control of E3 again with it.
  Started: that TYK2 set, image of 41760a1, eight GPUs (`runs/acc_annihilate_tyk2_full`). No
  result yet.
- Why: step 6 of the plan (the owner decides the defaults and what is implemented next).
- Refs: the plan, PR #9, `runs/configs/chain_acc_annihilate_tyk2_full.sh` (untracked)

### 2026-11-23 — [amendment] Fourth review by Codex (93d42ee): two more paths of a given schedule
- What: review 6016033556 (two P2), both fixed. With `--reschedule` a given file inside an
  archive of the leg that was begun and not completed is refused too. A schedule a leg has
  without start configurations gets the record of this leg before the walk through its windows.
- Why: the review after the push (the working agreement of PR #9).
- Refs: PR #9 (the review and its answer), `tests/unit/test_workflow.py`

### 2026-11-23 — [amendment] Third review by Codex (6b1a609): a given schedule is read, not copied first
- What: review 6015941311 (two P2), both fixed. A leg that is given its windows
  (`lambda_schedule.file`) reads the schedule and writes its `schedule.yaml` with the start
  configurations of the walk, not before it: a run stopped during the walk leaves no windows
  that look like those of an earlier version, and the schedule names this leg. With
  `--reschedule` only a file that is set aside is refused, not the one in `previous_<n>/`.
  Unit tests 707 passed, GPU tests 26 passed (the image `cufep:dev`).
- Why: the review after the push (the working agreement of PR #9).
- Refs: PR #9 (the review and its answer), `tests/unit/test_workflow.py`

### 2026-11-23 — [amendment] Second review by Codex (8dc042e): the origin of windows, a given schedule of the leg itself
- What: review 6015842320 (four P2); three fixed, one answered. `--reschedule` with
  `lambda_schedule.file` naming a file of the leg that is set aside is refused before anything is
  moved. Windows of adaptive lambda scheduling that a leg had without start configurations get
  the note that their origin is not recorded also when a file is named. That note is read from
  the files of the leg whenever its result is made (`cufep analyze` too). Not changed: a leg whose
  windows 2861b93, a commit inside this pull request, sampled first (no such directory exists).
  Unit tests 707 passed, GPU tests 26 passed (the image `cufep:dev`).
- Why: the review after the push (the working agreement of PR #9).
- Refs: PR #9 (the review and its answer), `tests/unit/test_workflow.py`

### 2026-11-23 — [amendment] Review by Codex of 2861b93: records that hold through other versions and interruptions
- What: review 6015499088 (one P1, seven P2), each fixed. A result that lacks
  `annihilate_electrostatics` takes it from its samples, before a run and in the combination; a
  stored ligand result is shown again only if it compared the conditions of the cycle this
  version compares. Samples without recorded conditions refuse a treatment their version did not
  have. A given schedule of another REST2 scale is refused before the leg takes it. A leg whose
  archive was not completed is refused until `--reschedule` completes it. Windows of an earlier
  version that a run samples first get its record, and the result keeps saying that their origin
  is not recorded. `windows_run_concurrently` is true only if windows ran at the same time.
- Why: the review after the push (the working agreement of PR #9).
- Refs: PR #9 (the review and its answer), `docs/protocol.md`, `tests/unit/test_workflow.py`

### 2026-11-23 — [progress] Accuracy plan, step 5: the bilayer equilibrated 100 ns; the control of E3 to 10 ns
- What: one run each, image of e77a6c5, kcal/mol. 4k (experiment -11.54) with
  `membrane.equilibration_ns: 100`: -19.84 ± 0.41, complex leg 44.32 ± 0.40 against 38.78, 37.36,
  40.90 of the three runs with 10 ns (the walk) and 44.87 of the benchmark run (windows started
  one from another); the area of the bilayer no longer changes at the end of the 100 ns (-0.008 %
  between its last two quarters; -0.9 to -2.5 % after 10 ns). The control of E3 continued to
  10 ns: complex leg 35.39 ± 0.66 against 40.74 of the first repeat continued to 10 ns; the two
  ways of starting the windows do not come closer. No cause is established by one run each.
- Why: step 5 of the plan (controls whose condition was met).
- Refs: the plan ("手順 5 の結果", "手順 5 までのまとめ"), `runs/acc_*` (untracked)

### 2026-11-23 — [progress] Accuracy plan, step 5: annihilated electrostatics, the squared soft-core, the control of E3
- What: one run each on ejm_49 (experiment -7.75; the defaults three times: -11.84, -8.92, -9.40;
  kcal/mol; everything else as the full run). `alchemy.annihilate_electrostatics`: -7.71 ± 0.41;
  two torsions of the ligand that stayed as in the input are turned at the end in 23 and 17 of 36
  complex windows and 16 and 11 of 17 solvent windows. `alchemy.softcore_b` 2 with alpha 1:
  -8.78 ± 0.34 (40 and 24 windows). Control of E3, the first repeat's complex leg with its 7
  windows of sterics 0.25 or less started from the decoupled end after 50 ns there: 35.26 ± 0.48
  against 40.91 ± 0.36, the whole difference between sterics 0.30 and 0.10; it rises during the
  production (halves 34.31, 36.23); binding free energy -3.28 ± 0.54. One run each: no cause is
  established. Not finished: 4k with 100 ns of bilayer equilibration; that control to 10 ns.
- Why: step 5 of the plan (one run per new setting; controls whose condition was met).
- Refs: the plan ("手順 5 の結果"), `runs/acc_*` (untracked), `spikes/m25_*.py`

### 2026-11-23 — [design] `analysis.detect_equilibration`: automatic equilibration detection as a setting
- What: off by default. On, the analysis of a leg leaves out, after `sampling.equilibration_ns`,
  the iterations before the time origin from which the effective energy has the most uncorrelated
  samples (the rule of openmmtools, which OpenFE's protocols run); the free energy, its parts and
  the numbers of the structure are of the rest, and the result records what was left out. Only
  the start is taken from the detection; the samples are decorrelated window by window as before
  (cuFEP's own). The analysis of the default is unchanged (version 10, the pinned numbers). Unit
  tests 707 passed, GPU tests 26 passed (the image `cufep:dev`).
- Why: step 4e of the plan; what it does on the stored benchmark legs is in the entry below.
- Refs: `docs/configuration.md` (basis), `docs/protocol.md`, `tests/unit/test_equilibration.py`

### 2026-11-23 — [progress] Accuracy plan: equilibration detection on the stored legs, acceptance of water relocation
- What: no run. Automatic equilibration detection (the rule of openmmtools) on the production of
  the 66 stored legs of e77a6c5 leaves out 1.04 ns (TYK2) and 2.30 ns (A2A) of the complex leg on
  average; kcal/mol: TYK2 mean signed error -1.20 to -1.29, RMSE after removing it 1.25 to 1.12,
  Kendall tau 0.47 to 0.52; A2A -4.14 to -3.79, 2.68 to 2.73, 0.34 to 0.38. Water relocation
  (Ding et al.) at the decoupled end of 4k, 200 trial moves each way, both tests of the rule (the
  second with the energy of the simulation): accepted 0.012 into and 0.004 out of the sphere with
  1024 trial poses, 0.046 and 0.010 with 4096. The control of E3 is defined and queued.
- Why: steps 4e and 4d of the plan (measured before a setting is wired or a move implemented).
- Refs: the plan ("手順 4e の評価と、E3 の対照の作り方"), `spikes/m21_*.py detect`, `spikes/m24_*.py`

### 2026-11-23 — [amendment] Review of the three settings: windows are held to the System they were made for
- What: independent review of dd075d6..0815fd4 (five findings, each reproduced), and a second
  reader of the fix (none at that level; two lesser points closed). The start configurations
  record the settings of the System (`alchemy`, `sampling.rest2`) and the windows they are of: a
  run that gives other settings to a leg with windows and no samples is refused before it writes
  anything; start configurations of other windows are made again. Correction of the entry below:
  a leg of an earlier version has no `start_configurations` in its result. Settings of `alchemy`
  added since no longer make the same YAML "another configuration". Unit tests 706 passed, GPU
  tests 26 passed (the image `cufep:dev`).
- Why: the review before the push (`.claude/rules/fep-invariants.md`).
- Refs: PR #9, `docs/protocol.md` (adaptive lambda scheduling), `tests/unit/test_workflow.py`

### 2026-11-23 — [progress] Accuracy plan, steps 1 and 3: repeats, REST2 off, 10 ns, MD at the decoupled end
- What: image of e77a6c5, the recorded settings of the full runs, kcal/mol. ejm_49 (experiment
  -7.75): -11.84 ± 0.57 (the benchmark run), -8.92 ± 0.44, -9.40 ± 0.29, standard deviation 1.57
  (complex leg 1.29); REST2 off: -9.76 ± 0.39; the first repeat continued to 10 ns: -9.21 ± 0.43.
  4k (-11.54), three runs started by the walk: -14.49 ± 0.51, -13.07 ± 0.56, -16.50 ± 0.40 (1.72);
  the benchmark run, whose windows were started one from another: -20.32 ± 0.52 (complex leg 44.87
  against 38.78, 37.36, 40.90); to 10 ns: -14.38 ± 0.60. Plain MD: the bilayer of 4k with the solute
  held stops shrinking at about 70 ns (62.1 nm2; about 66 after the default 10 ns); at the
  decoupled end of 4k the water in the place of the ligand rises from 10.7 to about 15 molecules in
  20 to 30 ns, at that of ejm_49 it does not change.
- Why: steps 1 and 3 of the plan.
- Refs: the plan ("手順 1 と 3 の結果"), `spikes/m22_decoupled_end_md.py`, `runs/acc_*` (untracked)

### 2026-11-23 — [design] Three settings: the start of the windows, annihilated electrostatics, soft-core power
- What: `lambda_schedule.adaptive.start_configurations` (walk, the default, or sequential): what
  the windows of the precalculation start from no longer follows from the number of workers a leg
  got; it is recorded with `start_configs.npz`, in the log and the result.
  `alchemy.annihilate_electrostatics` (default false): the electrostatics inside the ligand go with
  its charges by the rule of openmmtools with exact PME, which OpenFE's ABFE protocol runs; legs
  that differ in it are not combined. `alchemy.softcore_b` (1 or 2, default 1). With the defaults
  the System and the recorded conditions of the stored benchmark legs are reproduced. Unit tests
  706 passed, GPU tests 26 passed. Not run on a benchmark; no default changed.
- Why: steps 4a to 4c of the plan (remedies as settings; defaults are the owner's decision).
- Refs: the plan, PR #9, `docs/configuration.md` (basis of the three), `docs/protocol.md`

### 2026-11-22 — [progress] Accuracy plan, step 2: what the stored full runs say
- What: from the files of the runs of e77a6c5 and 3b45bfe, no new calculation; kcal/mol
  (`spikes/m21_stored_run_measurements.py`, reviewed by a reader who did not write it). A2A: the XY
  area of the bilayer falls through all 10 ns of its equilibration (16 of 17 legs, -0.33 nm2/ns)
  and on, from 69 to about 62 nm2 in 40 ns; in the 7 legs whose precalculation had one worker the
  last windows start at 62.05 nm2 and the first at 66.05. Second minus first half of the
  production, complex leg: TYK2 restrain +0.51, discharge +0.40, vanish -0.06; A2A +0.66, -0.11,
  -0.97, with water entering the place of the ligand (+2.02 molecules, 16 of 17). The benchmark
  inputs hold no crystal water. The entry below: -1.12, not -1.13 (unrounded errors).
- Why: step 2 of the plan: what the stored runs decide needs no run.
- Refs: the plan ("手順 2 の結果"), PR #9

### 2026-11-22 — [progress] Plan started: the causes of the errors measured, the remedies implemented
- What: plan `docs/plans/2026-11-22-accuracy-causes-and-fixes.md` (in progress). Step 1 runs in
  the image of e77a6c5 with the recorded settings of the full runs: ejm_49 twice, 4k three times,
  ejm_49 once with `sampling.rest2.scale: 1.0`; no result yet. PR #8 is merged (its plan: done).
  Correction of the open item on the workers of the precalculation ("The free energies do not
  depend on it"): with one worker the start configurations are made in another way (4 complex
  legs of TYK2, 7 of A2A); their mean signed errors are -1.42 and -5.85 kcal/mol against -1.13
  and -2.95 of the other legs (other ligands, found afterwards: no cause follows from it).
- Why: the owner's order (2026-11-22): find what improves the accuracy and implement it, few runs.
- Refs: the plan, its pull request, issue #5

### 2026-11-22 — [progress] A2A full with the present defaults: 17 of 17; the wiki from this run
- What: one calculation per compound, image of e77a6c5, eight GPUs, exit 0; recorded as the run
  wrote it in `benchmarks/results/a2a/`. kcal/mol: mean signed error -4.14 [-5.36, -2.85], RMSE
  after removing the mean error 2.68 [1.76, 3.24], Kendall tau 0.34 [-0.03, 0.67] (FEP+ -0.16,
  1.08, 0.59; the run of 3b45bfe -4.12, 2.26, 0.38; Felis: offset 2.74, RMSE after offset 1.16,
  tau 0.65). No result NOT RELIABLE (lowest overlap 0.105); a window with fewer than 50
  independent samples in the complex leg of 14/17. 4e: -13.50 ± 0.34. `docs/wiki/Accuracy.md`
  and `Accuracy-ja.md` are rewritten from the run of both sets, with a section that puts the run
  of 3b45bfe beside it; both READMEs, `docs/protocol.md` and `docs/configuration.md` follow.
- Why: the owner's order (2026-11-22); steps 3 to 6 of the plan.
- Refs: PR #8, `benchmarks/results/README.md`, `docs/wiki/Accuracy.md`, `spikes/wiki_tables.py`

### 2026-11-22 — [progress] TYK2 full with the present defaults: 16 of 16 ligands
- What: one calculation per ligand, image of e77a6c5, eight GPUs, exit 0; recorded as the run
  wrote it in `benchmarks/results/tyk2/` (the record of 3b45bfe is in the tree of cda6965).
  kcal/mol: mean signed error -1.20 [-1.83, -0.60], RMSE after removing the mean error 1.25
  [0.75, 1.62], Kendall tau 0.47 [0.12, 0.75] (FEP+ 0.00, 0.47, 0.81; the run of 3b45bfe -0.62,
  1.74, 0.12; Felis, three calculations averaged: offset 0.04, RMSE after offset 0.82, tau 0.68).
  No result NOT RELIABLE (lowest overlap 0.140); a window with fewer than 50 independent samples
  in 12/16. Every restraint by `interactions` (VAL 981); complex legs 31 to 36 windows from 30.
  Seen in the run: how the precalculation holds workers (Open items). A2A is being calculated.
- Why: the owner's order (2026-11-22); step 3 and 4 of the plan.
- Refs: PR #8, `benchmarks/results/README.md`, `spikes/benchmark_progress.py` (Felis rows)

### 2026-11-22 — [progress] Plan started: both full benchmark sets once with the present defaults
- What: plan `docs/plans/2026-11-22-full-benchmarks-with-the-present-defaults.md` (in progress).
  TYK2 (16 ligands), then A2A (17 compounds): tier full, one calculation per ligand, eight GPUs,
  in the image built from e77a6c5 (`main` after PR #7; its conda environment is the layer of the
  image of 5e2cf33). No file of the code, the examples or the benchmarks changes: they follow the
  defaults (`restraints.selection: interactions`; the complex leg from 30 windows, the overlap of
  a pair alone, 0.30). The results will replace `benchmarks/results/` and the numbers of
  `docs/wiki/Accuracy.md`. By the owner's order no unit tests, GPU tests or reviews are run for
  this plan. No result yet.
- Why: the owner's order (2026-11-22).
- Refs: the plan, its pull request

### 2026-11-22 — [progress] PR #7 merged on the owner's order: the start of the complex leg
- What: plan `docs/plans/2026-11-21-als-initial-window-design.md` is done (10 steps, two
  independent reviews, six passes of Codex, the last without a finding; nine runs of the TYK2
  example) and its pull request is merged into `main`: there adaptive lambda scheduling of the
  complex leg starts from 30 windows and reads the overlap of a pair alone (threshold 0.30),
  `max_windows` is 100 and the window settings can differ between the legs. Not run with these
  defaults: the A2A example, the subset and full benchmarks.
- Why: the owner's order (2026-11-22).
- Refs: PR #7

### 2026-11-22 — [amendment] Review by Codex of the new defaults: fixes and a correction
- What: review 6007410417 (seven P2), each reproduced. Correction of `docs/configuration.md` and
  of the entry below: an element of the matrix of a stage can reach 0.30, at an end of a stage (at
  most 0.333 among 784 recorded pairs); 26 or 27 of the 29 pairs of the default start read at or
  below 0.30 there in the runs of A (6 by the pair alone), and the run to `max_windows` was of
  harmonic windows. `cufep benchmark run` prints the notes about the file of its example. The
  figure script counts the last exchange, reads results of earlier versions and draws moves rarer
  than 0.001. B and C came from 37 legs, not 33. Declined: an old YAML with `max_windows.complex`
  below 30 is refused with the setting to add. In the image: unit tests 680 passed.
- Why: the review after the push (the working agreement of PR #7).
- Refs: PR #7 (review 6007410417 and its replies), `docs/protocol.md`, `docs/configuration.md`

### 2026-11-22 — [design] The complex leg starts from the windows of mode fixed and reads the overlap of a pair
- What: defaults of `lambda_schedule.adaptive` for the complex leg: `initial_windows` restrain 6,
  discharge 11, vanish the 15 values of `windows.complex.vanish` (3, 5 and 9 until now);
  `overlap_matrix` pair with `overlap_threshold` 0.30 (stage with 0.18 until now). The solvent leg
  is unchanged (5 and 9 windows, stage, 0.18). The examples and the benchmarks set none of these
  and follow the defaults (`cufep plan` of both examples; the smoke tier of both sets, exit 0).
  Not run with them: the A2A example, the subset and full benchmarks. A leg whose threshold is
  not given has that of the matrix it reads (0.18 stage, 0.30 pair; an independent review:
  `overlap_matrix: stage` alone kept 0.30 and went to `max_windows`); a threshold without its
  matrix gets a note. In the image: unit tests 679 passed, GPU tests 25 passed.
- Why: the owner's choice (2026-11-22) of start A from the nine runs of the entry below.
- Refs: PR #7, `docs/configuration.md` (basis), `docs/protocol.md` ("The starts of the complex
  leg that were compared"), `.claude/rules/fep-invariants.md`

### 2026-11-22 — [progress] Three starts of the complex leg on the TYK2 example: nine runs
- What: step 8 of the plan. ejm_31, 5 ns, image of 5e2cf33, three calculations per start with the
  same YAML and seed; complex leg by the overlap of a pair alone, threshold 0.30; kcal/mol,
  experiment -9.54. A (30 windows, those of mode fixed): -9.36, -9.63, -9.33 (standard deviation
  0.17). B (30, denser at vanish 0.7 to 0.9): -10.01, -9.64, -11.71 (1.11). C (59, placed as B):
  -11.43, -6.41, -7.64 (2.62). The default, four runs: 2.09. Standard errors 0.34 to 0.59. Lowest
  overlap 0.081 (C) to 0.153 (A); 0 or 1 round trip in every complex leg. Three runs give a
  standard deviation only roughly. `spikes/m20_replica_exchange_figures.py` draws the moves of
  the replicas. The owner chose A (2026-11-22).
- Why: the owner's hypothesis of 2026-11-21: more initial windows, placed by design.
- Refs: PR #7, the plan (results), `spikes/m19_window_runs.py`, `runs/tyk2_windows_*` (untracked)

### 2026-11-21 — [amendment] Reviews of PR #7 before its runs: fixes; the start of candidate C made again
- What: an independent review (no must-fix) and Codex (ten P2 by reading), each finding reproduced
  first. A start is a candidate to the six decimals cuFEP writes (a recorded start was refused with
  100 candidates). A leg that keeps its `schedule.yaml` says so in its log. One count of independent
  samples for the check and for tables (`counted_samples`). The design script moved windows that
  fell on one candidate upwards: 14 of the 37 inner vanish values of candidate C were up to 0.03 too
  high; a candidate step now holds at most one interval, the rest is shared by weight (B unchanged).
  Documents corrected. Not changed: `cufep plan`, the four decimals of records. In the image: unit
  tests 675 passed, GPU tests 25 passed.
- Why: the whole diff is read by someone who did not write it before the runs of the plan.
- Refs: PR #7 (review 6005834599 and its replies), `spikes/m18_window_design.py`, `docs/protocol.md`

### 2026-11-21 — [progress] The overlap of a pair alone for adaptive lambda scheduling; settings per leg
- What: `lambda_schedule.adaptive.overlap_matrix`: `stage` (the paper's matrix of all windows of a
  stage; the default until the candidates of the plan have run) or `pair` (the two neighbouring
  windows alone; cuFEP's own, the owner's decision). `mode`, `overlap_threshold`, `overlap_matrix`
  and `candidates` take one value or one per leg. `schedule.yaml` keeps the matrix and, with `pair`,
  the overlap of each pair beside the element of the stage. The documents now say that the rule
  spaces a bad section evenly again, so given start values inside one move (the commit of the entry
  below said none is removed). In the image: unit tests 674 passed, GPU tests 25 passed.
- Why: an element of the stage matrix falls when windows get close (harmonic windows: at most
  0.242), so many initial windows or a higher threshold run to `max_windows`; legs set separately.
- Refs: PR #7, the plan, `docs/configuration.md`, `docs/protocol.md` (adaptive lambda scheduling)

### 2026-11-21 — [progress] The start of adaptive lambda scheduling can be given as lambda values
- What: `lambda_schedule.adaptive.initial_windows` takes per stage a number of evenly spaced
  windows, as before, or the lambda values, which need not be evenly spaced and must be candidates;
  the start is written to `schedule.yaml` (`initial_lambda`). A start the precalculation cannot use
  (a value that is no candidate, a number that does not fit on the candidates, more windows than
  `max_windows`) is refused when the configuration is read; a number that did not fit used to stop
  the leg after its pre-equilibration. Defaults unchanged. In the image: unit tests 663 passed,
  GPU tests 25 passed (one GPU).
- Why: the owner's hypothesis (2026-11-21): more initial windows, not evenly spaced; step 3 of the plan.
- Refs: PR #7, `docs/configuration.md` (`initial_windows`), `src/cufep/alchemy/candidates.py`

### 2026-11-21 — [design] `lambda_schedule.adaptive.max_windows` is 100 in both legs
- What: the largest number of lambda windows of a leg in adaptive lambda scheduling goes from 48
  (complex) and 32 (solvent) to 100. Nothing else changes: with the threshold 0.18 the legs of
  the two full benchmark runs had 16 to 30 windows. A leg whose precalculation does not reach the
  threshold now grows to 100 before it ends with its warning.
  Unit tests in the image: 654 passed; GPU tests not run (they set the limit themselves).
- Why: the owner's order (2026-11-21); step 2 of the plan, whose candidates start from more windows.
- Refs: PR #7, `docs/plans/2026-11-21-als-initial-window-design.md`, `docs/configuration.md`
  (`max_windows`)

### 2026-11-21 — [design] Plan: the initial windows of adaptive lambda scheduling, three candidates
- What: the owner's decisions: `max_windows` 100; ALS stays on and starts from more windows that
  need not be evenly spaced; a higher threshold, for which a deficient pair is read from the overlap
  of the two neighbouring windows alone (cuFEP's own; the paper's matrix stays a setting); every
  window setting per leg in the YAML. Three candidates for the complex leg (OpenFE's values; a
  layout by where ALS put windows times the square root of the statistical inefficiency; that
  layout doubled), three runs of the TYK2 example each. Defaults change after the owner picks.
- Why: the complex leg differs between runs (standard deviation 1.9 kcal/mol); in the stored
  benchmark legs 31 of the 41 windows with fewer than 50 independent samples lie at vanish 0.7-1.0.
- Refs: `docs/plans/2026-11-21-als-initial-window-design.md` (not implemented yet), issue #5

### 2026-11-21 — [progress] PR #6 merged on the owner's order: the restraint from interactions
- What: plan `docs/plans/2026-11-21-restraints-from-md-interactions.md` is done (14 steps, an
  independent review, seven passes of Codex, both examples) and its pull request is merged into
  `main`: `restraints.selection: interactions` is the default there. The spread between runs
  (the entry below) was measured and is not explained.
- Why: the owner's order (2026-11-21).
- Refs: PR #6

### 2026-11-21 — [progress] The TYK2 example three more times: 3.9 kcal/mol between runs
- What: on the owner's order, three runs of the example as it is (image of 1b770da, 4 GPUs each,
  the same YAML and seed): -12.23 ± 0.64, -8.84 ± 0.91, -8.33 ± 0.74 kcal/mol; with the run of
  720cdb1 (-12.16, the same code of the sampling): mean -10.39, standard deviation 2.09. The four
  chose the same anchors with the same reference angles; the release of the restraint differs by
  0.02. The spread is in the complex leg (39.34 to 42.95; solvent leg 20.13 to 20.77): 0.8
  kcal/mol at the end of the restrain stage, 1.9 at the end of the discharge stage, 3.6 at the
  end. Within one run the 1 ns blocks of the complex leg range over 5 kcal/mol.
- Why: to measure the spread between runs of the method as it is (issue #5). No cause is established.
- Refs: PR #6, the plan (its section on these runs), `runs/tyk2_spread_1b770da_{1,2,3}` (untracked)

### 2026-11-21 — [progress] Step 14: both examples from the pose that was given
- What: one calculation each with the image of 720cdb1 (4 GPUs, 5 ns of production per window,
  the default `interactions`). TYK2 ejm_31: -12.16 ± 0.32 kcal/mol (experiment -9.54), restraint
  on VAL 981 as in the four earlier runs. A2A 4e: -15.47 ± 1.00 (experiment -12.07), restraint on
  GLU 169; the hydrogen bonds with ASN 253 of the input pose are kept in the MD (648 and 462 of
  800 frames). Overlap criterion met in all legs; a window with fewer than 50 independent
  samples in one leg of each. The same commands again computed nothing again.
- Why: the last step of the plan. With one calculation each and a spread between runs of 2.7
  kcal/mol (TYK2), the runs do not say whether the change of the start moved the values.
- Refs: PR #6, the plan (its section on these runs), `runs/*_interactions_720cdb1` (untracked)

### 2026-11-21 — [amendment] Confirmation passes of Codex (third to fifth): fixes
- What: three passes that confirm the fixes (reviews 6004258602, 6004435142, 6004511116 on PR #6;
  read only). After the last two: the record of a pre-equilibration that holds the solute has no
  `md_ns` (a change of that setting, which such a leg does not read, had refused the run), and the
  files of the two commits that recorded it (720cdb1, 48213b7: the example runs) stay usable;
  `equil.npz` names the precision of the platform where the platform has its own; the documents
  give the lengths with a bilayer and "at most 200 frames" for the RMSD. Not changed, reasons on
  the PR: 4, 16, 19, 29, 30 and two new points about a refusal after a changed setting.
- Why: the owner's order (a review by Codex after fixes; only what needs fixing is fixed).
- Refs: PR #6, the plan (its last section)

### 2026-11-21 — [design] The MD for the restraint starts from the pose that was given
- What: a complex leg with `restraints.selection: interactions` holds the heavy atoms of protein and
  ligand through NVT and NPT (and through `membrane.equilibration_ns` for a bilayer) and runs no
  free MD before its four trajectories; the alchemical run starts from the same configuration.
  `auto`, `manual` and the solvent leg are unchanged. The distance force constant stays 10
  kcal/mol/A^2, also the owner's decision (it is 0.1 to 0.2 of the 1.5 to 2.5 kcal/mol the restraint costs).
- Why: the owner's decision. After 10 ns of free MD two runs of the A2A example had the ligand in
  two states and chose two restraints (ALA 59, ASN 253; -12.14 and -16.85 kcal/mol); the method
  starts its trajectories from the minimised input.
- Refs: PR #6, the plan (its last section), `docs/protocol.md` (steps 1 and 2)

### 2026-11-21 — [amendment] Re-review by Codex: fixes; two runs of the TYK2 example 5 kcal/mol apart
- What: 36 findings by reading, each reproduced before it was changed (88965b8); seven not changed
  (reasons on the PR). The six coordinates of a restraint are measured as its force measures them
  (OpenMM's periodic rule for every displacement); OpenFE's flat-angle rule is asked once, with the
  constants the restraint gets, of the frames, the start and the reference angles; settings of
  records are compared without a tolerance. The TYK2 example ran twice with `interactions`: -10.85
  ± 0.65 (image 0f3aa32) and -5.83 ± 0.75 kcal/mol (fce6929): same anchors and force constants,
  the difference in the vanish stage; code of the alchemical run and analysis unchanged between them.
- Why: the owner's order (a review by Codex after fixes; only what needs fixing is fixed).
- Refs: PR #6 (review 6003995828), the plan (its last two sections), issue #5

### 2026-11-21 — [amendment] Second review (Codex) of the restraint from interactions: fixes
- What: 26 findings by reading (11 P1), each reproduced before it was changed. The nearest image in a
  skewed cell; the six coordinates of a restraint in the image its force measures in; the start held
  to the rules of one configuration; OpenFE's flat-angle rule with the force constants that
  `force_constants: auto` gives (all three selections); a candidate without reference values passed
  over; a fraction of the frames rounded down as written; whole numbers of records compared exactly;
  a restraint tied to its pre-equilibration; residues named as the input names them. Three findings
  not changed (reasons on the PR): a threshold of no frame stays a refusal by the owner's decision.
- Why: the owner's order of 2026-11-21 (a review by Codex after the push).
- Refs: PR #6 (review 6003453011; commits b4b26e6, 9b0f8fd), the plan (its last section)

### 2026-11-21 — [amendment] Review of the restraint from interactions; plain MD in the precision asked
- What: an independent review of `main..f5a77ce` found no input with a wrong number that passes
  every check; its four P2 and four P3 are fixed. The ligand next to the protein is in the image
  of its nearest protein atom (one rule for the interactions, the search of `auto` and the pose
  RMSD); a run asks guest anchors of the ligands whose complex leg it runs; the record of a
  pre-equilibration holds `backend.fallback: none`; `host_max_distance_nm` is documented for every
  selection. Plain MD runs in the precision of the YAML, single too (it ran in mixed then).
- Why: step 13 of the plan; the precision is the owner's decision of 2026-11-21.
- Refs: PR #6 (1739162, 0db38f6, 8b7ba95, 75a1697), the plan (its last section), `docs/configuration.md`

### 2026-11-21 — [design] The default `restraints.selection` is `interactions`
- What: a configuration that names no selection chooses the Boresch restraint from the
  protein-ligand interactions of four unrestrained trajectories of the complex; `auto` (the
  search of OpenFE's protocol, the default until now) and `manual` are selectable. Both
  examples and with them both benchmark sets run so; the smoke tier of a benchmark shortens
  those trajectories. A restraint made with `auto` is refused by a run of the default (another
  selection): give `restraints.selection: auto` to go on with such a directory.
- Why: the owner's decision of 2026-11-21.
- Refs: PR #6, `docs/configuration.md` (`restraints.selection`), `docs/protocol.md` (step 2)

### 2026-11-21 — [progress] `restraints.selection: interactions` can be chosen
- What: the complex leg can choose its Boresch restraint from four unrestrained NPT trajectories
  (3 ns, first 1 ns left out) that start from the end of the pre-equilibration and run as every
  plain MD of the leg does (backend, fallback, the settings of the YAML): ProLIF interactions
  and DSSP per frame, anchors by the rule of Ding et al. (thresholds of the paper as settings,
  the ranking constants of its source), the candidate also held to OpenFE's two rules,
  reference values from histograms. `interactions.json` / `.csv` per leg, `restraint_choice` in
  the results. Default unchanged (`auto`). CPU tests only so far.
- Refs: PR #6, `docs/protocol.md` ("Steps of one leg", step 2), `docs/configuration.md`
  (`restraints.interactions` and its basis), `.claude/rules/fep-invariants.md`

### 2026-11-21 — [amendment] The plain MD of a leg obeys `backend.fallback` and the precision rule
- What: the unrestrained MD of the pre-equilibration moved to stock OpenMM when the backend
  could not run it or failed, whatever `backend.fallback` said, and noted only a failure in the
  result. Now `none` stops the leg with the reason, a backend that cannot run the MD is a note
  of the result too, and the plugin gets mixed precision where double is asked, as in the
  alchemical run (it was given "double", refused it, and stock OpenMM ran the MD).
- Why: found while planning the MD of the restraint, which runs through the same function
  (`unrestrained_md`); a recovery is always in the log and the result.
- Refs: `tests/unit/test_plain_md.py`, `docs/protocol.md` ("Steps of one leg", step 1)

### 2026-11-21 — [design] Plan: the Boresch restraint from the interactions of unrestrained MD
- What: plan started. A new `restraints.selection: interactions`, to become the default: four
  unrestrained NPT runs of the complex (3 ns each, first 1 ns dropped), ProLIF interactions and
  DSSP over their frames, anchors and reference values by the rule of Ding et al.
  (arXiv:2603.22274 v3, sec. 2.1 and 2.4, and its source at commit d6dff91); the present search
  stays as `auto`. The MD runs by the settings of the YAML on the backend of the leg.
- Why: the owner's order of 2026-11-21 (the mode as the default, the source read where the
  paper is silent, both examples run once, a draft pull request).
- Refs: `docs/plans/2026-11-21-restraints-from-md-interactions.md`, issue #5

### 2026-11-21 — [progress] Full TYK2 and A2A benchmarks; accuracy wiki
- What: TYK2 (16) and A2A (17) run once each with the example settings (5 ns per window, commit
  3b45bfe); recorded in `benchmarks/results/`; wiki pages in English and Japanese compare them
  with experiment, FEP+ and Felis. cuFEP: RMSE after removing the mean error 1.74 / 2.26
  kcal/mol, Kendall tau 0.12 / 0.38, mean signed error -0.62 / -4.12; FEP+ 0.47 / 1.08, 0.81 /
  0.59. The report gained Pearson r and a figure ligand by ligand.
- Refs: PR #4, issue #5, `docs/wiki/Accuracy.md`

### 2026-11-20 — [progress] Benchmarks with the settings of the examples
- What: a benchmark set reads its example's `config.yaml` and changes only the input files, the
  ligands and the output directory (smoke also shortens sampling, never lengthening a setting);
  both examples set 5 ns of production per window (default 10 ns). The benchmark report compares
  every ligand with experiment and FEP+, NOT RELIABLE ones included, with signed errors, where a
  leg is below the level of overlap (`overlap_below_level`) and a breakdown of the two groups.
- Why: the owner's order: benchmarks with the example settings, NOT RELIABLE results compared too.
- Refs: PR #4, `docs/plans/2026-11-20-full-benchmarks-and-accuracy-wiki.md`

### 2026-11-20 — [progress] Wording fixes and ruff
- What: the findings of the independent review of PR #2 (README, rules, wrappers, harness
  checks); no decision presented as following a commercial FEP product, enforced by
  `scripts/check_names.py`; ruff 0.17.5 with the rules of fmeta, the code changed to pass it
  (behaviour unchanged: the ASTs of the mechanical steps compared, 558 unit and 17 GPU tests).
- Why: the owner's rule on names of commercial products; lint left from PR #2.
- Refs: PR #3, `docs/plans/2026-11-20-wording-and-lint.md`

### 2026-11-20 — [progress] Development harness and OSS README
- What: `CLAUDE.md` / `AGENTS.md`, `.claude/rules/` (Docker execution, progress log, free-energy
  invariants), SessionStart hook and `PROGRESS.md` with its size check, `docs/plans/`,
  `scripts/in_docker.sh`, CI job `harness`; README in English and Japanese, `CONTRIBUTING.md`.
  `docs/PLAN.md` moved to `docs/plans/2026-11-18-abfe-engine.md`.
- Why: the project's rules lived only in agents' private notes; the README was not written for
  outside users. The owner's rule for these documents: no statement that a decision of cuFEP
  follows or copies a commercial FEP product; such names appear only in accuracy comparisons
  and in citations of sources.
- Refs: PR #2, `docs/plans/2026-11-20-oss-readme-and-harness.md`

### 2026-11-20 — [progress] PR #1 merged: the ABFE engine
- What: the engine of plan revisions 1 to 15 merged into `main` as 31a720e, after the review
  rounds of PR #1. Only published criteria decide (analysis version 10), ALS threshold 0.18,
  REST2 on the pocket by default.
- Refs: PR #1, `docs/plans/2026-11-18-abfe-engine.md`, `docs/protocol.md`

