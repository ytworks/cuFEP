# cuFEP benchmarks

| Set | Target | Source subset | Compounds | RBFE network | Protocols |
|---|---|---|---:|---|---|
| `tyk2` | TYK2 kinase (PDB 4GIH) | `jacs_set/tyk2` | 16 | LOMAP, 22 edges | ABFE, RBFE |
| `a2a` | Adenosine A2A receptor in a bilayer (PDB 5OLZ) | `gpcrs/a2a_hip278` | 17 (29 states) | LOMAP, 21 edges | ABFE, RBFE |
| `hsp90_kung` | HSP90 Kung (PDB 3RLP) | `waterset/hsp90_kung` | 11 | Published, 19 edges | RBFE |
| `brd41_ash106` | BRD4 with protonated Asp106 (PDB 5I88) | `waterset/brd41_ASH106` | 8 | Published, 11 edges | RBFE |
| `thrombin_core` | Thrombin | `jacs_set/thrombin_core` | 11 | Published, 14 edges | ABFE, RBFE |
| `thrombin_grandfep` | Thrombin | GrandFEP, local import | 21 | Published, 21 edges | RBFE |
| `thrombin_abfep_holo` | Thrombin | Chen et al., local import | 11 | — | ABFE |
| `jnk1_charge` | JNK1 kinase | `charge_annhil/jnk1` | 3 (5 states) | Published, 8 edges | RBFE |
| `cdk2_charge` | CDK2 kinase | `charge_annhil/cdk2` | 3 (4 states) | Published, 6 edges | RBFE |
| `a2a_charge_4o`, `a2a_charge_4f`, `a2a_charge_4e` | A2A in POPC | `gpcrs/a2a_hip278` | 1 each (2 states) | Published deprotonation, 1 edge each | RBFE pilot |

## Charged ligands

These sets are for validation. No physical accuracy result is available yet.
Ross Thrombin, JNK1 and CDK2 use the MIT-licensed
[b93b888 revision](https://github.com/schrodinger/public_binding_free_energy_benchmark/tree/b93b88882ddd6808d0930d74ff32a3c5c6ef3f5e).
The A2A pilots use the original files in `a2a/inputs/`. The manifest
`THIRD_PARTY/SHA256SUMS` pins the inputs and curated records. To audit all the Ross
maps from a local copy of that revision, run the following command at the repository root.

```bash
scripts/in_docker.sh python -m cufep.benchmarks.audit runs/ross-v1/public_binding_free_energy_benchmark-b93b88882ddd6808d0930d74ff32a3c5c6ef3f5e -o runs/benchmark_inputs/audit.json
```

The audit found 2,283 directed edges in 92 maps, including 769 with the same nonzero
charge and 95 with a change of charge. The selection here has 52 RBFE edges and 22 ABFE
ligand calculations across the separate sources.

- **Thrombin** has +1 ligands. RBFE uses the default solvent-ion balance. ABFE discharges
  a chloride ion with the ligand in both legs (`alchemy.charge_change: counterion`).
  Ross and Chen retain the sulfated peptide on chain I, each in the source's chemical
  state. These protocols use `forcefield.cofactor_charges: am1bcc-nagl` for that peptide.
  GrandFEP uses the published Tyr substitution and original pose names. Import
  the two optional sets separately using the [source and licence instructions](THIRD_PARTY/thrombin.md).
  GrandFEP requires noncommercial use. The importer checks the originals and records
  the local files in `origin.json`. Keep these files under `runs/benchmark_inputs/`.
- **JNK1** and **CDK2** use the original directed maps, including neutral edges.
  `water_to_ion` applies to changes of ±1 or ±2 e. CDK2 retains phosphothreonine.
  The protocols use the pH values in the published pKa files, 7.2 for JNK1 and 7.5
  for CDK2. The curated SDF omits the parent assay tags. The compound and state IDs
  are in `ligands.csv`. A complete map supplies the state free energies and their
  covariance. For each compound the report computes
  `−RT log Σᵢ pᵢ exp(−ΔGᵢ/RT)`, using solution fractions from the two-state pKa
  equilibria, then centres the compounds on the experimental mean. Propagation
  includes the state covariance and treats pKa as fixed. The published CDK2
  predictions for compound 39 differ by 0.01 kcal/mol between rows. The comparison
  uses the predominant state `39charg` (−8.23 kcal/mol) and keeps both source rows.
  Bennett and CCC predictions are separate state-edge comparisons. A missing edge
  prevents compound scoring.
- **A2A** has three independent deprotonation pilots, for 4o, 4f and 4e D. Each
  has one measured parent. The report gives transformation diagnostics without an
  experimental state difference or a compound ranking.

The full protocols under `protocols/` request 5 ns per window and one calculation per
edge for RBFE, 10 ns and three repeats per ligand for ABFE. They disable GCMC and use
REST2. Charge-changing maps start with 24 adaptive windows. Benchmark configurations
record the input hashes in `configs/benchmark.yaml`. Resume with the same set, protocol,
inputs and settings. Use separate directories for the different Thrombin sources.
After a restart, the absolute report keeps outstanding ligands in the denominator
and leaves their estimates blank until their results are current again. Failed or
unfinished calculations prevent a full-set accuracy comparison.

### GPU validation recipe

Use a clean checkout of the commit to be tested and its frozen GPU image. Record the
commit and image ID. Import the optional inputs first. The commands below use host GPU
numbers 0–6. Each command gives its run a private group of devices and runs both legs.
Run a block only when the previous jobs have finished and their checks have passed.
First run the charged GPU tests on stock CUDA and cuPotential. Check that the
plugin tests actually ran. These cover matched energies and forces, a charged
REST2 pocket, 4 fs HMR NPT at both deletion points for water → Na⁺, and water
moves with a checkpoint restart. The first pilot block then creates files and
launches three jobs (2 + 2 + 3 GPUs).

```bash
export IMAGE="cufep:$(git rev-parse --short HEAD)"
docker image inspect --format '{{.Id}}' "$IMAGE"
scripts/in_docker.sh --image "$IMAGE" --gpus 0 python -m pytest -q -rs tests/gpu/test_charged_*.py
```

```bash
GPUS=0 spikes/run_frozen.sh benchmark configs thrombin_core --protocol rbfe --tier full -o runs/pilot/ross
GPUS=0 spikes/run_frozen.sh benchmark configs jnk1_charge --protocol rbfe --tier full -o runs/pilot/jnk1
GPUS=0 spikes/run_frozen.sh benchmark configs thrombin_abfep_holo --protocol abfe --tier full -o runs/pilot/chen
GPUS=0,1 spikes/run_frozen.sh rbfe run runs/pilot/ross/configs/set.yaml --edge '6a~1d' &
ross=$!
GPUS=2,3 spikes/run_frozen.sh rbfe run runs/pilot/jnk1/configs/set.yaml --edge '6a~19b_charg' --edge '6a~19a_charg' --edge '19b_charg~19a_charg' &
jnk1=$!
GPUS=4,5,6 spikes/run_frozen.sh run runs/pilot/chen/configs/set.yaml --ligand 6a &
chen=$!
for pid in "$ross" "$jnk1" "$chen"; do
  wait "$pid" || echo "Pilot $pid failed"
done
```

Inspect each exit and leg result, including the recorded charge, compensation sites,
overlap and independent sample counts. Repeat the JNK1 +2 transformation in reverse
as a separate −2 check outside the published map. CDK2 and membrane pilots can use
the remaining devices.

```bash
GPUS=0 spikes/run_frozen.sh benchmark configs cdk2_charge --protocol rbfe --tier full -o runs/pilot/cdk2
GPUS=0,1 spikes/run_frozen.sh rbfe run benchmarks/protocols/jnk1_minus_two.yaml --edge '19a_charg~19b_charg' &
reverse=$!
GPUS=2,3 spikes/run_frozen.sh rbfe run runs/pilot/cdk2/configs/set.yaml --edge '39neu~39charg' &
cdk2=$!
GPUS=4,5,6 spikes/run_frozen.sh benchmark run a2a_charge_4o --protocol rbfe --tier full -o runs/pilot/4o &
a2a=$!
for pid in "$reverse" "$cdk2" "$a2a"; do
  wait "$pid" || echo "Pilot $pid failed"
done
```

Compare the two equal-charge paths on the same Ross edge. Keep the inputs,
sampling settings and GPUs of the first pilot and use a fresh output directory.
Check the recorded methods in both legs of both runs. If the first run selected
`mapped_core` automatically, it cannot serve as the solvent-ion comparison.
Inspect ΔΔG and its uncertainty, overlap, effective samples per window and the
mobile ion distances. In a separate JNK1 run enable the product's default GCMC
explicitly because the benchmark overrides it. Check the active water counts
and the exclusion of the transforming waters.

```bash
printf 'alchemy:\n  same_charge_balance: mapped_core\n' > runs/pilot/mapped.yaml
GPUS=0 spikes/run_frozen.sh benchmark configs thrombin_core --protocol rbfe --tier full --settings runs/pilot/mapped.yaml -o runs/pilot/ross-mapped
GPUS=0,1 spikes/run_frozen.sh rbfe run runs/pilot/ross-mapped/configs/set.yaml --edge '6a~1d'
printf 'sampling:\n  gcmc:\n    enabled: true\n' > runs/pilot/gcmc.yaml
GPUS=0 spikes/run_frozen.sh benchmark configs jnk1_charge --protocol rbfe --tier full --settings runs/pilot/gcmc.yaml -o runs/pilot/jnk1-gcmc
GPUS=2,3 spikes/run_frozen.sh rbfe run runs/pilot/jnk1-gcmc/configs/set.yaml --edge '19b_charg~19a_charg'
```

For the full sets, run these two queues concurrently (4 + 3 GPUs). Each queue
stops on the first failed command. Inspect both statuses and the generated reports,
including incomplete edges and repeats, cycle closures and sampling diagnostics.
Rerun a stopped command with the same output directory to resume.

```bash
(
  set -e
  for name in thrombin_core thrombin_grandfep jnk1_charge cdk2_charge a2a_charge_4o a2a_charge_4f a2a_charge_4e; do
    GPUS=0,1,2,3 spikes/run_frozen.sh benchmark run "$name" --protocol rbfe --tier full -o "runs/full/rbfe/$name"
  done
) &
relative=$!
(
  set -e
  for name in thrombin_abfep_holo thrombin_core; do
    GPUS=4,5,6 spikes/run_frozen.sh benchmark run "$name" --protocol abfe --tier full -o "runs/full/abfe/$name"
  done
) &
absolute=$!
wait "$relative" || echo "RBFE queue failed"
wait "$absolute" || echo "ABFE queue failed"
```

## Absolute benchmarks

The TYK2 and A2A absolute sets run with the settings of their examples (`examples/kinase_tyk2/config.yaml`,
`examples/membrane_a2a/config.yaml`; `src/cufep/benchmarks/registry.yaml`): everything in that
configuration but the input files, the choice of ligands and the output directory (the smoke tier
also shortens the sampling, never lengthening a setting of the example, and runs one calculation per ligand; the
other tiers three, the default). The example's protein is the set's protein file and its ligand is one of the set's
records.

`cufep benchmark configs` writes these settings as one configuration file per compound into `<directory>/configs`
(`--settings FILE`, `--repeats` and `--gpus` put settings on top); `cufep benchmark run` writes them if the directory
has none and runs them one after another, each as a run of that compound alone, the next compound prepared on the
processor while one runs. The same command again continues a set that was stopped; other settings are refused with
what differs.

## Relative benchmarks

Use `--protocol rbfe` for the relative sets. The official image includes the data and the examples
apart from the two optional Thrombin imports.
The `smoke` tier shortens sampling and runs the first edge of the example. The `full` tier uses all
compounds, with one file and one calculation per edge. TYK2 and A2A use LOMAP. HSP90 and BRD4
use the ordered, directed edge lists in their original `*_edges.csv` files. Their first edges are
`cmpd_16~cmpd_13` and `cmpd_2~cmpd_5`, respectively. Use `--edge` to select edges of a full run.

Run these commands inside the official image. Replace `hsp90_kung` with `brd41_ash106` for BRD4.

```bash
cufep benchmark list
cufep benchmark plan hsp90_kung --protocol rbfe
cufep benchmark run hsp90_kung --protocol rbfe --tier smoke
cufep benchmark configs hsp90_kung --protocol rbfe --tier full -o runs/hsp
cufep benchmark run hsp90_kung --protocol rbfe --tier full -o runs/hsp
cufep benchmark report hsp90_kung runs/hsp --protocol rbfe
```

Use `--parallel-edges` with `--protocol rbfe` to schedule the selected edges as one network.
All selected inputs are prepared first. The default processes one edge at a time.
Set `--settings FILE` and `--gpus` when first creating the files. Repeating the run in the
same directory uses the saved files. Each benchmark report compares dG and ddG with experiment,
FEP+ (the published map, `edge_predictions_*_out.csv`) and OpenFE where included (TYK2).
The report contains Markdown, CSV tables and scatter plots when estimates are available.
`rbfe_report.json` includes the underlying rows, cuFEP's centred compound metrics and direct
edge metrics, and the per-repeat sampling diagnostics recorded in the summary. For each leg
these include neighbouring exchange acceptance and round trips. Counts of water moves and
occupancy are available for methods recording them.

## Sources and curation

The two water displacement sets use
[revision b93b888](https://github.com/schrodinger/public_binding_free_energy_benchmark/tree/b93b88882ddd6808d0930d74ff32a3c5c6ef3f5e).
Their PDB files, SDF files, metadata and maps are from `fep_benchmark_inputs/structure_inputs/waterset`.
The ligand and edge predictions come from the corresponding `waterset` directories under
`21_4_results/ligand_predictions` and `21_4_results/edge_predictions`. The latter files have an
`edge_predictions_` prefix here to keep both sets of predictions together. The BRD4 input PDB
specifies protonated Asp106 via HD2. Both sets retain the crystallographic water records of the
input and the original ligand coordinates. Names such as `cmpd 2 (methyl)` become `cmpd_2`
within a set. The `sdf_record` column retains the complete name used by the input map and results.
Each compound in these sets has one neutral record. To reproduce the curated SDF and CSV files
for all sets, run `scripts/in_docker.sh python -m cufep.benchmarks.curate` from the repository root.

The full runs recorded in `results/` used the defaults at the commits listed in `results/README.md`. The accuracy pages of the wiki
(`docs/wiki/Accuracy*.md`) are made from those records.

`*/inputs/` holds unmodified files from the Schrödinger
[public binding free energy benchmark](https://github.com/schrodinger/public_binding_free_energy_benchmark)
(MIT licence, see `THIRD_PARTY/`): protein PDB, ligand SDF with experimental dG
(`r_exp_dg`, kcal/mol), perturbation edges, and the FEP+ per-ligand predictions
(`*_out.csv`, columns `Exp. dG` / `Pred. dG`). `THIRD_PARTY/SHA256SUMS` pins the
downloaded files (TYK2 and A2A retrieved 2026-11-18 from the `main` branch). The FEP+ per-edge predictions
(`edge_predictions_*_out.csv`, from `21_4_results/edge_predictions/`, columns `Exp. ddG`, `Bennett ddG`,
`CCC ddG` and their errors) were retrieved on 2026-11-25 for the relative examples (`examples/rbfe_*`).

`tyk2/inputs/openfe_dg_tyk2.csv` and `openfe_edges_tyk2.csv` are the published results of OpenFE on this
set (OpenFE 1.0.1, relative hybrid topology protocol, 11 lambda windows of 5 ns, three repeats per edge, the
22 edges of a LOMAP network): the header and the rows whose `dataset_name` is
`tyk2_genentech/jacs_set_tyk2/results_data`, unchanged, of `combined_pymbar3_calculated_dg_data.csv` (SHA256
f2c9b6e30a5b9d2ba51b51813d8bdf5f3c6c2c42281a2d2eb555c96e25edf27d) and `combined_pymbar3_edge_data.csv` (SHA256
7df72fba96afaf57669a0e3f60003efd902d1bc37e04f956be788e5991b73ddd) in
`industry_benchmarks/analysis/processed_results/` of
[IndustryBenchmarks2024](https://github.com/OpenFreeEnergy/IndustryBenchmarks2024) v1.0.0 (Baumann et al.,
Zenodo, doi:10.5281/zenodo.17245550; MIT licence, copyright 2024 Open Free Energy, see `THIRD_PARTY/`),
retrieved on 2026-11-27. Their dG are referenced to the mean of the experimental values. The project published
no result for A2A, so the relative A2A benchmark is compared with experiment and FEP+ alone.
