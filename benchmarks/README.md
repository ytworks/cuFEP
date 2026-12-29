# cuFEP benchmarks

| Set | Target | Source subset | Compounds | RBFE network | Protocols |
|---|---|---|---:|---|---|
| `tyk2` | TYK2 kinase (PDB 4GIH) | `jacs_set/tyk2` | 16 | LOMAP, 22 edges | ABFE, RBFE |
| `a2a` | Adenosine A2A receptor in a bilayer (PDB 5OLZ) | `gpcrs/a2a_hip278` | 17 (29 states) | LOMAP, 21 edges | ABFE, RBFE |
| `hsp90_kung` | HSP90 Kung (PDB 3RLP) | `waterset/hsp90_kung` | 11 | Published, 19 edges | RBFE |
| `brd41_ash106` | BRD4 with protonated Asp106 (PDB 5I88) | `waterset/brd41_ASH106` | 8 | Published, 11 edges | RBFE |

## Absolute benchmarks

An absolute set runs with the settings of its example (`examples/kinase_tyk2/config.yaml`,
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

Use `--protocol rbfe` for all four sets. The official image includes the data and the examples.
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
