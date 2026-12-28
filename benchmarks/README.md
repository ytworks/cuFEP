# cuFEP benchmarks

| Set | Target | Source subset | Ligands |
|---|---|---|---|
| `tyk2` | TYK2 kinase (PDB 4GIH) | `jacs_set/tyk2` | 16 |
| `a2a` | Adenosine A2A receptor (PDB 5OLZ), membrane | `gpcrs/a2a_hip278` | 17 compounds (29 states) |
| `jnk1_charge` | JNK1 kinase, RBFE | Ross v1.0 `charge_annhil/jnk1` | 5 states of 3 compounds, 8 edges |
| `thrombin_grandfep` | Thrombin, RBFE | Hui and de Groot | 21 states, 21 edges |
| `thrombin_abfep_holo` | Thrombin, experimental ABFE | Chen et al., holo | 11 ligands, 3 repeats each |

For choosing defaults, follow the [paired comparison plan](../docs/plans/2026-12-29-binding-defaults.md).
The public NPT control, the manually centred water move and the 5 ns absolute
benchmark each differ from an ordinary calculation.

## Published maps

The three new entries use the published input states and directed maps with cuFEP's
force fields. Import both Thrombin sets separately following the [source and licence
notes](THIRD_PARTY/thrombin.md). The imported material stays out of Git and the Docker
build context. The original
JNK1 files are from [Ross v1.0](https://github.com/schrodinger/public_binding_free_energy_benchmark/tree/b93b88882ddd6808d0930d74ff32a3c5c6ef3f5e)
under the MIT licence. File hashes are in `THIRD_PARTY/SHA256SUMS`.

Use the same pinned image and data root throughout. For a frozen run, set `IMAGE` to the
image built from the chosen commit. Replace `cufep` in every command below with
`spikes/run_frozen.sh --work-data` from the repository root. This reads the imported
inputs and settings under `/work` while keeping the installed code in the image.
Without this flag the image uses its bundled data, which omit both Thrombin sets.

```bash
spikes/run_frozen.sh --work-data benchmark plan thrombin_grandfep --protocol rbfe --tier full
```

First check the inputs and generate all configurations without MD.

```bash
cufep benchmark plan jnk1_charge --protocol rbfe --tier full
cufep benchmark plan thrombin_grandfep --protocol rbfe --tier full
cufep benchmark plan thrombin_grandfep --protocol rbfe --tier full --settings benchmarks/protocols/water_swap.yaml
cufep benchmark plan thrombin_abfep_holo --protocol abfe --tier full
cufep benchmark configs jnk1_charge --protocol rbfe --tier full -o runs/jnk
cufep benchmark configs thrombin_grandfep --protocol rbfe --tier full -o runs/control
cufep benchmark configs thrombin_grandfep --protocol rbfe --tier full -o runs/swap --settings benchmarks/protocols/water_swap.yaml
cufep benchmark configs thrombin_abfep_holo --protocol abfe --tier full -o runs/holo
```

**Validation sequence after GPU checks.** Both Thrombin arms use stock OpenMM and NPT
during ordinary MD. The only difference is the complex water move. The matched solvent
legs are copied once, including their samples and restart records. Reuse requires a
fresh target, identical code and inputs, matching solvent conditions and a completed
control. The normal resume checks still apply. An interrupted copy cannot publish a
partial set of edges.

```bash
cufep benchmark run jnk1_charge --protocol rbfe --tier full -o runs/jnk
cufep benchmark run thrombin_grandfep --protocol rbfe --tier full -o runs/control
cufep benchmark reuse-solvent runs/control runs/swap --dry-run
cufep benchmark reuse-solvent runs/control runs/swap
cufep benchmark run thrombin_grandfep --protocol rbfe --tier full -o runs/swap
```

Each full run keeps every edge in the denominator. The 79 distinct legs comprise
21 shared solvent legs, 42 Thrombin complexes and 16 JNK1 legs. The initial
12 windows × 5 ns give 4.74 µs of production before adaptive additions, equilibration
or switching. GrandFEP used 16 windows, one 15 ns complex run and three shared 8 ns
solvent runs per window. Its published results are separate comparators.

For each edge, the paired difference is the new estimate minus the control
recorded at transfer. The identical solvent contribution cancels. With one
repeat the complex covariance cannot be estimated and `difference_se` is
`null`. With multiple repeats the report uses the sample standard deviation
of the paired differences divided by the square root of the repeat count.
`shared_solvent_variance` records the variance of the common solvent mean
in (kcal/mol)².

JNK1 uses `system.use_sdf_experiment: false` for the full network and each
generated edge. The repeated SDF values describe parent compounds. The
report uses the [pH 7.2 solution populations](jnk1_charge/inputs/jnk1_pka.txt),
sums binding constants within each parent and propagates the full state
covariance. After all eight edges qualify it aligns the mean over the three
compounds with their experimental mean and scores those three affinities.
The state edges retain the published Bennett and CCC predictions without
experimental edge errors. For ordinary runs see [combining ligand
states](../docs/state-populations.md).

The report in `rbfe_report.json`, Markdown and CSV distinguishes coverage from
accuracy. The comparison requires the complete map, all planned repeats and full
lengths. Smoke runs and short diagnostics do not qualify. The overlap and sampling
checks are unchanged. The [holo configuration](protocols/thrombin_absolute.yaml)
preserves chain I, including the protonated sulfate, as a whole molecule with NAGL
charges. The ligands still use AM1-BCC. This is a cuFEP parameterization of the public
structure. Its counterion path and the receptor need physical validation before using
the comparison. After GPU validation the full command is
`cufep benchmark run thrombin_abfep_holo --protocol abfe --tier full -o runs/holo`.
Only all 11 ligands with all three full repeats qualify for the report.

To inventory all public maps without launching extra benchmarks, run
`cufep benchmark audit PATH_TO_ROSS_V1 -o runs/audit.json` on the extracted tree.
The cycle rank change is a screening flag. It does not prove that a ring bond is broken
by the chosen atom mapping. Public CSVs do not recover exclusions stored only in FMP.

## TYK2 and A2A

A set runs with the settings of its example (`examples/kinase_tyk2/config.yaml`,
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

By relative calculations (`--protocol rbfe`, tiers `smoke` and `full`; `docs/rbfe.md`, "Benchmarks") a set runs with
the settings of its relative example (`examples/rbfe_tyk2/config.yaml`, `examples/rbfe_a2a_membrane/config.yaml`)
on every compound of the set and the LOMAP network of `cufep rbfe` (TYK2 22 edges, A2A 21), one configuration file
and one calculation per edge; its report compares the dG and the ddG with experiment, FEP+ (the published map,
`edge_predictions_*_out.csv`) and OpenFE (TYK2 only).

The full runs recorded in `results/` used the defaults at the commits listed in `results/README.md`. The accuracy pages of the wiki
(`docs/wiki/Accuracy*.md`) are made from those records.

`*/inputs/` holds unmodified files from the Schrödinger
[public binding free energy benchmark](https://github.com/schrodinger/public_binding_free_energy_benchmark)
(MIT licence, see `THIRD_PARTY/`): protein PDB, ligand SDF with experimental dG
(`r_exp_dg`, kcal/mol), perturbation edges, and the FEP+ per-ligand predictions
(`*_out.csv`, columns `Exp. dG` / `Pred. dG`). `THIRD_PARTY/SHA256SUMS` pins the
downloaded files (retrieved 2026-11-18 from the `main` branch). The FEP+ per-edge predictions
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
