# Thrombin benchmark inputs

The two sets have distinct prepared receptors, poses, experimental values and licences.
Import each set locally from the repository root. The source archives and generated files
stay outside version control and the Docker build context.

```bash
scripts/in_docker.sh python -m cufep.benchmarks.import_thrombin thrombin_grandfep
scripts/in_docker.sh python -m cufep.benchmarks.import_thrombin thrombin_abfep_holo
```

For offline use, add `--source-dir runs/thrombin_sources` and place the two originals for
that set in the directory with the filenames below. Their SHA-256 hashes are pinned in
`src/cufep/benchmarks/import_thrombin.py`. A successful import creates `benchmarks/NAME/`
with `protein.pdb`, `ligands.sdf`, `ligands.csv` and `origin.json` (source URLs and file
hashes). Use `--output DIR` to choose another directory. Reimporting leaves an identical
set untouched and refuses to overwrite different files. All energies are in kcal/mol.

## GrandFEP relative benchmark

Chenggong Hui and Bert L. de Groot, [JCTC 2026](https://doi.org/10.1021/acs.jctc.6c00593).
The two supporting archives on Figshare are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

- [ct6c00593_si_001.zip](https://doi.org/10.1021/acs.jctc.6c00593.s001) contains the results.
- [ct6c00593_si_003.zip](https://doi.org/10.1021/acs.jctc.6c00593.s003) contains the structures.

The importer copies `structures/thro/pro_prep/protein.pdb` and
`structures/thro/lig_prep/ligands.sdf` unchanged, keeping all pose names. The receptor
has the authors' Tyr replacement for sulfated Tyr, four disulfides, one sodium ion and
157 waters. The accompanying preparation notes are in `pro_prep/PREPARATION_DEATILS.md`.

The source of the reference values is the Thrombin rows of the two top-level
`*_8_systems_A14Tip3p_kcal.csv` tables. `references.csv` retains both 15 ns ligand predictions
and their uncertainties. `edges.csv` retains all 21 experimental differences, with the
published A to B direction and original precision. The ligand values have five decimal places,
so differences between rounded ligand values can differ from the edge table by up to 0.00001.
`edge_references.csv` gives each 15 ns protein-leg result minus the mean of the three 8 ns solvent
repeats. Both methods share these solvent repeats. The `fepplus_dg_kcal_mol` column is empty.
This map has one independent cycle, through 5, 7b and 7f.

For a separate comparison with a selected flip axis, the terminal phenyl at endpoint B
is attached through atoms 19 and 20 (zero-based SDF indices) in all 21 directed edges.
Use `sampling.terminal_flip.axes: [[B, 19, 20]]` for that comparison. This explicit
selection can turn the destination ring even when it is outside the mapped core, as on
the edges from 5 to 6a and 6b with the default mapper. The published terminal-flip
experiment used a different atom mapping and velocity rule. See the
[relative protocol](../../docs/rbfe.md) for cuFEP's moves.

## Holo absolute benchmark

Wei Chen et al., [JCIM 2023](https://doi.org/10.1021/acs.jcim.3c00013).
The source is the [public ABFEP data](https://github.com/schrodinger/public_ABFEP_data/tree/b20ed06609a9e7947b1609c5f45fb80cc6fc4895)
([MIT licence](https://github.com/schrodinger/public_ABFEP_data/blob/b20ed06609a9e7947b1609c5f45fb80cc6fc4895/LICENSE),
copyright 2023 Schrodinger, Inc.).

- `InputFiles_ABFEP/Congeneric_8proteins_ABFEP/thrombin_holo_pv.mae`
- `Results_ABFEP/Congeneric_8proteins_ABFEP.xlsx`

RDKit converts entry 1 to PDB and all 11 ligand entries to SDF with explicit hydrogens.
The receptor retains sulfated tyrosine 63 on chain I, two sodium ions and 15 waters.
The experimental values and `fepplus_dg_kcal_mol` come from columns C and H of the
`thrombin` sheet. H is the raw mean of the three holo calculations. The shifted sheet,
apo calculations and relative predictions are separate comparisons. The
[authors' preprint](https://www.cambridge.org/engage/chemrxiv/article-details/63a23f6116e9a872d32f81ef)
reports the mean of separately scored repeats. The cuFEP report compares the raw means
from the workbook and also scores these means after centring. These operations give
different RMSE values. See [the receptor treatment](../../docs/receptor-parameters.md)
and [the charge path](../../docs/charged-abfe.md) for the cuFEP choices and their limits.
