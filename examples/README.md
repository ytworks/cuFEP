# cuFEP examples

## One ligand or one edge

Use the files below with the usual commands. You can check the selection with
`cufep plan` or `cufep rbfe plan` before running any MD. The JNK1 example reads
the original files from `benchmarks/jnk1_charge/inputs`.

To see the [complete YAML options](../docs/configuration.md#generate-complete-editable-inputs)
including [overlap or BAR placement](../docs/configuration.md#adaptive-window-placement), run

```bash
cufep init examples/kinase_tyk2/protein.pdb examples/kinase_tyk2/ligand.sdf --full -o abfe.yaml
cufep rbfe init examples/rbfe_tyk2/protein.pdb examples/rbfe_tyk2/ligands.sdf --full -o rbfe.yaml
```

The relative example file has three poses. To select one pair set
`system.ligand_names: [ejm_31, ejm_46]` and `network.edges: [[ejm_31, ejm_46]]`.

With one pose, the whole ABFE file can be `system: {protein: receptor.pdb, ligand: pose.sdf}`.
For one RBFE edge use `system: {protein: receptor.pdb, ligands: pair.sdf}` with two named poses.
Use `network.edges: [[A, B]]` to fix the direction. The ABFE restraint atoms come from MD.
The following two examples also select records and suppress compound assay tags on individual states.

| Calculation | YAML | Production per window |
|---|---|---|
| One charged pose with automatic protocol selection | [JNK1 19a_charg](kinase_jnk1/one_ligand_auto.yaml) | 10 ns × 3 |
| One pair with automatic protocol selection | [JNK1 6a → 19a_charg](rbfe_jnk1/one_edge_auto.yaml) | 5 ns × 1 |
| One neutral ligand with experimental Water-Swap | [TYK2 ejm_31](kinase_tyk2/config_water_swap.yaml) | 10 ns × 3 repeats |
| One directed edge with all defaults | [TYK2 ejm_31 → ejm_46](rbfe_tyk2/one_edge.yaml) | 5 ns × 1 |
| One edge using separate ligand topologies | [TYK2 ejm_31 → ejm_46](rbfe_tyk2/one_edge_septop.yaml) | 5 ns × 1 |
| The same edge with experimental Water-Swap | [TYK2 ejm_31 → ejm_46](rbfe_tyk2/one_edge_water_swap.yaml) | 5 ns × 1 |
| One charge-changing edge with water-to-ion compensation | [JNK1 6a → 19a_charg](rbfe_jnk1/one_edge_charge.yaml) | 5 ns × 1 |
| One charged ligand with a co-discharged counterion | [JNK1 19a_charg](kinase_jnk1/one_ligand_charge.yaml) | 10 ns × 3 |
| One ligand with GCNCMC, BAR placement and side-chain REST2 | [TYK2 ejm_31](kinase_tyk2/config_gcncmc.yaml) | 10 ns × 3 |
| One edge with the same three options | [TYK2 ejm_31 → ejm_46](rbfe_tyk2/one_edge_gcncmc.yaml) | 5 ns × 1 |

These inputs select individual calculations. Use the [benchmark commands](../benchmarks/README.md#published-maps)
for evaluation across the entire map.

With more than two poses the same minimal RBFE file requests a network. Inspect
the full selection with `cufep rbfe plan input.yaml`. Each edge keeps its planned
topology throughout the run. A pair with no mapped atoms must overlap in the
same pocket for automatic [SepTop](../docs/septop.md). Its two physical complexes
use independent MD to choose restraints. In the explicit SepTop example above
add `septop_restraints: {selection: interactions}` under `alchemy` to request this MD.

For a list of optional [nonaromatic rotation axes](../docs/configuration.md#suggested-terminal-flip-axes),
run `cufep rbfe plan examples/rbfe_jnk1/state_populations.yaml --suggest-flip-axes`.

For multiple states, see [population weighting](../docs/state-populations.md).
For two runs that differ in complex water moves, see [solvent reuse](../docs/solvent-reuse.md).

To return to the defaults, start from the original input in a fresh output directory.
In particular, remove the entire `sampling.gcmc` override when switching back from
GCNCMC. A resolved YAML contains the chosen `attempts` and `batch_size` as well as
`ncmc`. The ordinary absolute protocol leaves GCMC off and the relative protocol
enables instantaneous GCMC unless the network involves charge changes, SepTop or Water-Swap.
See [receptor parameters](../docs/receptor-parameters.md)
for both protocols' cofactor, residue template and metal coordination settings.

## Original examples

Each directory holds the only two inputs cuFEP needs, a protein PDB and a ligand SDF with
the ligand in the pocket, plus a configuration that names them and an output directory.
Both structures come from the Schrödinger public binding free energy benchmark (MIT
licence, see `benchmarks/THIRD_PARTY/`).

| directory | system | experiment |
|---|---|---|
| `kinase_tyk2/` | TYK2 kinase (PDB 4GIH) with ligand ejm_31 | -9.54 kcal/mol |
| `membrane_a2a/` | adenosine A2A receptor (PDB 5OLZ) with compound 4e, in a POPC bilayer | -12.07 kcal/mol |
| `rbfe_tyk2/` | relative binding free energies (`cufep rbfe`): TYK2 with ejm_31, ejm_46 and ejm_49, three edges in a cycle | -9.54, -11.31, -7.75 kcal/mol |
| `rbfe_a2a_membrane/` | relative binding free energies: A2A in a POPC bilayer with 4e, 4b and 4o, three edges in a cycle | -12.07, -9.96, -11.36 kcal/mol |

```bash
cufep() { docker run --rm --gpus all --shm-size=16g -u "$(id -u):$(id -g)" -v "$PWD":/work cufep:latest "$@"; }

cufep plan examples/kinase_tyk2/config.yaml     # settings and lambda windows of the run
cufep run  examples/kinase_tyk2/config.yaml     # 5 ns per window, three calculations (the default)
cufep run  examples/membrane_a2a/config.yaml
cufep rbfe run examples/rbfe_tyk2/config.yaml  # relative: docs/rbfe.md
cufep rbfe run examples/rbfe_a2a_membrane/config.yaml
```

For a first look that finishes in minutes, run one calculation and shorten the sampling on the
command line (the result then rests on far fewer samples than the checks of the analysis ask for):

```bash
cufep run examples/kinase_tyk2/config.yaml --repeats 1 --production-ns 0.2 -o runs/tyk2_try
```

Everything a configuration does not name is a default. Among the defaults, the Boresch restraint
of the complex leg is chosen from the interactions between protein and ligand in four short
unrestrained trajectories of the complex (`restraints.selection: interactions`,
`docs/configuration.md`); they run before the lambda windows are chosen, also in the short first
look above.

The A2A configuration switches the membrane on with `membrane: {enabled: true}`. cuFEP then
orients the complex, builds a POPC bilayer around it and hydrates the pocket. Without that
line a system is always simulated in water.

`kinase_tyk2/` also holds four configurations of methods that are off by default and have not been
run on a benchmark set yet (`docs/protocol.md`, "Other paths, another restraint, the receptor"):
`config_paths.yaml` (the restraint switched on in parts while the ligand is decoupled, and softened
torsions of the ligand), `config_lddm.yaml` (a restraint between the centres of groups of atoms, fitted to
the unrestrained complex), `config_lddm_spherical_euler.yaml` (that restraint in spherical coordinates and
Euler angles) and `config_receptor.yaml` (the reorganization of the receptor by confine and
release, with two more legs per repeat).
