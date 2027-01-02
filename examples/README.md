# cuFEP examples

Each configuration names a protein PDB, a ligand SDF with the ligands in the pocket and an
output directory. The HSP90 and BRD4 examples read the data in `benchmarks/` directly.
The structures come from the Schrödinger public binding free energy benchmark (MIT
licence, see `benchmarks/THIRD_PARTY/`).

| directory | system | experiment |
|---|---|---|
| `kinase_tyk2/` | TYK2 kinase (PDB 4GIH) with ligand ejm_31 | -9.54 kcal/mol |
| `membrane_a2a/` | adenosine A2A receptor (PDB 5OLZ) with compound 4e, in a POPC bilayer | -12.07 kcal/mol |
| `rbfe_tyk2/` | relative binding free energies (`cufep rbfe`): TYK2 with ejm_31, ejm_46 and ejm_49, three edges in a cycle | -9.54, -11.31, -7.75 kcal/mol |
| `rbfe_a2a_membrane/` | relative binding free energies: A2A in a POPC bilayer with 4e, 4b and 4o, three edges in a cycle | -12.07, -9.96, -11.36 kcal/mol |
| `rbfe_hsp90_kung/` | HSP90 Kung, cmpd_16 → cmpd_13 | -10.33, -10.15 kcal/mol |
| `rbfe_brd41_ash106/` | BRD4 ASH106, cmpd_2 → cmpd_5 | -9.59, -7.64 kcal/mol |

```bash
cufep() { docker run --rm --gpus all --shm-size=16g -u "$(id -u):$(id -g)" -v "$PWD":/work cufep:latest "$@"; }

cufep plan examples/kinase_tyk2/config.yaml     # settings and lambda windows of the run
cufep run  examples/kinase_tyk2/config.yaml     # 5 ns per window, three calculations (the default)
cufep run  examples/membrane_a2a/config.yaml
cufep rbfe run examples/rbfe_tyk2/config.yaml  # relative: docs/rbfe.md
cufep rbfe run examples/rbfe_a2a_membrane/config.yaml
cufep rbfe plan examples/rbfe_hsp90_kung/config.yaml
cufep rbfe plan examples/rbfe_brd41_ash106/config.yaml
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
