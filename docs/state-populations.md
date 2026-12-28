# Combining ligand states in ABFE and RBFE

Use `analysis.state_populations` when several SDF records describe different
solution states of one compound. cuFEP calculates each state or transformation
as usual and adds one binding free energy per compound. Supply the states, their
poses and the solution populations or pKa values. This option generates no
structures and makes no changes to sampling.

The defaults are `analysis.state_populations: []` and
`system.use_sdf_experiment: true`. Existing YAML files need no changes.
A run without populations keeps its usual tables. It reads experimental dG
from the SDF tags `r_exp_dg`, `exp_dg` or `dG_exp` unless you set
`system.use_sdf_experiment: false`. For both ABFE and RBFE an explicit
`system.experiment` CSV with columns `ligand,dg` takes precedence over those
tags. Use SDF titles and finite dG values in kcal/mol. The file may cover a
subset of the ligands and must include at least one selected ligand.

## Choose the calculation

| Question | Example | Result |
|---|---|---|
| How strongly does one specified state bind? | [ABFE of 19a_charg](../examples/kinase_jnk1/one_ligand_charge.yaml) | Absolute dG of that state |
| How does binding change along one edge? | [RBFE from 6a to 19a_charg](../examples/rbfe_jnk1/one_edge_charge.yaml) | ddG of the two specified states |
| How strongly does compound 19a bind at pH 7.2? | [ABFE of both states](../examples/kinase_jnk1/state_populations.yaml) | Absolute dG of 19a |
| How do three compounds compare at pH 7.2? | [RBFE of all five states and eight edges](../examples/rbfe_jnk1/state_populations.yaml) | dG relative to the mean of the three compounds |

One state cannot supply the affinity of another state. An edge between two
states of the same compound cannot determine a relative affinity between
compounds. If an SDF repeats a parent measurement on each state, disable the
tags even for a single-state or single-edge calculation. With populations
enabled, cuFEP automatically ignores SDF measurements and rejects a
`system.experiment` CSV. Compare experimental affinities at the compound level.

## Specify solution populations

The relative JNK1 example uses the [published pKa file](../benchmarks/jnk1_charge/inputs/jnk1_pka.txt).
The same fields work in an absolute calculation.

```yaml
thermodynamics:
  ph: 7.2
analysis:
  state_populations:
    - {compound: 6a, fractions: {6a: 1.0}}
    - {compound: 19a, deprotonated: 19a_neu, protonated: 19a_charg, pka: 9.46}
    - {compound: 19b, deprotonated: 19b_charg, protonated: 19b_neu, pka: 2.13}
```

Use one entry per unique `compound`. Each state name must match an SDF title
exactly. Quote numeric titles in YAML. Cover every selected state once,
including single-state compounds. The selection comes from the SDF and
`system.ligand_names`. RBFE needs at least two compounds in one connected
state network.

To compare the combined estimates to experiment, add
`compound_experiment: parents.csv` alongside `state_populations` under
`analysis`. Give exactly one finite value in kcal/mol per compound.
For the JNK1 example the table reads

```csv
compound,dg
6a,-7.41
19a,-5.86
19b,-6.30
```

cuFEP checks membership before the run. Only the combined estimates enter
the comparison. The two compound tables include `exp_dg_kcal_mol` and
`error_kcal_mol` (prediction minus experiment). The JSON also includes
`comparison` statistics. No measurement is assigned to an individual state.

For compound tables and ABFE ligand measurements, the resolved YAML points
to a copy of the selected values in the run directory. Its filename includes
a checksum. Keep this file with the run for reanalysis. Editing the original
CSV leaves recorded results unchanged. RBFE records individual ligand
measurements in `network.json`.

* `fractions` maps state names to positive solution fractions that sum to one
  for the compound. For example, `fractions: {tautomer_A: 0.75, tautomer_B: 0.25}`
  specifies a fixed mixture. Provide fractions for coupled equilibria or more
  than two states. Use distinct solution states to avoid counting the same
  population twice.
* `deprotonated`, `protonated` and `pka` specify one two-state equilibrium.
  The deprotonated-to-protonated fraction ratio is 10 raised to
  `thermodynamics.ph - pka`. The protonated state must have one more unit of
  formal charge. In 19b it is the neutral state. The charge check does not
  verify the chemistry of the pair.

For charge changes, keep the [ABFE counterion](charged-abfe.md) or
[RBFE](rbfe.md) settings of the corresponding example when applicable.

## Run and inspect the results

Run these commands from the repository root in the cuFEP image. The two
`plan` commands check inputs without MD.

```bash
cufep plan examples/kinase_jnk1/state_populations.yaml
cufep rbfe plan examples/rbfe_jnk1/state_populations.yaml
cufep run examples/kinase_jnk1/state_populations.yaml
cufep rbfe run examples/rbfe_jnk1/state_populations.yaml
cufep analyze runs/jnk1_abfe_populations
cufep rbfe analyze runs/jnk1_rbfe_populations
```

Both analysis commands read the run's recorded settings and results. Keep the
original inputs available. For population analysis RBFE checks the recorded
network against the full plan, rerunning LOMAP if the edges were automatic.
The ABFE command prints JSON and accepts no
overrides at the run root. Point it at a leg directory for the usual leg
analysis. RBFE prints the network and compound estimates. Add `--write` to
`cufep rbfe analyze` to update its tables.

The run writes `compounds.csv` with `compound`, `dg_kcal_mol`,
`standard_error` and `reference`. The JSON file `compounds.json` records the
input `state_populations`, calculated `solution_fractions`, `ph`,
`temperature_K`, `uncertainty`, `covariance_order` and `covariance` for
complete results. The covariance is in (kcal/mol)². RBFE also includes the
record in `summary.json` under `state_populations`. The original ABFE
state estimates and RBFE edge and state estimates remain in their usual
tables.

Check `complete` before reading the compound values. Incomplete states,
repeats or edges withhold the entire comparison. The JSON gives a `withheld`
reason and the CSV has only a header. Rerunning with populations disabled
also invalidates earlier compound tables. Review the overlap and sample
diagnostics of the underlying legs separately.

## Interpret the estimates

For state binding free energies Gᵢ and unbound fractions pᵢ, the compound
free energy is −RT log Σᵢ pᵢ exp(−Gᵢ/RT). cuFEP uses the run temperature,
sums binding constants in log space and propagates the covariance through
this transformation to first order. It treats the fractions and pKa values
as fixed.

* **ABFE** uses the absolute scale (`reference: absolute`). It assumes
  independent states. One repeat uses the reported standard error of that
  state's binding free energy. Multiple independent repeats use their sample
  standard deviation divided by the square root of the repeat count.
* **RBFE** fits the full state network by maximum likelihood and propagates
  its covariance, including correlations between states. The compound
  estimates are then centred on their own mean (`reference: network`).
  With `compound_experiment`, cuFEP shifts this mean to the experimental
  compound mean (`reference: experiment`) after combining states.
  For a difference B − A use variance C[B,B] + C[A,A] − 2 C[A,B] from the
  compound covariance matrix. The [JNK1 benchmark](../benchmarks/README.md)
  uses the same experimental alignment for scoring.
