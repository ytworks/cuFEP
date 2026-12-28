# Charged ligands in absolute binding calculations

For an ordinary `cufep run`, provide the protein and a posed ligand with explicit
hydrogens and formal charges. When a selected ligand has nonzero charge and the
choice is omitted, cuFEP selects `counterion` and, for active REST2 with no region
specified, heats the ligand alone. Check `cufep plan` or the run's `auto_report.md`.
An explicit `alchemy.charge_change: reject` still stops the run. A fully expanded
configuration makes this choice explicit.

The following settings pin the experimental protocol. In a mixed SDF, neutral
ligands have no counterion transformation. REST2 settings apply to the whole
selection. A neutral-only selection keeps the original pocket default. Use a
separate directory if changing the selection also changes the sampled region.

```yaml
alchemy:
  charge_change: counterion
sampling:
  rest2:
    region: ligand
  gcmc:
    enabled: false
  relocation_mc:
    enabled: false
  water_swap:
    enabled: false
```

Use a soluble receptor with `receptor_reorganization.mode: "off"`. Use ligand-only REST2
without additional residues or atoms, or switch REST2 off with `sampling.rest2.scale: 1`.
Both the stock OpenMM and cuPotential backends use the same prepared System. To compare
them for a particular ligand on a GPU, run `cufep validate` with the same configuration.

## Charge path

[Mey et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8388617/) describe changing the charge
of an ion to compensate for the ligand charge change. cuFEP makes the following choices.

1. In each prepared box, choose one mobile chloride per positive unit of ligand charge
   or one mobile sodium per negative unit. Only monatomic ions added during solvation are
   eligible. Each choice maximizes the minimum periodic distance to the input atoms
   (including the ligand) and previously selected ions. Selection uses the prepared
   coordinates before equilibration. No extra salt is added. Preparation stops if a box
   has too few suitable ions. Check the box size and `thermodynamics.ionic_strength_M`
   before preparing a new run.
2. Keep each ion's Lennard-Jones parameters, mass and mobility unchanged. In the PME force
   multiply both the ligand and selected ion charges by
   `lambda_electrostatics / sqrt(rest2_scale)`. The coupled endpoint contains physical
   salt. The decoupled endpoint contains the selected ions as neutral Lennard-Jones particles.
   Ligand sterics and internal interactions follow the chosen absolute protocol.
3. Check the sum of the ligand charges against its formal charge and the solvated charge
   against zero. The unscaled PME charge and the coefficient of the shared parameter each
   sum to zero within numerical precision. This also keeps boosted windows neutral.
   cuPotential converts the resulting NonbondedForce with its particle parameter offsets.
4. Use the same ion species, count and Lennard-Jones parameters in the complex and solvent.
   The binding estimate remains the solvent decoupling free energy minus the complex
   decoupling free energy minus the complex restraint release. There is no restraint
   on the ions, ion release term or additional finite-size correction.

## Records and interpretation

`prep/prep.json` records `counterion.complex` and `counterion.solvent`, including zero-based
atom indices, initial separations in nm and ion sigma and epsilon in nm and kJ/mol.
The selected ions are part of the sample conditions checked on restart. Each leg's
`result.json` records `counterion.windows` with the ligand and total PME charges in units
of the elementary charge. Reanalysis uses the recorded states and conditions.

The cycle assumes the ion's discharge free energy cancels between the two bulk solutions.
An initially distant mobile ion can associate with the ligand or receptor. Differences in
the ionic environment and finite periodic boxes may bias the result even at zero total
charge. Check ion contacts and the dependence on box size before drawing conclusions
from a charged series. See [the co-annihilation example in Figure 7](https://doi.org/10.1021/acs.jctc.1c01251)
and [Grundschober and Petrov](https://doi.org/10.1021/acs.jctc.5c00192).

`tests/unit/test_abfe_charge.py` checks charges through the path and independent endpoint
energies and forces for both legs on the Reference platform. Verification of cuPotential
still requires a CUDA machine with the plugin. Run
`scripts/in_docker.sh --gpus 0 python -m pytest -q tests/gpu/test_charged_abfe.py`
there to compare state energy differences and initial forces to tight double-precision PME.
These tests address the Hamiltonian. The accuracy of this protocol on charged binding
benchmarks requires separate validation.
