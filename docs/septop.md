# Separated topologies for ring and scaffold changes

Choose this [relative calculation](rbfe.md) for an opening or closing ring,
including a macrocycle, or two binding poses without a common scaffold. The
ligands keep their own connectivity, constraints and conformations. They can
occupy overlapping positions in the input. Give each molecule as a complete
SDF record with explicit hydrogens and a binding pose in the protein frame.

For an ordinary [two-pose calculation](rbfe.md#what-cufep-chooses-for-two-poses),
cuFEP selects SepTop automatically when the topology is omitted and Kartograf
returns no mapped atoms, provided both poses share a protein contact and
overlap in the supplied coordinate frame. It disables the default complex GCMC moves if the
input contains no GCMC settings. An explicit `alchemy.topology: hybrid` requires
a mapping. A partial mapping still selects the hybrid, even for a ring change.
To choose SepTop for such an edge, give the explicit settings below.

The [one-edge TYK2 example](../examples/rbfe_tyk2/one_edge_septop.yaml)
selects ejm_31 → ejm_46 from an existing three-ligand SDF. It demonstrates
the same method on a pair that can also be mapped. From the repository root run

```sh
cufep rbfe plan examples/rbfe_tyk2/one_edge_septop.yaml
cufep rbfe run examples/rbfe_tyk2/one_edge_septop.yaml
```

For a ring opening, supply the protein and two poses as follows.

```yaml
system:
  protein: protein.pdb
  ligands: ligands.sdf
network:
  edges: [[ring, chain]]
alchemy:
  topology: septop
sampling:
  gcmc:
    enabled: false
output:
  dir: runs/ring_opening
```

Replace `ring` and `chain` with SDF titles. Run `cufep rbfe plan config.yaml`
then `cufep rbfe run config.yaml`. For two ligands, omitting the edge selects
SDF order. For a larger network supply every edge. Explicit SepTop skips both
Kartograf and LOMAP. It reports zero shared ligand atoms. Leave GCMC, Water-Swap and
GaMD off for this path. REST2 and the choice of fixed or adaptive windows
remain available. The stock OpenMM and split cuPotential backends use the same
Hamiltonian. The GPU comparison still requires a machine with the plugin.

## How the two complex restraints are selected

An automatically selected SepTop edge uses `interactions`. An explicit
`alchemy.topology: septop` keeps the existing single-pose search. To use
MD on an explicit edge, add the following to the same `alchemy` section.
To request the single-pose search explicitly, set `selection: pose`.

```yaml
alchemy:
  topology: septop
  septop_restraints:
    selection: interactions
    interactions:
      trajectories: 4
      length_ns: 3.0
      discard_ns: 1.0
      frame_interval_ps: 10.0
```

The nested `interactions` settings above show their defaults. They can
be omitted. The [ABFE interaction search](configuration.md) runs separately
in each physical complex, A and B, for every repeat. Each complex has its own
pre-equilibration, followed by four independent unrestrained trajectories.
The defaults therefore add 24 ns of MD per edge and repeat, plus the two
pre-equilibrations. The first 1 ns of each trajectory is discarded. The
distance-based search on those frames is the fallback when no interaction
supplies usable anchors. Failure of both searches stops the leg. The
solvent leg has no additional MD. Planning and dry runs start no MD.

Each of `repeat_<n>/complex/septop_a/` and `septop_b/` contains
`equil.npz`, `restraint_md/trajectory_<i>.npz`, `interactions.json`,
`interactions.csv` and `restraint.json`. The latter gives atom indices in
the physical complex. The complex result records both sources under
`septop.endpoints` and the two restraints in hybrid atom indices under
`septop.restraint_a` and `septop.restraint_b`. cuFEP checks the remapped
anchors in the hybrid pose and after hybrid pre-equilibration. A restart
reuses completed stages only with matching input files, settings, seeds
and starting configurations. Changing the selection or its settings
after starting the restraint MD requires a new output directory.

## Thermodynamic cycle

The direction is ΔG(bind, B) − ΔG(bind, A). cuFEP follows the complex cycle in
[Rocklin, Mobley and Dill (2013), Fig. 2](https://doi.org/10.1063/1.4792251).
Both molecules are present in both legs at every window. There are no bonded
junctions between disappearing groups and a shared core. Each molecule retains
its bonds, angles, torsions, constraints and intramolecular Coulomb and
Lennard-Jones terms, including the force field's 1–4 interactions. The isolated
ligand contributions at the ends cancel between the legs. The two ligands have
no direct nonbonded interactions with one another. As in the mapped path,
charges coupled to the environment enter the periodic PME sum, including
periodic images at intermediate charge states.

cuFEP uses a single exchange coordinate x. The following segment lengths and
quadratic restraint ramps are implementation choices. Each row starts from
the end of the preceding row.

| x | Change |
|---|---|
| 0 to 0.1 | Turn on A's Boresch restraint quadratically. B starts fully restrained and decoupled. |
| 0.1 to 0.4 | Turn on B's soft-core Lennard-Jones interactions with the environment. |
| 0.4 to 0.6 | Transfer the charges from A to B linearly with both molecules at full steric strength. |
| 0.6 to 0.9 | Turn off A's soft-core Lennard-Jones interactions with the environment. |
| 0.9 to 1 | Release B's Boresch restraint with the reversed quadratic ramp. A ends fully restrained and decoupled. |

Ramping the two real-ligand restraints is part of the sampled path. The two
ideal-gas transfers in the paper are evaluated by numerical integration of
the six [Boresch coordinates](https://doi.org/10.1021/jp0217839), using the
same implementation as the absolute calculation. Write
`Rᵢ = −RT ln(8π² V° / Zᵢ)` for release of decoupled ligand i from its
orientational restraint to 1 M. Insertion of B costs −Rᵦ and release of A
contributes Rₐ. The complex Hamiltonian contains a configuration-independent
term

```text
x × (Rₐ − Rᵦ + RT ln(nₐ / nᵦ)).
```

It contributes to the reduced potentials used by MBAR and hence to the
reported ΔG and all partial estimates. It contributes no forces or sampling
variance. **Do not add a second standard-state correction.** The complex
`result.json` records the two restraints, release terms, symmetry contribution
and total offset in kJ/mol under `septop`.

The default nᵢ is 1. If the bound single-pose calculation samples just one of
two symmetry-equivalent orientations of A, set
`alchemy.septop_multiplicity: {ring: 2}` for A named `ring`. This increases
the calculated B minus A affinity difference by RT ln 2. Count only equivalent
orientations excluded by the pose definition. Distinct binding modes with
different energies require separate estimates and population weighting.

In solvent the calculation transforms A to B in one box with one harmonic
distance restraint between a central heavy atom in each ligand. This replaces
the two hydration calculations of Rocklin et al. The zero-length spring uses
4184 kJ mol⁻¹ nm⁻² and unwrapped separation. Integration over translation and
rotation of the decoupled molecule produces the same factor at both endpoints.
The solvent offset is zero. The interaction ramps match the complex leg.

## Construction and limits

The solvent box must accommodate both poses. After placing solvent around A,
cuFEP also removes waters whose oxygen is closer than 0.22 nm to a heavy atom
of B. The two end systems contain the same remaining waters. For coincident
input atoms, B is translated by 0.0001 nm before minimization to avoid a
singularity in the PME exclusion calculation.

For membrane proteins the bilayer is built around ligand A. In the complex,
cuFEP checks ligand B against lipid heavy atoms under periodic boundaries.
A heavy-atom contact closer than 0.24 nm stops preparation. Check both
poses and the membrane placement before rerunning. Receptor cofactors are
excluded from the lipid selection.

The `pose` search uses the prepared input poses. For each
ligand cuFEP tries bonded heavy-atom triples in order of centrality of the
first atom. It tests nearby backbone N–Cα–C triples in either direction
against the existing Boresch geometry rules, using periodic displacements.
The first usable pair of triples supplies the six reference values. The host
distance range (0.5–1.5 nm), flat-angle check (10 kT), collinearity check
and force constants (10 kcal mol⁻¹ Å⁻² and 80 kcal mol⁻¹ rad⁻²) are those
of cuFEP's [Boresch restraint search](configuration.md). This construction
uses no independent MD trajectory to rank the anchors. Check the selected
pose and anchors for flexible ligands. An unusable anchor set stops the leg.

Both molecules are hot in the perturbed REST2 region. For equal formal charges
the exchange of charge alone preserves the total at every x. REST2 scaling
of a charged hot region can change the intermediate system charge. The end
states have unit REST2 scale. A change in formal charge requires the
[co-alchemical water treatment](rbfe.md#charge) and its input restrictions.
For an ordinary calculation with a charge change of ±1 or ±2 e,
omitting `alchemy.charge_change` selects `water_to_ion`.
Charge-changing edges require a soluble system.
The PME contribution to each state's reduced potential is evaluated directly.
The usual overlap, independent sample and connected-window checks apply.

Unit tests compare ring opening against isolated and solvated endpoint systems,
the forces on the coupled ligand, and state energies for macrocyclization and
charge transfer. These are implementation checks. They do not establish
accuracy on a public macrocycle series.
