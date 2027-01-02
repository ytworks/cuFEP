# Relative binding free energies (`cufep rbfe`)

`cufep rbfe` computes the relative binding free energy (ddG) of every edge of a network of ligands and, from
the network, the binding free energy (dG) of every ligand. It shares with the absolute binding free energies
of `cufep run` the backends (the cuPotential plugin by default, stock OpenMM as the fallback), the
preparation of the protein, the bilayer and the water, the pre-equilibration, Hamiltonian replica exchange
with REST2, adaptive lambda scheduling, the GPU scheduler with NVIDIA MPS, and the analysis of a leg (MBAR
and its checks, `docs/protocol.md`, "Checks of the analysis"). Its YAML is its own.

The two are two protocols of one engine of a leg (`src/cufep/engine/`): a leg goes from one end state to the
other through lambda windows, and the engine runs it whatever its states are (the pre-equilibration, the
backend, the windows and the start configurations of their replicas, the replica exchange, the fallback to stock
OpenMM, the analysis of the path). The protocol of the ABFE decouples a ligand (stages restrain, discharge,
vanish); the protocol of a relative leg transforms ligand A into B through a hybrid topology (stage morph). The
result of a leg gives the free energy along its path as `delta_g` (kJ/mol), with the checks of the analysis and
the hybrid topology. The sections that mean the same in both YAMLs are one schema (`CommonConfig`).

```bash
cufep rbfe plan config.yaml      # ligands, edges and atom mappings, without simulating
cufep rbfe run config.yaml       # run (or resume) every edge
cufep rbfe analyze runs/rbfe     # the ddG and dG from the results the legs have; writes nothing
cufep rbfe analyze runs/rbfe --write   # ... and writes edges.csv, ligands.csv and summary.json again, under the
                                       # lock of the directory; refused where the summary holds the ddG of an
                                       # edge, or repeats for which it refused the edge one, and the directory
                                       # not every file that was made from (both legs of each such repeat, the
                                       # record of the prepared edge, the record of the samples where the
                                       # summary has the water moves of a leg from it), or where the summary
                                       # cannot be read and the legs do not give the values of the two tables.
                                       # A leg that a run began and did not finish has no result, and its
                                       # repeat is left out, as by a run
```

`cufep rbfe run` ends with exit code 1 when a leg of this run failed or has no free energy (windows that its
samples do not connect), 0 otherwise (also when some edges have no
ddG yet because only some legs were run, `--leg`). A run in a directory that holds results is refused before it
writes anything if a prepared edge of the network (one it runs, or one whose results it combines) was made
from other inputs or settings (protein, ligands, force
field, solvation, bilayer, cutoff, ionic strength, pH ...), or if a leg it runs has a pre-equilibration, lambda
windows or samples it cannot go on from: made with other settings (the grand canonical moves of water and their
values of the water among them), by a mover of another rule (samples of versions before 2026-11-28, whose moves
left the velocities of an inserted water as they were, are analysed as they are and not extended), or of another
System than this version builds (its checksum; the hybrid System of every leg with samples is built for that
before the run starts, several legs at a time). A leg stopped at the checkpoint of the start of its replica
exchange, before its first sample, is held to the conditions recorded with that checkpoint in the same way where
its start configurations have to be made again. A run is also refused if results that it would combine at its end
without sampling them (those of the edges or legs it does not run) are not what the directory made them from any
more, so that they would be combined without the comparisons made before: the record of the samples from which
the summary has the grand canonical moves of water of a complex leg (a result of an earlier version has them
there) was set aside; the result of a leg that the summary read is gone (not where a run began the leg again and
did not finish it: its `started.json` or `error.json` is there); or an edge has results and no record of its
prepared systems. Each such leg is held to the summary by itself, whatever the other leg of its repeat has now,
and only the repeats that the run combines (`sampling.repeats`); every result the run will combine must be one
that can be read. Where the summary of the directory cannot be
read (truncated, or not the record a run writes), `edges.csv` is the record of every edge with a leg the run does
not sample (the edges it does not run; with `--leg`, every edge): the legs as they are must give the ddG it holds,
since no repeat can be held to a record of its own; `cufep rbfe analyze DIRECTORY --write` makes the summary again
where they do. A result or a record of a prepared edge that cannot be read is named. The
directory, its record of the configuration and the results of its legs then stay as they were.

## Inputs

- `system.protein`: the protein PDB, prepared as for the ABFE (`docs/protocol.md`, "Inputs").
- `system.ligands`: one SDF with every ligand of the network, each with explicit hydrogens and its pose in
  the pocket, all in one frame (as the public benchmark gives them). The atom mapping is made from these
  poses.
- Experimental values (optional): `system.experiment` (a CSV with the columns `ligand` and `dg`, kcal/mol)
  or the SDF tags `r_exp_dg` or `exp_dg`. They set the one constant of the dG that the edges leave, and are
  given next to the results.
- Equal formal charges are supported by default. For a change of ±1 or ±2 e, explicitly set
  `alchemy.charge_change: water_to_ion`. The same choice applies to both legs.
  `cufep rbfe plan` shows the whole network even when this option is off.
  A run checks the requested transformations after applying `--edge`. An edge
  outside that selection can still contribute its previously verified results.

## The calculation of an edge

An edge A -> B has two legs, the complex and the ligand in solvent, each a transformation of A into B along
one coordinate lambda from 0 (A) to 1 (B): ddG = dG(complex) - dG(solvent), with the standard error
sqrt(se_complex^2 + se_solvent^2). The legs of all repeats of an edge must have been made under the same
conditions (temperature, pressure, prepared systems, correction of the dispersion tail: the check of the ABFE),
and each must have its standard error; otherwise the edge has no ddG, says why, and the network is made from the
other edges. The end states A and B are each built in a force field that holds its own ligand alone (two ligands
of one bonded graph in one force field would share the template of one, with its charges).

### Charge conservation

Solvation neutralizes state A. On an edge between ligands with the same
nonzero charge, both physical endpoints must be neutral. Unique atoms can
change charge at different stages and REST2 can scale a charged hot region.
Choose the intermediate path with `alchemy.same_charge_balance`.

- `none` (default) keeps the ordinary hybrid electrostatics. At λ = 0 and 1
  with REST2 scale 1, the absolute system charge must be below 1e-8 e. Every
  intermediate total must be finite and is recorded, even when nonzero.
- `solvent_ions` cancels the residual over one independently added counterion per
  unit of absolute ligand charge. A positive ligand requires chloride, a negative
  one requires sodium. If either leg lacks suitable ions, preparation fails with
  the leg, required count and separation. cuFEP neither adds salt nor changes the
  path. A protein that neutralizes its ligand may leave no counterions at zero salt.
- `mapped_core` distributes the residual over mapped heavy ligand atoms.
  Particle charges enter PME. Separate 1–4 charge products keep the hybrid
  interpolation of the endpoint exceptions.

The two compensating methods require neutrality at every window. These paths
share the same physical endpoints. Sampling efficiency and finite-run error
can differ. Neutral edges retain their existing path.

Both legs record the actual method and any sites in `prep/prep.json`. Changing
the method or the ion cutoff used in a search requires a fresh preparation.
An older preparation that automatically selected `mapped_core` for both legs
can be resumed by explicitly choosing that method. cuFEP checks the original
records, input identities and both endpoint digests and preserves their history.
When resuming a network that used different paths, select the edges that used
the requested method with `--edge`. The other edges keep their recorded methods
for analysis. Their inputs, applicable distance settings and files are still checked.

For a change in formal charge use `alchemy.charge_change: water_to_ion`. One or two
added bulk waters become Cl− for an increase, Na+ for a decrease. The oxygen carries
the ion parameters at B. The other sites lose all nonbonded interactions while the
water masses, constraints and any virtual site stay in place. The chosen water remains
cold. Its original charge distribution fades with the unscaled core coordinate and
its oxygen balances every PME charge coefficient. This compensates even the unique
atoms and hot environment on intermediate windows. Its changing LJ interactions
are in the hybrid soft-core force. The force field of the chosen water supplies
the ion parameters.

Each selected water or ion must initially be at least `alchemy.ion_min_distance_nm`
(default 0.8 nm) from receptor heavy atoms including structural metals and ions,
both ligand poses and the other selections under periodic boundaries. Each leg
tries the farthest site first and backtracks if that would block a valid set.
Only added solvent is eligible. In POPC every site of a selected molecule must
lie beyond the bulk boundary in absolute wrapped z. A water may straddle the
periodic boundary. No restraint holds it there. Site indices belong to A.
A lack of suitable waters fails that edge. There is no change of method for
`water_to_ion`.

When `alchemy.charge_change: water_to_ion` is set, GCMC defaults to **off**
for the entire network, including neutral edges and `--edge` runs. To opt in,
set `sampling.gcmc.enabled: true` for instantaneous moves or supply an active
`sampling.gcmc.ncmc` section for GCNCMC. Water-Swap remains a separate opt-in.
To continue an earlier run that used GCMC, set the flag explicitly. A change
of ensemble requires a new run. GCMC, GCNCMC and Water-Swap exclude transforming
waters from their ghost and move pools. The screening potential
uses the starting water charges and omits the soft-core oxygen LJ interaction.
The full-energy Metropolis correction accounts for the difference. Efficiency
near a mobile ion and GPU stability still need measurement.

The fixed 24-window schedule uses `lambda_schedule: {mode: fixed, windows: 24}`.
Adaptive overlap, BAR and ALS followed by BAR use the same Hamiltonian. The
preparation, window starts, sample conditions and checkpoints bind the calculation
to its charge protocol. Each leg's `result.json` stores `charge.sites`, the total
PME charge at every window and, for mobile sites, the minimum, mean, maximum and
count of the periodic distance to the nearest solute heavy atom and wrapped z in nm.
Neither `none` nor `mapped_core` has a separate ion to track. These paths still need physical
validation. See [the charged benchmark protocols](../benchmarks/README.md).

### Atom mapping

Kartograf (Ries et al., J. Chem. Theory Comput. 2024) maps the atoms of the two poses: atoms at most 0.95 A
apart, hydrogens only onto hydrogens, whole rings only and no ring that changes, no bond broken; its defaults,
which are those of OpenFE's relative protocol. Then OpenFE's rule from perses: where a constrained bond
between two mapped atoms changes its length, or is constrained at one end only, its hydrogen leaves the
mapping.

### Hybrid topology

The rules of the HybridTopologyFactory of OpenFE's relative protocol (openfe 1.13, from perses), with
`turn_off_core_unique_exceptions` (its default since 1.11), quoted in `src/cufep/rbfe/hybrid.py`:

- mapped (core) atoms take the parameters of A at lambda 0 and of B at 1: charges, Lennard-Jones (sigma and
  epsilon of every pair interpolated linearly between its values in A and in B), and bonds, angles and
  torsions of core atoms;
- atoms unique to A lose their charges in the first half of lambda and their Lennard-Jones in the second,
  atoms unique to B gain their Lennard-Jones in the first half and their charges in the second (OpenFE's
  default lambda functions); the Lennard-Jones of a unique atom goes with the soft-core of Gapsys, Seeliger
  and de Groot (J. Chem. Theory Comput. 2012, 8, 2373), alpha 0.85; charges have no soft-core;
- a unique atom keeps all its bonded terms at full strength at both ends (a dummy), in both legs alike; the
  atoms unique to A and those unique to B never interact;
- a pair of core atoms that is an exception of the force field (1-2, 1-3 or 1-4) at one end only, which happens
  only where the atoms between them change (a linker of another length, a ring opened or closed), has its
  charge product and Lennard-Jones interpolated linearly between the exception at that end and the normal pair
  at the other, as OpenFE's hybrid;
- a bonded term that a System has twice counts twice (OpenFE keeps one of them); the bonds, angles and torsions
  of the environment are those of A, and an edge whose B has other ones is refused.
  If both endpoints have torsions, they must agree on whether these terms use
  periodic boundary conditions. All hybrid torsion forces retain that convention.

Junctions (`alchemy.dummy_bonded_terms`, default `separated` since 2026-11-30 by the owner's decision; until then
`all`, every bonded term of a dummy kept, as OpenFE's hybrid topology keeps them; `src/cufep/rbfe/junctions.py`): at
an end the atoms unique
to the other ligand are dummies that keep their bonded terms. The free energy is that of the physical ligand only
if the dummies contribute a constant to the partition function whatever the physical atoms do, and redundant terms
between dummies and physical atoms break that (Fleck, Wieder and Boresch, J. Chem. Theory Comput. 2021, 17, 4403:
"a dummy atom is attached to physical atoms by three nonredundant bonded energy terms"; a naive treatment gave
errors of up to 0.6 kcal/mol in relative solvation free energies at triple junctions, and none that was apparent
at terminal and dual ones). What was measured here (kcal/mol; the record of the plan of 2026-11-28): with `all` the
physical atoms at the junctions of TYK2 ejm_55 -> ejm_54 have another distribution at both ends than in the ligand
alone, with `separated` that of the ligand alone (`spikes/m47_core_distributions.py`); both benchmark sets (the
prepared edges of the records of commit 957a9cf) run with each, one calculation per edge, the other settings the same: root mean square difference from experiment
over the 6 TYK2 edges with a triple junction 0.59 with `separated` against 0.91 with `all` (the same in two more
calculations of each of those edges), over the edges with dual junctions 0.79 against 0.73 (TYK2, 12 edges) and 1.61
against 1.68 (A2A, 16 edges; it has no triple junction), where the two differ by the spread between two
calculations; over all edges 0.74 against 0.78 (TYK2, 22) and 1.47 against 1.52 (A2A, 21); round trips, overlap and
the number of windows as with `all`. With `separated`:

- what a junction is in this hybrid (cuFEP's reading): no term joins atoms unique to A with atoms unique to B, and
  the terms of a dummy are those of its own ligand, so the physical groups on the bridge atom that the rule counts
  are the core atoms bonded to it in the ligand of the dummies;
- terminal junction (one core atom R on the bridge X), the paper's rule: "one can always keep all bond angle
  terms"; of the dihedrals Q-R-X-D, "for one of them [the physical atoms two bonds away from the bridge], all
  dihedral angles reaching into the dummy group(s) can be kept. Any dihedral angle terms that originate from the
  respective other physical atoms and reach into the dummy group(s) have to be deleted";
- dual junction (two core atoms), the paper's first way ("a consecutive bond, angle, and dihedral angle term";
  "To prevent flapping, the periodicity of the dihedral angle term has to be removed"; its calculation TOL2PYR-2:
  "the force constant of the dihedral angle was increased to 100 kcal/mol, its periodicity changed to 1"), with
  the dihedral counted from the second core atom on the bridge: each dummy D on the bridge keeps its bond and its
  angle to one core atom R and gets one dihedral of periodicity 1 and 100 kcal/mol, that of the four atoms D, X, R
  and R' (the other core atom on X: the turn of D about the line X-R, counted from R'), whose minimum is where D
  is in the input structure of its ligand; its other angle to a core atom and every force-field dihedral and
  improper from it into the physical part are deleted, and of the dihedrals of the dummies behind it those that
  end at another core atom than R. The paper's dihedral is consecutive (D-X-R-Q, Q a physical atom on R); to
  close it with R' is cuFEP's own (since 2026-11-30) and keeps the paper's condition: the place of D is given by a
  distance, an angle and a dihedral to three physical atoms, and its contribution is a constant. The reason is
  what the consecutive dihedral did where the atoms on the bridge turn about the bond X-R (below);
- triple junction (three), planar or not: the same three terms. The paper works triple junctions out with angles
  (two of 90 degrees where the physical part is planar; weak ones, 3.55 kcal/mol/rad^2, where it is not, which
  mitigate its effect: "the best one can do"); to anchor the dummy of a triple junction by a bond, an angle and a dihedral is
  cuFEP's application of the paper's condition;
- a deleted term goes to zero towards the end at which its unique atoms are dummies, the added dihedral is on at
  that end only, and at the other end every term is that of the force field. Choices the paper leaves free are
  cuFEP's own: core atoms in the order of their number of bonds (most first), then their number; R and R' are the
  first pair of core atoms on the bridge, in that order, that does not lie on a line with the bridge in the input
  structure of either ligand (the cosine of the angle R-X-R' within 0.9; a rule of construction);
- left as they are and named in the result of the leg (`hybrid.junctions`): more than three core atoms on the
  bridge, dummies bonded to more than one core atom (a ring that closes at one end), and a bridge whose core atoms
  all lie on a line with it.

Why the dihedral is counted from an atom on the bridge. Until 2026-11-30 it was the paper's consecutive one,
D-X-R-Q, and tied D across the bond X-R to Q with 100 kcal/mol and one minimum at every lambda but that of the end
at which D is physical. On TYK2 ejm_55 -> ejm_54 (O-CH3 becomes NH-CH2-CH3) the bridges are the oxygen that becomes
the nitrogen and the methyl carbon that becomes the CH2: the carbon that appears on the latter was held to the
carbonyl carbon beyond the bond N-CH2, so the ethyl group stayed in the rotamer of the input structure in every
window but the last, while the hydrogens of the physical methyl group turned under it (and the hydrogen that
appears on the nitrogen had first been tied to a hydrogen of that methyl group, by another choice of Q). The
distributions of the physical atoms at both ends were those of the ligand alone (`spikes/m47_core_distributions.py`),
but four calculations of the edge gave ddG of -0.17 to +1.55 kcal/mol where four with every term kept gave +0.48 to
+0.72, and its solvent leg alone -9.74 to -8.22 (plan of 2026-11-28, record of item 3). Counted from R', the
dihedral holds the dummy to the atoms of its own bridge, where the angles of the force field hold it once it is
physical, whatever turns on the bonds beyond. (In the paper's example the bridge is a ring atom with its two
neighbours in the ring, where nothing turns on the bond X-R.) The rule that keeps R' off the line X-R reads the
two input structures only, and nothing holds it off that line during a run. With REST2 the added dihedral is
scaled only where R and R' are bonded to each other (a bridge in a ring of three atoms).

Why not the paper's two angles of 90 degrees at a dual junction (its calculations of dual junctions used them):
measured by quadrature over the directions of the dummy (`spikes/out/m45`), its contribution then follows
-ln(sin angle) of the angle between the two core atoms to four digits (0.43 kT between 100 and 140 degrees, against
5.5 kT with every term kept), the Jacobian of two angles to two directions; with a bond, an angle and a dihedral it
is constant. Unit tests hold the rule to its known answers: at a terminal junction the integral over the turn of
the dummy is the analytic constant with `separated` and changes by 2.0 kT with the angle between two physical atoms
with `all`; at a dual and at a triple junction the integral over the directions of the dummy is the same to 1e-9
for physical angles of 105 to 125 degrees and two dihedrals with `separated`, and changes by more than 1 kT with
`all`; a dummy turned together with the atoms of its bridge about the bond X-R has the energy it had, and turned
alone that of the added dihedral.

In the recorded benchmarks (`spikes/m45_junctions_of_a_run.py`, the hybrids of the solvent legs built with the
setting) the 22 TYK2 edges have 47 bridge atoms with dummies: 7 terminal, 28 dual and 12 triple junctions (the
last in 6 edges); the 21 A2A edges have 47: 15 terminal and 32 dual ones. None is left as it is.

How the energy is carried (cuFEP's own; the energies are those of the rules): the NonbondedForce, which the
cuPotential plugin replaces, holds only the charges of the ligand, as particle parameter offsets under the
three electrostatic lambdas and REST2 (`spikes/m36`: the plugin gives the differences between states within
0.037 kT of a System with the charges written in; with `sampling.rest2.region: perturbed` there is a fourth
lambda, that of the charges of the core atoms outside the hot region). The Lennard-Jones of the ligand with its surroundings is a
CustomNonbondedForce on the stock kernels, as in the ABFE, and every pair inside the ligand is computed
explicitly, without cutoff, as the ABFE computes them (`docs/protocol.md`, "Interactions inside the ligand").

### Lambda windows

See [BAR placement and water trajectories](rbfe-windows.md) for redistribution
of the initial windows (`bar`) or the windows chosen by ALS (`als_then_bar`),
and for optional all-window recording and export.

Omit `lambda_schedule` to start both the complex and solvent legs with 12 adaptive windows.
Rounding 12 evenly spaced points to the nearest of 101 candidates gives the initial λ values
`[0, 0.09, 0.18, 0.27, 0.36, 0.45, 0.55, 0.64, 0.73, 0.82, 0.91, 1]`.
The largest initial REST2 scale is 1.45 with the default peak setting of 1.5.
The precalculation adds a window where neighbouring windows overlap by 0.04 or less, following
Midgley et al. (J. Chem. Inf. Model. 2025, 65, 512). The final number and positions of the
windows depend on the overlap in each leg.

Leave `lambda_schedule.adaptive.initial_windows` unset to use 12 windows, limited by the
candidate grid and the cap on the total count. For example, `candidates: 11` gives 11 initial
windows. Adding `max_windows: 10` gives 10. The count is resolved after applying the benchmark
settings and is written to the set and edge configurations.

An explicit count or list of λ values must fit both limits. To start with 9 as in the paper and
the previous default, set `lambda_schedule.adaptive.initial_windows: 9`.

Each leg has its own precalculation (`lambda_schedule.adaptive.legs: each`): 50 ps in each new window in the
solvent leg (the paper's), 500 ps after 500 ps in the complex leg (the values of the ABFE), the windows of an
iteration at the same time on the GPUs of the leg. The paper decides the windows of both legs from the ligand
in solution (`legs: solvent`); in the TYK2 example that left a pair of windows of a complex leg at an overlap of
0.013.

With `lambda_schedule.mode: fixed` alone, both legs use 12 evenly spaced windows at λ = i/11
for i = 0 through 11. Fixed windows do not round to the adaptive candidate grid. To choose
your own, set `lambda_schedule.windows` to a count or list of λ values for both legs, or give
each leg its own with `{complex: ..., solvent: ...}`.

Both modes require at least one intermediate window in each leg when REST2 or GaMD is enabled.
With REST2 the scale must exceed 1 in at least one intermediate window. Both endpoints always
have scale 1. On the default adaptive grid all ten intermediate windows have a scale above 1.
The fixed grid reaches about 1.4545 at λ = 5/11 and 6/11. On resume, cuFEP checks the actual
scales of the saved windows, including windows taken from the solvent leg. It reuses valid
windows. Use `--reschedule` to replace a schedule and start the leg again.

By default, windows that a leg does not choose itself start from the end of its pre-equilibration.
At λ = 0 the atoms unique to B do not interact, so water can occupy their positions. To remove
clashes, cuFEP minimises each window in its own state on stock OpenMM (up to 5,000 iterations,
as in OpenFE). Each window then runs 10 ps of MD on the backend of the leg. The start record
names this backend in `start_backend`. Replica exchange equilibration relaxes the windows further.

With `lambda_schedule.start_configurations: precalculation` such windows start as a precalculation of adaptive
lambda scheduling starts the windows of its first iteration instead: a walk through the windows in order from the
end of the pre-equilibration (`adaptive.walk_ps` in each), then in each window the MD of a window of the
precalculation (`adaptive.equilibration_ps` and `adaptive.window_ps`), on the backend of the leg and with its water
moves, without a minimisation and without recording energies. Given windows and windows that a precalculation
chose then differ in their lambda values alone, which is what a comparison of the two needs (cuFEP's own; a unit
test holds that the given windows are handed the configurations of the same walk, to the bit, in the same states,
and integrate as many steps). The result of a leg gives its MD after the pre-equilibration in ps
(`md_ps`: what made its windows, and its replica exchange), so that a leg with given windows can be given the MD
of one whose precalculation chose them, with `sampling.production_ns` (one number, or one for each leg); where the
record of the start configurations does not tell what made the windows (a leg that kept windows it had), the
number is not given. The start is that of a precalculation that walks (`adaptive.start_configurations: walk`, the
default); with `sequential` the setting is refused. The MD of a window made so is held to the interval of the
barostat as that of a window of a precalculation is (it must hold a move of the barostat), in every leg that gets it
and has a barostat. The complex leg with instantaneous GCMC uses fixed volume during
alchemical sampling. GCNCMC first prepares the windows in restrained NPT and then
fixes a common box. BAR placement always uses NPT.

### Sampling

The hybrid system starts at λ = 0 with ligand A and the atoms unique to B as dummies.
After minimisation, [pre-equilibration](protocol.md#steps-of-one-leg) uses the selected
backend from the first warming step through NVT and NPT. The solvent leg has a further
0.5 ns of MD. The complex leg holds the solute in its pose throughout, including
`membrane.equilibration_ns` for a new bilayer, as OpenFE starts its relative legs
from the minimised input pose. Both legs use the ABFE `sampling.pre_equilibration` settings.
For cuPotential, use a fresh `output.dir` if an older `equil.npz` lacks the initial MD
backend record. `--reschedule` retains that file.

For [Water-Swap and GCNCMC](rbfe-water.md#one-switching-path), only the
NCMC trial uses a separate stock OpenMM Context on the replica's device.
The leg's backend still runs ordinary MD and evaluates both physical endpoints.

Hamiltonian replica exchange applies REST2 to the atoms of the hybrid ligand that the
transformation changes, using the scale from the ABFE `sampling.rest2` settings. Each
window runs 1 ns of equilibration and 5 ns of production, the defaults of OpenFE's
relative protocol. Each edge gets one calculation (`sampling.repeats: 1`).

REST2 on the atoms that a transformation changes (`sampling.rest2.region: perturbed`, the default since 2026-11-30
by the owner's decision; item 4 of the plan of 2026-11-28, issue #27; until then the default was `pocket`, that of
the ABFE: the whole hybrid ligand and the residues around it). What was measured (kcal/mol; the record of the
plan): both benchmark sets run again with this region and the terminal flip moves below, one calculation per edge,
against the records of commit 957a9cf with the pocket hot: the median of the round trips of the complex leg 58 against 8
(TYK2, 22 edges) and 123 against 38 (A2A, 21 edges), that of the standard error of a ddG 0.14 against 0.28 and 0.11
against 0.17, the root mean square difference from experiment 0.78 against 0.89 and 1.52 against 1.66 (a difference
that one calculation per edge does not separate from the spread between two calculations); on two TYK2 edges the
whole ligand hot without the pocket (`region: ligand`) and REST2 off made as many round trips as this region. The
hot region is a part of the hybrid ligand, the same in both legs, and
no residue of the protein (`sampling.rest2.residues` is refused with it). A hot region that is a part of the ligand
is in the literature: Wang, Berne and Friesner (PNAS 2012, 109, 1937, Methods) write that "a proper choice of hot
region would include the ligand and the protein residues surrounding the ligand" and that for the two systems of
the paper "only the residue Val111 or the P1 pyridine ring was included in the hot region"; Liao et al. (J. Chem.
Theory Comput. 2024, doi:10.1021/acs.jctc.4c00954) write that "the REST2 hot atoms are by default limited to the
alchemical ligand atoms only". Neither gives a rule for which atoms those are, so the rule is cuFEP's own
(`perturbed_atoms` in `src/cufep/rbfe/hybrid.py`): the unique atoms of both ligands, and the core atoms that

- are in a bonded term (a bond or a constraint, an angle, a torsion) with a unique atom, the dihedral that
  anchors a dummy with `alchemy.dummy_bonded_terms: separated` among them,
- are in a bond, an angle or a torsion among core atoms that the two ligands do not both have with the same
  parameters (a term is the same whichever way round a ligand lists its atoms: a torsion of four atoms is that
  of the four in reverse), or
- have other Lennard-Jones parameters in the two ligands.

The charge of an atom does not decide: charges are assigned to a ligand as a whole, the charge of nearly every core
atom differs a little between two ligands, and a level for "differs" would be a number without a source. The result
of a leg gives the number of hot atoms, the hot core atoms and the largest difference of the charge of a cold atom
(`rest2` in `result.json`). The scaling is that of the other regions (Wang, Friesner and Berne 2011): a pair of two
hot atoms carries s, a pair of a hot and a cold atom sqrt(s), a pair of two cold atoms 1, and a proper torsion
carries s if its four atoms are hot; the first and the last window are not scaled. If the rule finds every atom of
the ligand, the System is that of `region: ligand`. If it finds no atoms with REST2 enabled,
the leg stops before sampling. Set `sampling.rest2.region: ligand` to heat the entire ligand.

With `sampling.rest2.boundary_torsions: true`, every region scales a proper
torsion by `s^(n/4)` for n hot atoms. This includes the protein boundary of
`region: pocket` and of `region: ligand` with explicit `residues`. The peak
temperature scale must exceed 1. Here s is its reciprocal at that window. This applies to the complete interpolated energy and to terms common to the two
ligands. Improper torsions keep their energy, including terms unique to either ligand
that [GrandFEP scales](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/relative.py#L4507-L4572).
With `region: ligand`, boundary scaling requires explicit protein residues because
no covalent bond connects the ligand to its environment. The two endpoints always have s = 1.
See [the source of the rule](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/relative.py#L3456-L3473).
The default is false. In the leg result, `rest2.torsion_terms_scaled` counts
nonzero scaled proper terms, including interpolated core terms. The subset
with one to three hot atoms is reported as `rest2.boundary_torsions_scaled`.

The [water sampling settings](rbfe-water.md) cover NPT water transfer and fixed-cell
grand canonical insertion and deletion. The [window and trajectory settings](rbfe-windows.md)
cover BAR placement and export of water coordinates.

To use [selective dihedral GaMD](protocol.md#selective-dihedral-gamd), set `sampling.rest2.scale: 1`
and `sampling.gamd.enabled: true`. Each leg boosts the proper torsions of the entire hybrid ligand as
one region. The energy includes the terms specific to A and B with their coefficients at that lambda,
including terms that turn off at a dummy end. Neither the REST2 region nor the ABFE pocket cutoff selects
atoms here. The two ends have zero boost. Each leg therefore needs at least three windows, including
the initial placement of an adaptive schedule. Even if the complex takes the solvent leg's windows,
the two legs calibrate the boost separately. The default water and terminal flip moves remain enabled.

The complex leg uses grand canonical moves of water (`sampling.gcmc`) by default
except in `water_to_ion` networks. As in the ABFE (`docs/protocol.md`,
`src/cufep/sampling/gcmc.py`), water is inserted into and
deleted from a sphere around the heavy atoms of the hybrid ligand (those of A and of B, so that the sphere is one
whichever way the edge is run), in equilibrium with bulk water. The waters farthest from the ligand are ghosts from
the start; the pre-equilibration, with its barostat, settles the cell without them, and the windows and the replica
exchange keep the cell of its last configuration, without a barostat. A ghost has no charge and no Lennard-Jones in
the NonbondedForce and in the Lennard-Jones of the hybrid ligand with its environment. The trials are first
evaluated with a stand-in energy in which each atom of the hybrid ligand has its charge and Lennard-Jones at the
lambda of the window; the one that passes is tested with the full potential of the replica. The solvent leg has no
moves. The windows a leg does not choose itself make the moves in the MD of their start too, on workers and in the
process of the leg alike. `auto` gives the excess chemical potential and the standard volume of the water only at
the conditions they were determined at (298.15 K, 1 bar, 0.15 M ionic strength and a cutoff of 0.9 nm). A run under
others gives its own numbers or switches the moves off. A directory of a version before the moves, run again with
its YAML, is refused before anything is written (the pre-equilibration of its complex legs was made without
ghosts), and says that `sampling.gcmc.enabled: false` continues it as it was made.

Terminal flip moves (`sampling.terminal_flip`, on by default since 2026-11-30 by the owner's decision;
`src/cufep/sampling/terminal_flip.py`): a terminal
aromatic group of the hybrid ligand is turned by half a turn about the bond that joins it to the rest of the
ligand, and the move is accepted with the potential energy of the replica's state (including REST2 or GaMD), so
each window keeps its distribution. A ring whose two orientations differ (a substituent in one ortho or meta
position, a ring atom of another element) is rarely turned by MD in a pocket; the move proposes the other
orientation directly. The method is terminal flip Monte Carlo as SOMD2 implements it (OpenBioSim/somd2,
`runner/_samplers/_terminal_flip.py`: an anchor outside rings, a ring atom as pivot, everything beyond the pivot
turned by a multiple of 360/n degrees taken from the ring, the Metropolis criterion on the potential energy of the
Context, one attempt per cycle). GrandFEP's
[TerminalFlipMC](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/sampler/base.py#L2175)
accepts manually specified rotations and redraws velocities. Its
[`scale_dihe`](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/Script/hybrid.py#L106)
treats dummy torsions by periodicity, retaining periodicity two and impropers.
cuFEP retains its separated dummy bonded terms and automatic half-turn rule (issue #27):

- the axis is a bond in no ring and the pivot an atom of an aromatic ring (the anchor may be an atom of another
  ring, as in a biaryl);
- beyond the axis lies one ring system and atoms in no ring, with fewer heavy atoms than on the side of the anchor
  (the terminal side of the bond is the smaller one; with as many on both sides neither is turned);
- the two ring neighbours of the pivot are not equivalent atoms (a phenyl or a 2,6-dichlorophenyl ring is not
  turned: half a turn gives the configuration it had);
- in the hybrid the anchor and the whole ring system of each ligand are core atoms, the group is terminal in both
  ligands and its orientations
  differ in at least one; the unique atoms of both ligands beyond the pivot turn with the ring;
- the angle is half a turn for every group, fixed when the leg is set up (the exocyclic bond of an aromatic atom
  lies in the plane of its ring); the velocities of the turned atoms are turned with them;
- the atoms are turned where they are in the coordinates of the Context, and none is moved to a periodic image:
  OpenMM computes the constraints and the bonded terms of a molecule from those coordinates as they are, so the
  ligand is whole in them also across the edge of the cell, the turn keeps every constrained distance, and the
  move made twice gives the configuration it started from (accepted by the energies of two configurations alone,
  a move must be its own inverse).

One move per replica is attempted for every `interval_ps` of its MD (2.5 ps: one per iteration), in both legs,
by the replica exchange (the windows of a precalculation and the start of given windows make none). The moves and
their acceptance are in the result of a leg by lambda window (`terminal_flip`), and the samples record the rule,
the interval and the groups. The text of the rule names the move too and changes with it: the move is outside the
System, and a leg does not go on from samples made by another move (those made before 2026-11-30, when every atom
was turned by its nearest image to the pivot, among them). A leg whose hybrid ligand has no such group is sampled as without the setting, and
its samples are those of a calculation without it. In the recorded benchmarks no edge of TYK2 has such a group
and 13 of the 21 edges of A2A have one (`spikes/m40_rbfe_edge_classes.py`).

A second move of a group (`sampling.terminal_flip.opposite_substituent_stays`, on by default with the moves;
cuFEP's own, not in SOMD2's implementation). Half a turn of the whole group carries a hydrogen that is off the axis to the mirrored
side, so a ring with a hydroxyl group opposite the pivot loses the hydrogen bond of that group and is never turned:
on the three A2A edges with a 4-hydroxyphenyl or a 3-chloro-4-hydroxyphenyl ring 0 to 2 of 3880 moves were accepted
in the complex leg (plan of 2026-11-28, record of item 2). With the setting, a group whose pivot is in one ring, of
six atoms, and whose ring atom opposite the pivot (Y) carries one atom outside the ring (X) with atoms beyond it, in
either ligand, has a second move: after the half turn of the group the atoms beyond X are turned by half a turn
about the line through Y and X. Both turns are rigid (bond lengths, the angles at X and constrained bonds are kept),
and the bond Y-X lies near the axis, so those atoms end close to where they were while the ring has turned. The
move done twice gives the configuration it started from, so it is accepted by the same criterion. The two moves of
a group are chosen with the same probability; a leg in which no group has the second move is sampled, and
recorded, as without the setting.

### Membrane proteins

`membrane.enabled` builds the complex leg in a POPC bilayer (Lipid21) as the ABFE does, with the membrane
barostat; the solvent leg is in water. Ligand B is moved with the rigid motion that the building of the
system gave ligand A. With a water of more than three sites the bilayer is built with the 3-site water of the
lipid patch and given the water of the run afterwards, as in the ABFE.

## The network

- Edges: `network.edges`, or the LOMAP network (Liu et al., J. Comput. Aided Mol. Des. 2013; lomap2's
  `generate_lomap_network` with its default score and Kartograf, as the OpenFE benchmark of Baumann et al.
  2026 planned its networks): edges of score 0.4 or more, every ligand in a cycle.
- Cycle closure: the sum of the ddG around every cycle of a cycle basis, with its standard error, as
  numbers without a verdict.
- The two legs of an edge are subtracted only if they treated the bonded terms of their dummies alike
  (`alchemy.dummy_bonded_terms`, as the result of a leg records it from its samples; samples of a version before
  the setting kept every term): the free energy of a leg holds the contribution of its dummies, which is another
  one with each treatment and cancels only between legs of one. A repeat whose legs differ gives no ddG, an edge
  whose repeats differ gives none, and edges that differ give their ddG and no network (the run says what
  differs). An edge without dummies (every atom of both ligands mapped) is the same System with either treatment
  and differs from no other in it, whatever its legs record. A run checks only the legs it runs before it starts, so legs made with another setting by an earlier
  `--leg` or `--edge` of the same directory are found here. The pre-equilibration of a leg (the hybrid System at
  lambda 0, where the atoms unique to B are dummies) records the treatment too, and nothing else is read for such
  a file. A file of a version that did not name it is used only if every record that was made from it, the
  settings of lambda windows or of a replica exchange (its samples, or the checkpoint of its start), tells that it
  was made as the run treats the dummies. These records are read wherever they lie: in the directory of the leg
  (also what a cuPotential run that failed left there, `hrex_failed_cupotential*/`) and in the archives of
  `--reschedule` (`previous_<n>/`) that hold a copy of the pre-equilibration identical to the file. A leg that is
  started anew, also one whose run was interrupted after it had set its windows aside, is so held to the same
  records as before, by the run before it writes anything and by the leg before it sets anything aside. A record
  that cannot be read tells nothing. The configuration kept in the directory does not tell it, since it is that of
  the last run, which can have been one of another edge. If nothing tells it, or the records tell more than one
  treatment, the file is not used (the refusal says so; without the file the leg is pre-equilibrated again).
- The edges combined into cycle closures and dG must have been made under the same conditions (temperature,
  pressure, tail correction, and the grand canonical moves of water of their complex legs: with or without them,
  the same excess chemical potential and standard volume of water, as the samples record them) from the same
  preparation besides their ligands (protein, force field, solvation, bilayer, pH ...), and a ligand of one name
  must be one molecule in all of them; otherwise each edge gives its ddG and the run says what differs, without
  cycle closures and without dG. The repeats of an edge whose complex legs were sampled with other moves give no
  ddG. Whether a complex leg made the moves is known of every result (a result of an earlier version with the
  counts of the moves made them); where the values of the water are not recorded (such a result without its
  samples), the edge is compared by the moves alone and the summary names it and its repeats. The result of a
  complex leg, and with it every repeat and edge of the summary (`water_moves`), also records the rule of the mover
  for the velocities of an inserted water (`velocities_of_an_inserted_water`; none for samples of a version
  before 2026-11-28, `water_rule_not_recorded`; the rule of a result is read from the record of its samples
  alone, so that a result whose HDF5 parts were set aside is still combined). Edges of rules that are known to
  differ are combined into one network, and a note of the summary names the edges of each rule (what the earlier
  rule does to a ddG has not been measured). An edge without a recorded rule is named as one of which it cannot
  be told whether it was sampled under the rule of the edges that record one, which the note names too; a network
  none of whose edges records a rule has a note that says so.
- `edges.csv` gives the lowest overlap of all iterations and that among the samples of the estimate, the two
  checks behind NOT RELIABLE, the window with the fewest independent samples of each leg and the legs below the
  level of the analysis (`few_independent_samples`; Mey et al. 2020), and the LOMAP score of the mapping.
- dG of every ligand, from the edges alone: the maximum likelihood estimate of Xu (J. Chem. Inf. Model.
  2019, 59, 4720), by cinnabar's solver (OpenFE's `openfe gather --report dg`), edges weighted by the inverse
  of their variance. The edges fix the differences between the ligands; the one constant they leave is set
  as relative calculations set it:
  - with experimental values: the mean of the estimates of the ligands that have one is the mean of those
    values (the predictions of the public benchmark of Ross et al., Commun. Chem. 2023, and of the OpenFE
    benchmark of Baumann et al. 2026 are referenced so). The standard error of a ligand is that of its
    estimate against that mean;
  - without any: the mean of all estimates is 0 (cinnabar's output), dG relative to the mean of the network;
    the result says so.

## Benchmarks

`cufep benchmark run NAME --protocol rbfe --tier full` runs the complete network with the settings
of the set's relative example. `--tier smoke` runs the first example edge with shorter sampling.
Use `cufep benchmark plan NAME` to inspect the network and atom mappings before simulation.

| NAME | Compounds | Directed edges | Network |
|---|---:|---:|---|
| `tyk2` | 16 | 22 | LOMAP, in the same directions as OpenFE (IndustryBenchmarks2024, Baumann et al.) |
| `a2a` | 17 | 21 | LOMAP, receptor in a POPC bilayer |
| `hsp90_kung` | 11 | 19 | Published water displacement map, starting with `cmpd_16~cmpd_13` |
| `brd41_ash106` | 8 | 11 | Published water displacement map, starting with `cmpd_2~cmpd_5` |

The two water displacement sets support RBFE only. Their directed edges come from the input maps
with the compound names translated via `ligands.csv`. The original files, including the coordinates
of the input waters and the proton on BRD4 Asp106, are included in the image.

`cufep benchmark configs` writes one file per edge in `<directory>/configs/<edge>.yaml` without
running it. `--settings FILE` applies settings on top of those of the example. The runner executes
each file in order and combines the edge results to estimate the network. For a partial run,
select the desired edges with `--edge A~B` and use the same directory to continue the network.

`cufep benchmark report NAME DIR --protocol rbfe` compares a run
with experiment and the published results (`rbfe_report.md`, `rbfe_report_ligands.csv`, `rbfe_report_edges.csv`,
two figures): the dG of the compounds and the ddG of the edges of every method on the same compounds and edges,
with 95 % bootstrap intervals (for the dG, each method centred on the compounds compared, in every resample), and
for every edge its LOMAP score, its windows, lowest overlap, fewest independent samples, the backend of its legs
and its flags (NOT RELIABLE, few independent samples). The report is made from `summary.json` of the run, so it
can be made again from the files that are kept of a run (`benchmarks/results/`); of a summary of an earlier
version the legs with few independent samples are those the analysis noted in the repeats of each ddG (or, without
its notes, the numbers of the legs against the level of the run), and "not recorded" is said of a leg for which
the summary gives neither. A
directory that is not a run of the set named is refused before anything is written (`benchmarks/README.md`).
The machine-readable `rbfe_report.json` includes the comparison rows, centred dG and direct ddG metrics,
and sampling diagnostics by edge, repeat and leg. The latter include round trips, exchange acceptance
per neighbouring window pair and counts of water moves when the analysis recorded them.

## Ligand–environment dispersion

The default truncates the hybrid interaction at the real-space cutoff.
The environment keeps its own correction. RBFE requires `analysis.lrc: none`.
Remove the obsolete `sampling.record_lrc` key from any old input, even if it
was false. Previously saved results that report a post-sampling correction
are excluded from RBFE network analysis and benchmark scoring.

Set `alchemy.ligand_lj_lrc: true` to include the homogeneous OpenMM long-range
correction of the hybrid LJ interaction groups at each lambda, including volume
changes, exchanges and physical endpoints of water moves. This follows the
[hybrid force option](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/relative.py#L3745-L3752)
with cuFEP's soft core. The leg records `lrc_method: hamiltonian`.

In a fixed cell with grand canonical water moves, cuFEP integrates the
homogeneous correction analytically. OpenMM 8.6.1 can abort during numerical
integration after a ghost mask changes on CUDA. For each ligand–environment
pair the term is 16π ε [σ¹²/(9 r_c⁹) − σ⁶/(3 r_c³)] N/[(N+1)V], with
OpenMM's interaction-group normalization for N particles in volume V.
The interpolated pair parameters and REST2 factor are the same as for
the short-range potential. The analytic form requires the soft core to
end before the cutoff. The sum over identical waters scales with the number
currently interacting, including at both endpoints of insertion or deletion.
The pre-equilibration and NPT legs use OpenMM's volume-dependent integral.
With instantaneous GCMC, the box in `equil.npz` must match the checkpoint
or, in its absence, the starts of the retained windows. With GCNCMC the
fixed cell comes from the restrained window starts in `start_configs.npz`.
This file is required whenever samples or a checkpoint exist. The original
NPT box in `equil.npz` cannot replace the compressed cell.
This check precedes replacement of the run records even if sampling has yet
to start. Restore the matching file or use `--reschedule` to replace the windows.

For a single leg, `cufep analyze LEG_DIR` prints the A-to-B `delta_g` in kJ/mol
and leaves the run files unchanged. The recorded protocol determines whether
the Hamiltonian included the correction.

## Not in this version

- Changes exceeding two elementary charges or changes without an explicit water-to-ion protocol.
- Water relocation moves (`sampling.relocation_mc`) and `membrane.complex_leg: water`, which are of the ABFE.

## All settings and their defaults

The sections `membrane`, `forcefield`, `backend`, `thermodynamics`, `dynamics`, `solvation` and `resources`
are those of the ABFE (`docs/configuration.md`); `sampling` and `analysis` too, with the defaults below.

```yaml
network:
  edges: null
  distance_cutoff: 0.4
  max_path_length: 6
  require_cycle_covering: true
mapping:
  atom_max_distance_A: 0.95
  map_hydrogens_on_hydrogens_only: true
  map_exact_ring_matches_only: true
  allow_partial_fused_rings: true
  allow_bond_breaks: false
alchemy:
  charge_change: none
  ion_min_distance_nm: 0.8
  same_charge_balance: none
  lambda_path: openfe
  softcore_alpha: 0.85
  dummy_bonded_terms: separated   # separated (the terms of Fleck, Wieder and Boresch 2021) | all (every term kept)
  ligand_lj_lrc: false
lambda_schedule:
  mode: adaptive
  windows: 12
  start_configurations: pre_equilibration
  adaptive:
    placement: overlap
    bar_iterations: 5
    bar_exchange_ps: 0.8
    bar_window_ps: 1000.0
    bar_options: {ratio_threshold: 1.4, damping: 0.8, max_shift: 0.08, max_relative_shift: 0.8}
    overlap_threshold: 0.04
    overlap_matrix: stage
    candidates: 101
    initial_windows: 12
    window_ps:
      complex: 500.0
      solvent: 50.0
    equilibration_ps:
      complex: 500.0
      solvent: 0.0
    sample_interval_ps: 0.5
    start_configurations: walk
    walk_ps: 5.0
    max_windows: 100
    legs: each
sampling:
  pre_equilibration:
    complex: {nvt_ns: 0.25, npt_ns: 0.5, md_ns: 5.0}
    solvent: {nvt_ns: 0.1, npt_ns: 0.2, md_ns: 0.5}
  exchange: hrex
  time_per_iteration_ps: 2.5
  seed: 20261118
  checkpoint_interval_ps: 250.0
  trajectory_interval_ps: null
  production_ns: 5.0
  equilibration_ns: 1.0
  repeats: 1                      # one calculation per edge (the ABFE runs three)
  rest2:
    schedule: lambda_linear
    boundary_torsions: false
    scale: 1.5
    region: perturbed             # perturbed (the atoms of the ligand the transformation changes) | ligand | pocket
    pocket_cutoff_nm: 0.4
    residues: []
  gamd:
    enabled: false                # requires rest2.scale: 1
    sigma0_kcal_per_mol: 6.0
    calibration_ns: 1.0
    pocket_cutoff_nm: 0.4         # used only by the ABFE complex leg
  water_swap:
    enabled: false
    radius_nm: 0.85
    ligand_atom: null
  gcmc:
    enabled: true
    ncmc: null                    # {} selects GCNCMC (radius_nm: 0.85, ligand_atom: null)
    interval_ps: 4.0
    attempts: 2500
    batch_size: 1000
    radius_margin_nm: 0.3
    ghost_waters: auto
    excess_chemical_potential_kcal_per_mol: auto
    standard_volume_nm3: auto
  terminal_flip:
    enabled: true
    interval_ps: 2.5
    opposite_substituent_stays: true
analysis:
  lrc: none
output:
  dir: runs/cufep_rbfe
```

## Independent lambda paths and REST2 schedules

`alchemy.lambda_path: openfe` uses the original two-stage path. With `grandfep`,
unique A charges vanish in the first third, steric interactions switch in the
middle third, and unique B charges appear in the last third. Core interactions
and bonded terms still interpolate over the entire path.

`sampling.rest2.schedule: lambda_linear` keeps the temperature a function of
lambda. For `index_square_h` and `index_linear_h`, let u be the window index
divided by the last index. The weights are u(1−u) and min(u, 1−u), respectively.
Divide by the largest weight and interpolate the energy multiplier from 1
to the reciprocal of the requested peak temperature scale. This normalisation
puts the requested peak at the central window for an odd count and at both
central windows for an even count. Index schedules require a scale above one.
After insertion, adaptive placement samples the updated ladder again.
With `placement: als_then_bar`, BAR then redistributes the final ALS windows. Select
the path, schedule, placement and water method independently.

## Basis of the recommended values

| settings | recommended value | basis |
|---|---|---|
| `alchemy.lambda_path`, `sampling.rest2.schedule` | `openfe`, `lambda_linear` | Original cuFEP path and temperature scale. The three-stage and window-index alternatives follow [GrandFEP LambdaOpt](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/mdrun/lambda_opt.py#L104-L159). |
| `lambda_schedule.adaptive.placement`, `bar_*` | overlap. For BAR, 5 rounds, 1000 ps per window and 0.8 ps between exchanges | [LambdaOpt](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/mdrun/lambda_opt.py) with ratio 1.4, damping 0.8 and limits 0.08 absolute and 0.8 relative. cuFEP uses full precision and directly fills missing errors across all pairs. |
| `sampling.water_swap`, `sampling.gcmc.ncmc` | disabled and null | [Hui and de Groot 2026](https://doi.org/10.1021/acs.jctc.6c00593), [switching protocols](rbfe-water.md). Follow the public implementation for 79 interior intervals and the endpoint crossing test. cuFEP uses the cube root of the volume ratio, restrained solute heavy atoms and distinct ghosts. |
| `sampling.rest2.boundary_torsions` | false | [GrandFEP relative.py](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/relative.py#L3456-L3473). Apply the exponent n/4 to proper torsions only, with any cuFEP hot region. |
| `alchemy.ligand_lj_lrc` | false | [GrandFEP hybrid force](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/relative.py#L3745-L3752). OpenMM integral in NPT and the equivalent analytic term for a changing water mask at constant volume. |
| `sampling.trajectory_interval_ps` | null | [GrandFEP base.py](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/sampler/base.py#L1912) wraps molecules. cuFEP stores compressed snapshots and exports per-window DCD and JSONL on demand. |
| `mapping.*` | Kartograf's defaults | Kartograf (Ries et al. 2024); the defaults of OpenFE's relative protocol (since openfe 1.7) |
| `alchemy.charge_change` | none | A change of formal charge requires explicit `water_to_ion`. [Mey et al., §7.2.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC8388617/) discuss co-alchemical ions. The water sites and compensation of each PME coefficient are cuFEP choices. |
| `alchemy.ion_min_distance_nm` | 0.8 nm | cuFEP initial separation for solvent counterions and transforming waters. This construction setting neither restrains the sites nor tests trajectory quality. |
| `alchemy.same_charge_balance` | none | For equal charges, keep the standard hybrid path and neutral physical endpoints. [Petrov et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10809403/) discuss avoiding net-charge changes. The two optional intermediate compensation methods are cuFEP choices. |
| `alchemy.softcore_alpha` | 0.85 | Gapsys et al. 2012; OpenFE's `softcore_alpha` |
| `alchemy.dummy_bonded_terms` | separated | the owner's decision of 2026-11-30 (plan of 2026-11-28, issue #27): the terms of Fleck, Wieder and Boresch 2021 (three nonredundant terms per dummy), with the dihedral that anchors a dummy of a dual or triple junction counted from an atom on its bridge, which is cuFEP's own ("Hybrid topology" above, with what was measured); `all` keeps every bonded term of a dummy, as OpenFE's hybrid topology does, and was the default until then |
| `network.*` | LOMAP, score 0.4, every ligand in a cycle, paths of at most 6 edges | lomap2's defaults of `generate_lomap_network`, with which the OpenFE benchmark (Baumann et al. 2026) planned its networks |
| `lambda_schedule.adaptive.initial_windows` | 12 windows | The owner's choice on 2026-12-26 after [comparing initial window counts](plans/2026-12-25-rbfe-initial-windows.md) at 5 ns per window. Both targets had lower ΔG and ΔΔG RMSE at 12 than at 9. The paired 95% intervals for the changes included zero. |
| `lambda_schedule.adaptive.overlap_threshold`, `candidates`, `overlap_matrix` | 0.04, 101 candidates, the matrix of the stage | Midgley et al. 2025 |
| `lambda_schedule.adaptive.legs` | each | the owner's choice of 2026-11-25: the paper's (`solvent`, the windows of the ligand in solution for both legs) left a pair of windows of the ejm_31 -> ejm_49 complex leg of TYK2 at an overlap of 0.013 (where a precalculation of the solvent leg of another run had added a window); each leg its own precalculation, as the ABFE |
| `lambda_schedule.adaptive.window_ps`, `equilibration_ps` | solvent 50 ps and 0; complex 500 ps after 500 ps | the solvent leg: the paper's; the complex leg: the values of the ABFE, measured on TYK2 (`docs/protocol.md`, "What was measured on TYK2") |
| `lambda_schedule.windows` | 12 windows | The owner's choice on 2026-12-26 to use the same default count in fixed mode. The accuracy comparison used adaptive schedules. |
| `lambda_schedule.start_configurations` | pre_equilibration | windows a leg does not choose start from the end of its pre-equilibration, minimised in their own state, as OpenFE minimises every replica; `precalculation` (the start of the windows of the first iteration of adaptive lambda scheduling, Midgley et al. 2025, for given windows) is cuFEP's own, for comparisons of given windows with chosen ones |
| `sampling.production_ns`, `equilibration_ns` | 5 ns, 1 ns per window | OpenFE's relative protocol |
| `sampling.repeats` | 1 | the owner's decision of 2026-12-05: the absolute calculation runs three by default, a relative one one calculation per edge |
| `sampling.gcmc.enabled` | true in the complex leg, false for `water_to_ion` | The original RBFE default follows the owner's decision of 2026-11-28. The charged protocols use explicit opt-in pending GPU validation of transforming waters with moves (PR #108). Other settings follow the ABFE water model in `docs/configuration.md`. |
| `sampling.terminal_flip.enabled`, `interval_ps` | true; 2.5 ps | the owner's decision of 2026-11-30 (plan of 2026-11-28, issue #27): over the 21 A2A edges, 13 of which have a group the moves turn, the root mean square difference from experiment was 1.66 kcal/mol without the moves and 1.56 with them, one calculation each (two calculations with the moves on an edge that ends in an asymmetric ring differed by 0.5 to 0.6); one attempt per replica and iteration of the default length, as SOMD2 attempts one move per cycle of its replica exchange |
| `sampling.terminal_flip.opposite_substituent_stays` | true | the owner's decision of 2026-11-30; cuFEP's own second move ("Sampling" above), for rings whose substituent opposite the pivot has a hydrogen off the axis: with it the complex leg of 4o -> 4e accepted 31 moves where it had accepted none, and moved by +0.42 kcal/mol (kT ln 2 is 0.41) |
| `sampling.rest2` | 1.5 at λ = 0.5 (1.45 on the default initial grid), region `perturbed` | REST2 (Wang, Friesner and Berne 2011) for relative binding free energies: Wang, Berne and Friesner, PNAS 2012, 109, 1937; the scale is that of the ABFE (`docs/configuration.md`). The region `perturbed` (the atoms of the ligand that the transformation changes; the rule is cuFEP's own, "Sampling" above, with what was measured) is the owner's decision of 2026-11-30; `pocket`, the default of the ABFE, was that of a relative run until then, and the benchmark records of commit 957a9cf (in the tree of commit 773cb0f) are of it; those in `benchmarks/results/` are of `perturbed` |
| `sampling.gamd` | off | The [settings and basis of the ABFE](configuration.md#selecting-gamd). cuFEP chooses the whole hybrid ligand for both legs so the same region covers the two end states of the transformation. |
| `analysis.lrc` | none | OpenFE's `use_dispersion_correction: False` for the hybrid |
| the constant of the dG (no setting) | the mean of the experimental values, else the mean of the network | the dG of the public benchmark (Ross et al. 2023) and of the OpenFE benchmark (Baumann et al. 2026) are referenced to the mean of the experimental values; cinnabar gives estimates of mean 0 |
