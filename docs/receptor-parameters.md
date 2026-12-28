# Modified residues, metal ions and cofactors

ABFE and RBFE use the same receptor preparation. Each extra component remains fully
interacting in the complex at both endpoints and is absent from the solvent leg.
Its chemical state stays fixed while its coordinates evolve under MD. Receptor
cofactors are excluded from the alchemical ligand and from the protein atoms used
to choose restraint anchors. The ABFE receptor-only calculation also retains them.
The solute includes every cofactor, each explicitly coordinated metal centre and
its donors. Their heavy atoms follow the same position restraints as the rest of
the solute during pre-equilibration. Saved solute frames and correspondence between
bilayer and aqueous systems include these atoms. Free ions, water and membrane
lipids stay outside the solute. Existing preparations with user templates or
cofactors that predate this selection require a fresh output directory.

The defaults use the ordinary protein and water files, with no extra components.
cuFEP stops on an unparameterized TYS, TPO, SEP, PTR, CSO or CSS before PDBFixer
can replace it with its parent. The examples below are options for distinct kinds
of input. Relative input paths are resolved from the YAML file.

## Phosphoserine, phosphothreonine and phosphotyrosine

With the default protein file, a minimal ABFE or RBFE input selects the Amber
phosphate parameters when the PDB contains a state listed below and
`forcefield.phosphorylated` is omitted or set to `auto`. Explicit `false` disables this choice.
The six state names are recognized regardless of case and recorded in uppercase.
Use the uppercase name in a custom template for one of these states.
This normalization applies only to those six residue names.
The receptor is resolved before checking named REST2 atoms or the Water-Swap center.
For a benchmark, the choice uses the protein of the set after applying the settings
file. Each member inherits that same recorded choice.
The check skips whole cofactor chains and states already named by custom
templates. It uses the deposited residue names and never infers a protonation
state from pH. To select the paired files explicitly, use the following settings.

```yaml
forcefield:
  protein: amber14/protein.ff14SB.xml
  phosphorylated: true
```

This selects the paired `ffxml/amber/ff14SB.xml` and `phosaa14SB.xml` in
`openmmforcefields`. Their Amber atom type names agree, including phosphorus.
The default OpenMM protein-only XML has a different type namespace. The parameters
are from [Raguette et al. (2024)](https://doi.org/10.1021/acs.jctc.4c00732).

| Residue | Charge −2 e | Charge −1 e, H1P on O1P |
| --- | --- | --- |
| Phosphoserine | SEP | S1P |
| Phosphothreonine | TPO | T1P |
| Phosphotyrosine | PTR | Y1P |

The residue name selects the protonation state. The templates require two peptide
bonds, all heavy atoms, and phosphate oxygens O1P, O2P and O3P. Use the template
atom names, including OG for Y1P and OH for PTR in the installed library. Missing
hydrogens are added according to the template. Unexpected hydrogens, including H1P
in a dianionic template, stop preparation. A terminal modification needs a template
for that terminus.

The [Ross inputs](https://doi.org/10.1038/s42004-023-01019-9)
include older PDB names. Preparation records the conversion of TPO 1HG2 to HG21,
H11 bonded to backbone N to H, the negatively charged second terminal oxygen to OXT,
and the fully specified terminal –NH–CH₃ group labelled ALA to NME. The input
coordinates and elements are retained in these conversions.

Receptor-only checks built all seven phosphate-containing inputs, with charge
−2 e for all twelve modifications. They cover `charge_annhil` CDK2, IRAK4 s2 and
s3 and JAK1, `fragments` JAK2 set 1 and set 2 extra, and `jacs_set` CDK2.
These are unrelaxed structures. In IRAK4 and `jacs_set` CDK2, some new terminal
caps initially lie close to existing hydrogens. A separate minimization moving
only those caps relieved these contacts. Check the minimized structures before
interpreting any simulation. These checks establish no binding accuracy.

## Modified residues in the restraint search

ProLIF sees the peptide and its caps. It infers formal charges and bond orders from
the bonded structure with explicit hydrogens. A covalently bound metal center and
whole cofactor chains stay outside this selection. For example, the TYS of the
Thrombin holo structures is part of cofactor chain I. It cannot serve as a peptide
anchor. A sulfated tyrosine within a protein chain requires its own template.

Tests in the stock OpenMM image check a methylammonium contact near each of the
six phosphate states, a synthetic tyrosine sulfate anion and a coordinated
cysteine donor after removing its zinc partner from the analysis. Moving the
probe away removes the contact. DSSP retains the corresponding backbone columns.
These examples test the inferred chemistry of those states only. Check the
inferred charge and contacts of any new custom template independently.

## A residue or metal complex with its own parameters

```yaml
forcefield:
  residue_templates:
    - parameters/modified.xml
    - parameters/metal_complex.xml
```

Supply a compatible [OpenMM force field XML](https://docs.openmm.org/latest/userguide/application/06_creating_ffs.html)
for each new residue type. The files may contain `Info`, `AtomTypes`, `Residues`,
`HarmonicBondForce`, `HarmonicAngleForce`, `PeriodicTorsionForce` and
`NonbondedForce`. Define the heavy atoms and hydrogens, charges, all internal
`Bond` entries, and peptide `ExternalBond` entries for N and C where appropriate.
Use a distinct PDB residue name of one to three characters for each template.
For a modified amino acid, include the bonded N–CA–C–O backbone. Declare both
peptide junctions on an internal residue, only C at the N terminus and only N
at the C terminus. These junctions require no metal or `coordination_bonds`.
A residue uses the named template even if another residue in the protein has
the same bonded graph and different charges.
Use distinct new type names for new coefficients and the same 1–4 scaling as the
protein. Includes, scripts and replacement of existing templates are refused.
cuFEP checks the named atoms, connectivity, selected template and coverage of the
harmonic bond and angle terms. The source, applicability, torsions, charge model
and validation of user-supplied parameters remain the user's responsibility.

For a single nonbonded ion, cuFEP checks the element and any formal charge in
the PDB against the force field. Specify the oxidation state when it is ambiguous,
for example `2+` or `3+` in columns 79–80 for iron. A metal complex with bonded
terms can be supplied as a single, complete residue with a dedicated ffxml,
including the coordinating atoms. A separate ion with LINK or CONECT coordination
records is refused by default.

## Explicit bonds between a metal and other receptor residues

ABFE and RBFE accept the same optional atom pairs. This example assumes a user
has already prepared dedicated parameters for a zinc centre and its donors.

```yaml
forcefield:
  residue_templates: [parameters/zinc_site.xml]
  coordination_bonds:
    - ["Z:4:ZN", "A:23:SG"]
    - ["Z:4:ZN", "B:71:NE2"]
```

Each pair names the metal first and the coordinating atom second. Use
`chain:residue:atom` from the input PDB. Append an insertion code to the residue
number where needed, for example `A:23B:SG`. The first atom must occupy its own
single-atom residue. The donor must be a heavy atom in a different receptor
residue. Each name must identify one atom. Alternate locations and duplicate
pairs are refused. These bonds cannot cross into the alchemical ligand or a
separately supplied cofactor molecule.

The PDB must already use the names of the dedicated templates. For example,
a user might call the centre MZN and a coordinated cysteine CZS. The template
for MZN in the example needs two `<ExternalBond atomName="ZN"/>` entries,
one per donor. The CZS template needs one `<ExternalBond atomName="SG"/>`
and its peptide junctions at N and C. An internal peptide donor should contain
N, CA, C and O and all side-chain atoms of the specified state. Preserve the
original chain and sequence identifiers in the YAML even when protein preparation
renumbers the chains. A custom residue with a peptide backbone linked to its
chain participates in protein selections, including REST2 and the search for
restraint anchors. The metal itself remains outside these selections.

Use new atom types in the supplied ffxml for both ends of every metal bond.
The files must specify the charge distribution, protonation state, bonded and
nonbonded parameters, and compatible 1–4 scaling. The net charge and chemical
validity of the entire site require independent review. cuFEP never fits the
coefficients, assigns cross-residue bonds by distance or converts ordinary CYS,
HIS or ion templates to metal-bound forms.

The preparation checks the following conditions.

- All external bonds of the supplied templates must be accounted for by peptide
  junctions or explicitly listed pairs. If the PDB supplies LINK or CONECT
  partners for a centre, their set must match the YAML. A PDB without such
  records may use the complete YAML list.
- The prepared topology must contain exactly one bond per pair, including after
  capping and hydrogen addition. Each bond must be excluded from the ordinary
  nonbonded interaction. Harmonic bonds and angles need active coefficients, and
  every four-atom path traversing a listed bond needs a nonzero periodic torsion
  in the system. Models that intentionally omit such torsions require a different
  implementation.
- The parameters and the declared pairs are part of the preparation record.
  Changing the pairs or editing the parameter files requires a new preparation.

Tests use synthetic coefficients. They check the energy change on extending a
metal bond, retention of both peptide junctions for a dedicated sulfur donor,
and the saved complex and solvent systems of both protocols. These tests supply
no physical metal model for any benchmark.

## Complete noncovalent molecules

```yaml
system:
  cofactors: [cofactor.sdf]
  cofactor_chains: ["I"]
forcefield:
  cofactor_charges: am1bcc-nagl
```

Either list can be left empty. For an SDF, use a single connected molecule with
explicit hydrogens, a 3D pose in the receptor frame and the intended formal charges.
Omit this molecule from the protein PDB. For a PDB chain, provide a unique chain ID
and a single model with all atoms, element symbols, formal charges, hydrogens and
all CONECT records. Repeated target serials represent bond orders, as in the
imported Thrombin PDB. cuFEP derives stereochemistry from the supplied coordinates.
No bond is inferred by proximity. The chain cannot share bonds with the receptor.

Each chain followed by each SDF is represented as a single residue X01, X02, …,
in input order. A generated name must not collide with a force-field residue
template. The original residue numbers within such a chain are unavailable
for selection. The force field is `forcefield.ligand`. For these components alone,
`forcefield.cofactor_charges` accepts `am1bcc`, `am1bcc-nagl` or `null` to inherit
`forcefield.ligand_charges`. OpenMM matches residue graphs by element and
connectivity. cuFEP refuses indistinguishable cofactor and ligand graphs, including
different stereoisomers, to prevent unintended charge reuse.

## The absolute Thrombin input

Import the [Chen et al. holo set](../benchmarks/THIRD_PARTY/thrombin.md#holo-absolute-benchmark)
and use [the absolute protocol](../benchmarks/protocols/thrombin_absolute.yaml).
The relevant choices are

```yaml
system:
  cofactor_chains: ["I"]
forcefield:
  ligand_charges: am1bcc
  cofactor_charges: am1bcc-nagl
alchemy:
  charge_change: counterion
sampling:
  rest2:
    region: ligand
```

Chain I runs from GLY54 to TYS63. The imported PDB explicitly contains O3–H3 on
the sulfate and C–HXT on the terminal carbonyl carbon. Replacing TYS with TYR,
using an anionic internal sulfotyrosine template, or adding a peptide cap would
change that structure. The intact chain has 160 atoms, 162 bonds, ten stereocentres
and charge −4 e. The remaining receptor keeps the two sodium ions and fifteen
crystal waters. The [relative Thrombin input](../benchmarks/THIRD_PARTY/thrombin.md#grandfep-relative-benchmark)
has a different receptor and should be prepared separately.

Using OpenFF 2.2.1 for this entire chain with
[NAGL AM1-BCC rc.3](https://docs.openforcefield.org/projects/nagl-models/en/stable/models/openff-gnn-am1bcc-0.1.0-rc3/)
is a cuFEP modelling choice. It avoids the AmberTools AM1-BCC calculation on
the 160-atom chain. The eleven alchemical ligands retain AmberTools AM1-BCC.
This choice preserves the supplied structure but has no demonstrated equivalence
to the original study's force field or accuracy. After preparation, all eleven
complexes and eleven solvent systems were read back and gave finite initial
PME energies and forces on OpenMM Reference. In every complex the −4 e chain
retained the input coordinates and 162 bonds. The chain was absent from each
solvent system. The largest absolute net charge was 1.38 × 10⁻¹⁴ e before
[joint discharge with a chloride ion](charged-abfe.md). This check covered
system construction and energy evaluation only.

## Reusing a preparation

Preparation records include the selected chain IDs, coordination pairs, charge method, protein digest
and SHA-256 digests of the cofactor SDFs, custom ffxml and optional Amber pair.
Changing these inputs invalidates the preparation. Legacy ABFE records without
input metadata remain usable under the original defaults. They cannot satisfy a
request for any new receptor component or template.
