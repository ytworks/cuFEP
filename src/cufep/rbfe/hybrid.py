"""Hybrid topology of two ligands, for relative binding free energies.

The energy of every state is that of the HybridTopologyFactory of OpenFE's relative protocol
(openfe 1.13, ``openfe/protocols/openmm_rfe/_rfe_utils/relative.py``, from perses) with
``interpolate_old_and_new_14s=True`` (OpenFE's ``turn_off_core_unique_exceptions``, its default since
1.11) and the soft-core Lennard-Jones of Gapsys, Seeliger and de Groot (J. Chem. Theory Comput. 2012,
8, 2373) with alpha 0.85 (OpenFE's ``softcore_LJ: gapsys``, ``softcore_alpha``).

Atom classes (OpenFE's words). The ligand of state A is the *old* ligand, that of state B the *new* one.
    environment   everything that is not a ligand atom: the same atoms, with the same parameters, in both
    core          ligand atoms mapped onto each other: the parameters of A at lambda 0, those of B at 1
    unique old    ligand atoms of A that are not mapped: interacting at lambda 0, not at 1
    unique new    ligand atoms of B that are not mapped: not interacting at lambda 0, interacting at 1

The hybrid System has the atoms of System A in their order, then the unique new atoms.

Bonded terms (OpenFE's rules)
    * bonds and angles of core atoms only: force constant and length (angle) interpolated linearly with
      ``lambda_bonds`` (``lambda_angles``); a term that exists in one end state only has the force
      constant 0 in the other, with the length of the one it has;
    * torsions of core atoms only: a term present in both end states (same atoms, periodicity, phase and
      force constant) stays as it is; one present in one end state only goes off (or on) linearly with
      ``lambda_torsions``;
    * every term with a unique atom, and every environment term, stays on at full strength throughout:
      the unique atoms are dummies that keep their bonded terms at the end where they do not interact,
      in both legs alike. With ``dummy_bonded_terms="separated"`` the angles and torsions between dummies and
      physical atoms that the rule of Fleck, Wieder and Boresch (2021) removes at a junction go to zero towards
      the end at which their unique atoms are dummies, as a core term of one end does, and a dummy on a bridge
      with two or three core atoms gets one dihedral that is on at that end only (:mod:`cufep.rbfe.junctions`).

Nonbonded terms (OpenFE's rules)
    * charges: core q_A + lambda_electrostatics_core (q_B - q_A); unique old q_A (1 -
      lambda_electrostatics_delete); unique new q_B lambda_electrostatics_insert;
    * Lennard-Jones with the environment and between ligand atoms: epsilon and sigma of a pair
      interpolated linearly between its values in A and in B (Lorentz-Berthelot mixing of the
      parameters of each end; a unique atom has epsilon 0 at the end where it does not exist) with
      ``lambda_sterics_core`` for a pair of core (and environment) atoms, ``lambda_sterics_delete`` for a
      pair with a unique old atom and ``lambda_sterics_insert`` for one with a unique new atom; for the
      last two the soft-core of Gapsys: below r_LJ = alpha ((26/7) sigma^6 lambda')^(1/6), with lambda'
      the lambda_sterics_delete of an old pair and 1 - lambda_sterics_insert of a new one, the potential is
      continued as OpenFE writes it (``_nonbonded_custom``);
    * pairs inside the ligand that are exceptions of the force field (1-4 pairs and those cuFEP's force
      field excludes): a core pair has its charge product and its sigma and epsilon interpolated linearly
      with lambda_electrostatics_core and lambda_sterics_core (the values of an end state where the pair is
      not an exception are those of the normal pair); a pair with a unique old atom has charge product
      times (1 - lambda_electrostatics_delete) and its Lennard-Jones switched off by
      lambda_sterics_delete with the soft-core; a pair with a unique new atom the same with insert;
    * other pairs inside the ligand: the product of the two charges, Lennard-Jones as above;
    * a unique old and a unique new atom never interact.

Layout (cuFEP's own, so that the cuPotential plugin, which replaces only the ``NonbondedForce``, carries
only charges; ``docs/plans/2026-11-25-rbfe.md``, ``spikes/m36``):
    ``NonbondedForce`` (group 0)
        the environment as in System A; every ligand atom with its charge through particle parameter
        offsets under the three electrostatic lambdas and no Lennard-Jones; every pair of ligand atoms an
        exception without charge and Lennard-Jones.
    ``CustomBondForce`` "cufep_ligand_coulomb" (group 0)
        the Coulomb energy of every pair of ligand atoms (unique old x unique new excepted) as the rules
        give it. No cutoff: the pair at its nearest image, and the NonbondedForce keeps its other images
        in reciprocal space, so that this is the Ewald energy of the pair, as in the ABFE
        (``docs/protocol.md``, "Interactions inside the ligand").
    ``CustomNonbondedForce`` "cufep_hybrid_lj" (group 1)
        Lennard-Jones of the ligand with the environment, OpenFE's expression, interaction groups (core,
        environment), (unique old, environment), (unique new, environment).
    ``CustomBondForce`` "cufep_ligand_lj" (group 5)
        Lennard-Jones of every pair of ligand atoms (unique old x unique new excepted), no cutoff (OpenFE
        cuts the pairs that are not exceptions at the cutoff; the ABFE keeps them all, ``docs/protocol.md``).
    core bonds, angles and improper torsions (group 4), core proper torsions (group 5).

Groups: 0 is an exact quadratic in the charges, so in each linear interval of the charge schedule an exact
quadratic in lambda (and with REST2 in (lambda sqrt(s), sqrt(s))). The default path has two intervals,
GrandFEP's path three. Both use the same forces. Groups 1, 4 and 5 are evaluated per lambda value
(:mod:`cufep.rbfe.states`).

REST2 (Wang, Friesner and Berne 2011) as in the ABFE (``cufep.alchemy.factory``): the hot region is the
whole hybrid ligand and the environment atoms ``rest2_atoms``. Charges of hot atoms carry sqrt(s): the
three electrostatic lambdas are lambda sqrt(s) (the ABFE folds sqrt(s) into lambda_electrostatics the same
way) and the base charges of the ligand carry an offset under rest2_dq; the Lennard-Jones of the ligand
with the environment carries sqrt(s) per hot atom; the pairs inside the ligand and the proper torsions of
the hot region carry s.

``rest2_region="perturbed"`` heats a part of the ligand only, and no atom of the environment
(:func:`perturbed_atoms` for the atoms). A pair of two hot atoms carries s, a pair of a hot and a cold atom
sqrt(s), a pair of two cold atoms 1, and a proper torsion carries s if its four atoms are hot, as in the
whole-ligand region. The charge of a cold core atom is q_A + ``lambda_electrostatics_core_cold`` (q_B - q_A),
under a lambda that does not carry sqrt(s); the Lennard-Jones pairs inside the ligand are in three forces
(two hot atoms: group 5; one: group 6, "cufep_ligand_lj_mixed"; none: group 4, "cufep_ligand_lj_cold"), and
the core proper torsions that are not all hot join the improper ones in group 4. Group 0 is then, in each
interval, an exact quadratic in lambda for each power of sqrt(s) up to the second. If the rule finds every
atom of the ligand, the System is that of the whole-ligand region.

An equal-charge edge normally keeps the unmodified charge path, including non-neutral intermediate
states. When compensation is enabled, the sum of each independent charge offset is cancelled, including
those of REST2 and of the separate insertion and deletion stages. On equal-charge edges, the compensating
charge goes on cold salt ions or mapped heavy atoms and vanishes at both physical ends. On a
charge-changing edge it goes on the oxygens of selected cold waters. Their neutral water charge
distribution fades linearly with x. Each O becomes an ion at B, retaining its water's masses,
constraints, internal exclusions and any virtual site. All changing Lennard-Jones pairs remain
in group 1. Compensating individual offsets and supporting two waters are cuFEP's choices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.alchemy.factory import (
    MAIN_GROUP,
    ONE_4PI_EPS0,
    REST2_DQ,
    REST2_DS,
    SOFTCORE_GROUP,
    AlchemyError,
    _move_hot_torsions,
)

LAMBDA_ELECTROSTATICS_CORE = "lambda_electrostatics_core"
LAMBDA_ELECTROSTATICS_DELETE = "lambda_electrostatics_delete"
LAMBDA_ELECTROSTATICS_INSERT = "lambda_electrostatics_insert"
LAMBDA_STERICS_CORE = "lambda_sterics_core"
LAMBDA_STERICS_INSERT = "lambda_sterics_insert"
LAMBDA_STERICS_DELETE = "lambda_sterics_delete"
LAMBDA_BONDS = "lambda_bonds"
LAMBDA_ANGLES = "lambda_angles"
LAMBDA_TORSIONS = "lambda_torsions"
ELECTROSTATIC_LAMBDAS = (LAMBDA_ELECTROSTATICS_CORE, LAMBDA_ELECTROSTATICS_DELETE, LAMBDA_ELECTROSTATICS_INSERT)
#: the core lambda without sqrt(s), for cold core charges and co-alchemical waters
LAMBDA_ELECTROSTATICS_CORE_COLD = "lambda_electrostatics_core_cold"
STERIC_LAMBDAS = (LAMBDA_STERICS_CORE, LAMBDA_STERICS_INSERT, LAMBDA_STERICS_DELETE)
BONDED_LAMBDAS = (LAMBDA_BONDS, LAMBDA_ANGLES, LAMBDA_TORSIONS)

#: OpenFE's default (``softcore_alpha``, Gapsys et al. 2012)
SOFTCORE_ALPHA = 0.85
#: groups of the hybrid System beyond those of the ABFE (cufep.alchemy.factory)
HYBRID_GROUP = 4          # core bonds, angles and improper torsions (not scaled by REST2)
HYBRID_HOT_GROUP = 5      # Lennard-Jones inside the ligand and core proper torsions (times s with REST2)
HYBRID_MIXED_GROUP = 6    # Lennard-Jones inside the ligand of a hot and a cold atom (times sqrt(s) with REST2)
BOUNDARY_GROUP = 7        # proper torsions crossing the REST2 boundary, s^(n_hot/4)

HYBRID_LJ_FORCE_NAME = "cufep_hybrid_lj"
LIGAND_COULOMB_FORCE_NAME = "cufep_ligand_coulomb"
LIGAND_LJ_FORCE_NAME = "cufep_ligand_lj"
LIGAND_LJ_MIXED_FORCE_NAME = "cufep_ligand_lj_mixed"
LIGAND_LJ_COLD_FORCE_NAME = "cufep_ligand_lj_cold"
CORE_BOND_FORCE_NAME = "cufep_core_bonds"
CORE_ANGLE_FORCE_NAME = "cufep_core_angles"
CORE_TORSION_FORCE_NAME = "cufep_core_torsions"
CORE_PROPER_TORSION_FORCE_NAME = "cufep_core_proper_torsions"

_E = unit.elementary_charge
_NM = unit.nanometer
_KJ = unit.kilojoule_per_mole
_RAD = unit.radian

#: OpenFE's soft-core Lennard-Jones (``_nonbonded_custom(v2=True)`` and ``_nonbonded_custom_sterics_common``),
#: with ``lambda_sterics`` and the flags of a pair defined by the caller
_GAPSYS = (
    "U_sterics = select(step(r - r_LJ), 4*epsilon*x*(x-1.0), U_sterics_quad);"
    "U_sterics_quad = Force*(((r - r_LJ)^2)/2 - (r - r_LJ)) + U_sterics_cut;"
    "U_sterics_cut = 4*epsilon*((sigma/r_LJ)^6)*(((sigma/r_LJ)^6) - 1.0);"
    "Force = -4*epsilon*((-12*sigma^12)/(r_LJ^13) + (6*sigma^6)/(r_LJ^7));"
    "x = (sigma/r)^6;"
    "r_LJ = softcore_alpha*((26/7)*(sigma^6)*lambda_sterics_deprecated)^(1/6);"
    "lambda_sterics_deprecated = new_interaction*(1.0 - lambda_sterics_insert) + old_interaction*lambda_sterics_delete;"
    "epsilon = (1-lambda_sterics)*epsilonA + lambda_sterics*epsilonB;"
    "sigma = (1-lambda_sterics)*sigmaA + lambda_sterics*sigmaB;"
    "lambda_sterics = core_interaction*lambda_sterics_core + new_interaction*lambda_sterics_insert"
    " + old_interaction*lambda_sterics_delete;"
)
#: the ligand with the environment: per-particle parameters and the mixing of each end (OpenFE's)
HYBRID_LJ_ENERGY = (
    "U_sterics;" + _GAPSYS
    + "core_interaction = delta(unique_old1+unique_old2+unique_new1+unique_new2);"
      "new_interaction = max(unique_new1, unique_new2); old_interaction = max(unique_old1, unique_old2);"
      "epsilonA = sqrt(epsilonA1*epsilonA2); epsilonB = sqrt(epsilonB1*epsilonB2);"
      "sigmaA = 0.5*(sigmaA1 + sigmaA2); sigmaB = 0.5*(sigmaB1 + sigmaB2);"
)
#: the same with the REST2 factor of each atom
HYBRID_LJ_ENERGY_REST2 = "(1+hot1*rest2_dq)*(1+hot2*rest2_dq)*" + HYBRID_LJ_ENERGY
#: a pair inside the ligand: parameters of the pair at each end, and its flags
LIGAND_LJ_ENERGY = (
    "U_sterics;" + _GAPSYS
    + "core_interaction = delta(unique_old+unique_new); new_interaction = unique_new; old_interaction = unique_old;"
)
_CHARGE = "q{k}0{dq} + q{k}c*" + LAMBDA_ELECTROSTATICS_CORE + " + q{k}d*" + LAMBDA_ELECTROSTATICS_DELETE \
    + " + q{k}i*" + LAMBDA_ELECTROSTATICS_INSERT


def ligand_coulomb_energy(rest2: bool, partial: bool = False, balance: dict[str, float] | None = None) -> str:
    """Coulomb energy of a pair inside the ligand: ``product`` 1 for the product of the two charges, 0
    for the charge product of an exception, both as offsets under the electrostatic lambdas.

    ``partial``: REST2 with cold atoms in the ligand, a pair with the flags ``hot1`` and ``hot2``. The charge of a
    hot atom carries sqrt(s) as in the whole-ligand region (the lambdas carry it, the base charge has rest2_dq);
    that of a cold atom, a core atom, is under ``lambda_electrostatics_core_cold``. The charge product of an
    exception carries sqrt(s) once for each hot atom.

    When a mapped atom balances the PME charge, its direct pair energy must use that same
    corrected charge. Exceptions retain their own interpolation between force-field products."""
    charge = _CHARGE
    dq = "*(1+rest2_dq)" if rest2 else ""
    if partial:
        core = ("({hot}*" + LAMBDA_ELECTROSTATICS_CORE + " + (1-{hot})*" + LAMBDA_ELECTROSTATICS_CORE_COLD + ")")
        charge = ("q{k}0*(1+hot{k}*rest2_dq) + q{k}c*" + core.format(hot="hot{k}") + " + q{k}d*"
                  + LAMBDA_ELECTROSTATICS_DELETE + " + q{k}i*" + LAMBDA_ELECTROSTATICS_INSERT)
        qq = ("(qq0*(1+one_hot*rest2_dq) + qqc*" + core.format(hot="one_hot") + " + qqd*"
              + LAMBDA_ELECTROSTATICS_DELETE + " + qqi*" + LAMBDA_ELECTROSTATICS_INSERT + ")*(1+hot1*hot2*rest2_dq)")
        qq += ";one_hot = max(hot1, hot2)"
    else:
        qq = ("(qq0" + dq + " + qqc*" + LAMBDA_ELECTROSTATICS_CORE + " + qqd*" + LAMBDA_ELECTROSTATICS_DELETE
              + " + qqi*" + LAMBDA_ELECTROSTATICS_INSERT + ")" + dq)
    correction = ""
    if balance:
        charge += " + balance{k}*shift"
        correction = ";shift = " + " + ".join(f"({value!r})*{name}" for name, value in balance.items())
    return (f"{ONE_4PI_EPS0!r}*(product*q1*q2 + (1-product)*qq)/r;"
            f"qq = {qq};"
            f"q1 = {charge.format(k=1, dq=dq)};"
            f"q2 = {charge.format(k=2, dq=dq)}" + correction)


CORE_BOND_ENERGY = ("(K/2)*(r-length)^2; K = (1-lambda_bonds)*K1 + lambda_bonds*K2;"
                    "length = (1-lambda_bonds)*length1 + lambda_bonds*length2")
CORE_ANGLE_ENERGY = ("(K/2)*(theta-theta0)^2; K = (1.0-lambda_angles)*K_1 + lambda_angles*K_2;"
                     "theta0 = (1.0-lambda_angles)*theta0_1 + lambda_angles*theta0_2")
CORE_TORSION_ENERGY = ("(1-lambda_torsions)*U1 + lambda_torsions*U2; U1 = K1*(1+cos(periodicity1*theta-phase1));"
                       "U2 = K2*(1+cos(periodicity2*theta-phase2))")

_KNOWN_FORCES = {"HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce", "NonbondedForce",
                 "CMMotionRemover"}


@dataclass
class HybridSystem:
    system: mm.System
    #: positions of the hybrid System (nm): those of A, then the unique new atoms where B has them
    positions: np.ndarray
    core: tuple[int, ...]
    unique_old: tuple[int, ...]
    unique_new: tuple[int, ...]
    #: atom of System A (B) -> atom of the hybrid System
    a_to_hybrid: dict[int, int]
    b_to_hybrid: dict[int, int]
    #: (charge e, sigma nm, epsilon kJ/mol) of the atoms of ligand A (B), by hybrid index
    parameters_a: dict[int, tuple[float, float, float]]
    parameters_b: dict[int, tuple[float, float, float]]
    softcore_alpha: float = SOFTCORE_ALPHA
    rest2: bool = False
    rest2_atoms: tuple[int, ...] = ()
    rest2_torsions: int = 0
    boundary_terms: int = 0
    #: pairs of bonded atoms of the hybrid System (bonds and constraints of both end states)
    bonds: frozenset = field(default_factory=frozenset)
    #: with dummy_bonded_terms "separated": the junctions of both ends (cufep.rbfe.junctions.Junction.to_dict) and
    #: the number of torsion terms that go to zero towards the end at which their unique atoms are dummies
    junctions: tuple = ()
    torsions_off_at_an_end: int = 0
    #: the number of angle terms that go to zero there, and of dihedrals added there to anchor a dummy
    angles_off_at_an_end: int = 0
    torsions_added_at_an_end: int = 0
    #: REST2: the hot atoms of the ligand: all of them, or with rest2_region "perturbed" those of
    #: :func:`perturbed_atoms`; and the largest difference of the charge (e) of a cold atom between the ligands
    rest2_region: str = "ligand"
    rest2_ligand_atoms: tuple[int, ...] = ()
    rest2_cold_charge_change: float = 0.0
    alchemical_waters: tuple[tuple[int, ...], ...] = ()
    balance_atoms: tuple[int, ...] = ()

    @property
    def ligand_atoms(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.core) | set(self.unique_old) | set(self.unique_new)))

    @property
    def atoms_a(self) -> tuple[int, ...]:
        """The atoms of ligand A in the hybrid System."""
        return tuple(sorted(set(self.core) | set(self.unique_old)))

    @property
    def atoms_b(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.core) | set(self.unique_new)))


def _forces(system: mm.System, name: str) -> dict:
    forces = {}
    for force in system.getForces():
        kind = type(force).__name__
        if kind not in _KNOWN_FORCES:
            raise AlchemyError(f"System {name} has a {kind}, which the hybrid topology does not take")
        if kind in forces:
            raise AlchemyError(f"System {name} has more than one {kind}")
        forces[kind] = force
    if "NonbondedForce" not in forces:
        raise AlchemyError(f"System {name} has no NonbondedForce")
    return forces


def _nonbonded_terms(nb: mm.NonbondedForce) -> tuple[list, dict]:
    particles = []
    for i in range(nb.getNumParticles()):
        q, s, e = nb.getParticleParameters(i)
        particles.append((q.value_in_unit(_E), s.value_in_unit(_NM), e.value_in_unit(_KJ)))
    exceptions = {}
    for k in range(nb.getNumExceptions()):
        i, j, qq, s, e = nb.getExceptionParameters(k)
        exceptions[(min(i, j), max(i, j))] = (qq.value_in_unit(_E * _E), s.value_in_unit(_NM), e.value_in_unit(_KJ))
    return particles, exceptions


def _pair(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def _same_environment_term(what: str, key, in_a, in_b) -> None:
    """The bonded terms of the environment are those of A in the hybrid; B must have the same ones."""
    if in_a is None:
        raise AlchemyError(f"the environment {what} {key} is in B but not in A")
    if not np.allclose(in_a, in_b, rtol=1e-9, atol=0.0):
        raise AlchemyError(f"the environment {what} {key} has other parameters in B than in A: {in_b} and {in_a}")


def _differ(a, b) -> bool:
    """Whether two sets of parameters of a term differ (at 12 digits, as the key of a torsion term)."""
    return any(round(float(x), 12) != round(float(y), 12) for x, y in zip(a, b))


def perturbed_atoms(core: set[int], unique: set[int], terms_with_unique, core_terms_that_differ,
                    lennard_jones_a: dict, lennard_jones_b: dict) -> set[int]:
    """The hot atoms of ``rest2_region="perturbed"``: the atoms of the ligand that the transformation changes.

    The rule is cuFEP's own (the sources name a part of the ligand or "the alchemical ligand atoms" and give no
    rule, ``docs/rbfe.md``): the unique atoms of both ligands, and the core atoms

    * in a bonded term (a bond or a constraint, an angle, a torsion) with a unique atom, the dihedral that anchors
      a dummy with ``dummy_bonded_terms="separated"`` among them,
    * in a bond, an angle or a torsion among core atoms that the two ligands do not both have with the same
      parameters (whichever way round each lists the atoms of the term),
    * whose Lennard-Jones parameters differ between the ligands.

    The charge of an atom does not decide: charges are assigned to a ligand as a whole, and those of nearly every
    core atom differ a little between two ligands. ``terms_with_unique`` and ``core_terms_that_differ`` are the
    atoms of those terms; ``lennard_jones_*`` (sigma, epsilon) of the core atoms at each end.
    """
    hot = set(unique)
    for atoms in (*terms_with_unique, *core_terms_that_differ):
        hot.update(i for i in atoms if i in core)
    hot.update(i for i in core if _differ(lennard_jones_a[i], lennard_jones_b[i]))
    return hot


def _check_charge_sites(waters, balance, env, hot_env, core, h_to_b, particles_a, particles_b,
                        exceptions_a, exceptions_b, charge_a, charge_b) -> None:
    """Only the named alchemical waters may have changed parameters in the environment."""
    from cufep.alchemy.charge import require_charge

    difference = charge_a - charge_b
    if balance:
        require_charge(difference, what="difference of the balanced ligands")
        if waters or len(set(balance)) != len(balance):
            raise AlchemyError("charge balancing requires distinct atoms on an equal-charge edge")
        if set(balance) <= core:
            return
        if (not set(balance) <= set(env) - set(hot_env)
                or any(i in balance or j in balance for i, j in exceptions_a)):
            raise AlchemyError("balance_atoms must be mapped atoms or independent cold monovalent ions")
        for i in balance:
            require_charge(particles_a[i][0], -math.copysign(1., charge_a), "monovalent counterion")
        return
    sites = {i for w in waters for i in w}
    require_charge(abs(difference), len(waters), "absolute difference of the ligands")
    if (len(waters) not in (1, 2)
            or len(sites) != sum(map(len, waters)) or not sites <= set(env) - set(hot_env)
            or any(len(w) not in (3, 4) for w in waters)):
        raise AlchemyError("water_to_ion requires one distinct cold water per unit change in charge (±1 or ±2)")
    for oxygen, *others in waters:
        water = [oxygen, *others]
        require_charge(math.fsum(particles_a[i][0] for i in water), what="alchemical water")
        require_charge(particles_b[h_to_b[oxygen]][0], math.copysign(1., difference), "opposite ion")
        if (particles_a[oxygen][2] <= 0 or particles_b[h_to_b[oxygen]][2] <= 0
                or any(particles_a[i][2] or particles_b[h_to_b[i]][2] or particles_b[h_to_b[i]][0] for i in others)):
            raise AlchemyError("each neutral water must become one opposite ion with noninteracting extra sites")
        for k, i in enumerate(water):
            for j in water[k + 1:]:
                for exc, key in ((exceptions_a, _pair(i, j)), (exceptions_b, _pair(h_to_b[i], h_to_b[j]))):
                    if key not in exc or exc[key][0] or exc[key][2]:
                        raise AlchemyError("the sites of an alchemical water must exclude each other")


def _balance_charges(nb, waters, atoms, particles_a) -> dict[str, float]:
    """Cancel the coefficient of every global in the total PME charge, including REST2."""
    from cufep.alchemy.charge import charge_offsets

    targets = [w[0] for w in waters] if waters else atoms
    shifts = {name: -float(dq) / len(targets) for name, dq in charge_offsets(nb).items() if dq}
    if waters:
        # Remove the neutral charge distribution (including the 4th site) separately from
        # adding the ion charge. The unscaled x for O may also occur in the ligand offsets.
        for w in waters:
            for i in w:
                if particles_a[i][0]:
                    nb.addParticleParameterOffset(LAMBDA_ELECTROSTATICS_CORE_COLD, i, -particles_a[i][0], 0.0, 0.0)
    # A mapped atom may already have an offset for this parameter. Keep one per particle and
    # parameter, also for water oxygen in a transformation of a partially heated ligand.
    prior = {}
    for k in range(nb.getNumParticleParameterOffsets()):
        name, h, dq, _, _ = nb.getParticleParameterOffset(k)
        if h in targets:
            prior[h, name] = k, dq
    for h in targets:
        for name, delta in shifts.items():
            if (h, name) in prior:
                k, dq = prior[h, name]
                nb.setParticleParameterOffset(k, name, h, dq + delta, 0.0, 0.0)
            else:
                nb.addParticleParameterOffset(name, h, delta, 0.0, 0.0)
    return shifts


def make_hybrid_system(system_a: mm.System, positions_a, ligand_a, system_b: mm.System, positions_b, ligand_b,
                       core_map: dict[int, int], softcore_alpha: float = SOFTCORE_ALPHA, rest2: bool = False,
                       rest2_atoms=(), dummy_bonded_terms: str = "all", rest2_region: str = "ligand",
                       boundary_torsions: bool = False, ligand_lj_lrc: bool = False,
                       alchemical_waters=(), balance_atoms=(), endpoint_only=False) -> HybridSystem:
    """The hybrid System of two end states.

    ``system_a`` and ``system_b`` hold the same environment, atom for atom in the same order, and the
    ligands ``ligand_a`` and ``ligand_b`` (atom indices of each System); ``core_map`` maps atoms of ligand A
    to atoms of ligand B (indices of the Systems). ``positions_*`` are in nm; the hybrid has the positions
    of A and, for the unique new atoms, those of B. ``rest2_atoms`` are environment atoms (indices of A,
    which are those of the hybrid) of the hot region; with ``rest2_region`` "ligand" the whole ligand is in it,
    with "perturbed" the atoms of :func:`perturbed_atoms` and no atom of the environment.
    ``alchemical_waters`` (O, H, H[, M]) or ``balance_atoms`` are also indices of A.
    ``endpoint_only`` keeps an equal nonzero charge edge uncompensated between the neutral physical ends.
    """
    if rest2_region not in ("ligand", "perturbed"):
        raise AlchemyError(f"rest2_region is ligand or perturbed, not {rest2_region!r}")
    if rest2_region == "perturbed" and len(tuple(rest2_atoms)):
        raise AlchemyError("the perturbed region of REST2 has no atoms of the environment")
    lig_a, lig_b = sorted(int(i) for i in ligand_a), sorted(int(i) for i in ligand_b)
    set_a, set_b = set(lig_a), set(lig_b)
    core_map = {int(i): int(j) for i, j in core_map.items()}
    if not core_map:
        raise AlchemyError("the atom mapping is empty")
    if not set(core_map) <= set_a or not set(core_map.values()) <= set_b:
        raise AlchemyError("the atom mapping has atoms that are not atoms of the ligands")
    if len(set(core_map.values())) != len(core_map):
        raise AlchemyError("the atom mapping maps two atoms of A onto one atom of B")
    env_a = [i for i in range(system_a.getNumParticles()) if i not in set_a]
    env_b = [i for i in range(system_b.getNumParticles()) if i not in set_b]
    if len(env_a) != len(env_b):
        raise AlchemyError(f"the environments differ: {len(env_a)} atoms in A, {len(env_b)} in B")
    forces_a, forces_b = _forces(system_a, "A"), _forces(system_b, "B")
    nb_a, nb_b = forces_a["NonbondedForce"], forces_b["NonbondedForce"]
    if nb_a.getNonbondedMethod() not in (mm.NonbondedForce.PME, mm.NonbondedForce.LJPME):
        raise AlchemyError("the NonbondedForce must use PME")
    if nb_a.getUseSwitchingFunction():
        raise AlchemyError("a switching function is not supported")
    particles_a, exceptions_a = _nonbonded_terms(nb_a)
    particles_b, exceptions_b = _nonbonded_terms(nb_b)

    # ---- atoms of the hybrid ------------------------------------------------------------
    unique_old = [i for i in lig_a if i not in core_map]
    unique_b = [j for j in lig_b if j not in set(core_map.values())]
    n_a = system_a.getNumParticles()
    a_to_h = {i: i for i in range(n_a)}
    b_to_h = {j: i for i, j in zip(env_a, env_b)}
    b_to_h.update({j: i for i, j in core_map.items()})
    for k, j in enumerate(unique_b):
        b_to_h[j] = n_a + k
    h_to_b = {h: j for j, h in b_to_h.items()}
    core = sorted(core_map)
    unique_new = [n_a + k for k in range(len(unique_b))]
    env = env_a
    core_set, old_set, new_set = set(core), set(unique_old), set(unique_new)
    ligand = sorted(core_set | old_set | new_set)
    ligand_set = set(ligand)
    waters = tuple(tuple(w) for w in alchemical_waters)
    balance = tuple(balance_atoms)
    sites = {i for w in waters for i in w}
    if endpoint_only:
        from cufep.alchemy.charge import require_charge

        if waters or balance:
            raise AlchemyError("endpoint-only charge treatment cannot have compensating sites")
        qa = math.fsum(particles_a[i][0] for i in lig_a)
        qb = math.fsum(particles_b[i][0] for i in lig_b)
        require_charge(qa, qb, "ligand A versus B")
        for particles in (particles_a, particles_b):
            require_charge(math.fsum(p[0] for p in particles))
    if waters or balance:
        charge_a = math.fsum(particles_a[i][0] for i in lig_a)
        charge_b = math.fsum(particles_b[i][0] for i in lig_b)
        _check_charge_sites(waters, balance, env, rest2_atoms, core_set, h_to_b, particles_a, particles_b,
                            exceptions_a, exceptions_b, charge_a, charge_b)
    for i, j in zip(env_a, env_b):
        if i not in sites and particles_a[i] != particles_b[j]:
            raise AlchemyError(f"environment atom {i} of A and {j} of B have other parameters")

    out = mm.System()
    for i in range(n_a):
        mass = system_a.getParticleMass(i)
        if i in core_map:
            mass = (mass + system_b.getParticleMass(core_map[i])) / 2   # OpenFE: the mean of the two
        out.addParticle(mass)
    for j in unique_b:
        out.addParticle(system_b.getParticleMass(j))
    out.setDefaultPeriodicBoxVectors(*system_a.getDefaultPeriodicBoxVectors())
    for i in range(n_a):
        if system_a.isVirtualSite(i):
            if i in set_a:
                raise AlchemyError("a ligand atom of A is a virtual site")
            out.setVirtualSite(i, _copy_virtual_site(system_a.getVirtualSite(i)))
    if any(system_b.isVirtualSite(j) for j in lig_b):
        raise AlchemyError("a ligand atom of B is a virtual site")

    # ---- constraints: those of A, then those of B that A does not have (OpenFE) ----------------
    lengths: dict[tuple[int, int], float] = {}
    for system, to_h in ((system_a, a_to_h), (system_b, b_to_h)):
        for k in range(system.getNumConstraints()):
            i, j, d = system.getConstraintParameters(k)
            key, d = _pair(to_h[i], to_h[j]), d.value_in_unit(_NM)
            if key not in lengths:
                out.addConstraint(key[0], key[1], d)
                lengths[key] = d
            elif abs(lengths[key] - d) > 1e-12:
                raise AlchemyError(f"the length of the constraint of atoms {key} changes between A and B; "
                                   "the mapping must leave out such atoms (constrained_bond_rule)")

    def kind(atoms) -> str:
        s = set(atoms)
        if s & old_set and s & new_set:
            raise AlchemyError(f"a term joins unique atoms of both ligands: {sorted(s)}")
        if s & old_set:
            return "old"
        if s & new_set:
            return "new"
        if s <= core_set:
            return "core"
        if s & ligand_set:
            raise AlchemyError(f"a term joins the ligand to the environment: {sorted(s)}")
        return "env"

    bonds_hybrid: set[tuple[int, int]] = set(lengths)
    #: for the perturbed region of REST2: the atoms of the angles and torsions with a unique atom, and of the bonds,
    #: angles and torsions among core atoms that the two ligands do not both have with the same parameters
    of_unique: list[tuple] = []
    differing: list[tuple] = []

    # ---- bonds ---------------------------------------------------------------------------
    standard_bonds = mm.HarmonicBondForce()
    core_bonds = mm.CustomBondForce(CORE_BOND_ENERGY)
    core_bonds.setName(CORE_BOND_FORCE_NAME)
    for p in ("length1", "K1", "length2", "K2"):
        core_bonds.addPerBondParameter(p)
    core_bonds.addGlobalParameter(LAMBDA_BONDS, 0.0)
    bonds_b = {}
    if "HarmonicBondForce" in forces_b:
        f = forces_b["HarmonicBondForce"]
        for k in range(f.getNumBonds()):
            i, j, r0, kk = f.getBondParameters(k)
            bonds_b[_pair(b_to_h[i], b_to_h[j])] = (r0.value_in_unit(_NM), kk.value_in_unit(_KJ / _NM ** 2))
    done, env_bonds = set(), {}
    if "HarmonicBondForce" in forces_a:
        f = forces_a["HarmonicBondForce"]
        for k in range(f.getNumBonds()):
            i, j, r0, kk = f.getBondParameters(k)
            r0, kk = r0.value_in_unit(_NM), kk.value_in_unit(_KJ / _NM ** 2)
            key = _pair(i, j)
            bonds_hybrid.add(key)
            which = kind(key)
            if which == "core":
                r0_b, k_b = bonds_b.get(key, (r0, 0.0))
                core_bonds.addBond(key[0], key[1], [r0, kk, r0_b, k_b])
                done.add(key)
                if _differ((r0, kk), (r0_b, k_b)):
                    differing.append(key)
            else:
                standard_bonds.addBond(key[0], key[1], r0, kk)
                if which == "env":
                    env_bonds[key] = (r0, kk)
    for key, (r0, kk) in bonds_b.items():
        bonds_hybrid.add(key)
        which = kind(key)
        if which == "new":
            standard_bonds.addBond(key[0], key[1], r0, kk)
        elif which == "core" and key not in done:
            core_bonds.addBond(key[0], key[1], [r0, 0.0, r0, kk])
            differing.append(key)
        elif which == "env":
            _same_environment_term("bond", key, env_bonds.pop(key, None), (r0, kk))
    if env_bonds:
        raise AlchemyError(f"the environment bond {next(iter(env_bonds))} is in A but not in B")

    def angle_key(a, b, c):
        return (a, b, c) if a < c else (c, b, a)

    # ---- junctions: what the dummies keep of their bonded terms at each end (cufep.rbfe.junctions) ----------
    # With "separated" an angle or a torsion between dummies and physical atoms that the rule deletes goes to force
    # constant zero towards the end at which its unique atoms are dummies, and a dihedral the rule adds to anchor a
    # dummy is on at that end only, through the forces that carry the core terms of one end; with "all" every term
    # of the force field is kept and none is added
    if dummy_bonded_terms not in ("all", "separated"):
        raise AlchemyError(f"dummy_bonded_terms is all or separated, not {dummy_bonded_terms!r}")
    junctions: list = []
    #: the angles (their keys) of unique atoms that are off at the end at which those atoms are dummies
    angles_off: dict[str, set] = {"old": set(), "new": set()}
    #: the atoms of the torsions of unique atoms that are off at the end at which they are dummies
    torsions_off: dict[str, set] = {"old": set(), "new": set()}
    #: dihedrals that anchor a dummy at the end at which it is one: (atoms, periodicity, phase, k)
    torsions_added: dict[str, list] = {"old": [], "new": []}
    if dummy_bonded_terms == "separated":
        from cufep.rbfe.junctions import end_terms

        def terms_of(system, forces, to_h, members, unique: str) -> tuple:
            """Of one ligand, in atoms of the hybrid: its bonded pairs (bonds and constraints), its angle terms with
            a unique atom (their atoms), the equilibrium angles among its core atoms, the atoms of its torsions with a
            unique atom."""
            pairs = set()
            if "HarmonicBondForce" in forces:
                f = forces["HarmonicBondForce"]
                for k in range(f.getNumBonds()):
                    i, j, _r0, _kk = f.getBondParameters(k)
                    pairs.add(_pair(to_h[i], to_h[j]))
            for k in range(system.getNumConstraints()):
                i, j, _d = system.getConstraintParameters(k)
                pairs.add(_pair(to_h[i], to_h[j]))
            with_unique, among_core, torsion_atoms = [], {}, []
            if "HarmonicAngleForce" in forces:
                f = forces["HarmonicAngleForce"]
                for k in range(f.getNumAngles()):
                    i, j, m, t0, kk = f.getAngleParameters(k)
                    key = angle_key(to_h[i], to_h[j], to_h[m])
                    which = kind(key)
                    if which == unique:
                        with_unique.append(key)
                    elif which == "core":
                        among_core[key] = t0.value_in_unit(_RAD)
            if "PeriodicTorsionForce" in forces:
                f = forces["PeriodicTorsionForce"]
                for k in range(f.getNumTorsions()):
                    i, j, m, n, _per, _phase, _kk = f.getTorsionParameters(k)
                    atoms = (to_h[i], to_h[j], to_h[m], to_h[n])
                    if kind(atoms) == unique and atoms not in torsion_atoms:
                        torsion_atoms.append(atoms)
            return {p for p in pairs if p[0] in members and p[1] in members}, with_unique, among_core, torsion_atoms

        of_a = terms_of(system_a, forces_a, a_to_h, core_set | old_set, "old")
        of_b = terms_of(system_b, forces_b, b_to_h, core_set | new_set, "new")
        # at the end of A the atoms unique to B are the dummies, and their terms are those of B. A dummy is anchored
        # where it is in the input structure of its own ligand, among the atoms of that ligand; the two core atoms
        # of its dihedral lie on a line with the bridge in neither ligand
        input_a, input_b = np.asarray(positions_a, dtype=float), np.asarray(positions_b, dtype=float)
        where_a = {h: input_a[h] for h in lig_a}
        where_b = {h: input_b[h_to_b[h]] for h in (*core, *unique_new)}
        ends_of = (("new", "A", of_b, new_set, where_b, where_a), ("old", "B", of_a, old_set, where_a, where_b))
        for name, end, mine, dummies, where, where_physical in ends_of:
            found = end_terms(end, mine[0], core_set, dummies, mine[1], mine[3], where, where_physical)
            junctions += found.junctions
            angles_off[name] = {mine[1][k] for k in found.angles_off}
            torsions_off[name] = {mine[3][k] for k in found.torsions_off}
            torsions_added[name] = list(found.torsions_added)

    # ---- angles --------------------------------------------------------------------------
    standard_angles = mm.HarmonicAngleForce()
    core_angles = mm.CustomAngleForce(CORE_ANGLE_ENERGY)
    core_angles.setName(CORE_ANGLE_FORCE_NAME)
    for p in ("theta0_1", "K_1", "theta0_2", "K_2"):
        core_angles.addPerAngleParameter(p)
    core_angles.addGlobalParameter(LAMBDA_ANGLES, 0.0)

    angles_b = {}
    if "HarmonicAngleForce" in forces_b:
        f = forces_b["HarmonicAngleForce"]
        for k in range(f.getNumAngles()):
            i, j, m, t0, kk = f.getAngleParameters(k)
            angles_b[angle_key(b_to_h[i], b_to_h[j], b_to_h[m])] = (t0.value_in_unit(_RAD),
                                                                   kk.value_in_unit(_KJ / _RAD ** 2))
    done, env_angles = set(), {}
    if "HarmonicAngleForce" in forces_a:
        f = forces_a["HarmonicAngleForce"]
        for k in range(f.getNumAngles()):
            i, j, m, t0, kk = f.getAngleParameters(k)
            t0, kk = t0.value_in_unit(_RAD), kk.value_in_unit(_KJ / _RAD ** 2)
            key = angle_key(i, j, m)
            which = kind(key)
            if which == "core":
                t0_b, k_b = angles_b.get(key, (t0, 0.0))
                core_angles.addAngle(*key, [t0, kk, t0_b, k_b])
                done.add(key)
                if _differ((t0, kk), (t0_b, k_b)):
                    differing.append(key)
            else:
                if which == "old" and key in angles_off["old"]:
                    core_angles.addAngle(*key, [t0, kk, t0, 0.0])      # of A alone: off at the end of B
                else:
                    standard_angles.addAngle(*key, t0, kk)
                if which == "env":
                    env_angles[key] = (t0, kk)
                else:
                    of_unique.append(key)
    for key, (t0, kk) in angles_b.items():
        which = kind(key)
        if which == "new":
            of_unique.append(key)
            if key in angles_off["new"]:
                core_angles.addAngle(*key, [t0, 0.0, t0, kk])
            else:
                standard_angles.addAngle(*key, t0, kk)
        elif which == "core" and key not in done:
            core_angles.addAngle(*key, [t0, 0.0, t0, kk])
            differing.append(key)
        elif which == "env":
            _same_environment_term("angle", key, env_angles.pop(key, None), (t0, kk))
    if env_angles:
        raise AlchemyError(f"the environment angle {next(iter(env_angles))} is in A but not in B")

    # ---- torsions ------------------------------------------------------------------------
    standard_torsions = mm.PeriodicTorsionForce()
    # Common terms share one force, so both endpoints must use the same imaging rule.
    periodicities = {f.usesPeriodicBoundaryConditions() for forces in (forces_a, forces_b)
                     if (f := forces.get("PeriodicTorsionForce")) is not None and f.getNumTorsions()}
    if len(periodicities) > 1:
        raise AlchemyError("the torsions of A and B use different periodic boundary conditions")
    standard_torsions.setUsesPeriodicBoundaryConditions(True in periodicities)
    core_torsions = []           # (atoms, [periodicity1, phase1, K1, periodicity2, phase2, K2])

    def torsion_terms(f, to_h, unique: str):
        unique_terms, interpolated = [], {}
        for k in range(f.getNumTorsions()):
            i, j, m, n, per, phase, kk = f.getTorsionParameters(k)
            atoms = (to_h[i], to_h[j], to_h[m], to_h[n])
            phase, kk = phase.value_in_unit(_RAD), kk.value_in_unit(_KJ)
            which = kind(atoms)
            if which == unique:
                unique_terms.append((atoms, int(per), phase, kk))
            elif which in ("core", "env"):
                # OpenFE's key: the atoms and the parameters rounded to 12 digits; a term that a System has twice
                # counts twice (OpenFE keeps one of them, and the end would not be that System)
                interpolated.setdefault((atoms, int(per), round(phase, 12), round(kk, 12)), []).append(
                    (atoms, int(per), phase, kk))
        return unique_terms, interpolated

    old_unique, old_terms = torsion_terms(forces_a["PeriodicTorsionForce"], a_to_h, "old") \
        if "PeriodicTorsionForce" in forces_a else ([], {})
    new_unique, new_terms = torsion_terms(forces_b["PeriodicTorsionForce"], b_to_h, "new") \
        if "PeriodicTorsionForce" in forces_b else ([], {})
    for atoms, per, phase, kk in old_unique:
        if atoms in torsions_off["old"]:
            core_torsions.append((atoms, [per, phase, kk, 0.0, 0.0, 0.0]))
        else:
            standard_torsions.addTorsion(*atoms, per, phase, kk)
    for atoms, per, phase, kk in new_unique:
        if atoms in torsions_off["new"]:
            core_torsions.append((atoms, [0.0, 0.0, 0.0, per, phase, kk]))
        else:
            standard_torsions.addTorsion(*atoms, per, phase, kk)
    # the dihedrals that anchor dummies: on at the end at which their unique atoms are dummies, off at the other
    for atoms, per, phase, kk in torsions_added["new"]:
        core_torsions.append((atoms, [per, phase, kk, 0.0, 0.0, 0.0]))
    for atoms, per, phase, kk in torsions_added["old"]:
        core_torsions.append((atoms, [0.0, 0.0, 0.0, per, phase, kk]))
    # they are bonded terms with a unique atom, also where the force field has no torsion through their atoms
    # (review of 72f9e0e: the rule of the perturbed region of REST2 did not read them)
    of_unique += [atoms for atoms, *_rest in (*torsions_added["new"], *torsions_added["old"])]
    # for the rule of the perturbed region of REST2 a torsion is the same term whichever way round its four atoms
    # are listed (the dihedral of four points is that of the four in reverse): one that A lists as (i, j, m, n) and
    # B as (n, m, j, i), with the same parameters, is a term both ligands have, and its atoms are not heated for
    # it. (Review of f3559f6: the order alone, which a force field is free in, put four unchanged atoms away from
    # the substituent into the hot region. The terms of the System are left as they are: such a term goes off for
    # A and on for B, with the same energy in every configuration.)
    def either_way(key):
        atoms, per, phase, kk = key
        return (min(atoms, atoms[::-1]), per, phase, kk)

    listed = {}
    for end, terms in (("old", old_terms), ("new", new_terms)):
        for key, same in terms.items():
            listed[end, either_way(key)] = listed.get((end, either_way(key)), 0) + len(same)

    def both_have(key) -> bool:
        return listed.get(("old", either_way(key)), 0) == listed.get(("new", either_way(key)), 0)

    # a term both ends have (as many times as both have it) is standard; the others go from one end to the other
    for key in sorted(old_terms.keys() & new_terms.keys()):
        for atoms, per, phase, kk in new_terms[key][:len(old_terms[key])]:
            standard_torsions.addTorsion(*atoms, per, phase, kk)
    for key in sorted(old_terms):
        for atoms, per, phase, kk in old_terms[key][len(new_terms.get(key, ())):]:
            if kind(atoms) == "env":
                raise AlchemyError(f"the environment torsion {atoms} differs between A and B")
            core_torsions.append((atoms, [per, phase, kk, 0.0, 0.0, 0.0]))
            if kk != 0.0 and not both_have(key):
                differing.append(atoms)
    for key in sorted(new_terms):
        for atoms, per, phase, kk in new_terms[key][len(old_terms.get(key, ())):]:
            if kind(atoms) == "env":
                raise AlchemyError(f"the environment torsion {atoms} differs between A and B")
            core_torsions.append((atoms, [0.0, 0.0, 0.0, per, phase, kk]))
            if kk != 0.0 and not both_have(key):
                differing.append(atoms)
    of_unique += [atoms for atoms, _per, _phase, kk in (*old_unique, *new_unique) if kk != 0.0]

    # ---- NonbondedForce: charges through offsets, no ligand Lennard-Jones ------------------------
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nb_a.getNonbondedMethod())
    nb.setCutoffDistance(nb_a.getCutoffDistance())
    nb.setEwaldErrorTolerance(nb_a.getEwaldErrorTolerance())
    nb.setPMEParameters(*nb_a.getPMEParameters())
    nb.setLJPMEParameters(*nb_a.getLJPMEParameters())
    nb.setUseDispersionCorrection(nb_a.getUseDispersionCorrection())
    nb.setUseSwitchingFunction(False)
    nb.setExceptionsUsePeriodicBoundaryConditions(nb_a.getExceptionsUsePeriodicBoundaryConditions())
    for name in ELECTROSTATIC_LAMBDAS:
        nb.addGlobalParameter(name, 0.0)
    #: charges of the ligand: base, and the offsets under core, delete and insert
    charge = {}
    params_a, params_b = {}, {}
    for h in range(out.getNumParticles()):
        if h in core_set:
            qa, sa, ea = particles_a[h]
            qb, sb, eb = particles_b[core_map[h]]
            charge[h] = (qa, qb - qa, 0.0, 0.0)
            params_a[h], params_b[h] = (qa, sa, ea), (qb, sb, eb)
            nb.addParticle(qa, sa, 0.0)
        elif h in old_set:
            qa, sa, ea = particles_a[h]
            charge[h] = (qa, 0.0, -qa, 0.0)
            params_a[h] = (qa, sa, ea)
            nb.addParticle(qa, sa, 0.0)
        elif h in new_set:
            qb, sb, eb = particles_b[h_to_b[h]]
            charge[h] = (0.0, 0.0, 0.0, qb)
            params_b[h] = (qb, sb, eb)
            nb.addParticle(0.0, sb, 0.0)
        elif h in sites:
            q, sigma, _ = particles_a[h]
            nb.addParticle(q, sigma, 0.0)  # group 1 holds all LJ pairs of the transforming oxygen
        else:
            nb.addParticle(*particles_a[h])
    # ---- REST2: the hot atoms of the ligand ----------------------------------------------------
    hot_ligand = ligand_set
    if rest2 and rest2_region == "perturbed":
        of_unique += [pair for pair in bonds_hybrid if kind(pair) in ("old", "new")]
        hot_ligand = perturbed_atoms(core_set, old_set | new_set, of_unique, differing,
                                     {h: params_a[h][1:] for h in core}, {h: params_b[h][1:] for h in core})
        if not hot_ligand:
            raise AlchemyError("REST2 is enabled but the perturbed region contains no atoms. "
                               "Use sampling.rest2.region: ligand to heat the whole ligand")
    #: cold atoms in the ligand: only then the System differs from that of the whole-ligand region
    partial = hot_ligand != ligand_set
    cold_charge_change = max((abs(charge[h][1]) for h in ligand_set - hot_ligand), default=0.0)
    if partial or waters:
        nb.addGlobalParameter(LAMBDA_ELECTROSTATICS_CORE_COLD, 0.0)
    for h in ligand:
        _q0, dc, dd, di = charge[h]
        names = ELECTROSTATIC_LAMBDAS if h in hot_ligand else (LAMBDA_ELECTROSTATICS_CORE_COLD,
                                                               *ELECTROSTATIC_LAMBDAS[1:])
        for name, d in zip(names, (dc, dd, di)):
            if d != 0.0:
                nb.addParticleParameterOffset(name, h, d, 0.0, 0.0)
    for (i, j), (qq, s, e) in exceptions_a.items():
        if i in set_a or j in set_a:
            if not (i in set_a and j in set_a):
                raise AlchemyError("an exception joins ligand A to the environment (covalent ligand?)")
            continue
        nb.addException(i, j, qq, s, e)
    for (i, j) in exceptions_b:
        if (i in set_b) != (j in set_b):
            raise AlchemyError("an exception joins ligand B to the environment (covalent ligand?)")
    for a, i in enumerate(ligand):
        for j in ligand[a + 1:]:
            nb.addException(i, j, 0.0, 0.3, 0.0)

    # ---- REST2: hot environment atoms and environment exceptions --------------------------------
    hot_env = tuple(sorted({int(i) for i in rest2_atoms}))
    if hot_env and not rest2:
        raise AlchemyError("rest2_atoms given without rest2")
    if any(i in ligand_set or i < 0 or i >= n_a for i in hot_env):
        raise AlchemyError("rest2_atoms must be environment atoms")
    region = hot_ligand | set(hot_env)
    if rest2:
        nb.addGlobalParameter(REST2_DQ, 0.0)
        nb.addGlobalParameter(REST2_DS, 0.0)
        for h in ligand:
            q0 = charge[h][0]
            if q0 != 0.0 and h in hot_ligand:
                nb.addParticleParameterOffset(REST2_DQ, h, q0, 0.0, 0.0)
        for h in hot_env:
            q, _s, e = particles_a[h]
            if q != 0.0:
                nb.addParticleParameterOffset(REST2_DQ, h, q, 0.0, 0.0)
            if e != 0.0:
                nb.addParticleParameterOffset(REST2_DS, h, 0.0, 0.0, e)
        for k in range(nb.getNumExceptions()):
            i, j, qq, _s, e = nb.getExceptionParameters(k)
            n_hot = (i in region) + (j in region)
            qq, e = qq.value_in_unit(_E * _E), e.value_in_unit(_KJ)
            if n_hot and (qq != 0.0 or e != 0.0):
                nb.addExceptionParameterOffset(REST2_DS if n_hot == 2 else REST2_DQ, k, qq, 0.0, e)

    core_shifts = {}
    if waters or balance:
        shifts = _balance_charges(nb, waters, balance, particles_a)
        if core_set.intersection(balance):
            core_shifts = shifts

    # ---- pairs inside the ligand -------------------------------------------------------------
    coulomb = mm.CustomBondForce(ligand_coulomb_energy(rest2, partial, core_shifts))
    coulomb.setName(LIGAND_COULOMB_FORCE_NAME)
    for name in ("product", "q10", "q1c", "q1d", "q1i", "q20", "q2c", "q2d", "q2i", "qq0", "qqc", "qqd", "qqi",
                 *(("hot1", "hot2") if partial else ()), *(("balance1", "balance2") if core_shifts else ())):
        coulomb.addPerBondParameter(name)
    for name in ELECTROSTATIC_LAMBDAS + ((LAMBDA_ELECTROSTATICS_CORE_COLD,) if partial else ()):
        coulomb.addGlobalParameter(name, 0.0)
    if rest2:
        coulomb.addGlobalParameter(REST2_DQ, 0.0)

    def ligand_lj(factor: str, name: str, parameter: str | None) -> mm.CustomBondForce:
        force = mm.CustomBondForce(factor + LIGAND_LJ_ENERGY)
        force.setName(name)
        for p in ("sigmaA", "epsilonA", "sigmaB", "epsilonB", "unique_old", "unique_new"):
            force.addPerBondParameter(p)
        force.addGlobalParameter("softcore_alpha", float(softcore_alpha))
        for p in STERIC_LAMBDAS:
            force.addGlobalParameter(p, 0.0)
        if parameter is not None:
            force.addGlobalParameter(parameter, 0.0)
        return force

    # the pairs of two hot atoms (every pair, with the whole ligand hot); with cold atoms in the ligand also the
    # pairs of a hot and a cold atom, which carry sqrt(s), and those of two cold atoms, which carry nothing
    lj = ligand_lj("(1+rest2_ds)*" if rest2 else "", LIGAND_LJ_FORCE_NAME, REST2_DS if rest2 else None)
    lj_of_hot_atoms = {2: lj}
    if partial:
        lj_of_hot_atoms[1] = ligand_lj("(1+rest2_dq)*", LIGAND_LJ_MIXED_FORCE_NAME, REST2_DQ)
        lj_of_hot_atoms[0] = ligand_lj("", LIGAND_LJ_COLD_FORCE_NAME, None)

    def lj_end(h: int, end: str):
        """sigma and epsilon of a ligand atom at one end (a unique atom: its sigma, epsilon 0, as OpenFE)."""
        if end == "a":
            p = params_a.get(h) or (0.0, params_b[h][1], 0.0)
        else:
            p = params_b.get(h) or (0.0, params_a[h][1], 0.0)
        return p[1], p[2]

    def end_pair(i: int, j: int, end: str):
        """(charge product, sigma, epsilon, exception) of a pair at one end; None if it does not exist there."""
        if end == "a":
            if i not in params_a or j not in params_a:
                return None
            key, ex, pp = _pair(i, j), exceptions_a, particles_a
        else:
            if i not in params_b or j not in params_b:
                return None
            key, ex, pp = _pair(h_to_b[i], h_to_b[j]), exceptions_b, particles_b
        if key in ex:
            qq, s, e = ex[key]
            return qq, s, e, True
        qi, si, ei = pp[key[0]]
        qj, sj, ej = pp[key[1]]
        return qi * qj, 0.5 * (si + sj), math.sqrt(ei * ej), False

    for a, i in enumerate(ligand):
        for j in ligand[a + 1:]:
            if {i, j} & old_set and {i, j} & new_set:
                continue                                            # never interact
            pair_kind = kind((i, j))
            end_a, end_b = end_pair(i, j, "a"), end_pair(i, j, "b")
            if pair_kind == "core":
                exception = end_a[3] or end_b[3]
                if exception:
                    # an exception at one end at least: charge product and LJ interpolated linearly
                    qq0, qqc = end_a[0], end_b[0] - end_a[0]
                    coulomb_terms = [0.0, *[0.0] * 8, qq0, qqc, 0.0, 0.0]
                else:
                    coulomb_terms = [1.0, *charge[i], *charge[j], 0.0, 0.0, 0.0, 0.0]
                sig_a, eps_a, sig_b, eps_b = end_a[1], end_a[2], end_b[1], end_b[2]
                flags = (0.0, 0.0)
            else:
                old = pair_kind == "old"
                here = end_a if old else end_b
                exception = here[3]
                if exception:
                    qq = here[0]
                    coulomb_terms = [0.0, *[0.0] * 8, qq if old else 0.0, 0.0, -qq if old else 0.0,
                                     0.0 if old else qq]
                    sig_a = sig_b = here[1]
                    eps_a, eps_b = (here[2], 0.0) if old else (0.0, here[2])
                else:
                    coulomb_terms = [1.0, *charge[i], *charge[j], 0.0, 0.0, 0.0, 0.0]
                    (sai, eai), (saj, eaj) = lj_end(i, "a"), lj_end(j, "a")
                    (sbi, ebi), (sbj, ebj) = lj_end(i, "b"), lj_end(j, "b")
                    sig_a, eps_a = 0.5 * (sai + saj), math.sqrt(eai * eaj)
                    sig_b, eps_b = 0.5 * (sbi + sbj), math.sqrt(ebi * ebj)
                flags = (1.0, 0.0) if old else (0.0, 1.0)
            hot_i, hot_j = i in hot_ligand, j in hot_ligand
            shifted_pair = core_shifts and not exception and i in balance and j in balance
            if shifted_pair or any(v != 0.0 for v in coulomb_terms[1:]):
                if partial:
                    coulomb_terms.extend((float(hot_i), float(hot_j)))
                if core_shifts:
                    coulomb_terms.extend((float(i in balance), float(j in balance)))
                coulomb.addBond(i, j, coulomb_terms)
            if eps_a != 0.0 or eps_b != 0.0:
                lj_of_hot_atoms[hot_i + hot_j].addBond(i, j, [sig_a, eps_a, sig_b, eps_b, *flags])
    periodic = nb_a.getExceptionsUsePeriodicBoundaryConditions()
    coulomb.setUsesPeriodicBoundaryConditions(periodic)
    for force in lj_of_hot_atoms.values():
        force.setUsesPeriodicBoundaryConditions(periodic)

    # ---- Lennard-Jones of the ligand with the environment ------------------------------------
    sc = mm.CustomNonbondedForce(HYBRID_LJ_ENERGY_REST2 if rest2 else HYBRID_LJ_ENERGY)
    sc.setName(HYBRID_LJ_FORCE_NAME)
    sc.addGlobalParameter("softcore_alpha", float(softcore_alpha))
    for name in STERIC_LAMBDAS:
        sc.addGlobalParameter(name, 0.0)
    for name in ("sigmaA", "epsilonA", "sigmaB", "epsilonB", "unique_old", "unique_new"):
        sc.addPerParticleParameter(name)
    if rest2:
        sc.addGlobalParameter(REST2_DQ, 0.0)
        sc.addPerParticleParameter("hot")
    for h in range(out.getNumParticles()):
        if h in core_set:
            row = [params_a[h][1], params_a[h][2], params_b[h][1], params_b[h][2], 0.0, 0.0]
        elif h in old_set:
            row = [params_a[h][1], params_a[h][2], params_a[h][1], 0.0, 1.0, 0.0]
        elif h in new_set:
            row = [params_b[h][1], 0.0, params_b[h][1], params_b[h][2], 0.0, 1.0]
        elif h in sites:
            row = [*particles_a[h][1:], *particles_b[h_to_b[h]][1:], 0.0, 0.0]
        else:
            _q, s, e = particles_a[h]
            row = [s, e, s, e, 0.0, 0.0]
        sc.addParticle(row + ([1.0 if h in region else 0.0] if rest2 else []))
    sc.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    sc.setCutoffDistance(nb.getCutoffDistance())
    sc.setUseSwitchingFunction(False)
    # With co-alchemical waters, every changing LJ pair belongs to this force exactly once.
    sc.setUseLongRangeCorrection(ligand_lj_lrc)
    environment = set(env)
    for group in (core_set, old_set, new_set):
        if group:
            sc.addInteractionGroup(group, environment)
    if waters:
        # Include all ordinary waters in the environment of each group for water moves.
        # Add each O-O pair once, in the interaction group of the earlier oxygen.
        others = environment - sites
        for w in reversed(waters):
            if others:
                sc.addInteractionGroup({w[0]}, others)
            others.add(w[0])
    for k in range(nb.getNumExceptions()):
        i, j, *_ = nb.getExceptionParameters(k)
        sc.addExclusion(i, j)

    # ---- assemble -------------------------------------------------------------------------------
    nb.setForceGroup(MAIN_GROUP)
    out.addForce(nb)
    for force in (standard_bonds, standard_angles, standard_torsions, coulomb):
        force.setForceGroup(MAIN_GROUP)
        out.addForce(force)
    sc.setForceGroup(SOFTCORE_GROUP)
    out.addForce(sc)
    for force in (core_bonds, core_angles):
        force.setForceGroup(HYBRID_GROUP)
        out.addForce(force)
    lj.setForceGroup(HYBRID_HOT_GROUP)
    out.addForce(lj)
    for hot_atoms, group in ((1, HYBRID_MIXED_GROUP), (0, HYBRID_GROUP)):
        if hot_atoms in lj_of_hot_atoms and lj_of_hot_atoms[hot_atoms].getNumBonds():
            lj_of_hot_atoms[hot_atoms].setForceGroup(group)
            out.addForce(lj_of_hot_atoms[hot_atoms])

    def proper(atoms) -> bool:
        i, j, m, n = atoms
        return _pair(i, j) in bonds_hybrid and _pair(j, m) in bonds_hybrid and _pair(m, n) in bonds_hybrid

    impropers = mm.CustomTorsionForce(CORE_TORSION_ENERGY)
    impropers.setName(CORE_TORSION_FORCE_NAME)
    # the REST2 factor multiplies the whole torsion, the term of A and the term of B, as the evaluator of the states
    # scales the whole group (review of PR #21: put in front of (1-lambda)*U1 + lambda*U2 it multiplied the term of
    # A alone, and a window with s != 1 sampled another Hamiltonian than the one MBAR was given)
    propers = mm.CustomTorsionForce(f"(1+rest2_ds)*U_torsion; U_torsion = {CORE_TORSION_ENERGY}" if rest2
                                    else CORE_TORSION_ENERGY)
    propers.setName(CORE_PROPER_TORSION_FORCE_NAME)
    for force in (impropers, propers):
        force.setUsesPeriodicBoundaryConditions(standard_torsions.usesPeriodicBoundaryConditions())
        for p in ("periodicity1", "phase1", "K1", "periodicity2", "phase2", "K2"):
            force.addPerTorsionParameter(p)
        force.addGlobalParameter(LAMBDA_TORSIONS, 0.0)
    if rest2:
        propers.addGlobalParameter(REST2_DS, 0.0)
    boundary = None
    if boundary_torsions:
        if not rest2:
            raise AlchemyError("boundary_torsions requires REST2")
        boundary = mm.CustomTorsionForce(f"(1+rest2_ds)^exponent*U; U = {CORE_TORSION_ENERGY}")
        boundary.setName("cufep_rest2_boundary")
        boundary.setUsesPeriodicBoundaryConditions(standard_torsions.usesPeriodicBoundaryConditions())
        boundary.setForceGroup(BOUNDARY_GROUP)
        boundary.addGlobalParameter(REST2_DS, 0.0)
        boundary.addGlobalParameter(LAMBDA_TORSIONS, 0.0)
        for i in range(propers.getNumPerTorsionParameters()):
            boundary.addPerTorsionParameter(propers.getPerTorsionParameterName(i))
        boundary.addPerTorsionParameter("exponent")
        # A common term has identical parameters at both ends. Remove it from the
        # unscaled force exactly once. Only bonded chains are proper dihedrals.
        for i in range(standard_torsions.getNumTorsions()):
            *atoms, period, phase, k = standard_torsions.getTorsionParameters(i)
            n = sum(atom in region for atom in atoms)
            if 0 < n < 4 and proper(atoms) and k.value_in_unit(_KJ):
                term = [period, phase.value_in_unit(_RAD), k.value_in_unit(_KJ)]
                boundary.addTorsion(*atoms, term + term + [n / 4])
                standard_torsions.setTorsionParameters(i, *atoms, period, phase, 0.0)
    n_hot_core = 0
    for atoms, values in core_torsions:
        if boundary is not None and proper(atoms):
            n = sum(atom in region for atom in atoms)
            if 0 < n < 4 and (values[2] or values[5]):
                boundary.addTorsion(*atoms, [*values, n / 4])
                continue
        # a proper torsion carries s if its four atoms are hot, as those of the PeriodicTorsionForce
        # (_move_hot_torsions); the whole ligand is hot unless the region is the perturbed one
        if proper(atoms) and set(atoms) <= region:
            propers.addTorsion(*atoms, values)
            if rest2 and (values[2] or values[5]):
                n_hot_core += 1
        else:
            impropers.addTorsion(*atoms, values)
    impropers.setForceGroup(HYBRID_GROUP)
    propers.setForceGroup(HYBRID_HOT_GROUP)
    out.addForce(impropers)
    out.addForce(propers)
    n_boundary = boundary.getNumTorsions() if boundary is not None else 0
    if n_boundary:
        out.addForce(boundary)
    if "CMMotionRemover" in forces_a:
        out.addForce(mm.CMMotionRemover(forces_a["CMMotionRemover"].getFrequency()))
    n_rest2_torsions = _move_hot_torsions(out, region, bonds_hybrid) if rest2 else 0
    if not rest2:
        # without REST2 the core proper torsions are a part of the hybrid group like the impropers
        propers.setForceGroup(HYBRID_GROUP)

    if waters or balance or endpoint_only:
        from cufep.alchemy.charge import check_charge, install_dispersion

        if not endpoint_only:
            check_charge(out)
        install_dispersion(out, alchemical_waters=waters)

    pos_a = np.asarray(positions_a, dtype=float)
    pos_b = np.asarray(positions_b, dtype=float)
    positions = np.vstack([pos_a, pos_b[unique_b]]) if unique_b else pos_a.copy()
    return HybridSystem(system=out, positions=positions, core=tuple(core), unique_old=tuple(unique_old),
                        unique_new=tuple(unique_new), a_to_hybrid=a_to_h, b_to_hybrid=b_to_h,
                        parameters_a=params_a, parameters_b=params_b, softcore_alpha=float(softcore_alpha),
                        rest2=bool(rest2), rest2_atoms=hot_env,
                        rest2_torsions=n_rest2_torsions + n_hot_core + n_boundary,
                        boundary_terms=n_boundary,
                        bonds=frozenset(bonds_hybrid), junctions=tuple(j.to_dict() for j in junctions),
                        torsions_off_at_an_end=sum(atoms in torsions_off["old"] for atoms, *_rest in old_unique)
                        + sum(atoms in torsions_off["new"] for atoms, *_rest in new_unique),
                        angles_off_at_an_end=len(angles_off["old"]) + len(angles_off["new"]),
                        torsions_added_at_an_end=len(torsions_added["old"]) + len(torsions_added["new"]),
                        rest2_region=rest2_region if rest2 else "ligand",
                        rest2_ligand_atoms=tuple(sorted(hot_ligand)) if rest2 else (),
                        rest2_cold_charge_change=float(cold_charge_change),
                        alchemical_waters=waters, balance_atoms=balance)


def _copy_virtual_site(site):
    """A copy of a virtual site of an environment atom (its atoms keep their indices in the hybrid)."""
    if isinstance(site, mm.ThreeParticleAverageSite):
        return mm.ThreeParticleAverageSite(site.getParticle(0), site.getParticle(1), site.getParticle(2),
                                           site.getWeight(0), site.getWeight(1), site.getWeight(2))
    if isinstance(site, mm.TwoParticleAverageSite):
        return mm.TwoParticleAverageSite(site.getParticle(0), site.getParticle(1), site.getWeight(0), site.getWeight(1))
    if isinstance(site, mm.OutOfPlaneSite):
        return mm.OutOfPlaneSite(site.getParticle(0), site.getParticle(1), site.getParticle(2),
                                 site.getWeight12(), site.getWeight13(), site.getWeightCross())
    raise AlchemyError(f"virtual site {type(site).__name__} is not supported")
