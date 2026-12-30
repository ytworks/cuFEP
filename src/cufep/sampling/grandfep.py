"""Water coupling paths for Hui and de Groot, doi:10.1021/acs.jctc.6c00593, sections 2.1 and 2.2.

Numerical knots from deGrootLab/GrandFEP 5e94f82, test/hspw_tutorial/JOB/tip3p_REST2/protein/
WaterMC_80l_40MD and GC_80l_40MD_31RE_200MD (prot.yml, prot_eq.yml). Index 37 differs between
the two protocols. Time reversal reverses the ordered pairs of couplings, including that knot.
"""

import math

import openmm as mm
import openmm.unit as u

# All the Coulomb weights below the junction are zero. All LJ weights above it are one.
_LJ = (
    0.000000000000, 0.065987164360, 0.125946166347, 0.171815850423, 0.214338106225, 0.244199691054,
    0.271915636119, 0.295081930525, 0.316944544482, 0.334185910579, 0.350441825224, 0.365152750539,
    0.379403640885, 0.392553749836, 0.405443412512, 0.418280522513, 0.431183236867, 0.445108390633,
    0.459532467722, 0.475295626331, 0.491831950888, 0.510600799697, 0.530549910772, 0.552235444898,
    0.574928270614, 0.599407145639, 0.624971554883, 0.652039894051, 0.680151138666, 0.710131237662,
    0.741469300220, 0.774656418319, 0.809309819843, 0.846131921700, 0.884711996854, 0.925200351551,
    0.967205554803,
)
_CHARGE = (
    0.012109555290, 0.047727189254, 0.083937399484, 0.120397326363, 0.156825424208, 0.192979959886,
    0.228300511941, 0.262586388683, 0.295732984079, 0.327528682582, 0.358156065278, 0.387356497179,
    0.415590864516, 0.442598435398, 0.468758778558, 0.493757878613, 0.518199496702, 0.541867357526,
    0.565054987553, 0.587465550401, 0.609595303119, 0.631263289052, 0.652662961246, 0.673488244033,
    0.694155180932, 0.714463113892, 0.734591465991, 0.754208677942, 0.773687965729, 0.792821180827,
    0.811769258360, 0.830184781887, 0.848413988593, 0.866213530892, 0.883745660004, 0.900450330570,
    0.916866728595, 0.932544065044, 0.947855978016, 0.961751368250, 0.975307594103, 0.987813450609,
    1.000000000000,
)
SWAP_PATH = tuple((x, 0.) for x in (*_LJ, 0.99)) + tuple((1., q) for q in _CHARGE)
GC_PATH = tuple((x, 0.) for x in (*_LJ, 0.999)) + tuple((1., q) for q in _CHARGE)


def switching_integrator(temperature_K, friction_per_ps, seed):
    """On-step BAOAB for both MD and switching (GrandFEP 5e94f82, sampler/base.py).

    Use the constrained V R O R V splitting of openmmtools.BAOABIntegrator.
    A position projection also changes the velocity by the displacement divided
    by the duration of that drift. The barostat, if present, advances once per step.
    """
    dt = 4 * u.femtosecond
    decay = math.exp(-friction_per_ps * dt.value_in_unit(u.picosecond))
    kt = u.MOLAR_GAS_CONSTANT_R * temperature_K * u.kelvin
    integrator = mm.CustomIntegrator(dt)
    integrator.setConstraintTolerance(1e-6)
    integrator.setRandomNumberSeed(int(seed))
    integrator.addGlobalVariable("baoab_decay", decay)
    integrator.addGlobalVariable("baoab_noise", math.sqrt((1 - decay**2) * kt.value_in_unit(u.kilojoule_per_mole)))
    integrator.addPerDofVariable("unconstrained", 0.)
    integrator.addUpdateContextState()
    integrator.addComputePerDof("v", "v+0.5*dt*f/m")
    integrator.addConstrainVelocities()
    for half in range(2):
        integrator.addComputePerDof("x", "x+0.5*dt*v")
        integrator.addComputePerDof("unconstrained", "x")
        integrator.addConstrainPositions()
        integrator.addComputePerDof("v", "v+2*(x-unconstrained)/dt")
        integrator.addConstrainVelocities()
        if half == 0:
            integrator.addComputePerDof("v", "baoab_decay*v+baoab_noise*gaussian/sqrt(m)")
            integrator.addConstrainVelocities()
    integrator.addComputePerDof("v", "v+0.5*dt*f/m")
    integrator.addConstrainVelocities()
    return integrator
