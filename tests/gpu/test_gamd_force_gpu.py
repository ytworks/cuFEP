"""GaMD on stock CUDA and cuPotential, including the worker's XML round trip."""
from dataclasses import replace

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest
from conftest import build_dipeptides_in_water, build_hybrid_edge, path_check_case, potential, reference_context

from cufep.alchemy.factory import bonded_pairs
from cufep.alchemy.gamd import GAMD_GROUP, basis_values, install_gamd, region_energies
from cufep.backends import get_backend
from cufep.backends.base import clone_system
from cufep.backends.cupotential import CuPotentialBackend
from cufep.engine.protocol import make_state_evaluator
from cufep.sampling.states import R_GAS, set_state

pytestmark = pytest.mark.gpu
CUDA = any(mm.Platform.getPlatform(i).getName() == "CUDA" for i in range(mm.Platform.getNumPlatforms()))
needs_plugin = pytest.mark.skipif(not CuPotentialBackend.available()[0], reason="cuPotential not available")


@pytest.fixture(scope="module", params=["abfe", "rbfe", "abfe-rest2", "rbfe-rest2"])
def gamd_leg(request):
    rest2 = request.param.endswith("-rest2")
    if request.param.startswith("abfe"):
        peptides = build_dipeptides_in_water(box_nm=3.2)
        case = path_check_case(peptides, rest2, "different", "impropers")
        system, states, pos, box = (case[key] for key in ("system", "states", "positions", "box"))
        hot = case["ligand"] + peptides[-1][:12] if rest2 else None
        install_gamd(system, case["ligand"], peptides[-1], bonded_pairs(system), hybrid=False, hot_atoms=hot)
    else:
        from cufep.rbfe.hybrid import make_hybrid_system
        from cufep.rbfe.states import HybridState

        *edge, box = build_hybrid_edge(box_nm=3.2)
        hybrid = make_hybrid_system(*edge, dummy_bonded_terms="separated", rest2=rest2,
                                    rest2_region="perturbed" if rest2 else "ligand")
        system, pos = hybrid.system, hybrid.positions
        states = [HybridState(x, 1 + min(x, 1 - x) if rest2 else 1.0) for x in (0.0, 0.2, 0.5, 0.7, 1.0)]
        install_gamd(system, hybrid.ligand_atoms, (), hybrid.bonds, hybrid=True,
                     hot_atoms=hybrid.rest2_ligand_atoms if rest2 else None)
    reference = reference_context(system, pos, box)
    basis = basis_values(reference)
    fixed = []
    for i, state in enumerate(states):
        if i not in (0, len(states) - 1):
            state = replace(state, gamd=tuple((float(v) + 20, 0.01) for v in region_energies(basis, state)))
        fixed.append(state)
    set_state(reference, fixed[2])
    return system, pos, box, fixed, _boost(reference)


def _boost(context):
    st = context.getState(getEnergy=True, getForces=True, groups={GAMD_GROUP})
    kj = unit.kilojoule_per_mole
    return st.getPotentialEnergy().value_in_unit(kj), st.getForces(asNumpy=True).value_in_unit(kj / unit.nanometer)


@pytest.mark.skipif(not CUDA, reason="no CUDA platform")
@pytest.mark.parametrize("backend", [
    "openmm", pytest.param("cupotential", marks=[needs_plugin, pytest.mark.cupotential]),
])
def test_gamd_on_cuda_gives_the_reference_force_and_the_energy_of_each_window(gamd_leg, backend):
    system, pos, box, states, (e, f) = gamd_leg
    be = get_backend(backend)
    integ = be.make_integrator(300 * unit.kelvin, 1 / unit.picosecond, 1 * unit.femtoseconds, seed=9)
    ctx = be.make_context(be.prepare_system(clone_system(system), 0), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    set_state(ctx, states[2])
    measured_e, measured_f = _boost(ctx)
    # Relative energy and force tolerances of test_gpu.py, applied here to just the GaMD group.
    assert measured_e == pytest.approx(e, rel=1e-4)
    assert np.linalg.norm(f - measured_f) < 1e-3 * np.linalg.norm(f)
    # One Context changes state repeatedly. Each cross energy must include the *target* boost.
    red, _ = make_state_evaluator(ctx, states, 300.0, None).reduced_potentials(restore=states[2])
    assert _boost(ctx)[0] == pytest.approx(measured_e, rel=1e-5)
    direct = []
    for state in states:
        set_state(ctx, state)
        direct.append(potential(ctx) / (300 * R_GAS))
    direct = np.asarray(direct)
    assert np.max(np.abs((red - red[0]) - (direct - direct[0]))) < 0.02
    # Exercise MD on the converted System as well as direct energy queries.
    set_state(ctx, states[2])
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, 9)
    integ.step(5)
    at = basis_values(ctx)
    expected = sum(0.5 * k * max(e - v, 0) ** 2
                   for (e, k), v in zip(states[2].gamd, region_energies(at, states[2]), strict=True))
    assert _boost(ctx)[0] == pytest.approx(expected, rel=1e-4, abs=1e-5)
    assert np.isfinite(potential(ctx))
