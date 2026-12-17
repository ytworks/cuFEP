"""The states of a path on one platform: the record of the differences that the tests hold to their tolerances
(issue #34, work 1; ``cufep.alchemy.path_check``), written as JSON.

    scripts/in_docker.sh python spikes/m63_path_state_record.py Reference -o spikes/out/m63/reference.json
    scripts/in_docker.sh --gpus 0 python spikes/m63_path_state_record.py openmm -o spikes/out/m63/openmm.json
    scripts/in_docker.sh --gpus 0 python spikes/m63_path_state_record.py cupotential --box-nm 3.2

The platform is ``Reference`` or ``CPU`` (OpenMM's platforms of that name; CPU with one thread and deterministic
forces) or a backend of cuFEP, ``openmm`` or ``cupotential`` (the GPU a leg runs on; the plugin needs a box of
3.2 nm). The inputs are the cells of the test matrix (``PATH_CHECK_CASES`` in ``tests/conftest.py``): two
alanine dipeptides in water, REST2 off and on, the two coefficients of the restraint equal and different, and no
rotatable bond, one, or two with an improper torsion about one of them. One record per cell: every difference
with its unit and the tolerance given here (``--tolerance NAME=VALUE``, none by default), the platform, its
precision, the states. Nothing is timed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import openmm as mm
import openmm.unit as u

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from conftest import PATH_CHECK_CASES, build_dipeptides_in_water, path_check_case  # noqa: E402

from cufep.alchemy.path_check import UNITS, beyond_tolerance, path_state_record  # noqa: E402


def context_maker(platform: str, device: int):
    """``(system -> Context on the platform, the name of the backend in the record)``."""
    if platform in ("Reference", "CPU"):
        properties = {"Threads": "1", "DeterministicForces": "true"} if platform == "CPU" else {}

        def make(system):
            return mm.Context(system, mm.VerletIntegrator(0.001 * u.picoseconds),
                              mm.Platform.getPlatformByName(platform), properties)

        return make, f"OpenMM {platform} platform"
    from cufep.backends import get_backend

    backend = get_backend(platform)

    def make(system):
        integrator = backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
        return backend.make_context(backend.prepare_system(system), integrator, device)

    return make, backend.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("platform", choices=["Reference", "CPU", "openmm", "cupotential"])
    parser.add_argument("--box-nm", type=float, default=None,
                        help="edge of the box of water (default: 2.4 on Reference and CPU, 3.2 on a backend)")
    parser.add_argument("--device", type=int, default=0, help="the GPU of a backend")
    parser.add_argument("--tolerance", action="append", default=[], metavar="NAME=VALUE",
                        help=f"a tolerance for a number of the record ({', '.join(UNITS)})")
    parser.add_argument("-o", "--output", type=Path, default=None, help="the JSON file (default: standard output)")
    args = parser.parse_args()
    tolerances = {name: float(value) for name, value in (item.split("=", 1) for item in args.tolerance)}
    box_nm = args.box_nm if args.box_nm is not None else (2.4 if args.platform in ("Reference", "CPU") else 3.2)
    dipeptides = build_dipeptides_in_water(box_nm=box_nm)
    context_of, backend = context_maker(args.platform, args.device)
    records, beyond = [], 0
    for rest2, coefficients, softened in PATH_CHECK_CASES:
        record = path_state_record(context_of=context_of, backend=backend, tolerances=tolerances,
                                   **path_check_case(dipeptides, rest2, coefficients, softened))
        records.append(record)
        numbers = ", ".join(f"{name} {number['value']:.2e}" for name, number in record["differences"].items()
                            if number["value"] is not None)
        print(f"REST2 {'on' if rest2 else 'off'}, coefficients {coefficients}, {softened}: {numbers}", file=sys.stderr)
        for line in beyond_tolerance(record):
            beyond += 1
            print(f"  beyond its tolerance: {line}", file=sys.stderr)
    text = json.dumps(records, indent=1)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 1 if beyond else 0


if __name__ == "__main__":
    sys.exit(main())
