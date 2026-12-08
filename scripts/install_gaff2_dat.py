"""Install the parameter file of GAFF2 version 2.30 (``forcefield.ligand: gaff-2.2.30``) into this environment.

openmmforcefields' ``GAFFTemplateGenerator`` takes every GAFF parameter of a ligand from the frcmod file that
AmberTools' parmchk2 writes from the gaff.dat it is given (with the atom types of AmberTools' antechamber);
openmmforcefields carries the files up to GAFF2 2.2.20. GAFF2 2.30 (October 2025) is distributed only in the
gaff2.dat of AmberTools 26.0, which cannot be installed beside the OpenMM 8.4 the cuPotential plugin is built for
(openmmforcefields 0.15.1 needs AmberTools < 25). The data of antechamber (``dat/antechamber``: atom types,
parmchk2's tables, BCC parameters) of AmberTools 24.8 and 26.0 are the same files; what 2.30 changes is the
parameter file. This script takes that file from the conda-forge package of AmberTools 26.0 (its sha256 pinned),
checks its first line and writes it where :func:`cufep.prep.forcefield.gaff_parameter_file` looks for it. It is run
when the image is built and in CI.

    python scripts/install_gaff2_dat.py
"""
from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

PACKAGE = ("https://conda.anaconda.org/conda-forge/linux-64/"
           "ambertools-26.0-cuda_None_nompi_py310hd4529b1_100.conda")
SHA256 = "43d7caf7e01c6e1ea59b5bbac67aae4aa4b3acd11fe0ba8bc4cfc1085ab33d07"
MEMBER = "dat/leap/parm/gaff2.dat"
FIRST_LINE = "AMBER General Force Field for organic molecules (Version 2.2.30, Oct 2025)"
#: where cuFEP looks for the parameter files of the GAFF versions it adds (cufep.prep.forcefield)
TARGET = Path(sys.prefix) / "share" / "cufep" / "gaff" / "gaff-2.2.30.dat"


def gaff2_dat(package: bytes) -> bytes:
    """The gaff2.dat of a conda package (.conda: a zip holding the zstandard tar ``pkg-*.tar.zst``)."""
    import zstandard

    archive = zipfile.ZipFile(io.BytesIO(package))
    name = next(n for n in archive.namelist() if n.startswith("pkg-"))
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(archive.open(name)), mode="r|") as tar:
        for member in tar:
            if member.name == MEMBER:
                return tar.extractfile(member).read()
    raise SystemExit(f"{PACKAGE}: no {MEMBER}")


def main() -> int:
    package = urllib.request.urlopen(PACKAGE).read()
    digest = hashlib.sha256(package).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{PACKAGE}: sha256 {digest}, expected {SHA256}")
    data = gaff2_dat(package)
    first = data.decode().splitlines()[0].strip()
    if first != FIRST_LINE:
        raise SystemExit(f"{MEMBER} of {PACKAGE} begins {first!r}, expected {FIRST_LINE!r}")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)
    print(f"{TARGET}: {first}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
