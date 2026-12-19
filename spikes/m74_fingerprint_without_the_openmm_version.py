"""``spikes/m39`` or ``spikes/m52`` with the checksum of a System taken from its XML as OpenMM 8.4 wrote it.

The conditions of the samples of a leg hold a checksum of the XML of its System (``LegSpec.conditions``), and
the XML names the version of OpenMM that wrote it, in one attribute of its first element
(``<System openmmVersion="8.4" ...>``). The records so far were written with OpenMM 8.4. In an image with another
OpenMM every checksum differs by that attribute, so samples are not continued after OpenMM has been upgraded
(``docs/protocol.md``, the conditions of the samples), and ``m39`` and ``m52`` report every leg as different whatever
its System is (plan of 2026-12-20, check A3: all 182 legs compared in the image with 8.6.1).

This script runs one of the two with the attribute written as the records have it before the checksum is taken, and
changes nothing else: a leg it reports as the same has, in this image, a System whose XML is that of the record
byte for byte apart from that attribute. It answers whether the image builds the System of the record; it reads
only, and it changes nothing of what a run does or continues.

    scripts/in_docker.sh python spikes/m74_fingerprint_without_the_openmm_version.py \
        spikes/m39_same_system_as_a_record.py runs/benchmark_rbfe_tyk2_full_openff221_172ef9f [EDGE ...]
"""
from __future__ import annotations

import hashlib
import re
import runpy
import sys

#: the version of OpenMM in the XML of the Systems of the records
AS_THE_RECORDS = "8.4"
VERSION = re.compile(r'(<System\b[^>]*?\bopenmmVersion=")[^"]*(")')


def main(script: str, *arguments: str) -> None:
    from cufep.sampling import worker

    conditions_as_they_are = worker.LegSpec.conditions

    def conditions(self) -> dict:
        out = conditions_as_they_are(self)
        xml, replaced = VERSION.subn(rf"\g<1>{AS_THE_RECORDS}\g<2>", self.system_xml, count=1)
        if replaced != 1:
            raise SystemExit("the XML of a System does not name the version of OpenMM in its first element")
        out["system_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
        return out

    worker.LegSpec.conditions = conditions
    sys.argv = [script, *arguments]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(*sys.argv[1:])
