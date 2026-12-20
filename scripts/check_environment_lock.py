#!/usr/bin/env python3
"""The lock holds what the environment files ask for.

The image and the ``unit`` job of CI install ``docker/conda-linux-64.lock``, package by package; nothing is resolved.
``docker/environment.yml`` and ``docker/environment-rbfe.yml`` say what cuFEP needs, by name. This check fails if a
package one of the two names is not in the lock, or is there in a version the file does not ask for: an
environment file that was changed without the lock would change nothing of what runs. A version asked for in a form
this check does not read fails it too.

Standard library only (the ``harness`` job of CI and the hosts run it without the conda environment).

    python scripts/check_environment_lock.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "docker" / "conda-linux-64.lock"
FILES = (ROOT / "docker" / "environment.yml", ROOT / "docker" / "environment-rbfe.yml")


def locked(text: str) -> dict[str, str]:
    """name -> version of every package of an explicit lock (``.../NAME-VERSION-BUILD.conda#MD5``)."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("http"):
            continue
        file = re.sub(r"\.(conda|tar\.bz2)$", "", line.split("#")[0].rsplit("/", 1)[1])
        name, version, _build = file.rsplit("-", 2)
        out[name] = version
    return out


def asked(text: str) -> list[tuple[str, str]]:
    """(name, what is asked of its version) of every dependency of an environment file."""
    out, inside = [], False
    for line in text.splitlines():
        if re.match(r"^dependencies:\s*$", line):
            inside = True
        elif inside and (found := re.match(r"^\s+-\s+([A-Za-z0-9_.\-]+)\s*([<>=!].*)?$", line.split("#")[0].rstrip())):
            out.append((found.group(1), (found.group(2) or "").strip()))
        elif inside and line.strip() and not line.startswith((" ", "#")):
            inside = False
    return out


def numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+")[0]))


def satisfies(version: str, wanted: str) -> bool | None:
    """Whether ``version`` is one that ``wanted`` asks for: nothing, ``=X`` or ``=X.*`` (X and what follows it),
    ``==X``, ``>=X``, each with one version X. None for every other form (two comparisons, an upper limit, an
    alternative), which this check does not read: it is reported, never passed (review of 5ba5c8a: of
    ``>=8.4,<8.6`` the numbers 8, 4, 8, 6 were read, and 8.6.1 passed)."""
    if not wanted:
        return True
    if found := re.fullmatch(r"==([0-9][0-9A-Za-z.]*)", wanted):
        return version == found.group(1)
    if found := re.fullmatch(r">=([0-9][0-9.]*)", wanted):
        return numbers(version) >= numbers(found.group(1))
    if found := re.fullmatch(r"=([0-9][0-9A-Za-z.]*?)(\.\*|\*)?", wanted):
        stem = found.group(1)
        return version == stem or version.startswith(stem + ".")
    return None


def problems() -> list[str]:
    have = locked(LOCK.read_text())
    out = []
    for file in FILES:
        for name, wanted in asked(file.read_text()):
            where = f"{file.relative_to(ROOT)}: {name}{wanted}"
            if name not in have:
                out.append(f"{where} is not in {LOCK.relative_to(ROOT)}")
            elif (fits := satisfies(have[name], wanted)) is None:
                out.append(f"{where}: this check does not read that form (it reads =X, =X.*, ==X and >=X), so it "
                           f"cannot say whether {name} {have[name]} of {LOCK.relative_to(ROOT)} is asked for")
            elif not fits:
                out.append(f"{where}, but {LOCK.relative_to(ROOT)} has {name} {have[name]}")
    return out


def main() -> int:
    found = problems()
    for line in found:
        print(line)
    if found:
        print(f"{LOCK.relative_to(ROOT)} is not what the environment files ask for: make the lock again "
              "(its first lines say how)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
