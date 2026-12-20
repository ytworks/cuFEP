#!/usr/bin/env python3
"""The lock holds what the environment files ask for.

The image and the ``unit`` job of CI install ``docker/conda-linux-64.lock``, package by package; nothing is resolved.
``docker/environment.yml`` and ``docker/environment-rbfe.yml`` say what cuFEP needs, by name. This check fails if a
package one of the two names is not in the lock, or is there in a version the file does not ask for: an
environment file that was changed without the lock would change nothing of what runs. A version asked for in a form
this check does not read fails it too, and so does every line among the dependencies that it does not read.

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


def locked(text: str) -> tuple[dict[str, str], list[str]]:
    """(name -> version of every package of an explicit lock (``.../NAME-VERSION-BUILD.conda#MD5``), what of the
    lock this check does not read: a line that is no comment, not ``@EXPLICIT`` and no such address with its
    checksum (the checksum is what keeps a rebuild from changing a package), and a package the lock names
    twice). A line ends at a line feed and nowhere else."""
    out, unread = {}, []
    for raw in text.split("\n"):
        line = raw.strip(" \t\r")
        if not line or line.startswith("#") or line == "@EXPLICIT":
            continue
        found = re.fullmatch(r"https?://[^\s?#]+/([^/\s?#]+)\.(?:conda|tar\.bz2)#[0-9a-f]{32}", line)
        parts = found.group(1).rsplit("-", 2) if found else []
        if len(parts) != 3 or parts[0] in out:
            unread.append(line)
            continue
        out[parts[0]] = parts[1]
    return out, unread


def asked(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """((name, what is asked of its version) of every dependency of an environment file, what of its dependencies
    this check does not read).

    A dependency is a line ``- NAME`` or ``- NAME`` with a comparison after the name, under a line ``dependencies:``
    (a comment may follow either). Every other line there is not read and is given back as it is, so that it is
    reported and never passed over: a quoted one (``- "openmm>=8.4,<8.6"``), a version after a space, a channel
    before the name, a list within the list; so is a file in which no line ``dependencies:`` is found (review of
    e68de0d: a line the pattern did not match, and the whole list under ``dependencies: # a comment``, dropped out
    of the check without a word)."""
    out, unread, inside, lists = [], [], False, 0
    for raw in text.split("\n"):                                     # (a line ends at a line feed and nowhere else)
        line = raw.split("#")[0].rstrip(" \t\r")
        if not line.strip(" \t"):
            continue
        if line[0] not in " \t-":                                    # a key of the file ends the list before it
            inside = line == "dependencies:"
            lists += inside
            if not inside and "dependencies" in line:
                unread.append(raw.strip())               # (the key spelled another way, or with its list on its line)
            continue
        if not inside:
            continue
        if found := re.fullmatch(r"\s*-\s+([A-Za-z0-9_.\-]+)\s*([<>=!~].*)?", line):
            out.append((found.group(1), (found.group(2) or "").strip()))
        else:
            unread.append(raw.strip())
    if not lists:
        unread.append("(no line 'dependencies:' in the file)")
    return out, unread


def numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+")[0]))


#: a version this check compares by its numbers: numbers with dots between them, nothing else
NUMBERS = r"[0-9]+(?:\.[0-9]+)*"


def satisfies(version: str, wanted: str) -> bool | None:
    """Whether ``version`` is one that ``wanted`` asks for: nothing, ``=X`` or ``=X.*`` (X and what follows it),
    ``==X``, ``>=X``, each with one version X. None for every other form (two comparisons, an upper limit, an
    alternative, a pattern without the dot), which this check does not read: it is reported, never passed (review
    of 5ba5c8a: of ``>=8.4,<8.6`` the numbers 8, 4, 8, 6 were read, and 8.6.1 passed). ``>=X`` is read only between
    versions that are numbers and dots; of a version with letters (a release candidate) it cannot say which is
    the later."""
    if not wanted:
        return True
    if found := re.fullmatch(r"==([0-9][0-9A-Za-z.]*)", wanted):
        return version == found.group(1)
    if found := re.fullmatch(rf">=({NUMBERS})", wanted):
        return numbers(version) >= numbers(found.group(1)) if re.fullmatch(NUMBERS, version) else None
    if found := re.fullmatch(r"=([0-9][0-9A-Za-z.]*?)(\.\*)?", wanted):
        stem = found.group(1)
        return version == stem or version.startswith(stem + ".")
    return None


def problems() -> list[str]:
    have, unread = locked(LOCK.read_text())
    out = [f"{LOCK.relative_to(ROOT)}: this check does not read the line {line} (the address of one package, each "
           "package once)" for line in unread]
    for file in FILES:
        dependencies, unread = asked(file.read_text())
        for line in unread:
            out.append(f"{file.relative_to(ROOT)}: this check does not read {line} among its dependencies (it reads "
                       "'- NAME' with nothing, =X, =X.*, ==X or >=X after the name), so it cannot hold the lock to it")
        for name, wanted in dependencies:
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
