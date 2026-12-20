"""The development harness: the size budget of PROGRESS.md, and the check that the English and
the Japanese README say the same thing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_progress_size  # noqa: E402
import check_readme_pair  # noqa: E402


def test_progress_log_budget():
    entry = "### 2026-01-01 — [progress] x\n- What: y\n"
    good = "# Progress\n\n## Product\n\n## Current Status\n\n## Change Log\n\n" + entry * 10
    assert check_progress_size.problems_in(good) == []
    assert any("11 Change Log entries" in p for p in check_progress_size.problems_in(good + entry))
    assert any("sections" in p for p in check_progress_size.problems_in(good.replace("## Product\n", "")))
    assert any("lines" in p for p in check_progress_size.problems_in(good + "x\n" * 200))


ENGLISH = """# tool
[English](README.md) | [日本語](README.ja.md)

- [Install](#install)

## Install

```bash
tool run config.yaml   # run or resume
```

See [the protocol](docs/protocol.md#adaptive-lambda-scheduling).

### Details
"""

JAPANESE = """# tool
[English](README.md) | [日本語](README.ja.md)

- [インストール](#インストール)

## インストール

```bash
tool run config.yaml   # 実行または再開
```

[プロトコル](docs/protocol.md#adaptive-lambda-scheduling) を参照。

### 詳細
"""


def test_the_two_readmes_are_compared_by_outline_commands_and_links(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "protocol.md").write_text("# The protocol\n\n### Adaptive lambda scheduling\n")
    for name, text in zip(check_readme_pair.PAIR, (ENGLISH, JAPANESE)):
        (tmp_path / name).write_text(text)

    def problems(japanese):
        return check_readme_pair.pair_problems(ENGLISH, japanese, tmp_path)

    # translated prose, headings and comments are allowed to differ; anchors of Japanese headings resolve
    assert problems(JAPANESE) == []
    assert any("headings differ" in p for p in problems(JAPANESE.replace("### 詳細\n", "")))
    assert any("code block 1 differs" in p for p in problems(JAPANESE.replace("config.yaml", "other.yaml")))
    assert any("links to files differ" in p for p in problems(JAPANESE.replace("docs/protocol.md", "LICENSE")))
    assert any("does not link to README.md" in p for p in problems(JAPANESE.replace("[English](README.md) | ", "")))
    assert any("no such file" in p
               for p in problems(JAPANESE.replace("docs/protocol.md#", "docs/missing.md#")))
    assert any("no such heading" in p for p in problems(JAPANESE.replace("#adaptive-lambda", "#fixed-lambda")))
    assert any("#インストール: no such heading" in p for p in problems(JAPANESE.replace("## インストール", "## 導入")))


def test_the_wiki_pages_are_compared_like_the_readmes_and_by_the_numbers_in_their_tables(tmp_path):
    """The accuracy page of the wiki in English and in Japanese: the same outline, figures and numbers in
    the tables (cells of prose are translated and are not compared); each links to the other's wiki page."""
    pair = check_readme_pair.PAIRS[1]
    wiki = check_readme_pair.WIKI
    (tmp_path / "docs" / "wiki" / "images").mkdir(parents=True)
    (tmp_path / "docs" / "wiki" / "images" / "tyk2.png").write_bytes(b"png")
    english = (f"# Accuracy\n[日本語]({wiki}Accuracy-ja)\n\n## TYK2\n\n| ligand | experiment | cuFEP | note |\n"
               "|---|---|---|---|\n| ejm_31 | -9.54 | -10.12 ± 0.50 | two windows |\n\n![TYK2](images/tyk2.png)\n")
    japanese = (f"# 精度\n[English]({wiki}Accuracy)\n\n## TYK2\n\n| リガンド | 実験値 | cuFEP | 注 |\n"
                "|---|---|---|---|\n| ejm_31 | −9.54 | -10.12 ± 0.50 | 2 つの窓 |\n\n![TYK2](images/tyk2.png)\n")

    def problems(japanese):
        return check_readme_pair.pair_problems(english, japanese, tmp_path, pair)

    assert problems(japanese) == []
    assert any("the numbers in the tables differ" in p and "'-10.12' / '-10.21'" in p
               for p in problems(japanese.replace("-10.12", "-10.21")))
    assert any("numbers in the tables differ" in p for p in problems(japanese.replace(" ± 0.50", "")))
    assert any(f"does not link to {wiki}Accuracy" in p for p in problems(japanese.replace(f"({wiki}Accuracy)", "")))
    assert any("links to files differ" in p for p in problems(japanese.replace("![TYK2](images/tyk2.png)", "")))
    assert any("no such file" in p for p in problems(japanese.replace("tyk2.png", "a2a.png")))


def test_anchors_are_those_github_gives():
    assert check_readme_pair.slug("How cuFEP compares") == "how-cufep-compares"
    assert check_readme_pair.slug("`sampling.rest2` and REST2 (pocket)") == "samplingrest2-and-rest2-pocket"
    assert check_readme_pair.slug("結果の読み方") == "結果の読み方"
    assert check_readme_pair.anchors("## Notes\n\n## Notes\n") == {"notes", "notes-1"}


def test_progress_log_reads_fenced_code_as_text_and_checks_the_budgets_of_the_sections():
    """Review of PR 2: a fenced `## Example` was taken for a section and a fenced `###` line for an
    entry; the budgets of Product (25 lines) and Current Status (80) were not checked."""
    entry = "### 2026-01-01 — [progress] x\n- What: y\n"
    good = "# Progress\n\n## Product\n\n## Current Status\n\n## Change Log\n\n" + entry * 10
    fenced = good.replace("## Current Status\n", "## Current Status\n```markdown\n## Example\n### 2026\n```\n")
    assert check_progress_size.problems_in(fenced) == []
    assert any("## Product has 26 lines" in p
               for p in check_progress_size.problems_in(good.replace("## Product\n", "## Product\n" + "x\n" * 25)))
    assert any("## Current Status has 81 lines" in p for p in check_progress_size.problems_in(
        good.replace("## Current Status\n", "## Current Status\n" + "x\n" * 80)))


def test_the_readme_check_reads_markdown_as_github_does(tmp_path):
    """Review of PR 2: inputs on which the check of the README pair was wrong."""
    c = check_readme_pair
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a (b).md").write_text("# A\n")
    # commands in ~~~ fences are compared; a `#` inside quotes is no comment
    assert c.blocks_and_text("~~~bash\ncufep run x\n~~~\n")[0] == [["cufep run x"]]
    assert c.uncommented(['cufep run --label "run #1"  # comment']) == ['cufep run --label "run #1"']
    # a line that opens with an inline code span is no fence and hides nothing after it
    assert c.outline("```cufep``` runs it\n\n## A\n\n#### B\n") == [2, 4]
    # link targets: angle brackets, titles, references, HTML; percent-encoded paths; not in code spans
    text = ("[x](<docs/missing file.md>) [y](f.md 'title') [z][r] <a href=\"g.md\">g</a> "
            "[w](docs/a%20(b).md) `[v](docs/nothing.md)`\n\n[r]: h.md\n")
    assert sorted(c.links(text)) == sorted(["docs/missing file.md", "f.md", "h.md", "g.md", "docs/a%20(b).md"])
    missing = c.link_problems("README.md", text, tmp_path)
    assert sorted(p.split(": ")[1] for p in missing) == sorted([
        "link to docs/missing file.md", "link to f.md", "link to h.md", "link to g.md"])
    # anchors: headings with links and code, setext, indented ATX, HTML ids, numbering of repeats
    doc = ("### See [protocol](docs/protocol.md)\n\nTitle\n=====\n\n   ## Indented\n\n<a id=\"here\"></a>\n\n"
           "## Notes\n\n## Notes 1\n\n## Notes\n\n## `sampling.rest2` and REST2\n")
    assert c.anchors(doc) == {"see-protocol", "title", "indented", "here", "notes", "notes-1", "notes-2",
                              "samplingrest2-and-rest2"}


def fake_docker(tmp_path, missing=""):
    """A `docker` that records its arguments; `image inspect` fails for the image named missing."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.log"
    script = bin_dir / "docker"
    script.write_text(f"""#!/bin/bash
echo "$*" >> {log}
if [[ "$1 $2" == "image inspect" && "$3" == "{missing}" ]]; then exit 1; fi
if [[ "$1 $2" == "container inspect" ]]; then exit 1; fi
if [[ "$1" == run ]]; then printf '%s\\n' "$@"; fi
exit 0
""")
    script.chmod(0o755)
    return {**__import__("os").environ, "PATH": f"{bin_dir}:" + __import__("os").environ["PATH"]}, log


def test_spikes_run_sh_calls_the_image_as_it_did_before_the_wrapper(tmp_path):
    """Review of PR 2: GPUS=2 is a count of GPUs for docker, as in the old spikes/run.sh, and the
    script runs in /work from any directory."""
    import subprocess

    env, _ = fake_docker(tmp_path)
    run = lambda gpus=None: subprocess.run(  # noqa: E731
        ["bash", str(ROOT / "spikes" / "run.sh"), "x.py"], cwd=ROOT / "spikes", capture_output=True, text=True,
        env={**env, **({"GPUS": gpus} if gpus is not None else {})}).stdout.splitlines()
    args = run("2")
    assert args[args.index("--gpus") + 1] == "2" and args[args.index("-w") + 1] == "/work"
    assert args[-5:] == ["--entrypoint", "/usr/bin/env", "cufep:dev", "python", "x.py"]
    assert run()[run().index("--gpus") + 1] == "all"
    assert run('"device=1"')[run('"device=1"').index("--gpus") + 1] == '"device=1"'


def test_the_wrapper_never_builds_an_image_it_was_not_asked_to_build(tmp_path):
    """Review of PR 2: a missing tag was built from the working tree, so IMAGE=cufep:<commit> named a
    tree that was not that commit."""
    import subprocess

    env, log = fake_docker(tmp_path, missing="cufep:missing")
    wrapper = str(ROOT / "scripts" / "in_docker.sh")
    done = subprocess.run(["bash", wrapper, "--image", "cufep:missing", "python", "-V"], capture_output=True,
                          text=True, env=env)
    assert done.returncode == 2 and "not found" in done.stderr
    assert not any(line.startswith(("build", "run")) for line in log.read_text().splitlines())
    for bad in (["--gpus"], ["--gpus", '"device=1"'], ["--gpus", "0", "--docker-gpus", "2"]):
        assert subprocess.run(["bash", wrapper, *bad, "python"], capture_output=True, env=env).returncode == 2
    args = subprocess.run(["bash", wrapper, "--gpus", "6,7", "python"], capture_output=True, text=True,
                          env=env).stdout.splitlines()
    assert args[args.index("--gpus") + 1] == '"device=6,7"'


def test_names_of_commercial_fep_products_are_kept_to_accuracy_and_sources():
    """The owner's rule (2026-11-20): no text presents a decision of cuFEP as following a commercial FEP
    product; such names appear only where accuracy is compared and where a source is cited."""
    import check_names

    assert check_names.problems_in("docs/protocol.md", "as in FEP+ and Flare") == [
        "docs/protocol.md:1: Flare",
        "docs/protocol.md:1: FEP+ (only for comparing accuracy or citing a source, in the files listed in "
        "scripts/check_names.py)"]
    assert check_names.problems_in("src/cufep/mps.py", "\n# Desmond mps_factor") == ["src/cufep/mps.py:2: Desmond"]
    assert check_names.problems_in("src/cufep/benchmarks/runner.py", "| cuFEP | FEP+ |") == []
    assert check_names.problems_in("README.md", "the Schrödinger public binding free energy benchmark") == []
    assert check_names.problems_in("README.md", "the method of Cresset Flare") != []


def test_the_checks_hold_on_the_inputs_of_the_review_of_pr_3(tmp_path):
    """Independent review of PR 3: inputs on which the checks were still wrong."""
    import unicodedata

    import check_names

    c = check_readme_pair
    # PROGRESS.md: a line that opens with a code span is no fence (one reader of fences for both checks)
    progress = "# P\n\n## Product\n```x``` is a tool\n\n## Current Status\n\n## Change Log\n"
    assert check_progress_size.problems_in(progress) == []
    # names in any case and in decomposed Unicode
    assert len(check_names.problems_in("docs/protocol.md", "as desmond and flare and CRESSET do")) == 3
    assert check_names.problems_in("docs/protocol.md", unicodedata.normalize("NFD", "Schrödinger")) != []
    # README: fences inside list items, shortcut references, ids of any element, HTML comments,
    # links from the root and with a query, an apostrophe in a command, multi-line setext, entities
    assert c.blocks_and_text("1. run\n\n    ```bash\n    cufep run a.yaml\n    ```\n")[0] == [["    cufep run a.yaml"]]
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "p.md").write_text("# P\n")
    text = "[guide]\n\n[guide]: docs/missing.md\n\n[root](/docs/p.md) [raw](docs/p.md?plain=1)\n"
    assert [p.split(": ")[1] for p in c.link_problems("README.md", text, tmp_path)] == ["link to docs/missing.md"]
    assert c.anchors('<div id="x"></div>\n<h2 id="y">Y</h2>\n<a data-id="z"></a>\n') >= {"x", "y"}
    assert "z" not in c.anchors('<a data-id="z"></a>\n')
    assert c.outline("<!--\n## Hidden\n-->\n## Shown\n") == [2]
    assert c.uncommented(["echo it's fine # comment"]) == ["echo it's fine"]
    assert c.anchors("Line one\nline two\n========\n\n## A &amp; B\n") == {"line-one-line-two", "a--b"}


def test_the_scripts_import_only_names_that_cufep_has():
    """Review of PR #21 (P2): a function of the package was removed, and spikes/m35_bulk_water_gcmc.py, the check
    of the values of bulk water that the grand canonical moves use, stopped with an ImportError when it started.
    Every name that a script of spikes/ or scripts/ imports from cufep is one its module defines (or a module of
    the package), read from the source without importing anything."""
    import ast

    def defined(module: str) -> set[str] | None:
        base = ROOT / "src" / Path(*module.split("."))
        source = base.with_suffix(".py") if base.with_suffix(".py").exists() else base / "__init__.py"
        if not source.exists():
            return None
        names = {child.stem for child in base.iterdir()} if base.is_dir() else set()
        for node in ast.parse(source.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        return names

    scripts = sorted([*(ROOT / "spikes").glob("*.py"), *(ROOT / "scripts").glob("*.py")])
    assert len(scripts) > 40
    missing = []
    for script in scripts:
        for node in ast.walk(ast.parse(script.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "cufep":
                names = defined(node.module)
                for alias in node.names:
                    if names is None or alias.name not in names:
                        missing.append(f"{script.relative_to(ROOT)}: from {node.module} import {alias.name}")
    assert missing == []


def test_the_lock_holds_what_the_environment_files_ask_for(tmp_path, monkeypatch):
    """The image and the unit job of CI install the lock and resolve nothing: an environment file that asks for a
    package the lock does not hold, or for another version of one, is reported (the files of the repository are
    not)."""
    import check_environment_lock as check

    assert check.problems() == []
    lock = tmp_path / "conda-linux-64.lock"
    lock.write_text("# platform: linux-64\n@EXPLICIT\n"
                    "https://conda.anaconda.org/conda-forge/linux-64/openmm-8.6.1-py312hb1e61a7_1.conda#a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5\n"
                    "https://conda.anaconda.org/conda-forge/linux-64/python-3.12.16-h5f976f7_0_cpython.conda#b6b6b6b6b6b6b6b6b6b6b6b6b6b6b6b6\n"
                    "https://conda.anaconda.org/conda-forge/noarch/pydantic-2.14.4-pyhcf101f3_0.conda#c7c7c7c7c7c7c7c7c7c7c7c7c7c7c7c7\n")
    spec = tmp_path / "environment.yml"
    spec.write_text("name: cufep\nchannels:\n  - conda-forge\ndependencies:\n  - python=3.12\n  - openmm=8.4.*\n"
                    "  # a comment\n  - pydantic>=2\n  - rdkit\n")
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "LOCK", lock)
    monkeypatch.setattr(check, "FILES", (spec,))
    found = check.problems()
    assert len(found) == 2
    assert "openmm=8.4.*" in found[0] and "has openmm 8.6.1" in found[0] and "rdkit is not in" in found[1]
    # review of 5ba5c8a (P3): a form the check does not read is reported. Of ``>=8.4,<8.6`` it read the numbers
    # 8, 4, 8, 6, and the 8.6.1 of the lock, which that range leaves out, passed
    spec.write_text("dependencies:\n  - openmm>=8.4,<8.6\n  - python=3.12|3.13\n  - pydantic>=2\n")
    found = check.problems()
    assert len(found) == 2 and all("does not read that form" in line for line in found)
    assert "openmm>=8.4,<8.6" in found[0] and "python=3.12|3.13" in found[1]
    # review of e68de0d (P3): nor does a dependency drop out of the check before it is compared. Each of these
    # lines asks for an OpenMM the lock does not hold and was passed over: the pattern of a dependency did not match
    # it (quoted, the version after a space, a channel, a list of conditions), or its whole list was not found
    # (a comment after the key, no indentation)
    passed_over = ['  - "openmm>=8.4,<8.6"', "  - openmm 8.4.*", "  - conda-forge::openmm=8.4.*",
                   "  - openmm[version='>=8.4,<8.6']", "  - pip:"]
    for line in passed_over:
        spec.write_text(f"dependencies:\n{line}\n  - pydantic>=2\n")
        found = check.problems()
        assert len(found) == 1 and "does not read" in found[0] and line.strip() in found[0], (line, found)
    for text in ("dependencies: # what runs\n  - openmm=8.4.*\n", "dependencies:\n- openmm=8.4.*\nname: cufep\n",
                 "dependencies:\n  - openmm~=8.4\n", "dependencies:\n  - openmm=8.4*\n"):
        spec.write_text(text)
        found = check.problems()
        assert len(found) == 1 and "openmm" in found[0], (text, found)
    for text in ("name: cufep\n", "dependencies: [openmm=8.4.*]\n",
                 # (the review of this fix) the key spelled another way beside the list that is read; a character
                 # that ends a line for Python and not for YAML, after which the rest of the list was dropped
                 '"dependencies":\n  - openmm=8.4.*\ndependencies:\n  - pydantic>=2\n',
                 "dependencies:\n  - pydantic>=2\x0c,<2\n  - openmm=8.4.*\n"):
        spec.write_text(text)
        assert check.problems() and all("does not read" in line for line in check.problems()[:1]), text
    # the lock: a line that is not the address of one package, and a package named twice, are reported
    spec.write_text("dependencies:\n  - openmm=8.6.*\n")
    md5, other = "a5" * 16, "d8" * 16
    held = f"https://conda.anaconda.org/conda-forge/linux-64/openmm-8.6.1-py312_1.conda#{md5}"
    lock.write_text(f"@EXPLICIT\n{held}\n")
    assert check.problems() == []
    for line in ("file:///opt/openmm-8.6.1-py312_1.conda", "https://conda.anaconda.org/conda-forge/linux-64/openmm.conda",
                 f"https://conda.anaconda.org/conda-forge/linux-64/openmm-8.4.0-py312_0.conda#{other}",   # twice
                 "https://conda.anaconda.org/conda-forge/linux-64/pydantic-2.14.4-pyh_0.conda",       # no checksum
                 # (the review of this fix) two addresses on one line: the last one was read
                 f"https://h/linux-64/pydantic-1.0-py_0.conda?x=/pydantic-2.14.4-py_1.conda#{other}",
                 f"https://h/linux-64/pydantic-1.0-py_0.conda#{other}/pydantic-2.14.4-py_1.conda"):
        lock.write_text(f"@EXPLICIT\n{held}\n{line}\n")
        found = check.problems()
        assert len(found) == 1 and "does not read the line" in found[0] and line in found[0], (line, found)
    # ``>=`` is read between versions that are numbers alone: a release candidate is not later than its release
    lock.write_text("@EXPLICIT\nhttps://conda.anaconda.org/conda-forge/noarch/pydantic-2.0rc1-pyh_0.conda#c7c7c7c7c7c7c7c7c7c7c7c7c7c7c7c7\n")
    spec.write_text("dependencies:\n  - pydantic>=2.0\n")
    assert len(check.problems()) == 1 and "does not read that form" in check.problems()[0]
