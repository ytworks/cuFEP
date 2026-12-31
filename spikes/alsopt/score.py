"""Read the frozen w12 controls for the TYK2 ALS-to-BAR audit."""

import math
import re
from pathlib import Path

from als_checks import (
    ARMS,
    COMMIT,
    ROOT,
    S0,
    TARGETS,
    equal,
    need,
    read,
    sha,
)

from cufep.analysis.mbar import ANALYSIS_VERSION

OPS = ROOT / "ops"
FIRST = ARMS[0]
W12 = "w12"
SIZE = {"tyk2": (22, 16), "a2a": (21, 17)}
IMAGE = (ROOT / "image-id.txt").read_text().strip()
BASELINE = {
    "tyk2": "5a2dee542d04651f7e5af9f93bc6da6210cbc946c19f1a643928cdde15abf621",
    "a2a": "b96477cbb8bae5dfdc90ac50cfdca49046a430b539b6794c5494516410dcbdb5",
}

need(__debug__ and re.fullmatch("[a-f0-9]{40}", COMMIT) and re.fullmatch("sha256:[a-f0-9]{64}", IMAGE), ROOT)
equal(COMMIT, (ROOT / "commit.txt").read_text().strip(), ROOT)
equal(ANALYSIS_VERSION, 10, ROOT)
equal(sha(S0 / "archives.json"), "9d76c8c27258dde1dc4c6cbd96b4f99cb419b77413aba1d1371f86c8f87924cd", S0)
equal(sha(S0 / "plans.json"), "dd81ce4678011c90a4e49924e2ee8e9c36b9e6c53fdee2c79d966db0143a4ee0", S0)
archive = read(S0 / "archives.json")
nets = read(S0 / "plans.json")["networks"]
old = {(r["arm"], r["target"], r["edge"]): r for r in archive["edges"]}
equal(sha(Path("/work/spikes/rbfe_grand_scores.py")), archive["scorer_sha256"], S0)


def done(d):
    need((d / "done").is_file() and not (d / "attention").exists(), d)


def summary(target, path):
    s = read(path)
    edges, ligands = SIZE[target]
    need(not any(s.get(k) for k in ("not_run", "failed_in_this_run", "inconsistent_edges")), path)
    equal([e["edge"] for e in s["edges"]], nets[target]["edges"], path)
    equal(len(set(nets[target]["edges"])), edges, path)
    equal(set(s["dg"]["values"]), set(nets[target]["ligands"]), path)
    equal(len(s["dg"]["values"]), ligands, path)
    equal(len(s["cycle_closures"]), edges - ligands + 1, path)
    for c in s["cycle_closures"]:
        need(math.isfinite(c["sum_kcal_mol"]) and 0 < c["se_kcal_mol"] < math.inf, path)
    return s


def controls():
    refs = {}
    for t in TARGETS:
        path = Path(archive["snapshots"]) / W12 / t / "summary.json"
        equal(sha(path), BASELINE[t], path)
        refs[t] = summary(t, path)
        for e in refs[t]["edges"]:
            saved = old[W12, t, e["edge"]]
            equal(saved["source_commit"], "3c78d37f317e", path)
            for key in ("ddg", "se", "exp_ddg", "not_reliable", "few_samples"):
                equal(e[key], saved[key], e["edge"])
    return refs
