"""Check the one pre-review edge against the release image without running or editing either leg."""

import json
from pathlib import Path

import yaml
from als_checks import COMMIT, LEGS, ROOT, batch_report, equal, fields, load_rbfe_config, log_check, need, read, sha
from score import FIRST, IMAGE, OPS, W12, controls, done, nets, old

from cufep import __file__ as installed
from cufep.alchemy.schedule import Schedule
from cufep.rbfe.leg import check_leg_reuse

need(installed.startswith("/opt/"), installed)
equal(COMMIT, "76960f41141129091b168574db1387334cae1b83", "release")
equal(IMAGE, "sha256:0ac4a975df440dd288b2b920e02ca68461407bcae09a7c633ba6f8b6711774cd", "release")
controls()
out = ROOT / FIRST / "tyk2"
d = OPS / FIRST / "tyk2"
p = d / "first"
done(p)
source = (p / "image-id").read_text().strip()
equal(source, "sha256:9999b3655004341e62cf49e1172cd6d4b9e28e152a23405de69434511022383a", "pre-review image")
equal((p / "exit").read_text().strip(), "0", p)
log_check(p / "command.log")
job = read(d / "job.json")
edge = job["edges"][0]
equal(edge, "ejm_31~ejm_42", d)
cfg = load_rbfe_config(Path(job["yaml"]))
cfg_dict = cfg.model_dump(mode="json")
cfg_dict["resources"]["gpus"] = list(range(5))
effective = out / "resolved_config.yaml"
equal(yaml.safe_load(effective.read_text()), cfg_dict, effective)
equal(sha(out / "summary.json"), sha(p / "summary.json"), out)
need(not cfg.sampling.gamd.enabled, "GaMD was not part of this arm")
selected = dict(job, edges=[edge], edge_batches=[[edge]], yaml=str(effective), sha256=sha(effective))
report = batch_report(selected, dict(nets["tyk2"], selected=[edge]), {("tyk2", edge): old[W12, "tyk2", edge]}, old, 1)
fields(report, p, status="published", published=[edge], pending=[])
for leg in LEGS:
    f = out / "edges" / edge / "repeat_0" / leg
    check_leg_reuse(cfg, out / "edges" / edge, leg, 0)
    r = read(f / "result.json")
    s = Schedule.load(f / "schedule.yaml")
    equal(r["timestep_fs"], 4.0, f)
    equal(s.provenance["als"]["timestep_fs"], 4.0, f)
    equal(s.provenance["bar_timestep_fs"], 4.0, f)
    equal(s.provenance["als"]["final_lambda"]["morph"], s.provenance["bar_history"][0]["lambda"], f)
    need("gamd" not in s.provenance and "gamd" not in s.provenance["als"], f)
report.update(
    verified=True,
    source_image=source,
    source_base="bda5a18466ecdb99c00b18c00465c8060e9ceb4a",
    release=COMMIT,
    release_image=IMAGE,
    original_command_sha256=sha(p / "command.txt"),
    pre_review=True,
    changed_worker_reservation=True,
    analysis_version=10,
)
print(json.dumps(report, indent=2, allow_nan=False))
