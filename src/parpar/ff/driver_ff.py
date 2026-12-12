"""FF session driver = the c2 driver (HARD_STOP start-or-skip rule, partial zip after every job and every 10 minutes,
TERM handling, heartbeat, gate abort, exit codes 0/6/7/8/143) with the FF job list. Differences: jobs run as
`python -m parpar ff job ...`; jobs flagged `token` (private-repo upload/download, HF test dataset) get HF_TOKEN in
their environment (never printed); the decode estimate comes from the generator gate and the staged input."""
import json
import math

from ..c2 import driver as c2driver
from . import jobs_ff, plan_ff


class FFDriver(c2driver.Driver):
    job_cmd = ("ff", "job")
    common_models = plan_ff.COMMON

    def __init__(self, scfg, cfg_path, root, work, partial, smoke_only=False):
        scfg = dict(scfg)
        scfg.setdefault("must_run", plan_ff.must_run(scfg))
        super().__init__(scfg, cfg_path, root, work, partial, smoke_only)

    def build_jobs(self, scfg, smoke_only):
        return plan_ff.build(scfg, smoke_only)

    def default_priors(self, scfg):
        return plan_ff.priors(scfg)

    def job_env(self, job, env):
        if getattr(job, "token", False) and self.token:
            env["HF_TOKEN"] = self.token

    def summary(self, reps=2000):  # the c2 summary does not apply; package/score write the FF reports
        return None

    def after_ok(self, job):
        if job.id not in ("gate_qwen7b", "input"):
            return
        try:
            chf = self.root / "chosen" / f"{jobs_ff.FAMILY}.json"
            s = "rehearsal" if self.scfg["mode"] == plan_ff.FIT else "test"
            manf = self.root / s / "input" / "input_manifest.json"
            if not (chf.exists() and manf.exists()):
                return
            ch = json.loads(chf.read_text(encoding="utf-8"))
            man = json.loads(manf.read_text(encoding="utf-8"))
            fam = self.scfg["families"][jobs_ff.FAMILY]
            bs = max(1, ch.get("gen_batch") or fam.get("gen_batch", 8))
            load = max((v.get("load_s", 0) for v in (ch.get("model_status") or {}).values()), default=0)
            n_gate_batches = len(ch.get("gate_langs") or []) * math.ceil((ch.get("gate_n") or 3) / bs)
            per_batch = max(1.0, (ch["gen_s"] - load) / max(1, n_gate_batches))
            k = int(fam.get("shards", 2))
            keep = jobs_ff.session_langs(self.scfg)
            counts = {f: (v["lang"], v["n"]) for f, v in man["folders"].items() if keep is None or v["lang"] in keep}
            sh = jobs_ff.assign_shards(counts, k)
            batches = [sum(math.ceil(counts[f][1] / bs) for f in counts if sh[f] == i) for i in range(k)]
            est = per_batch * max(batches) + 1.2 * load + 120
            self.priors.defaults["dec"] = est
            c2driver.log(f"[prior] decode estimate from the gate + input: {est:.0f}s per shard job ({per_batch:.0f}s "
                         f"per batch of {bs}, batches per shard {batches})")
        except Exception as e:
            c2driver.log(f"[prior] could not update from {job.id}: {e}")
