"""FF job lists (pure python, unit-tested). Order = priority. Every session first self-smokes its real path (scorer +
validator, writer + zip validator, and per mode: private-repo upload smoke, tagger train-mode/save/reload, the
Qwen2.5-7B ban decode at the real budget) and aborts (exit 7) within minutes if a required gate fails.

fit (ff_fit, before the test):  gates -> rehearsal input -> tag_fit (all labelled data, seed 42) -> upload + verify ->
     fetch (fresh download, = the test-day path) -> spans -> decode x2 -> package -> in-sample rehearsal score
test (ff_test, after the test):  gates -> input (blind test) -> fetch (soft) -> tag_refit (only if fetch failed) ->
     spans -> decode x2 -> package"""
from ..c2.plan import Job

FIT, TEST = "fit", "test"
COMMON = ["google-bert/bert-base-multilingual-cased", "sentence-transformers/LaBSE"]


def priors(scfg):
    p = {"gate:scorer": 120, "gate:hub": 120, "gate:writer": 30, "gate:tagger": 480, "gate:qwen7b": 900,
         "input": 120, "tag_fit": 1500, "upload": 900, "fetch": 600, "tag_refit": 1500, "spans": 300,
         "dec": 3000, "package": 300, "score": 1200}
    p.update(scfg.get("priors", {}))
    return p


def build(scfg, smoke_only=False):
    mode = scfg["mode"]
    xlmr = scfg["taggers"]["xlmr"]["hf"]
    fam = scfg["families"]["qwen7b"]
    s = "rehearsal" if mode == FIT else "test"
    jobs = [Job("gate_scorer", "gate:scorer", ["scorer-gate"], gpus=0, gate="scorer"),
            Job("gate_writer", "gate:writer", ["gate-writer"], gpus=0, gate="writer")]
    sg = ["gate_scorer"]
    if mode == FIT:
        jobs.append(Job("gate_hub", "gate:hub", ["gate-hub"], gpus=0, gate="hub", token=True))
        jobs.append(Job("gate_tagger", "gate:tagger", ["gate-tagger"], models=[xlmr], gate="tagger", requires=sg))
    # test mode: the 7B download + gate waits for the blind input, so a session without a blind file exits 7
    # without touching a GPU (no race between the input gate and the scorer gate)
    gq_req = sg + (["input"] if mode == TEST and not smoke_only else [])
    jobs.append(Job("gate_qwen7b", "gate:qwen7b", ["gate-qwen"], gpus=fam.get("gpus", 1), gate="qwen7b",
                    candidates=fam["candidates"], requires=gq_req))
    if smoke_only:
        return jobs
    # the input job is a gate in test mode: no blind file -> abort at once (exit 7)
    jobs.append(Job("input", "input", ["input", "--set", s], gpus=0, token=(mode == TEST),
                    gate="input" if mode == TEST else ""))
    if mode == FIT:
        jobs.append(Job("tag_fit", "tag_fit", ["tag-fit"], requires=["gate_tagger", "input"], models=[xlmr]))
        jobs.append(Job("upload", "upload", ["upload"], gpus=0, requires=["tag_fit", "gate_hub"], token=True))
        jobs.append(Job("fetch", "fetch", ["fetch", "--set", s], gpus=0, requires=["upload"], token=True))
        span_req, span_after = ["fetch", "input"], []
    else:
        jobs.append(Job("fetch", "fetch", ["fetch", "--set", s], gpus=0, token=True))
        # no model prefetch: the refit downloads XLM-R itself, only when the fetch failed
        jobs.append(Job("tag_refit", "tag_refit", ["tag-refit", "--set", s], after=["fetch"]))
        span_req, span_after = ["input", "tag_refit"], ["fetch"]
    jobs.append(Job("spans", "spans", ["spans", "--set", s], requires=span_req, after=span_after))
    k = int(fam.get("shards", 2))
    dec = [f"dec_sh{i}" for i in range(k)]
    for i in range(k):
        jobs.append(Job(dec[i], "dec", ["decode", "--set", s, "--shard", f"{i}/{k}"], requires=["gate_qwen7b", "spans"]))
    jobs.append(Job("package", "package", ["package", "--set", s], gpus=0, requires=["input"], after=dec))
    if mode == FIT:
        jobs.append(Job("score", "score", ["rehearsal-score"], requires=["package"]))
    return jobs


def must_run(scfg):
    """Job id prefixes whose non-ok end makes the session PARTIAL (exit 8) rather than done."""
    if scfg["mode"] == FIT:
        return ["tag_fit", "upload", "fetch", "spans", "dec_", "package", "score"]
    return ["spans", "dec_", "package"]


def validate(scfg):
    probs = []
    if scfg.get("mode") not in (FIT, TEST):
        probs.append(f"mode must be fit or test, got {scfg.get('mode')}")
        return probs
    for key in ("hf_repo", "hf_prefix", "taggers", "families", "span_arms"):
        if key not in scfg:
            probs.append(f"missing key {key}")
    if probs:
        return probs
    if not scfg["hf_repo"].startswith("kietnt0603/"):
        probs.append("hf_repo must live under kietnt0603/ (private)")
    if scfg["span_arms"].get("ban_tagger") != "xlmr":
        probs.append("span_arms.ban_tagger must be xlmr (frozen system)")
    fam = scfg["families"].get("qwen7b", {})
    if [c.get("hf") for c in fam.get("candidates", [])] != ["Qwen/Qwen2.5-7B-Instruct"]:
        probs.append("the only generator candidate must be Qwen/Qwen2.5-7B-Instruct (frozen system, no fallback model)")
    if fam.get("arms") != ["ban_tagger"]:
        probs.append("generator arms must be [ban_tagger]")
    if scfg.get("tagger_seed", 42) != 42:
        probs.append("tagger seed must be 42 (D6: one seed)")
    if scfg["mode"] == TEST and not scfg.get("test_input", {}).get("order"):
        probs.append("test mode needs test_input.order")
    if scfg["mode"] == FIT and not scfg.get("rehearsal"):
        probs.append("fit mode needs a rehearsal block")
    ids = [j.id for j in build(scfg)]
    if len(ids) != len(set(ids)):
        probs.append("duplicate job ids")
    known = set(ids)
    for j in build(scfg):
        for d in j.requires + j.after:
            if d not in known:
                probs.append(f"{j.id}: unknown dependency {d}")
    return probs


def est_hours(scfg, ngpu=2):
    pr = priors(scfg)
    gpu_s = sum(pr.get(j.kind, 600) * max(1, j.gpus) for j in build(scfg) if j.gpus > 0)
    return gpu_s / ngpu / 3600 + 0.3
