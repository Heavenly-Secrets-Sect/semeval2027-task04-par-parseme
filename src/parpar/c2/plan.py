"""Session config -> ordered job list (pure python, unit-tested). Priority = list order: smoke gates first (fail fast),
then the meaning-filter thresholds and the CPU rescoring, then per draw/seed s: tagger folds of seed s, SFT folds of
seed s, decoding of draw s, scoring of draw s (so a killed session still holds complete, scored draws).

Pairing rule: evaluation draw s (sentence sample seed s) uses the tagger and the SFT adapters trained with seed s."""
import json
from dataclasses import dataclass, field
from pathlib import Path

COMMON_MODELS = ["google-bert/bert-base-multilingual-cased", "sentence-transformers/LaBSE", "intfloat/multilingual-e5-base"]


@dataclass
class Job:
    id: str
    kind: str                      # duration-prior key (measured durations of the same kind replace the prior)
    argv: list                     # arguments after `python -m parpar c2 job`
    gpus: int = 1                  # 0 = CPU (setsid, CUDA hidden), 1, or 2 (both T4s)
    requires: list = field(default_factory=list)   # must have succeeded
    after: list = field(default_factory=list)      # must have finished (any status)
    models: list = field(default_factory=list)     # HF repos the parent downloads before the start
    optional: bool = False         # failure does not fail the session
    gate: str = ""                 # "family" for candidate-trying gates (tagger:<t> | sft | <decode family>)
    candidates: list = field(default_factory=list)  # gate only: model specs tried in order
    hook: str = ""                 # parent-side pure-python step after the job (assemble)
    max_s: float = 0               # >0: the driver kills the job after this many seconds (counts as a failure)
    token: bool = False            # FF only: the job gets HF_TOKEN in its env (private repo upload/download)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def priors(scfg):
    p = {"mp": 300, "rescore": 1200, "score": 900, "gate:sft": 1500, "gate:scorer": 120}
    for t, tc in scfg.get("taggers", {}).items():
        p[f"tag:{t}"] = tc.get("est_s", 480)
        p[f"gate:tagger:{t}"] = 420
    for f, fc in scfg.get("families", {}).items():
        p[f"dec:{f}"] = fc.get("est_s", 700)
        p[f"gate:{f}"] = fc.get("gate_est_s", 900)
    if scfg.get("sft"):
        p["sft"] = scfg["sft"].get("est_s", 3000)
    return p


def build(scfg, smoke_only=False):
    k = scfg.get("n_folds", 5)
    draws = scfg["draws"]
    # ---- self-smoke of the session (fail fast): the REAL scorer + validator first (CPU, seconds; c2-r1 lost every
    # session to a scorer download), then one gate per model family (load -> train steps in train mode at the real
    # length / micro-batch -> predict -> BERTScore + validator), all before any real job ----
    jobs = [Job("gate_scorer", "gate:scorer", ["scorer-gate"], gpus=0, gate="scorer")]
    sg = ["gate_scorer"]
    for t, tc in scfg.get("taggers", {}).items():
        jobs.append(Job(f"gate_tagger_{t}", f"gate:tagger:{t}", ["tagger", "--tagger", t, "--seed", "42", "--fold", "0",
                                                                   "--smoke"],
                        models=[tc["hf"]], optional=tc.get("optional", False), gate=f"tagger:{t}", requires=sg))
    if scfg.get("sft"):
        sc = scfg["sft"]
        jobs.append(Job("gate_sft", "gate:sft", ["sft-gate"], gate="sft", candidates=sc["candidates"],
                        optional=sc.get("optional", False), requires=sg))
    for f, fc in scfg.get("families", {}).items():
        jobs.append(Job(f"gate_{f}", f"gate:{f}", ["gate", "--family", f], gpus=fc.get("gpus", 1), gate=f,
                        candidates=fc["candidates"], optional=fc.get("optional", False),
                        max_s=fc.get("gate_timeout_s", 0), requires=sg))
    jobs.append(Job("mp", "mp", ["mp"]))
    if smoke_only:
        return _serialize_families(scfg, jobs)
    if scfg.get("rescore_org"):
        jobs.append(Job("rescore_org", "rescore", ["rescore"], gpus=0, after=["mp"], optional=True))
    # ---- per draw / seed ----
    for s in draws:
        tag_ids = {}
        for t, tc in scfg.get("taggers", {}).items():
            if s not in tc.get("seeds", draws):
                continue
            ids = []
            for fo in range(k):
                j = Job(f"tag_{t}_s{s}_f{fo}", f"tag:{t}", ["tagger", "--tagger", t, "--seed", str(s), "--fold", str(fo)],
                        requires=[f"gate_tagger_{t}"], models=[tc["hf"]], optional=tc.get("optional", False),
                        hook=f"tagger:{t}:{s}")
                jobs.append(j)
                ids.append(j.id)
            tag_ids[t] = ids
        sft_ids = []
        if scfg.get("sft") and s in scfg["sft"].get("seeds", draws):
            sc = scfg["sft"]
            for fo in range(k):
                j = Job(f"sft_s{s}_f{fo}", "sft", ["sft", "--seed", str(s), "--fold", str(fo)], requires=["gate_sft"],
                        after=list(tag_ids.get(sc.get("tagger", "xlmr"), [])), optional=sc.get("optional", False),
                        hook=f"sft:{s}")
                jobs.append(j)
                sft_ids.append(j.id)
        dec_ids = []
        for f, fc in scfg.get("families", {}).items():
            if s not in fc.get("draws", draws):
                continue
            need = sorted({src.partition("+")[0] for a, src in scfg.get("span_arms", {}).items() if a in fc["arms"]})
            after = [i for t in need for i in tag_ids.get(t, [])]
            n_sh = fc.get("shards", 2)
            for sh in shard_ids(fc):
                j = Job(f"dec_{f}_d{s}_sh{sh}", f"dec:{f}", ["decode", "--family", f, "--draw", str(s), "--shard",
                                                            f"{sh}/{n_sh}"],
                        gpus=fc.get("gpus", 1), requires=[f"gate_{f}"], after=after, optional=fc.get("optional", False))
                jobs.append(j)
                dec_ids.append(j.id)
        if dec_ids or sft_ids:
            jobs.append(Job(f"score_d{s}", "score", ["score", "--draw", str(s)], after=dec_ids + sft_ids + ["mp"]))
    return _serialize_families(scfg, jobs)


def shard_ids(fc):
    """Shard indices this session decodes for a family: all of range(shards), or the subset `shard_subset` (c2-r5:
    one draw of gpt-oss-20b is split over two sessions; shard i of k holds the languages j with j % k == i, so the
    same-session Qwen2.5-7B reference with the same shards/subset decodes exactly the same sentences)."""
    n_sh = fc.get("shards", 2)
    sub = fc.get("shard_subset")
    return list(range(n_sh)) if sub is None else [int(x) for x in sub]


def shard_langs(fc, langs=None):
    """{shard index: [languages]} for the shards this session decodes (gen.generate_phase shards by language)."""
    from ..c1.config import LANGS13
    langs = list(langs or LANGS13)
    n_sh = fc.get("shards", 2)
    return {sh: [l for j, l in enumerate(langs) if j % n_sh == sh] for sh in shard_ids(fc)}


def decode_estimate(fc, chosen, n_langs=13):
    """Seconds for ONE decode job of a family, from its smoke gate (c2-r5 fix of the c2-r4 estimator, which assumed
    2 gate languages and added x1.5 for KA/EL although the gpt-oss gate already decodes KA).
    The gate decodes `gate_n` sentences of each gate language per arm at the real token budget, in batches of
    `gen_batch`; one batch costs about the same time whatever its fill (greedy, memory-bound), so:
    per_batch = (gate seconds - load) / (gate languages x arms x batches per gate language);
    job = per_batch x ceil(n_per_lang / gen_batch) x (languages of the largest shard) x arms x lang_factor
          + 1.2 x load + 120 s, with lang_factor 1.5 only when the gate saw neither KA nor EL (the long languages)."""
    import math
    arms = max(1, len(fc["arms"]))
    # what the gate actually ran (written to chosen/<family>.json since c2-r5; older files: 3 sentences per language)
    gl = chosen.get("gate_langs") or fc.get("gate_langs", ["FR", "HE"])
    gate_n = chosen.get("gate_n") or (fc.get("gate_n", 3) if "gen_s" in chosen else 3)
    bs = max(1, chosen.get("gen_batch") or fc.get("gen_batch", 8))
    load = max((v.get("load_s", 0) for v in (chosen.get("model_status") or {}).values()), default=0)
    gen_s = chosen.get("gen_s")
    if gen_s is None:  # chosen files written before c2-r5 only hold the per-sentence-arm mean
        gen_s = chosen["gen_s_per_sentence_arm"] * gate_n * len(gl) * arms
    n_gate_batches = len(gl) * arms * math.ceil(gate_n / bs)
    per_batch = max(1.0, (gen_s - load) / max(1, n_gate_batches))
    n_sh = max(1, fc.get("shards", 2))
    langs_per_job = math.ceil(n_langs / n_sh)
    factor = 1.0 if {"KA", "EL"} & set(gl) else 1.5
    batches = math.ceil(fc.get("n_per_lang", 25) / bs) * langs_per_job * arms
    est = per_batch * batches * factor
    # optional floor from an earlier round's measurement (gpt-oss-20b: ~94 s per sentence on 2 T4s, c2-r4 gate)
    floor = fc.get("est_floor_s_per_sentence", 0) * fc.get("n_per_lang", 25) * langs_per_job * arms
    return max(est, floor) + load * 1.2 + 120, per_batch


def _serialize_families(scfg, jobs):
    """Family option "after_families": its gate and decode jobs start only after every job of those families ended
    (disk: s3 deletes the 14B snapshot before downloading the 8B; the driver drops caches no pending job needs)."""
    for f, fc in scfg.get("families", {}).items():
        prev = [j.id for j in jobs for g in fc.get("after_families", [])
                if j.id == f"gate_{g}" or j.id.startswith(f"dec_{g}_")]
        for j in jobs:
            if j.id == f"gate_{f}" or j.id.startswith(f"dec_{f}_"):
                j.after = list(dict.fromkeys(j.after + prev))
    return jobs


def est_hours(scfg, ngpu=2):
    """Rough planned wall hours: sum of priors per GPU over the 2 T4s (a 2-GPU job counts on both), plus 0.25 h
    install/download. Used for kaggle-run.yml est_hours and the cycle card."""
    pr = priors(scfg)
    gpu_s = sum(pr.get(j.kind, 600) * max(1, j.gpus) for j in build(scfg) if j.gpus > 0)
    return gpu_s / ngpu / 3600 + 0.25


def validate(scfg):
    """Problems in a session config (empty = fine)."""
    probs = []
    arms_with_span = set(scfg.get("span_arms", {}))
    for f, fc in scfg.get("families", {}).items():
        if not fc.get("candidates"):
            probs.append(f"family {f}: no candidates")
        sub = fc.get("shard_subset")
        if sub is not None and (not sub or any(not 0 <= int(x) < fc.get("shards", 2) for x in sub)
                                or len(set(sub)) != len(sub)):
            probs.append(f"family {f}: shard_subset {sub} not a subset of range({fc.get('shards', 2)})")
        for c in fc.get("candidates", []):
            # c2-r4: triton's fp16 x MXFP4 matmul needs sm_89 (PTXAS error on the T4's sm_75); only dtype auto (bf16
            # activations) passed the gate
            if c.get("require_quantized") and c.get("dtype") == "float16":
                probs.append(f"family {f}: MXFP4 candidate with dtype float16 fails on T4 (sm_75); use dtype auto")
    pair_fams = scfg.get("same_rows", [])  # families that must decode exactly the same shards (rule d pairing)
    if pair_fams:
        fams = scfg.get("families", {})
        want = {f: (fams[f].get("shards", 2), shard_ids(fams[f])) for f in pair_fams if f in fams}
        if len(want) != len(pair_fams) or len(set(map(str, want.values()))) != 1:
            probs.append(f"same_rows families {pair_fams} do not decode the same shards: {want}")
        for a in fc.get("arms", []):
            if a in arms_with_span:
                t = scfg["span_arms"][a].partition("+")[0]
                if t not in scfg.get("taggers", {}):
                    probs.append(f"family {f}: arm {a} needs tagger {t}, not in this session")
    if scfg.get("sft"):
        t = scfg["sft"].get("tagger", "xlmr")
        if t not in scfg.get("taggers", {}):
            probs.append(f"sft needs tagger {t}")
        for s in scfg["sft"].get("seeds", []):
            if s not in scfg["draws"]:
                probs.append(f"sft seed {s} is not an evaluation draw (pairing rule)")
    for t, tc in scfg.get("taggers", {}).items():
        for s in tc.get("seeds", []):
            if s not in scfg["draws"]:
                probs.append(f"tagger {t} seed {s} is not an evaluation draw (pairing rule)")
    ids = [j.id for j in build(scfg)]
    for f, fc in scfg.get("families", {}).items():
        for g in fc.get("after_families", []):
            if g not in scfg.get("families", {}):
                probs.append(f"family {f}: after_families names unknown family {g}")
    if len(ids) != len(set(ids)):
        probs.append("duplicate job ids")
    known = set(ids)
    for j in build(scfg):
        for d in j.requires + j.after:
            if d not in known:
                probs.append(f"{j.id}: unknown dependency {d}")
    return probs
