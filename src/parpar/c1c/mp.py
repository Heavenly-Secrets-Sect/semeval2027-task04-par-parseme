"""Meaning-preservation filter (C1c, arm f1/c3): multilingual sentence-embedding cosine between the source sentence
and a candidate paraphrase, rejected below a per-language threshold chosen on TRAIN only.

Threshold (pure functions below, no model needed to test): for each language take the train sentences OUTSIDE every
evaluation sample of the C1c seeds, the cosines between source and each gold reference paraphrase (positives) and
between source and the reference of a DIFFERENT sentence (negatives). tau = percentile `percentile` of the positives,
raised to the `neg_percentile` of the negatives when the embedder's range is compressed (e5 gives high cosines even
for unrelated text), clamped to [floor, cap]. Languages with fewer than `min_refs` positives get the median tau."""
import json
import os
from pathlib import Path

from .. import data
from ..c1 import prompts, rerank


def percentile(xs, p):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def median(xs):
    return percentile(xs, 50)


def tau_from_sims(pos, neg, mpcfg):
    """(tau, details) for one language from positive and negative cosines."""
    p = percentile(pos, mpcfg["percentile"])
    n = percentile(neg, mpcfg["neg_percentile"]) if neg else float("nan")
    t = p if p == p else mpcfg["floor"]
    if n == n and n > t:
        t = n
    t = min(max(t, mpcfg["floor"]), mpcfg["cap"])
    return t, {"pos_p": p, "neg_p": n, "n_pos": len(pos), "n_neg": len(neg),
               "pos_median": median(pos), "neg_median": median(neg) if neg else float("nan")}


def load_embedder(cfg):
    """(embedder, name) for the meaning filter; falls back to the fallback embedder (recorded in the name)."""
    from ..c1.embed import Embedder
    m = cfg["mp"]
    try:
        return Embedder(m["embedder"], prefix=m["prefix"]), m["embedder"]
    except Exception as e:
        print(f"[mp] {m['embedder']} unavailable ({type(e).__name__}: {e}); using {m['fallback_embedder']}", flush=True)
        return Embedder(m["fallback_embedder"]), m["fallback_embedder"]


def _train_pairs(cfg, lang):
    """(source, [reference texts]) pairs from train sentences outside every evaluation sample."""
    gold_path, _ = data.split_paths(lang, cfg["split"])
    pool = data.usable(data.read_json(gold_path))
    banned = set()
    for s in cfg["mp"]["exclude_seeds"] + [cfg["seed"]]:
        banned |= {it["source_sent_id"] for it in data.sample(pool, cfg["n_per_lang"], s)}
    rest = [g for g in pool if g["source_sent_id"] not in banned]
    rest = data.sample(rest, cfg["mp"]["max_items"], 4242)
    out = []
    for g in rest:
        refs = [r for r in (prompts.ref_of(g, "creative"), prompts.ref_of(g, "minimal")) if r]
        if refs:
            out.append((g["raw_text"], list(dict.fromkeys(refs))))
    return out


def compute_thresholds(cfg, emb, name):
    res, taus = {}, []
    for lang in cfg["langs"]:
        pairs = _train_pairs(cfg, lang)
        pos, neg = [], []
        if pairs:
            srcs = [s for s, _ in pairs]
            e_src = emb.encode(srcs)
            flat = [(i, r) for i, (_, rs) in enumerate(pairs) for r in rs]
            e_ref = emb.encode([r for _, r in flat])
            pos = [float((e_src[i] * e_ref[j]).sum()) for j, (i, _) in enumerate(flat)]
            first = {}
            for j, (i, _) in enumerate(flat):
                first.setdefault(i, j)
            idx = [first[i] for i in range(len(pairs))]
            neg = [float((e_src[i] * e_ref[idx[(i + 1) % len(pairs)]]).sum()) for i in range(len(pairs))] if len(pairs) > 1 else []
        if len(pos) >= cfg["mp"]["min_refs"]:
            t, det = tau_from_sims(pos, neg, cfg["mp"])
            res[lang] = {"tau": t, **det}
            taus.append(t)
        else:
            res[lang] = {"tau": None, "n_pos": len(pos)}
    fill = median(taus) if taus else cfg["mp"]["floor"]
    for lang, r in res.items():
        if r["tau"] is None:
            r["tau"], r["filled_with_median"] = fill, True
    res["_embedder"] = name
    return res


def get_thresholds(cfg, emb, name):
    """Cached threshold file (written once per session by `c1c thresholds`); recomputed if it was made with another embedder."""
    f = cfg["mp"].get("threshold_file")
    if f and Path(f).exists():
        t = json.loads(Path(f).read_text(encoding="utf-8"))
        if t.get("_embedder") == name:
            return t
        print(f"[mp] threshold file was made with {t.get('_embedder')}, not {name}: recomputing", flush=True)
    t = compute_thresholds(cfg, emb, name)
    if f:
        Path(f).parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{f}.{os.getpid()}.tmp"
        Path(tmp).write_text(json.dumps(t, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
    return t


def cand_ok(c, source, tau):
    """A candidate passes the filter if: right language, every idiom form absent, not degenerate, not a copy,
    and meaning similarity at least tau."""
    return bool(c["lang_ok"] and c["absent"] and not rerank.degenerate(c["text"], source)
                and c["text"].strip() != source.strip() and c.get("mp") is not None and c["mp"] >= tau)


def select_simfilter(cands, source, tau):
    """Greedy-first policy: keep the greedy output (k == 0) when it passes; otherwise the passing candidate with the
    highest meaning similarity; if none passes keep the greedy output (fallback). Returns (index, info)."""
    gi = next((i for i, c in enumerate(cands) if c.get("k") == 0), 0)
    ok = [cand_ok(c, source, tau) for c in cands]
    if ok[gi]:
        return gi, {"greedy_ok": True, "fallback": False, "n_pass": sum(ok), "tau": tau}
    passing = [i for i, o in enumerate(ok) if o]
    if passing:
        best = max(passing, key=lambda i: (cands[i]["mp"], -i))
        return best, {"greedy_ok": False, "fallback": False, "n_pass": len(passing), "tau": tau}
    return gi, {"greedy_ok": False, "fallback": True, "n_pass": 0, "tau": tau}
