"""C1b aggregation over seed directories: per-arm table, paired differences with CI, kill decision.

Layout read: <root>/seed<S>/<model>/<arm>/<lang>/{persent.json,test.system.json} and <root>/seed<S>/metrics.csv.
Only the files written by the c1 score/report phases are used (no task data needed)."""
import csv
import json
import math
from pathlib import Path

from . import paired

REF = "a2_fewshot"       # the C1 few-shot arm named in the kill criterion
CAND = "z4_zs_rerank"    # zero-shot + ban + rerank
# C1 (release c1-bakeoff-004, seed 42, Qwen2.5-7B-Instruct) macro gated BERTScore, for a reproduction check
C1_REF = {"a1_zeroshot": 59.19, "a2_fewshot": 45.31, "a3_ban": 56.42, "a4_rerank": 57.21}
COLS = ["gated_bertscore", "gate_pass", "richness", "evenness", "entropy", "wrong_lang_lid218", "garbage_rate",
        "copy_rate", "sim_to_src", "judge_manual", "judge_wrong_lang", "judge_mwe_present"]


def _mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def _sd(xs):
    xs = [x for x in xs if x == x]
    if len(xs) < 2:
        return float("nan")
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def load_scores(root, model=None):
    """{arm: {(lang, sid): [bert per seed]}}, {arm: {seed: macro bert}}, seeds, model."""
    root = Path(root)
    per, seeds, models = {}, [], set()
    for sd in sorted(root.glob("seed*")):
        seed = int(sd.name[4:])
        for md in sorted(p for p in sd.iterdir() if p.is_dir() and p.name not in ("calib", "judge")):
            if model and md.name != model:
                continue
            for ad in sorted(p for p in md.iterdir() if p.is_dir() and p.name != "extract"):
                for ld in sorted(p for p in ad.iterdir() if p.is_dir() and (p / "persent.json").exists()):
                    ps = json.loads((ld / "persent.json").read_text(encoding="utf-8"))
                    if "bert" not in ps:
                        continue
                    models.add(md.name)
                    if seed not in seeds:
                        seeds.append(seed)
                    for sid, b in zip(ps["sids"], ps["bert"]):
                        per.setdefault(ad.name, {}).setdefault((ld.name, sid), {})[seed] = b
    arms = {a: {k: [v[s] for s in sorted(v)] for k, v in d.items()} for a, d in per.items()}
    macro_seed = {}
    for a, d in per.items():
        for seed in seeds:
            by = {}
            for (lang, sid), v in d.items():
                if seed in v:
                    by.setdefault(lang, []).append(v[seed])
            if by:
                macro_seed.setdefault(a, {})[seed] = _mean([_mean(x) for x in by.values()])
    return arms, macro_seed, sorted(seeds), sorted(models)


def load_macro_rows(root, model):
    """{arm: {col: [value per seed]}} from each seed's metrics.csv MACRO rows."""
    res = {}
    for sd in sorted(Path(root).glob("seed*")):
        f = sd / "metrics.csv"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("lang") != "MACRO" or r.get("model") != model:
                    continue
                for c in COLS:
                    try:
                        res.setdefault(r["arm"], {}).setdefault(c, []).append(float(r[c]))
                    except (KeyError, TypeError, ValueError):
                        pass
    return res


def compare(arms, cand, ref, reps=2000):
    if cand not in arms or ref not in arms:
        return None
    est, lo, hi, n, nl = paired.bootstrap(paired.cluster_diffs(arms[cand], arms[ref]), reps=reps)
    return {"cand": cand, "ref": ref, "diff": est, "lo": lo, "hi": hi, "n_sentences": n, "n_langs": nl,
            "beats": paired.verdict(lo)}


PAIRS = [(CAND, REF), ("z4_zs_rerank", "a2b_fewshot_fixed"), ("z4_zs_rerank", "a1_zeroshot"),
         ("z3_zs_ban", "a1_zeroshot"), ("z4_zs_rerank", "z3_zs_ban"), ("z4_zs_rerank", "z4_nodiv"),
         ("a2b_fewshot_fixed", REF), ("a1_zeroshot", REF)]


def summarize(root, model=None, reps=2000):
    arms, macro_seed, seeds, models = load_scores(root, model)
    if not arms:
        return {"error": "no scored arms found", "root": str(root)}
    model = model or (models[0] if models else None)
    side = load_macro_rows(root, model)
    table = {}
    for a in sorted(arms):
        ms = list(macro_seed.get(a, {}).values())
        row = {"seeds": sorted(macro_seed.get(a, {})), "gated_bertscore_mean": _mean(ms), "gated_bertscore_sd": _sd(ms),
               "per_seed": macro_seed.get(a, {})}
        for c in COLS[1:]:
            row[c] = _mean(side.get(a, {}).get(c, []))
        table[a] = row
    comps = [c for c in (compare(arms, x, y, reps) for x, y in PAIRS) if c]
    main = next((c for c in comps if c["cand"] == CAND and c["ref"] == REF), None)
    if main is None:
        decision = {"status": "undetermined", "why": f"{CAND} or {REF} missing"}
    elif main["beats"]:
        decision = {"status": "continue", "why": f"{CAND} beats {REF} by {main['diff']:.2f} (95% CI {main['lo']:.2f}..{main['hi']:.2f})"}
    else:
        decision = {"status": "kill", "why": f"{CAND} does not beat {REF}: diff {main['diff']:.2f} (95% CI {main['lo']:.2f}..{main['hi']:.2f}); keep the C1 arm and park prompt work"}
    repro = {a: {"c1": v, "now_seed42": macro_seed.get(a, {}).get(42)} for a, v in C1_REF.items() if a in macro_seed}
    return {"model": model, "seeds": seeds, "table": table, "comparisons": comps, "kill_decision": decision,
            "c1_reproduction_check": repro,
            "note": "gated BERTScore macro over languages; CI = paired bootstrap over sentences (clusters), "
                    "sentences resampled within language; exploratory, judge columns uncalibrated"}


def to_markdown(s):
    if "error" in s:
        return f"# C1b summary\n\n{s['error']}\n"
    L = [f"# C1b summary (model {s['model']}, seeds {s['seeds']})", "", s["note"], "",
         "| arm | seeds | gated BERTScore (mean +- sd over seeds) | gate | richness | evenness | entropy | wrong-lang (lid218) | garbage | copy | judge manual | judge wrong-lang | judge MWE present |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, p=3: "-" if x != x else f"{x:.{p}f}"
    for a, r in s["table"].items():
        L.append(f"| {a} | {len(r['seeds'])} | {f(r['gated_bertscore_mean'], 2)} +- {f(r['gated_bertscore_sd'], 2)} | "
                 f"{f(r['gate_pass'])} | {f(r['richness'], 1)} | {f(r['evenness'])} | {f(r['entropy'])} | "
                 f"{f(r['wrong_lang_lid218'])} | {f(r['garbage_rate'])} | {f(r['copy_rate'])} | "
                 f"{f(r['judge_manual'], 1)} | {f(r['judge_wrong_lang'])} | {f(r['judge_mwe_present'])} |")
    L += ["", "## Paired differences (candidate minus reference, gated BERTScore points)", "",
          "| candidate | reference | diff | 95% CI | sentences | CI excludes 0 (positive) |", "|---|---|---|---|---|---|"]
    for c in s["comparisons"]:
        L.append(f"| {c['cand']} | {c['ref']} | {c['diff']:.2f} | {c['lo']:.2f} .. {c['hi']:.2f} | {c['n_sentences']} | {c['beats']} |")
    L += ["", f"## Kill criterion: {s['kill_decision']['status']}", "", s["kill_decision"]["why"], "",
          "## Reproduction check against C1 (seed 42)", ""]
    for a, v in s["c1_reproduction_check"].items():
        L.append(f"- {a}: C1 {v['c1']:.2f}, now {f(v['now_seed42'] if v['now_seed42'] is not None else float('nan'), 2)}")
    return "\n".join(L) + "\n"


def write(root, out, model=None, reps=2000):
    s = summarize(root, model, reps)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c1b_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "c1b_summary.md").write_text(to_markdown(s), encoding="utf-8")
    return s
