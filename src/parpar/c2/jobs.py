"""C2 GPU/CPU job bodies other than training (one process each, launched by the session driver):
meaning-filter thresholds, decode-family smoke gate, decoding of one (family, draw, shard), scoring of one draw,
and the CPU rescoring of the organizers' shipped baseline predictions."""
import csv
import json
import math
import time
from pathlib import Path

from .. import data, metrics
from ..c1 import common, config, evalphase
from ..c1.config import LANGS13
from . import assemble, folds

ORG_MODEL = "organizers-gpt-oss-120b"
ORG_ARM = "org_baseline"


def chosen_file(root, family):
    return Path(root) / "chosen" / f"{family}.json"


def read_chosen(root, family):
    f = chosen_file(root, family)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# c2-r2 (owner-approved): one language-aware budget for EVERY arm, z3 control and SFT decoding included:
# min(cap, max(floor, ceil(2.5 x source tokens)) + extra). c2-r1 and earlier used a fixed 96 (cut KA/EL outputs).
GEN_BUDGET = {"max_new_tokens": 512, "mnt_ratio": 2.5, "mnt_floor": 64, "mnt_extra": 0}


def gen_budget(fam=None):
    fam = fam or {}
    return {k: fam.get(k, v) for k, v in GEN_BUDGET.items()}


def span_files(scfg, root, arms, draw):
    """arm -> span file for draw <draw> (tagger seed = draw)."""
    out = {}
    for arm in arms:
        src = scfg.get("span_arms", {}).get(arm)
        if not src:
            continue
        tname, _, lex = src.partition("+")
        out[arm] = str(assemble.tagger_dir(root, tname, draw) / ("spans_lex.json" if lex else "spans.json"))
    return out


def c1cfg(scfg, root, fam, spec, draw, arms, langs=None, n=None, mp=False):
    over = {"id": scfg["id"], "cycle": "C2", "seed": int(draw), "n_per_lang": n or scfg.get("n_per_lang", 25),
            "langs": langs or LANGS13, "arms": arms, "models": [spec] if spec else [{"name": "none", "hf": "none"}],
            "shard_by": "lang", "judge_enabled": False, "judge_flags": False, "bt": {"enabled": False},
            "calib": {"enabled": False}, "lid": ["lingua", "langid"], "steering": {"enabled": False},
            "gen_batch": (fam or {}).get("gen_batch", 8), **gen_budget(fam),
            "span_files": span_files(scfg, root, arms, draw),
            "mp": {"enabled": bool(mp), "threshold_file": str(Path(root) / "mp_threshold.json")}}
    return config.merge(config.DEFAULTS, over)


# ------------------------------------------------------------------ meaning-filter thresholds (side metric only)

def mp_thresholds(scfg, root):
    from ..c1c import mp
    cfg = c1cfg(scfg, root, None, None, 42, [], mp=True)
    emb, name = mp.load_embedder(cfg)
    t = mp.get_thresholds(cfg, emb, name)
    print(f"[mp] embedder {name}; tau " + " ".join(f"{l}={t[l]['tau']:.3f}" for l in LANGS13), flush=True)
    return 0


# ------------------------------------------------------------------ decode family: smoke gate and decoding

def gate(scfg, root, family, cand):
    """Real model, every arm of the family, the gate languages (FR + HE; gpt-oss adds KA), `gate_n` sentences each
    (default 3; c2-r5 gpt-oss: 4 = one full real batch); span-file arms use gold spans here. Writes
    chosen/<family>.json on success. Exit 0 ok, 9 gate failed (the driver tries the next candidate)."""
    fam = scfg["families"][family]
    spec = fam["candidates"][cand]
    out = Path(root) / "smoke" / family / f"cand{cand}"
    langs = fam.get("gate_langs", ["FR", "HE"])  # gpt-oss adds KA: the longest outputs, the real token budget
    gate_n = int(fam.get("gate_n", 3))
    t0 = time.time()
    cfg = c1cfg(scfg, root, fam, spec, 42, fam["arms"], langs=langs, n=gate_n)
    items = {l: data.usable(data.read_json(data.split_paths(l, "train")[0])) for l in langs}
    gfile = assemble.gold_spans_file(out / "gold_spans.json", items)
    cfg["span_files"] = {a: str(gfile) for a in cfg["span_files"]}
    from ..c1 import gen
    gen.generate_phase(cfg, out, (0, 1))
    st = json.loads((out / "model_status_0.json").read_text(encoding="utf-8")) if (out / "model_status_0.json").exists() else {}
    gen_s = time.time() - t0
    evalphase.score_phase(cfg, out)
    evalphase.report_phase(cfg, out)
    probs = smoke_problems(out, cfg, spec)
    if probs:
        print("[gate] FAILED " + family + " cand " + str(cand) + " (" + spec["hf"] + "): " + "; ".join(probs), flush=True)
        return 9
    res = {"family": family, "cand": cand, "spec": spec, "fallback": cand > 0, "gate_s": time.time() - t0,
           "gen_s": gen_s, "gate_n": gate_n, "gate_langs": langs, "gen_batch": cfg["gen_batch"],
           "gen_s_per_sentence_arm": gen_s / max(1, gate_n * len(langs) * len(fam["arms"])), "model_status": st}
    if cand > 0:
        print(f"[gate] !!!!!! FALLBACK for {family}: {fam['candidates'][0]['hf']} failed, using {spec['hf']}", flush=True)
    f = chosen_file(root, family)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[gate] OK {family}: {spec['hf']} ({res['gate_s']:.0f}s)", flush=True)
    return 0


MAX_SMOKE_TRUNC = 0.34  # a gate fails if more than a third of one cell's outputs hit the token budget


def validator_problems(pred_path, items):
    """Organizers' JSON schema + id alignment (data.validate_predictions); a missing jsonschema is a failure."""
    errs = data.validate_predictions(data.read_json(pred_path), data.to_blind(items))
    return [f"{Path(pred_path).parent.name}: validator: {e}" for e in errs]


def scorer_gate(scfg, root):
    """First job of every session (CPU, seconds): the REAL scorer (organizers' evaluate.py + BERTScore with the
    namespaced mBERT id, num_layers 9) and the organizers' validator on 2 FR sentences: gold creative reference as
    prediction (must pass the gate, BERTScore > 50) and the copied source (gate 0). Exit 0 ok, 9 failed."""
    import tempfile
    items = data.usable(data.read_json(data.split_paths("FR", "train")[0]))[:2]
    tmp = Path(tempfile.mkdtemp(prefix="c2_scorer_"))
    probs = []
    refs = []
    for it in items:
        lab = {l.split(":", 1)[0]: l.split(":", 1)[1].strip() for l in it["label"]}
        refs.append(lab.get("creative") or lab.get("minimal") or next(v for v in lab.values() if v))
    gp = tmp / "gold.json"
    data.write_json(gp, items)
    res = {}
    for name, preds in (("ref", refs), ("copy", [it["raw_text"] for it in items])):
        pp = tmp / f"{name}.json"
        data.write_predictions(pp, data.to_blind(items), preds)
        probs += validator_problems(pp, items)
        r = metrics.evaluate(gp, pp, False, per_sentence=True)
        res[name] = r["bertscore"]
        if not math.isfinite(r["bertscore"]):
            probs.append(f"{name}: non-finite BERTScore")
    if not res.get("ref", 0) > 50:
        probs.append(f"gold reference scored {res.get('ref')} (expected > 50)")
    if res.get("copy", 1) != 0:
        probs.append(f"copied source scored {res.get('copy')} (expected 0: gate)")
    import bert_score, huggingface_hub, transformers
    info = {"bert_model": metrics.BERT_MODEL, "num_layers": metrics.BERT_LAYERS, "scores": res, "problems": probs,
            "versions": {"bert_score": bert_score.__version__, "huggingface_hub": huggingface_hub.__version__,
                         "transformers": transformers.__version__}}
    f = Path(root) / "smoke" / "scorer.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"[scorer] {'FAIL' if probs else 'PASS'} {info}", flush=True)
    return 9 if probs else 0


def smoke_problems(out, cfg, spec):
    out = Path(out)
    probs = []
    for md in sorted(p for p in out.iterdir() if p.is_dir() and (p / cfg["arms"][0]).exists()) if cfg["arms"] else []:
        for arm in cfg["arms"]:
            for lang in cfg["langs"]:
                d = md / arm / lang
                if not (d / "test.system.json").exists():
                    continue
                probs += validator_problems(d / "test.system.json", common.sample_items(cfg, lang)[0])
                per = data.read_json(d / "meta.json").get("per_sentence", []) if (d / "meta.json").exists() else []
                fl = [p.get("truncated") for p in per if p.get("truncated") is not None]
                if fl and sum(fl) / len(fl) > MAX_SMOKE_TRUNC:
                    probs.append(f"{arm}/{lang}: {sum(fl)}/{len(fl)} outputs hit the token budget (truncated)")
    f = out / "metrics.csv"
    if not f.exists():
        return probs + ["metrics.csv missing (model skipped or no cell generated)"]
    with open(f, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["lang"] != "MACRO"]
    by = {(r["arm"], r["lang"]): r for r in rows}
    for arm in cfg["arms"]:
        for lang in cfg["langs"]:
            r = by.get((arm, lang))
            if r is None:
                probs.append(f"{arm}/{lang}: no scored row")
                continue
            try:
                v = float(r["gated_bertscore"])
                if not 0 <= v <= 100 or math.isnan(v):
                    probs.append(f"{arm}/{lang}: gated_bertscore {v}")
                if float(r["garbage_rate"]) > 0.67:
                    probs.append(f"{arm}/{lang}: garbage {r['garbage_rate']}")
                if float(r["copy_rate"]) > 0.67:
                    probs.append(f"{arm}/{lang}: copy {r['copy_rate']} (empty outputs fall back to the source)")
            except (KeyError, ValueError):
                probs.append(f"{arm}/{lang}: bad row")
    return probs


def decode(scfg, root, family, draw, shard):
    fam = scfg["families"][family]
    ch = read_chosen(root, family)
    if not ch:
        print(f"[decode] no chosen model for {family} (gate did not pass)", flush=True)
        return 9
    if ch.get("fallback") and fam.get("skip_if_fallback"):
        print(f"[decode] !!!!!! {family} fell back to {ch['spec']['hf']}: its arms would duplicate another session; "
              f"skipped", flush=True)
        return 0
    cfg = c1cfg(scfg, root, fam, ch["spec"], draw, fam["arms"])
    missing = [a for a, f in cfg["span_files"].items() if not Path(f).exists()]
    if missing:  # a required tagger's spans are missing: fail (never drop the arm silently)
        print(f"[decode] !!!!!! FAILED: span files missing for {missing} (draw {draw}): "
              f"{[cfg['span_files'][a] for a in missing]}", flush=True)
        return 10
    from ..c1 import gen
    gen.generate_phase(cfg, Path(root) / "draws" / f"seed{draw}", shard)
    return 0


def score(scfg, root, draw, sub="draws"):
    """Score every finished cell of one draw (resume-safe), then metrics.csv / decisions.json."""
    mpf = Path(root) / "mp_threshold.json"
    cfg = c1cfg(scfg, root, None, None, draw, [], mp=mpf.exists())
    out = Path(root) / sub / f"seed{draw}"
    if not out.exists():
        print(f"[score] nothing to score in {out}", flush=True)
        return 0
    evalphase.score_phase(cfg, out)
    evalphase.report_phase(cfg, out)
    return 0


# ------------------------------------------------------------------ organizers' baseline (CPU)

def _csv_scores(path):
    """{sid: (score_auto, total_manual_0_100)} from the organizers' CSV (positional columns)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) < 8:
                continue
            try:
                auto = float(row[3]) if row[3] != "" else float("nan")
                total = float(row[7]) / 12 * 100 if row[7] != "" else float("nan")
            except ValueError:
                continue
            out[row[0]] = (auto, total)
    return out


def _pearson(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x == x and y == y]
    n = len(pairs)
    if n < 3:
        return float("nan")
    mx, my = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x, _ in pairs))
    sy = math.sqrt(sum((y - my) ** 2 for _, y in pairs))
    return sum((x - mx) * (y - my) for x, y in pairs) / (sx * sy) if sx and sy else float("nan")


def rescore_org(scfg, root):
    """Rescore the shipped gpt-oss baseline predictions with OUR scorer: (1) full train vs the CSV score_auto, per
    sentence; (2) the evaluation draws, written as cells of root/org/seed<S>/ and scored with every side metric, so
    the baseline is a paired row of the summary. FR CSV is known buggy (idioms were highlighted)."""
    root = Path(root)
    base = data.DATA / "baseline-results"
    rep = {"langs": {}, "draws": {}, "note": "FR CSV scores come from a buggy run (idioms highlighted in the input)"}
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="c2_org_"))  # task data stays out of the result folder (and the zip)
    for lang in LANGS13:
        gold_path = data.split_paths(lang, "train")[0]
        gold = data.usable(data.read_json(gold_path))
        pred = {p["source_sent_id"]: p["prediction"] for p in data.read_json(base / lang / "test.system.json")}
        aligned = [{"source_sent_id": g["source_sent_id"], "prediction": pred.get(g["source_sent_id"], g["raw_text"])}
                   for g in gold]
        gp, pp = tmp / f"{lang}_gold.json", tmp / f"{lang}_pred.json"
        data.write_json(gp, gold)
        data.write_json(pp, aligned)
        ours = metrics.evaluate(gp, pp, lang == "JA", per_sentence=True)
        csvs = _csv_scores(base / lang / f"{lang}.csv")
        a = [csvs.get(g["source_sent_id"], (float("nan"),))[0] for g in gold]
        diffs = [abs(x - y) for x, y in zip(ours["per_sentence"], a) if y == y]
        rep["langs"][lang] = {"n": len(gold), "n_missing_pred": sum(g["source_sent_id"] not in pred for g in gold),
                              "ours_full": ours["bertscore"], "csv_full": _mean(a), "n_csv": len(diffs),
                              "mean_abs_diff": _mean(diffs), "max_abs_diff": max(diffs) if diffs else float("nan"),
                              "pearson": _pearson(ours["per_sentence"], a),
                              "manual_full": _mean([csvs.get(g["source_sent_id"], (0, float("nan")))[1] for g in gold])}
        gp.unlink(); pp.unlink()
        for draw in scfg["draws"]:
            cfg = {"split": "train", "n_per_lang": scfg.get("n_per_lang", 25), "seed": draw}
            its, _ = common.sample_items(cfg, lang)
            d = root / "org" / f"seed{draw}" / ORG_MODEL / ORG_ARM / lang
            if not common.done(d):
                common.write_arm(d, its, [pred.get(it["source_sent_id"], it["raw_text"]) for it in its],
                                 {"model": ORG_MODEL, "arm": ORG_ARM, "lang": lang, "n": len(its), "elapsed_s": 0.0,
                                  "per_sentence": [], "source": "baseline-results (organizers)"})
            rep["draws"].setdefault(str(draw), {})[lang] = {
                "csv_auto": _mean([csvs.get(it["source_sent_id"], (float("nan"),))[0] for it in its]),
                "manual": _mean([csvs.get(it["source_sent_id"], (0, float("nan")))[1] for it in its])}
    for draw in scfg["draws"]:
        score(scfg, root, draw, sub="org")
    for part in ("ours_full", "csv_full", "manual_full", "mean_abs_diff", "pearson"):
        rep[f"macro_{part}"] = _mean([v[part] for v in rep["langs"].values()])
    rep["macro13_draws_csv_auto"] = _mean([_mean([v["csv_auto"] for v in d.values()]) for d in rep["draws"].values()])
    rep["macro13_draws_manual"] = _mean([_mean([v["manual"] for v in d.values()]) for d in rep["draws"].values()])
    rows = {}
    for draw in scfg["draws"]:
        for lang in LANGS13:
            f = root / "org" / f"seed{draw}" / ORG_MODEL / ORG_ARM / lang / "score_row.json"
            if f.exists():
                rows.setdefault(str(draw), {})[lang] = json.loads(f.read_text(encoding="utf-8"))["gated_bertscore"]
    rep["macro13_draws_ours"] = _mean([_mean(list(d.values())) for d in rows.values()])
    (root / "org" / "rescore.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    L = ["# Organizers' baseline rescored with our scorer", "",
         f"Draws {scfg['draws']}: macro13 ours {rep['macro13_draws_ours']:.2f} vs CSV score_auto {rep['macro13_draws_csv_auto']:.2f}"
         f" (PAPER_PLAN fact 1 says 72.24); manual {rep['macro13_draws_manual']:.1f}.",
         f"Full train: ours {rep['macro_ours_full']:.2f} vs CSV {rep['macro_csv_full']:.2f}; mean |diff| per sentence "
         f"{rep['macro_mean_abs_diff']:.3f}; Pearson {rep['macro_pearson']:.3f}. {rep['note']}.", "",
         "| lang | n | ours full | CSV full | mean abs diff | max abs diff | Pearson | manual |", "|---|---|---|---|---|---|---|---|"]
    for l, v in rep["langs"].items():
        L.append(f"| {l} | {v['n']} | {v['ours_full']:.2f} | {v['csv_full']:.2f} | {v['mean_abs_diff']:.3f} | "
                 f"{v['max_abs_diff']:.2f} | {v['pearson']:.3f} | {v['manual_full']:.1f} |")
    (root / "org" / "rescore.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:4]), flush=True)
    return 0


def _mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")
