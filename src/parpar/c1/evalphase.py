"""Scoring, judging and reporting phases."""
import copy
import csv
import datetime
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from .. import data, metrics
from . import common, config, idiom, prompts, stats
from .embed import Embedder
from .langid import LangID
from .llm import Chat

NAN = float("nan")


def _mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def _gens(out):
    """(model dir, arm, lang) triples that have predictions."""
    for md in sorted(Path(out).iterdir()):
        if not md.is_dir() or md.name in ("calib", "judge"):
            continue
        for ad in sorted(p for p in md.iterdir() if p.is_dir() and p.name != "extract"):
            for ld in sorted(p for p in ad.iterdir() if p.is_dir() and common.done(p)):
                yield md, ad.name, ld.name


# ---------------------------------------------------------------- scoring

END_PUNCT = tuple(".!?\u3002\uff01\uff1f\u2026\u061f\u037e\u0589")


def stats_end_punct_missing(preds, srcs):
    """Share of outputs whose source ends with sentence punctuation (or a closing quote after it) but the output
    does not: a truncation proxy independent of the tokenizer (C2 ingest of c2-r1: KA 0.56-0.76 at 96 tokens)."""
    def ends(t):
        t = t.strip().rstrip("\"'\u201d\u00bb\u2019)]\u300d\u300f ")
        return t.endswith(END_PUNCT)
    pairs = [(p, s) for p, s in zip(preds, srcs) if ends(s)]
    return sum(not ends(p) for p, _ in pairs) / len(pairs) if pairs else 0.0


def gate_flags(gold_sub, preds, is_ja):
    ev = metrics.official()
    return [bool(ev.has_mwe_been_deleted({**copy.deepcopy(g), "prediction": p}, is_ja))
            for g, p in zip(gold_sub, preds)]


def score_phase(cfg, out):
    out = Path(out)
    lids = [LangID(b) for b in cfg["lid"]]
    emb = Embedder(cfg["embedder"])
    mp_emb, taus = None, {}
    if cfg["mp"]["enabled"]:  # C1c: meaning-preservation similarity of every arm, threshold chosen on train only
        from ..c1c import mp
        mp_emb, mp_name = mp.load_embedder(cfg)
        taus = mp.get_thresholds(cfg, mp_emb, mp_name)
    rows = []
    for md, arm, lang in _gens(out):
        d = md / arm / lang
        if (d / "score_row.json").exists() and (d / "persent.json").exists():  # resume: scored in an earlier pass
            rows.append(data.read_json(d / "score_row.json"))
            continue
        meta = data.read_json(d / "meta.json")
        items, _ = common.sample_items(cfg, lang)
        preds = [x["prediction"] for x in data.read_json(d / "test.system.json")]
        gold_sub = Path(tempfile.gettempdir()) / f"c1_gold_{md.name}_{arm}_{lang}.json"  # task data stays out of the zip
        data.write_json(gold_sub, items)
        ja = lang == "JA"
        off = metrics.evaluate(gold_sub, d / "test.system.json", ja, per_sentence=True)
        gate = gate_flags(items, preds, ja)
        srcs = [it["raw_text"] for it in items]
        sims = emb.cos(srcs, preds)
        row = {"model": md.name, "arm": arm, "lang": lang, "n": off["n"], "gated_bertscore": off["bertscore"],
               "gate_pass": sum(gate) / len(gate), "entropy": off["entropy"], "variety": off["variety"],
               "balance": off["balance"], "richness": off["variety"], "evenness": off["balance"], "copy_rate": sum(p.strip() == s.strip() for p, s in zip(preds, srcs)) / len(preds),
               "garbage_rate": sum(stats.garbage(p, s) for p, s in zip(preds, srcs)) / len(preds),
               "sim_to_src": _mean(sims), "elapsed_s": meta["elapsed_s"],
               "gold_sha": "h" + hashlib.sha256(gold_sub.read_bytes()).hexdigest()[:10]}
        gold_sub.unlink()
        msims = None
        if mp_emb is not None:
            tau = taus[lang]["tau"]
            msims = mp_emb.cos(srcs, preds)
            row.update(mp_sim_to_src=_mean(msims), mp_tau=tau, mp_below_tau=sum(m < tau for m in msims) / len(msims))
        for li in lids:
            row[f"wrong_lang_{li.requested}"] = sum(li.wrong(p, lang) for p in preds) / len(preds)
            row[f"src_wrong_lang_{li.requested}"] = sum(li.wrong(s, lang) for s in srcs) / len(srcs)
            row[f"backend_{li.requested}"] = li.backend
        # C2: our idiom-still-present rate = any content form of the GOLD span (or its stem) left in the output; a
        # stricter, model-free complement to the official gate (which only needs one idiom token removed)
        gforms = [idiom.content_forms(idiom.gold_span_tokens(it["text"]), lang, cfg["ban"]) for it in items]
        present = [bool(idiom.present(p, f, lang)) for p, f in zip(preds, gforms)]
        row["idiom_present_gold"] = sum(present) / len(present)
        per = meta.get("per_sentence", [])
        if arm in ("a3_ban", "a4_rerank") and (md / "extract" / f"{lang}.json").exists():
            ext = data.read_json(md / "extract" / f"{lang}.json")
            f1 = []
            for it in items:
                p = ext[it["source_sent_id"]]["parsed"]
                f1.append(idiom.span_f1(idiom.extracted_forms(p, lang, cfg["ban"]),
                                        idiom.gold_span_tokens(it["text"]), lang))
            row["extraction_f1"] = _mean(f1)
            row["extraction_fail"] = sum(1 for it in items if not ext[it["source_sent_id"]]["parsed"]) / len(items)
        # C2: truncation at the generation budget (flag from generate) and a model-free proxy (source ends with
        # sentence punctuation, the output does not), per language
        if per and "truncated" in per[0]:
            fl = [p["truncated"] for p in per if p.get("truncated") is not None]
            row["trunc_rate"] = sum(fl) / len(fl) if fl else float("nan")
            row["max_new_tokens_mean"] = _mean([p.get("max_new_tokens") for p in per if p.get("max_new_tokens")])
        row["end_punct_missing"] = stats_end_punct_missing(preds, srcs)
        if per and "fallback" in per[0]:
            row["fallback_rate"] = sum(p["fallback"] for p in per) / len(per)
            row["n_pass_mean"] = _mean([p["n_pass"] for p in per])
        data.write_json(d / "persent.json", {"gate": gate, "sim": sims, "mp": msims, "bert": off["per_sentence"],
                                             "present": present, "sids": [it["source_sent_id"] for it in items]})
        data.write_json(d / "score_row.json", row)
        rows.append(row)
        print(f"[score] {md.name} {arm} {lang} bert={row['gated_bertscore']:.1f} gate={row['gate_pass']:.2f}", flush=True)
    _write_csv(out / "metrics_core.csv", rows)
    verifier_calibration(cfg, out, emb)
    return rows


def verifier_calibration(cfg, out, emb):
    f = Path(out) / "calib" / "calib.json"
    if not f.exists():
        return
    rows = data.read_json(f)
    if not rows or "bt_src" not in rows[0]:  # back-translation verifier off (C1b)
        return
    ver = emb.cos([r["bt_src"] for r in rows], [r["bt_text"] for r in rows])
    lab = emb.cos([r["src"] for r in rows], [r["text"] for r in rows])
    res = []
    for name, sc in (("verifier_bt", ver), ("labse_direct", lab)):
        res += _auc_rows(name, rows, sc)
    _write_csv(Path(out) / "calibration_verifier.csv", res)


def _auc_rows(name, rows, scores):
    pos = [s for r, s in zip(rows, scores) if r["y"]]
    res = [{"scorer": name, "corruption": "all", "auc": stats.auc(pos, [s for r, s in zip(rows, scores) if not r["y"]]),
            "n_pos": len(pos)}]
    for k in sorted({r["kind"] for r in rows if not r["y"]}):
        neg = [s for r, s in zip(rows, scores) if r["kind"] == k]
        res.append({"scorer": name, "corruption": k, "auc": stats.auc(pos, neg), "n_pos": len(pos)})
    return res


# ---------------------------------------------------------------- judge

def family_of(model_dir_name, cfg):
    for m in cfg["models"]:
        if config.slug(m["name"]) == model_dir_name:
            return config.family(m["hf"])
    return model_dir_name


def judge_items(chat, lang_items):
    """lang_items: list of (lang, src, pred, span) -> list of (I, S, G) expectations."""
    convs = [prompts.judge_conv(l, s, p, sp, dim) for l, s, p, sp in lang_items for dim in "ISG"]
    ex = chat.digit_expectations(convs, bs=4)
    return [tuple(ex[3 * i:3 * i + 3]) for i in range(len(lang_items))]


def judge_flags(chat, lang_items):
    """lang_items: (lang, src, pred, span) -> list of (P(wrong language), P(idiom still present)) from the judge's
    next-token probability of the digit 1 (uncalibrated, exploratory)."""
    lg = chat.digit_expectations([prompts.judge_lang_conv(l, p) for l, s, p, sp in lang_items], bs=4,
                                 choices=("0", "1"))
    mw = chat.digit_expectations([prompts.judge_mwe_conv(l, s, p, sp) for l, s, p, sp in lang_items], bs=4,
                                 choices=("0", "1"))
    return [(1.0 - a, b) for a, b in zip(lg, mw)]


def _first_choice(gname, cfg, bad):
    """First configured judge of a different model family than the generator (ungated, probe ok)."""
    gfam = family_of(gname, cfg)
    for i, j in enumerate(cfg["judges"]):
        if config.family(j["hf"]) != gfam and j["name"] not in bad:
            return i, j
    return None, None


def judge_phase(cfg, out, shard=(0, 1)):
    """Judge every generator's outputs with a judge of ANOTHER family; judges load one at a time."""
    out = Path(out)
    pending = {}
    for md, arm, lang in _gens(out):
        pending.setdefault(md.name, []).append((md, arm, lang))
    bad = set()
    while pending:
        gname = next(iter(pending))
        ji, jspec = _first_choice(gname, cfg, bad)
        if jspec is None:
            print(f"[judge] no judge of another family available for {gname}", flush=True)
            pending.pop(gname)
            continue
        if ji % shard[1] != shard[0]:
            pending.pop(gname)
            continue
        info = common.gating([jspec])[jspec["name"]]
        if info["gated"] and not common.has_token():
            bad.add(jspec["name"])
            print(f"[judge] {jspec['name']} gated, skipped", flush=True)
            continue
        chat = Chat(jspec)
        ok, note = chat.probe()
        print(f"[judge] {jspec['name']} probe ok={ok} {note}", flush=True)
        if not ok:
            chat.unload()
            bad.add(jspec["name"])
            continue
        jdir = out / "judge" / config.slug(jspec["name"])
        calib_f = out / "calib" / "calib.json"
        if calib_f.exists() and not (jdir / "calib_scores.json").exists():
            rows = data.read_json(calib_f)
            data.write_json(jdir / "calib_scores.json",
                            judge_items(chat, [(r["lang"], r["src"], r["text"], r["span"]) for r in rows]))
        for g in [g for g in list(pending) if _first_choice(g, cfg, bad)[1] == jspec]:
            for md, arm, lang in pending.pop(g):
                f = jdir / g / arm / f"{lang}.json"
                ff = jdir / g / arm / f"{lang}.flags.json"
                if f.exists() and (ff.exists() or not cfg.get("judge_flags", False)):
                    continue
                if common.past_deadline("C1B_JUDGE_DEADLINE"):
                    print(f"[judge] deadline reached before {g} {arm} {lang}; leaving the rest unjudged", flush=True)
                    continue
                items, _ = common.sample_items(cfg, lang)
                preds = [x["prediction"] for x in data.read_json(md / arm / lang / "test.system.json")]
                li = [(lang, it["raw_text"], p, idiom.gold_span_text(it["text"], lang)) for it, p in zip(items, preds)]
                if not f.exists():
                    data.write_json(f, judge_items(chat, li))
                if cfg.get("judge_flags", False):
                    data.write_json(ff, judge_flags(chat, li))
                print(f"[judge] {jspec['name']} {g} {arm} {lang}", flush=True)
        chat.unload()


# ---------------------------------------------------------------- report

def _write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def _judge_for(out, cfg, model, arm, lang):
    for jd in sorted((Path(out) / "judge").glob("*")) if (Path(out) / "judge").exists() else []:
        f = jd / model / arm / f"{lang}.json"
        if f.exists():
            return jd.name, data.read_json(f)
    return None, None


def report_phase(cfg, out, log_runs=None):
    out = Path(out)
    rows = _read_csv(out / "metrics_core.csv")
    for r in rows:
        jn, sc = _judge_for(out, cfg, r["model"], r["arm"], r["lang"])
        if sc:
            gate = data.read_json(out / r["model"] / r["arm"] / r["lang"] / "persent.json")["gate"]
            man = [stats.manual_score(*s) for s in sc]
            fl = Path(out) / "judge" / jn / r["model"] / r["arm"] / f"{r['lang']}.flags.json"
            if fl.exists():
                fv = data.read_json(fl)
                r.update(judge_wrong_lang=_mean([float(a > 0.5) for a, b in fv]),
                         judge_mwe_present=_mean([float(b > 0.5) for a, b in fv]),
                         judge_p_wrong_lang=_mean([a for a, b in fv]), judge_p_mwe_present=_mean([b for a, b in fv]))
            r.update(judge=jn, judge_I=_mean([s[0] for s in sc]), judge_S=_mean([s[1] for s in sc]),
                     judge_G=_mean([s[2] for s in sc]), judge_manual=_mean(man),
                     judge_manual_gated=_mean([m if g else 0.0 for m, g in zip(man, gate)]))
    # macro rows over languages per (model, arm)
    macros = []
    for key in sorted({(r["model"], r["arm"]) for r in rows}):
        rs = [r for r in rows if (r["model"], r["arm"]) == key]
        m = {"model": key[0], "arm": key[1], "lang": "MACRO", "n": sum(r["n"] for r in rs)}
        for col in {k for r in rs for k, v in r.items() if isinstance(v, float)} - {"n", "elapsed_s"}:
            m[col] = _mean([r.get(col, NAN) for r in rs])
        m["elapsed_s"] = sum(r["elapsed_s"] for r in rs)
        macros.append(m)
    _write_csv(out / "metrics.csv", rows + macros)
    calib = _calibration_rows(cfg, out)
    _write_csv(out / "calibration.csv", calib)
    dec = decisions(cfg, rows, macros, calib)
    data.write_json(out / "decisions.json", dec)
    _runs_rows(cfg, out, macros, log_runs)
    for line in dec["summary"]:
        print(line)
    return dec


def _calibration_rows(cfg, out):
    out = Path(out)
    res = [{**r, "judge": ""} for r in _read_csv(out / "calibration_verifier.csv")]
    f = out / "calib" / "calib.json"
    if not f.exists():
        return res
    rows = data.read_json(f)
    for jd in sorted((out / "judge").glob("*")) if (out / "judge").exists() else []:
        sf = jd / "calib_scores.json"
        if not sf.exists():
            continue
        sc = data.read_json(sf)
        man = [stats.manual_score(*s) for s in sc]
        for name, vals in (("judge_manual", man), ("judge_I", [s[0] for s in sc]), ("judge_S", [s[1] for s in sc]),
                           ("judge_G", [s[2] for s in sc])):
            res += [{**r, "judge": jd.name} for r in _auc_rows(name, rows, vals)]
    return res


def decisions(cfg, rows, macros, calib):
    k = cfg["kill"]
    dec, lines = {"models": {}, "steering": None, "verifier": None, "judge": {}}, []
    primary = cfg["lid"][0]
    col = f"wrong_lang_{primary}"
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model and r["lang"] in k["langs"] and r["arm"] in ("a1_zeroshot", "a2_fewshot", "a3_ban", "z3_zs_ban")]
        rate = _mean([r.get(col, NAN) for r in rs])
        src = _mean([r.get(f"src_wrong_lang_{primary}", NAN) for r in rs])
        drop = rate == rate and rate > k["wrong_lang_max"]
        if rate != rate:
            lines.append(f"model {model}: none of {'/'.join(k['langs'])} was run, wrong-language rule not evaluated")
            dec["models"][model] = {"wrong_lang_kahefa": None, "drop": False}
            continue
        dec["models"][model] = {"wrong_lang_kahefa": rate, "source_baseline": src, "drop": drop,
                                "lid_backend": rs[0].get(f"backend_{primary}") if rs else None}
        lines.append(f"model {model}: wrong-language on {'/'.join(k['langs'])} (arms 1-3) = {rate:.3f} "
                     f"(source text {src:.3f}, lid={dec['models'][model]['lid_backend']}) -> {'DROP' if drop else 'keep'}")
    ban_rows = [m for m in macros if m["arm"] == "a3_ban"]
    for model in sorted({m["model"] for m in ban_rows}):
        ban = next(m for m in ban_rows if m["model"] == model)["gate_pass"]
        steers = [m for m in macros if m["model"] == model and config.is_steer(m["arm"])]
        if steers:
            best = max(steers, key=lambda m: m["gate_pass"])
            drop = ban >= best["gate_pass"]
            dec["steering"] = {**(dec["steering"] or {}), model: {"ban_gate_pass": ban, "best_steer": best["arm"],
                                                                  "best_steer_gate_pass": best["gate_pass"], "drop": drop}}
            lines.append(f"steering {model}: ban gate {ban:.3f} vs best steer {best['arm']} {best['gate_pass']:.3f} "
                         f"-> {'DROP steering' if drop else 'keep'}")
            for s in steers:
                base = next((m for m in macros if m["model"] == model and m["arm"] == "a2_fewshot"), None)
                if base and (s.get(col, 0) - base.get(col, 0) > k.get("degeneration_pp", 10) / 100
                             or s["garbage_rate"] - base["garbage_rate"] > 0.10):
                    lines.append(f"  WARNING {s['arm']}: degeneration (wrong-language/garbage up vs a2); alpha too high")
    jauc = {}
    for r in calib:
        if r["scorer"] == "judge_manual" and r["corruption"] == "all":
            jauc[r["judge"]] = r["auc"]
    dec["judge"] = jauc
    vauc = next((r["auc"] for r in calib if r["scorer"] == "verifier_bt" and r["corruption"] == "all"), None)
    if jauc:
        worst = min(jauc.values())
        drop = worst < k["judge_auc_min"]
        dec["verifier"] = {"judge_auc": jauc, "verifier_auc": vauc, "drop": drop}
        lines.append(f"judge calibration AUC {jauc} (min {k['judge_auc_min']}); verifier AUC {vauc} "
                     f"-> {'DROP verifier; LLM-judge scores untrustworthy (exploratory only)' if drop else 'keep verifier'}")
    else:
        lines.append("no judge calibration available (judge phase not run or calib disabled)")
    dec["summary"] = lines
    return dec


def _git_sha():
    try:
        return subprocess.check_output(["git", "-C", str(data.REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _runs_rows(cfg, out, macros, log_runs):
    header = "run_id,date,commit,cycle,variant,seed,split,fold,metric,value,gpu_hours,notes,data_hash".split(",")
    rows = []
    for m in macros:
        notes = (f"n={int(m['n'])} gate_pass={m['gate_pass']:.3f} wrong_lang={m.get('wrong_lang_' + cfg['lid'][0], NAN):.3f} "
                 f"garbage={m['garbage_rate']:.3f} entropy={m['entropy']:.3f} judge_manual={m.get('judge_manual', NAN):.1f}")
        rows.append([f"{cfg['cycle']}-{m['model']}-{m['arm']}-macro", datetime.date.today(), _git_sha(), cfg["cycle"],
                     f"{m['model']}/{m['arm']}", cfg["seed"], f"{cfg['split']}-sample", "", "gated_bertscore_macro",
                     f"{m['gated_bertscore']:.2f}", f"{m['elapsed_s'] / 3600:.2f}", notes, ""])
    with open(Path(out) / "runs_rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if log_runs:
        new = not Path(log_runs).exists()
        with open(log_runs, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            w.writerows(rows)
