"""Generation phase: extraction pass, arms 1-4 (+ steering ablation), calibration set. Resume-safe."""
import math
import json
import os
import time
from pathlib import Path

from .. import data
from . import ban, common, config, hints, idiom, prompts, rerank, steer
from .config import (A1, A2, A2B, A3, A4, A4_NOBT, A4_NODIV, BAN_GOLD, C2, C2_SIMPLE_ARMS, C3, C8, C_POOL_ARMS, F1, H1,
                     H2, HINT_ARMS, HINT_BAN_ARMS, RERANK_ARMS, SFT_BAN, SPAN_ARMS, Z3, Z4, Z4_NODIV, Z_RERANK_ARMS,
                     ZERO_SHOT_ARMS)
from .embed import Embedder
from .langid import LangID
from .llm import Chat, clean
from ..c1c import mp


def _bs(cfg):
    return cfg["gen_batch"]


def extract_spans(chat, cfg, lang, items, pool, dirm):
    """First LLM pass: the idiom span and its content words (the blind file does not mark it)."""
    f = dirm / "extract" / f"{lang}.json"
    if f.exists():
        return data.read_json(f)
    convs = [prompts.extract_conv(lang, it, prompts.pick_shots(it, pool, 3, cfg["seed"], cfg["shot_style"]))
             for it in items]
    raw = chat.generate(convs, max_new_tokens=100, bs=_bs(cfg))
    res = {it["source_sent_id"]: {"raw": r[0], "parsed": idiom.parse_extraction(r[0])}
           for it, r in zip(items, raw)}
    data.write_json(f, res)
    return res


def span_info(cfg, lang, item, ext):
    """(span text for the prompt, content forms) from the LLM extraction or the gold marks."""
    if cfg["idiom_source"] == "gold":
        toks = idiom.gold_span_tokens(item["text"])
        return idiom.gold_span_text(item["text"], lang), idiom.content_forms(toks, lang, cfg["ban"])
    p = ext[item["source_sent_id"]]["parsed"]
    return (p["idiom"] if p else ""), idiom.extracted_forms(p, lang, cfg["ban"])


_SPAN_FILES = {}


def _span_file(path):
    if path not in _SPAN_FILES:
        _SPAN_FILES[path] = data.read_json(path)
    return _SPAN_FILES[path]


def span_for(cfg, lang, item, ext, arm):
    """(span text, forms) for an arm: gold marks for ban_gold, the arm's span file for the C2 tagger/lexicon arms
    (a sentence missing from the file gets no span and no ban, counted as span_missing), else span_info."""
    if arm == BAN_GOLD:
        return span_info({**cfg, "idiom_source": "gold"}, lang, item, ext)
    f = cfg.get("span_files", {}).get(arm)
    if f:
        s = _span_file(f).get(f"{lang}|{item['source_sent_id']}")
        return (s["span"], list(s["forms"])) if s else ("", [])
    return span_info(cfg, lang, item, ext)


def _shots(cfg, lang, it, pool, arm):
    """Few-shot examples; arm a2b (or shot_filter.clean_only) keeps only shots whose reference removes the idiom."""
    clean_only = arm == A2B or cfg["shot_filter"]["clean_only"]
    return prompts.pick_shots(it, pool, cfg["n_shots"], cfg["seed"], cfg["shot_style"],
                              lang=lang if clean_only else None, ban_cfg=cfg["ban"])


def budget_for(n_src_tokens, cfg):
    """C2 language-aware generation budget: ratio x source tokens (KA/EL need many tokens per word), at least
    `mnt_floor`, plus `mnt_extra` (gpt-oss reasoning channel), at most `max_new_tokens`. Without `mnt_ratio` (C1-C1c
    configs) the fixed `max_new_tokens` is used, as before."""
    cap = int(cfg["max_new_tokens"])
    r = cfg.get("mnt_ratio")
    if not r:
        return cap
    want = max(int(cfg.get("mnt_floor", 64)), math.ceil(float(r) * n_src_tokens)) + int(cfg.get("mnt_extra", 0))
    return min(cap, want)


def token_budgets(tok, cfg, texts):
    if not cfg.get("mnt_ratio"):
        return [int(cfg["max_new_tokens"])] * len(texts)
    return [budget_for(len(tok(t, add_special_tokens=False)["input_ids"]), cfg) for t in texts]


def run_simple(chat, cfg, arm, lang, items, pool, ext, bans_for=None, bs=None):
    """Arms 1, 2, 2b, 3, z3 and the steering arms: one greedy completion per sentence."""
    seed, style, k = cfg["seed"], cfg["shot_style"], cfg["n_shots"]
    convs, spans, forms_l = [], [], []
    banned_arm = arm in (A3, Z3, H1, H2) or arm in HINT_BAN_ARMS or arm == SFT_BAN
    for it in items:
        shots = [] if arm in ZERO_SHOT_ARMS else _shots(cfg, lang, it, pool, arm)
        strict = arm == A2B
        if arm in (A3, Z3, H1, H2) or arm in HINT_BAN_ARMS:
            sp, forms = span_for(cfg, lang, it, ext, arm)
            convs.append(prompts.rewrite_conv(lang, it, shots, style, span=sp, variant=HINT_ARMS.get(arm)))
            spans.append(sp); forms_l.append(forms)
        elif arm == SFT_BAN:  # the SFT model was trained on the plain prompt: no hint, ban only
            sp, forms = span_for(cfg, lang, it, ext, arm)
            convs.append(prompts.rewrite_conv(lang, it, shots, style))
            spans.append(sp); forms_l.append(forms)
        else:
            convs.append(prompts.rewrite_conv(lang, it, shots, style, strict=strict))
    bans = None
    if banned_arm:
        bans = [ban.build_ban(chat.tok, f, it["raw_text"], lang, cfg["ban"]) if f else None
                for it, f in zip(items, forms_l)]
    mnts = token_budgets(chat.tok, cfg, [it["raw_text"] for it in items])
    raw = chat.generate(convs, max_new_tokens=mnts, bans=bans, bs=_bs(cfg))
    cut = list(getattr(chat, "last_truncated", []))
    cut = cut if len(cut) == len(items) else [None] * len(items)
    preds = [clean(r[0], it["raw_text"]) for r, it in zip(raw, items)]
    per = [{"sid": it["source_sent_id"], "raw": r[0], "max_new_tokens": m, "truncated": c}
           for it, r, m, c in zip(items, raw, mnts, cut)]
    if banned_arm:
        for p, sp, f, b in zip(per, spans, forms_l, bans):
            p.update(span=sp, forms=f, n_banned=len(b["single"]) + len(b["pair"]) if b else 0, span_missing=not f)
    return preds, per


def run_candidates(chat, cfg, lang, items, pool, ext, greedy, emb, lids, dirm, zero_shot=False, mp_emb=None):
    """Arm 4 / z4 pool: greedy (arm 3 / z3) + N sampled under the ban; features per candidate."""
    seed, style, k = cfg["seed"], cfg["shot_style"], cfg["n_shots"]
    convs, forms_l, bans = [], [], []
    for it in items:
        sp, forms = span_info(cfg, lang, it, ext)
        shots = [] if zero_shot else prompts.pick_shots(it, pool, k, seed, style)
        convs.append(prompts.rewrite_conv(lang, it, shots, style, span=sp))
        forms_l.append(forms)
        bans.append(ban.build_ban(chat.tok, forms, it["raw_text"], lang, cfg["ban"]) if forms else None)
    raw = chat.generate(convs, max_new_tokens=cfg["max_new_tokens"], sample=True, n=cfg["n_candidates"],
                        temperature=cfg["temperature"], top_p=cfg["top_p"], bans=bans, bs=cfg["cand_batch"],
                        seed=seed)
    pools = []
    for it, g, rs in zip(items, greedy, raw):
        texts, ks = [], []
        for k, t in enumerate([g] + [clean(r, "") for r in rs]):  # k = 0 greedy, k = j the j-th sample
            if t and t not in texts:
                texts.append(t); ks.append(k)
        pools.append(list(zip(ks, texts)))
    flat = [(i, t, k) for i, ts in enumerate(pools) for k, t in ts]
    src_emb = emb.encode([it["raw_text"] for it in items])
    c_emb = emb.encode([t for _, t, _ in flat])
    if mp_emb is not None:  # meaning-preservation embedder (C1c), separate from the LaBSE similarity used by the floor
        mp_src = mp_emb.encode([it["raw_text"] for it in items])
        mp_c = mp_emb.encode([t for _, t, _ in flat])
    use_bt = cfg["bt"]["enabled"]
    if use_bt:  # back-translation to English (verifier): source once, then every candidate
        bt_src = [r[0].strip() for r in chat.generate([prompts.translate_conv(lang, it["raw_text"]) for it in items],
                                                      max_new_tokens=cfg["max_new_tokens"], bs=_bs(cfg) * 2)]
        bt_c = [r[0].strip() for r in chat.generate([prompts.translate_conv(lang, t) for _, t, _ in flat],
                                                    max_new_tokens=cfg["max_new_tokens"], bs=_bs(cfg) * 2)]
        bt_src_e = emb.encode(bt_src)
        bt_c_e = emb.encode(bt_c)
    else:
        bt_src = [""] * len(items)
    cands = [[] for _ in items]
    for j, (i, t, k) in enumerate(flat):
        cands[i].append({
            "text": t, "k": k, "sim": float((src_emb[i] * c_emb[j]).sum()),
            "mp": float((mp_src[i] * mp_c[j]).sum()) if mp_emb is not None else None,
            "bt": float((bt_src_e[i] * bt_c_e[j]).sum()) if use_bt else None,
            "lang_ok": not lids[0].wrong(t, lang), "absent": idiom.all_absent(t, forms_l[i], lang),
            "bt_text": bt_c[j] if use_bt else ""})
    return [{"sid": it["source_sent_id"], "forms": f, "bt_src": b, "cands": c}
            for it, f, b, c in zip(items, forms_l, bt_src, cands)]


def select_variant(cfg, lang, items, pools, arm):
    used, preds, per = rerank.new_used(), [], []
    for it, p in zip(items, pools):
        i, info = rerank.select(p["cands"], it["raw_text"], lang, used, cfg,
                                use_bt=arm != A4_NOBT and cfg["bt"]["enabled"],
                                use_div=arm not in (A4_NODIV, Z4_NODIV))
        text = p["cands"][i]["text"]
        rerank.update_used(used, text, it["raw_text"], lang)
        preds.append(text)
        per.append({"sid": p["sid"], "chosen": i, "n_cands": len(p["cands"]), **info})
    return preds, per


def _greedy_z3(chat, cfg, out, m, lang, items, pool, ext):
    """The control arm's greedy outputs (read if finished, else generated now)."""
    d = common.arm_dir(out, m, Z3, lang)
    if common.done(d):
        return [x["prediction"] for x in data.read_json(d / "test.system.json")]
    return run_simple(chat, cfg, Z3, lang, items, pool, ext)[0]


def select_c(cfg, lang, items, pools, arm, tau):
    """C1c selection from the shared pool (greedy + n sampled under the ban). c1_n8: z4_nodiv rule on all candidates;
    c2_n4: the same rule on the greedy output plus the first 4 sampled candidates (a valid 4-sample pool);
    c3_n8_simfilter: meaning filter, greedy-first."""
    if arm == C3:
        preds, per = [], []
        for it, p in zip(items, pools):
            i, info = mp.select_simfilter(p["cands"], it["raw_text"], tau)
            preds.append(p["cands"][i]["text"])
            per.append({"sid": p["sid"], "chosen": i, "chosen_k": p["cands"][i]["k"], "n_cands": len(p["cands"]),
                        "chosen_mp": p["cands"][i]["mp"], **info})
        return preds, per
    if arm == C2:
        n = cfg.get("c2_n_samples", 4)
        pools = [{**p, "cands": [c for c in p["cands"] if c["k"] <= n]} for p in pools]
    return select_variant(cfg, lang, items, pools, Z4_NODIV)


def run_filter_arm(chat, cfg, lang, items, pool, ext, greedy, emb, lids, dirm, mp_emb, tau, pf):
    """f1: keep the z3 greedy output when it passes the meaning filter; resample (n candidates under the ban) only for the
    sentences it rejects, then take the passing candidate with the highest meaning similarity, else the greedy output."""
    srcs = [it["raw_text"] for it in items]
    forms = [span_info(cfg, lang, it, ext)[1] for it in items]
    g_src, g_emb = mp_emb.encode(srcs), mp_emb.encode(greedy)
    gc = [{"text": g, "k": 0, "lang_ok": not lids[0].wrong(g, lang), "absent": idiom.all_absent(g, f, lang),
           "mp": float((a * b).sum())} for g, f, a, b in zip(greedy, forms, g_src, g_emb)]
    fail = [i for i, c in enumerate(gc) if not mp.cand_ok(c, srcs[i], tau)]
    sub = run_candidates(chat, cfg, lang, [items[i] for i in fail], pool, ext, [greedy[i] for i in fail], emb, lids,
                         dirm, zero_shot=True, mp_emb=mp_emb) if fail else []
    data.write_json(pf, sub)
    by_i = dict(zip(fail, sub))
    preds, per = [], []
    for i, it in enumerate(items):
        cands = by_i[i]["cands"] if i in by_i else [gc[i]]
        j, info = mp.select_simfilter(cands, srcs[i], tau)
        preds.append(cands[j]["text"])
        per.append({"sid": it["source_sent_id"], "resampled": i in by_i, "chosen_k": cands[j]["k"],
                    "greedy_mp": gc[i]["mp"], "chosen_mp": cands[j]["mp"], **info})
    return preds, per


def steering_direction(chat, cfg, out_model_dir):
    """Direction from train pairs outside the evaluation sample, cached per model."""
    import torch
    f = out_model_dir / "steer_direction.pt"
    if f.exists():
        return torch.load(f)
    pairs = []
    for lang in cfg["langs"]:
        items, pool = common.sample_items(cfg, lang)
        sids = {i["source_sent_id"] for i in items}
        rest = [g for g in pool if g["source_sent_id"] not in sids]
        for g in data.sample(rest, cfg["steering"]["pairs_per_lang"], cfg["seed"] + 7):
            ref = prompts.ref_of(g, cfg["shot_style"])
            pairs.append((prompts.rewrite_conv(lang, g, [], cfg["shot_style"]), g["raw_text"], ref))
    d = steer.compute_direction(chat, pairs, cfg["steering"]["layer_frac"])
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, f)
    return d


def build_calib(chat, cfg, emb, out):
    """Calibration set for judge/verifier AUC: gold paraphrases (y=1) vs copy / LLM meaning-flip /
    wrong-language corruptions (y=0), with English back-translations for the verifier."""
    f = Path(out) / "calib" / "calib.json"
    if f.exists() or not cfg["calib"]["enabled"]:
        return
    rows, firsts = [], {}
    langs = cfg["langs"]
    for li, lang in enumerate(langs):
        gold_path, _ = data.split_paths(lang, cfg["split"])
        sel = data.sample([g for g in data.usable(data.read_json(gold_path)) if idiom.gold_span_tokens(g["text"])],
                          cfg["calib"]["n_per_lang"], cfg["seed"] + 1)
        flips = [r[0] for r in chat.generate([prompts.flip_conv(lang, g["raw_text"]) for g in sel],
                                             max_new_tokens=cfg["max_new_tokens"], bs=_bs(cfg))]
        for g, fl in zip(sel, flips):
            base = dict(lang=lang, sid=g["source_sent_id"], src=g["raw_text"],
                        span=idiom.gold_span_text(g["text"], lang))
            for l in g["label"]:
                k, v = l.split(":", 1)
                if v.strip():
                    rows.append({**base, "kind": "pos_" + k.strip().lower(), "y": 1, "text": v.strip()})
            rows.append({**base, "kind": "copy", "y": 0, "text": g["raw_text"]})
            rows.append({**base, "kind": "flip", "y": 0, "text": clean(fl, g["raw_text"])})
            firsts.setdefault(lang, prompts.ref_of(g, "minimal"))
    # wrong-language corruption: a gold paraphrase taken from another language
    others = {l: t for l, t in firsts.items() if t}
    keys = list(others)
    wl = []
    for i, r in enumerate(x for x in rows if x["kind"] == "copy"):
        o = keys[(keys.index(r["lang"]) + 1 + i % max(1, len(keys) - 1)) % len(keys)]
        if o != r["lang"]:
            wl.append({**r, "kind": "wrong_language", "y": 0, "text": others[o]})
    rows += wl
    if not cfg["bt"]["enabled"]:  # verifier off: the judge calibration needs no back-translations
        data.write_json(f, rows)
        return
    texts = list({r["text"] for r in rows} | {r["src"] for r in rows})
    lang_of = {}
    for r in rows:
        lang_of.setdefault(r["src"], r["lang"])
        lang_of.setdefault(r["text"], r["lang"])
    bts = chat.generate([prompts.translate_conv(lang_of[t], t) for t in texts], max_new_tokens=cfg["max_new_tokens"],
                        bs=_bs(cfg) * 2)
    bt = {t: b[0].strip() for t, b in zip(texts, bts)}
    for r in rows:
        r["bt_text"], r["bt_src"] = bt[r["text"]], bt[r["src"]]
    data.write_json(f, rows)


def generate_phase(cfg, out, shard=(0, 1)):
    out = Path(out)
    gate = common.gating(cfg["models"])
    data.write_json(out / f"gating_{shard[0]}.json", gate)
    status = {}
    lids = [LangID(b) for b in cfg["lid"]]
    emb = Embedder(cfg["embedder"])
    mp_emb, taus = None, {}
    if cfg["mp"]["enabled"]:
        mp_emb, mp_name = mp.load_embedder(cfg)
        taus = mp.get_thresholds(cfg, mp_emb, mp_name)
        print(f"[gen] meaning filter embedder {mp_name}; tau " + " ".join(f"{l}={taus[l]['tau']:.3f}" for l in cfg["langs"]),
              flush=True)
    elif any(a in cfg["arms"] for a in (C3, F1)):
        raise ValueError("arms c3/f1 need cfg['mp']['enabled']")
    by_lang = cfg["shard_by"] == "lang"
    langs = [l for j, l in enumerate(cfg["langs"]) if not by_lang or j % shard[1] == shard[0]]
    for mi, m in enumerate(cfg["models"]):
        if not by_lang and mi % shard[1] != shard[0]:
            continue
        name = m["name"]
        if gate[name]["gated"] and not common.has_token() and not common.cached(m["hf"]):
            status[name] = {"status": "skipped", "reason": f"gated ({gate[name]['gated']}) and no HF token"}
            print(f"[gen] {name}: {status[name]['reason']}", flush=True)
            continue
        dirm = out / config.slug(name)
        print(f"[gen] loading {m['hf']}", flush=True)
        chat = Chat(m)
        ok, note = chat.probe()
        status[name] = {"status": "ok" if ok else "skipped", "probe": note, "load_s": chat.load_s}
        print(f"[gen] {name} probe ok={ok} {note}", flush=True)
        if not ok:
            chat.unload()
            continue
        if shard[0] == 0:
            build_calib(chat, cfg, emb, out)
        direction = None
        if cfg["steering"]["enabled"]:
            direction = steering_direction(chat, cfg, dirm) if any(config.is_steer(a) for a in cfg["arms"]) else None
        stop = False
        for lang in langs:
            if stop:
                break
            items, pool = common.sample_items(cfg, lang)
            need_span = any(a in cfg["arms"] for a in SPAN_ARMS)
            ext = extract_spans(chat, cfg, lang, items, pool, dirm) if need_span and cfg["idiom_source"] == "llm" else {}
            for arm in cfg["arms"]:
                if lang not in config.arm_langs(cfg, arm):
                    continue
                d = common.arm_dir(out, m, arm, lang)
                if common.done(d):
                    continue
                if common.past_deadline("C1B_GEN_DEADLINE"):  # budget: stop starting new arms, the caller zips what exists
                    print(f"[gen] deadline reached before {name} {arm} {lang}; stopping generation", flush=True)
                    status[name]["stopped_at_deadline"] = f"{arm} {lang}"
                    if os.environ.get("C1_DEADLINE_MARK"):  # lets the shell tell 'out of time' from 'failed'
                        Path(os.environ["C1_DEADLINE_MARK"]).touch()
                    stop = True
                    break
                with common.Timer() as t:
                    if config.is_steer(arm):
                        alpha = config.steer_alpha(arm)
                        with steer.steering(chat, direction, alpha):
                            preds, per = run_simple(chat, cfg, A2, lang, items, pool, ext)
                        extra = {"alpha": alpha, "layer": direction["layer"]}
                    elif arm in (A1, A2, A2B, A3, Z3, H1, H2) or arm in C2_SIMPLE_ARMS:
                        preds, per = run_simple(chat, cfg, arm, lang, items, pool, ext)
                        extra = {"variant": HINT_ARMS[arm], "local_text": lang in hints.LOCAL} if arm in HINT_ARMS else {}
                    elif arm in C_POOL_ARMS:  # c2 / c1_n8 / c3 share one pool owned by c1_n8
                        pf = common.arm_dir(out, m, C8, lang) / "pool.json"
                        if not pf.exists():
                            greedy = _greedy_z3(chat, cfg, out, m, lang, items, pool, ext)
                            data.write_json(pf, run_candidates(chat, cfg, lang, items, pool, ext, greedy, emb, lids, dirm,
                                                               zero_shot=True, mp_emb=mp_emb))
                        preds, per = select_c(cfg, lang, items, data.read_json(pf), arm, taus.get(lang, {}).get("tau"))
                        extra = {"tau": taus.get(lang, {}).get("tau")}
                    elif arm == F1:
                        greedy = _greedy_z3(chat, cfg, out, m, lang, items, pool, ext)
                        preds, per = run_filter_arm(chat, cfg, lang, items, pool, ext, greedy, emb, lids, dirm, mp_emb,
                                                    taus[lang]["tau"], common.arm_dir(out, m, F1, lang) / "pool.json")
                        extra = {"tau": taus[lang]["tau"]}
                    else:  # rerank family: pool built once under A4 (few-shot base) or Z4 (zero-shot base), variants reuse it
                        zs = arm in Z_RERANK_ARMS
                        owner, base = (Z4, Z3) if zs else (A4, A3)
                        pf = common.arm_dir(out, m, owner, lang) / "pool.json"
                        if not pf.exists():
                            g = data.read_json(common.arm_dir(out, m, base, lang) / "test.system.json") \
                                if base in cfg["arms"] and common.done(common.arm_dir(out, m, base, lang)) else None
                            greedy = [x["prediction"] for x in g] if g else run_simple(chat, cfg, base, lang, items, pool, ext)[0]
                            data.write_json(pf, run_candidates(chat, cfg, lang, items, pool, ext, greedy, emb, lids, dirm,
                                                               zero_shot=zs))
                        preds, per = select_variant(cfg, lang, items, data.read_json(pf), arm)
                        extra = {}
                common.write_arm(d, items, preds, {"model": m["hf"], "arm": arm, "lang": lang, "n": len(items),
                                                   "elapsed_s": t.s, "per_sentence": per, **extra})
                print(f"[gen] {name} {arm} {lang} done in {t.s:.0f}s", flush=True)
        chat.unload()
    data.write_json(out / f"model_status_{shard[0]}.json", status)
