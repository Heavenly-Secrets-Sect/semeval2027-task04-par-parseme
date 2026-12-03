"""C2 aggregation over one or several result roots (one per session, label:path), each holding
seed<S>/<model>/<arm>/<lang>/{persent.json, score_row.json, meta.json}. A system = label:model:arm.

Statistics (PROTOCOL C2): PRIMARY = paired sentence-cluster bootstrap of the macro13 difference (a cluster is one
sentence id within its language, scores averaged over the draws in which it was sampled; 2,000 resamples, 95%
percentile), over the draws both systems completed. SECONDARY = paired t interval over draws (df = draws - 1).
Mandatory side metrics next to every score. Decision rules (a)-(d) of PAPER_PLAN section 8, as amended in PROTOCOL C2."""
import json
from pathlib import Path

from .. import data
from ..c1.config import LANGS13
from ..c1b import paired
from ..c1c.summary import mean, sd, seed_ci
from . import spans

WEAK = ["HE", "RO", "FR"]
SIDE = ["gate_pass", "copy_rate", "garbage_rate", "wrong_lang_lingua", "idiom_present_gold", "mp_below_tau", "entropy",
        "variety", "balance"]
CONTROL_MODEL, CONTROL_ARM = "qwen2.5-7b", "z3_zs_ban"
# upper bounds that use gold annotations (never a system, never in a selection rule): the gold span, and the lexicon of
# the OTHER gold annotations of the same idiom (folds are grouped by idiom, so a lexicon hit is gold from the held-out fold)
ORACLE_ARMS = ("ban_gold", "oracle_lex_tagger")
BANNED_ARMS = ("z3_zs_ban", "ban_tagger", "oracle_lex_tagger", "ban_gold", "ban_tagger_mdeb", "sft_ban_tagger")


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load(roots):
    """{system: {(seed, lang): cell}}; cell = {"bert", "sids", "gate", "row", "forms"}."""
    cells = {}
    for label, d in roots:
        d = Path(d)
        if not d.exists():
            continue
        for sd_ in sorted(d.glob("seed*")):
            try:
                seed = int(sd_.name[4:])
            except ValueError:
                continue
            for md in sorted(p for p in sd_.iterdir() if p.is_dir()):
                for ad in sorted(p for p in md.iterdir() if p.is_dir() and p.name != "extract"):
                    for ld in sorted(p for p in ad.iterdir() if p.is_dir()):
                        try:
                            ps, row = _read(ld / "persent.json"), _read(ld / "score_row.json")
                        except (OSError, ValueError):
                            continue
                        forms = None
                        try:
                            per = _read(ld / "meta.json").get("per_sentence", [])
                            if per and "forms" in per[0]:
                                forms = {p["sid"]: p["forms"] for p in per}
                        except (OSError, ValueError):
                            pass
                        cells.setdefault(f"{label}:{md.name}:{ad.name}", {})[(seed, ld.name)] = {
                            "bert": ps["bert"], "sids": ps["sids"], "gate": ps.get("gate"), "row": row, "forms": forms}
    return cells


def complete_seeds(c):
    seeds = sorted({s for s, _ in c})
    return [s for s in seeds if all((s, l) in c for l in LANGS13)]


def stats(c):
    seeds = complete_seeds(c)
    macro = {s: mean([mean(c[(s, l)]["bert"]) for l in LANGS13]) for s in seeds}
    weak = {s: mean([mean(c[(s, l)]["bert"]) for l in WEAK]) for s in seeds}
    side = {}
    for k in SIDE:
        side[k] = mean([c[(s, l)]["row"].get(k, float("nan")) for s in seeds for l in LANGS13
                        if isinstance(c[(s, l)]["row"].get(k), (int, float))])
    per_lang = {l: mean([mean(c[(s, l)]["bert"]) for s in seeds]) for l in LANGS13} if seeds else {}
    partial = sorted({s for s, _ in c} - set(seeds))
    return {"seeds": seeds, "incomplete_seeds": partial, "macro_per_seed": macro, "macro": mean(macro.values()),
            "macro_sd": sd(macro.values()), "weak": mean(weak.values()), "weak_per_seed": weak, "side": side,
            "per_lang": per_lang}


def pool(c, seeds, langs=LANGS13):
    out = {}
    for s in seeds:
        for l in langs:
            v = c.get((s, l))
            if v:
                for sid, b in zip(v["sids"], v["bert"]):
                    out.setdefault((l, sid), []).append(b)
    return out


def compare(ca, cb, sa, sb, reps=2000):
    seeds = sorted(set(sa["seeds"]) & set(sb["seeds"]))
    if not seeds:
        return {"n_seeds": 0}
    dm = [sa["macro_per_seed"][s] - sb["macro_per_seed"][s] for s in seeds]
    dw = [sa["weak_per_seed"][s] - sb["weak_per_seed"][s] for s in seeds]
    t_est, t_lo, t_hi, n = seed_ci(dm)
    w_est, w_lo, w_hi, _ = seed_ci(dw)
    b = paired.bootstrap(paired.cluster_diffs(pool(ca, seeds), pool(cb, seeds)), reps=reps)
    bw = paired.bootstrap(paired.cluster_diffs(pool(ca, seeds, WEAK), pool(cb, seeds, WEAK)), reps=reps)
    return {"n_seeds": n, "seeds": seeds, "diff": t_est, "t_lo": t_lo, "t_hi": t_hi, "boot": b[0], "boot_lo": b[1],
            "boot_hi": b[2], "n_sentences": b[3], "weak_diff": w_est, "weak_t_lo": w_lo, "weak_t_hi": w_hi,
            "weak_boot_lo": bw[1], "weak_boot_hi": bw[2], "beats_boot": paired.verdict(b[1]),
            "beats_t": t_lo == t_lo and t_lo > 0}


def _gold():
    out = {}
    for l in LANGS13:
        for it in data.usable(data.read_json(data.split_paths(l, "train")[0])):
            out[(l, it["source_sent_id"])] = it
    return out


def span_gate(c, gold):
    """Span-hit of the span the arm banned (forms in meta.json) vs the gold span, and the gate pass rate split by
    hit / miss (PAPER_PLAN fact 2, Figure 1)."""
    by_lang = {}
    for (s, l), v in c.items():
        if not v["forms"] or not v["gate"]:
            continue
        for sid, g in zip(v["sids"], v["gate"]):
            it = gold.get((l, sid))
            if it is None:
                continue
            raw = it["raw_text"]
            ev = spans.sentence_eval(raw, spans.gold_char_mask(it["text"], raw),
                                     spans.chars_from_forms(raw, v["forms"].get(sid, []), l), l)
            by_lang.setdefault(l, []).append((ev["hit"], bool(g)))
    res = {}
    for l, xs in by_lang.items():
        hit = [g for h, g in xs if h]
        miss = [g for h, g in xs if not h]
        res[l] = {"n": len(xs), "hit": len(hit) / len(xs), "gate_if_hit": mean([float(g) for g in hit]),
                  "gate_if_miss": mean([float(g) for g in miss])}
    if res:
        res["MACRO"] = {k: mean([v[k] for v in res.values()]) for k in ("hit", "gate_if_hit", "gate_if_miss")}
    return res


def tagger_tables(tagger_roots):
    out = {}
    for label, r in tagger_roots:
        for d in sorted((Path(r) / "tagger").glob("*")) if (Path(r) / "tagger").exists() else []:
            evs = [_read(f) for f in sorted(d.glob("seed*/span_eval.json"))]
            if not evs:
                continue
            ent = {"seeds": [e["seed"] for e in evs], "collapsed_folds": {e["seed"]: e["collapsed_folds"] for e in evs},
                   "spans_sha256": {e["seed"]: e.get("spans_sha256") for e in evs},
                   "train_seeds": {e["seed"]: e.get("train_seed", e["seed"]) for e in evs},
                   "lexicon_coverage": evs[0].get("lexicon_coverage"), "sources": {}}
            for src in ("tagger", "lex_tagger"):
                tab = {}
                for l in LANGS13 + ["MACRO"]:
                    tab[l] = {}
                    for m in ("micro_f1", "hit", "exact"):
                        vals = [e["sources"][src]["all"].get(l, {}).get(m, float("nan")) for e in evs]
                        tab[l][m] = mean(vals)
                        tab[l][m + "_sd"] = sd(vals)
                ent["sources"][src] = tab
            out[f"{label}:{d.name}"] = ent
    return out


def span_agreement(tagger_roots):
    """Across sessions, per tagger and draw seed: sha256 of spans.json and the share of sentences whose banned forms are
    identical to the first session's (GPU kernels are not bit-deterministic, so retrained taggers may differ)."""
    res = {}
    by = {}
    for label, r in tagger_roots:
        for f in sorted((Path(r) / "tagger").glob("*/seed*/spans.json")) if (Path(r) / "tagger").exists() else []:
            by.setdefault((f.parent.parent.name, f.parent.name), []).append((label, f))
    for (t, sd_), lst in by.items():
        ref_label, ref = lst[0][0], _read(lst[0][1])
        ent = {"reference": ref_label, "sessions": {}}
        for label, f in lst:
            x = _read(f)
            same = sum(1 for k, v in ref.items() if x.get(k, {}).get("forms") == v["forms"])
            sha = (f.parent / "spans.sha256").read_text().strip() if (f.parent / "spans.sha256").exists() else None
            ent["sessions"][label] = {"sha256": sha, "same_forms": same / max(1, len(ref))}
        res[f"{t}:{sd_}"] = ent
    return res


def pairs_for(systems, control):
    out = [(s, control) for s in systems if control and s != control]
    by = {}
    for s in systems:
        lab, model, arm = s.split(":", 2)
        by[(lab, model, arm)] = s
    for (lab, model, arm), s in by.items():
        for a, b in (("ban_tagger", "z3_zs_ban"), ("ban_tagger_mdeb", "ban_tagger"), ("oracle_lex_tagger", "ban_tagger"),
                     ("sft_ban_tagger", "sft_zs"), ("ban_gold", "ban_tagger")):
            if arm == a and (lab, model, b) in by:
                out.append((s, by[(lab, model, b)]))
        if control and arm == "ban_tagger":  # generator comparison: same spans -> the SAME session's Qwen2.5-7B reference
            cl, cm, _ = control.split(":", 2)
            ref = by.get((lab, cm, "ban_tagger")) or by.get((cl, cm, "ban_tagger"))
            if ref and ref != s and model != cm:
                out.append((s, ref))
        if control and arm == "sft_ban_tagger":
            cl, cm, _ = control.split(":", 2)
            ref = by.get((cl, cm, "ban_tagger"))
            if ref:
                out.append((s, ref))
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p); uniq.append(p)
    return uniq


def summarize(roots, scfg=None, reps=2000, tagger_roots=(), control=None, extra_pairs=()):
    cells = load(roots)
    st = {s: stats(c) for s, c in cells.items()}
    if control is None:
        control = next((s for s in st if s.split(":", 2)[1:] == [CONTROL_MODEL, CONTROL_ARM]), None)
    comps = {}
    for a, b in pairs_for(sorted(st), control) + [tuple(p) for p in extra_pairs]:
        if a in cells and b in cells:
            comps[f"{a} vs {b}"] = {"a": a, "b": b, **compare(cells[a], cells[b], st[a], st[b], reps)}
    gold = _gold()
    sg = {s: span_gate(cells[s], gold) for s in cells if s.split(":", 2)[2] in BANNED_ARMS}
    tt = tagger_tables(tagger_roots)
    res = {"control": control, "systems": st, "comparisons": comps, "span_gate": sg, "taggers": tt,
           "span_agreement": span_agreement(tagger_roots),
           "decisions": decide(st, comps, tt, control)}
    for label, r in roots:
        f = Path(r) / "rescore.json"
        if f.exists():
            x = _read(f)
            res["org_rescore"] = {k: v for k, v in x.items() if k.startswith("macro")}
    return res


def decide(st, comps, tt, control):
    d = {}
    if not control:
        return {"note": "no control (qwen2.5-7b z3_zs_ban) in these roots: decisions need the merged summary"}
    cl, cm, _ = control.split(":", 2)
    ctl = st[control]
    enc = f"{cl}:{cm}:ban_tagger"
    xl = tt.get(f"{cl}:xlmr") or next((v for k, v in tt.items() if k.endswith(":xlmr")), None)
    hit = xl["sources"]["tagger"]["MACRO"]["hit"] if xl else float("nan")
    c = comps.get(f"{enc} vs {control}")
    if c and c.get("n_seeds"):
        ok = hit == hit and hit > 0.60 and c["beats_boot"]
        d["a_encoder"] = {"span_hit_xlmr": hit, "diff": c["boot"], "boot_lo": c["boot_lo"], "t_lo": c["t_lo"],
                          "verdict": "ENCODER SURVIVES" if ok else "encoder does not survive (negative row in Table 2)"}
    g = comps.get(f"{cl}:{cm}:ban_gold vs {control}")
    if g and g.get("n_seeds"):
        d["b_oracle"] = {"diff": g["boot"], "boot_lo": g["boot_lo"], "boot_hi": g["boot_hi"],
                         "verdict": ("FALLBACK STORY (oracle gain < 5: identification is not the bottleneck)"
                                     if g["boot"] < 5 else "PROPOSE frame holds (oracle gain >= 5)")}
    for s, v in st.items():
        arm = s.split(":", 2)[2]
        if arm in ("sft_zs", "sft_ban_tagger") and v["seeds"]:
            ok = (v["macro"] >= ctl["macro"] and v["side"]["copy_rate"] <= 0.02 and v["side"]["garbage_rate"] <= 0.01
                  and not (v["side"]["mp_below_tau"] > ctl["side"]["mp_below_tau"] + 0.05))
            d.setdefault("c_sft", {})[s] = {"macro": v["macro"], "control": ctl["macro"], "side": v["side"],
                                            "verdict": "SFT continues" if ok else "SFT negative row"}
        lab = s.split(":", 2)[0]
        if arm == "ban_tagger" and s.split(":", 2)[1] != cm:
            c2 = comps.get(f"{s} vs {lab}:{cm}:ban_tagger") or comps.get(f"{s} vs {cl}:{cm}:ban_tagger")
            if c2 and c2.get("n_seeds"):
                ok = (c2["beats_boot"] and v["side"]["wrong_lang_lingua"] <= 0.05 and v["side"]["garbage_rate"] <= 0.01)
                d.setdefault("d_generator", {})[s] = {"diff": c2["boot"], "boot_lo": c2["boot_lo"],
                                                      "verdict": "switch candidate" if ok else "keep Qwen2.5-7B"}
    return d


# ------------------------------------------------------------------ output

def _f(x, p=2):
    return "-" if x is None or x != x else f"{x:.{p}f}"


def to_markdown(r):
    L = ["# C2 summary", "", f"Control: `{r['control']}`. PRIMARY CI = paired sentence-cluster bootstrap (95%), "
         "SECONDARY = paired t over draws (df = draws - 1). Systems missing a language in a draw drop that draw.", ""]
    L += ["| system | draws | macro13 +- sd | weak (HE/RO/FR) | " + " | ".join(SIDE) + " |",
          "|---|---|---|---|" + "---|" * len(SIDE)]
    order = sorted(r["systems"].items(), key=lambda kv: -(kv[1]["macro"] if kv[1]["macro"] == kv[1]["macro"] else -1e9))
    systems = [(s, v) for s, v in order if s.split(":", 2)[2] not in ORACLE_ARMS]
    oracles = [(s, v) for s, v in order if s.split(":", 2)[2] in ORACLE_ARMS]
    for s, v in systems:
        inc = f" (incomplete {v['incomplete_seeds']})" if v["incomplete_seeds"] else ""
        L.append(f"| {s} | {v['seeds']}{inc} | {_f(v['macro'])} +- {_f(v['macro_sd'])} | {_f(v['weak'])} | "
                 + " | ".join(_f(v["side"][k], 3) for k in SIDE) + " |")
    if oracles:
        L += ["", "## ORACLE / upper-bound rows (use gold annotations; not systems, in no selection rule)", "",
              "| oracle | draws | macro13 +- sd | weak | gate_pass | idiom_present_gold |", "|---|---|---|---|---|---|"]
        for s, v in oracles:
            L.append(f"| {s} | {v['seeds']} | {_f(v['macro'])} +- {_f(v['macro_sd'])} | {_f(v['weak'])} | "
                     f"{_f(v['side']['gate_pass'], 3)} | {_f(v['side']['idiom_present_gold'], 3)} |")
    L += ["", "## Paired comparisons (a - b)", "",
          "| a vs b | draws | diff | bootstrap CI | t CI | weak diff [boot CI] | beats (boot) |", "|---|---|---|---|---|---|---|"]
    for k, c in r["comparisons"].items():
        if not c.get("n_seeds"):
            L.append(f"| {k} | 0 | - | - | - | - | - |")
            continue
        L.append(f"| {k} | {c['seeds']} | {_f(c['boot'])} | [{_f(c['boot_lo'])}, {_f(c['boot_hi'])}] | "
                 f"[{_f(c['t_lo'])}, {_f(c['t_hi'])}] | {_f(c['weak_diff'])} [{_f(c['weak_boot_lo'])}, "
                 f"{_f(c['weak_boot_hi'])}] | {c['beats_boot']} |")
    L += ["", "## Per language (mean gated BERTScore over complete draws)", "",
          "| system | " + " | ".join(LANGS13) + " |", "|---|" + "---|" * 13]
    for s, v in sorted(r["systems"].items()):
        if v["per_lang"]:
            L.append(f"| {s} | " + " | ".join(_f(v["per_lang"][l], 1) for l in LANGS13) + " |")
    if r["taggers"]:
        L += ["", "## Idiom tagger span metrics (out-of-fold, all 1,601 train sentences; mean +- sd over training seeds)",
              "", "| tagger | source | " + " | ".join(LANGS13 + ["MACRO"]) + " |", "|---|---|" + "---|" * 14]
        for t, e in r["taggers"].items():
            for src, tab in e["sources"].items():
                for m in ("micro_f1", "hit", "exact"):
                    L.append(f"| {t} | {src} {m} | " + " | ".join(
                        f"{_f(tab[l][m])}+-{_f(tab[l][m + '_sd'])}" for l in LANGS13 + ["MACRO"]) + " |")
            cf = {s: v for s, v in e["collapsed_folds"].items() if v}
            if cf:
                L.append(f"\n**COLLAPSED folds {t}: {cf}**\n")
    if r["span_gate"]:
        L += ["", "## Span hit of the banned span vs gate pass (Figure 1)", "",
              "| system | hit | gate if hit | gate if miss | HE hit | HE gate if miss |", "|---|---|---|---|---|---|"]
        for s, v in sorted(r["span_gate"].items()):
            m, he = v.get("MACRO", {}), v.get("HE", {})
            L.append(f"| {s} | {_f(m.get('hit'), 3)} | {_f(m.get('gate_if_hit'), 3)} | {_f(m.get('gate_if_miss'), 3)} | "
                     f"{_f(he.get('hit'), 3)} | {_f(he.get('gate_if_miss'), 3)} |")
    if r.get("span_agreement"):
        L += ["", "## Tagger spans across sessions (same training seed; GPU kernels are not bit-deterministic)", "",
              "| tagger:seed | session | sha256 (12) | same forms as reference |", "|---|---|---|---|"]
        for k, e in r["span_agreement"].items():
            for lab, v in e["sessions"].items():
                L.append(f"| {k} | {lab} | {(v['sha256'] or '-')[:12]} | {_f(v['same_forms'], 3)} |")
    if r.get("org_rescore"):
        L += ["", "## Organizers' baseline rescored", "", "```", json.dumps(r["org_rescore"], indent=1), "```"]
    L += ["", "## Decision rules (PAPER_PLAN 8, PROTOCOL C2)", "", "```", json.dumps(r["decisions"], indent=1, default=str),
          "```", ""]
    return "\n".join(L)


def write(roots, out, scfg=None, reps=2000, tagger_roots=(), control=None, extra_pairs=()):
    r = summarize(roots, scfg, reps, tagger_roots, control, extra_pairs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c2_summary.json").write_text(json.dumps(r, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    (out / "c2_summary.md").write_text(to_markdown(r), encoding="utf-8")
    return r
