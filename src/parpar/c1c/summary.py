"""C1c aggregation: per language and per arm, paired differences against the control (z3) with 95% CIs over SEEDS
(paired t interval on the per-seed differences), sentence-level bootstrap as a secondary view, the kill decision,
and a list of incomplete seeds. Reads <root>/seed<S>/<model>/<arm>/<lang>/{persent.json,score_row.json}."""
import json
import math
from pathlib import Path

from ..c1 import config
from ..c1b import paired
from . import driver

CONTROL = config.Z3
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
SIDE = ["gate_pass", "copy_rate", "garbage_rate", "mp_sim_to_src", "mp_below_tau", "entropy"]
NAN = float("nan")


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def sd(xs):
    xs = [x for x in xs if x == x]
    if len(xs) < 2:
        return NAN
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def seed_ci(diffs):
    """(mean, lo, hi, n_seeds): paired t interval over seeds; lo/hi are NaN with fewer than 2 seeds."""
    d = [x for x in diffs if x == x]
    n = len(d)
    if n == 0:
        return NAN, NAN, NAN, 0
    m = sum(d) / n
    if n < 2:
        return m, NAN, NAN, n
    h = T975.get(n - 1, 2.0) * sd(d) / math.sqrt(n)
    return m, m - h, m + h, n


def beats(lo):
    return lo == lo and lo > 0


def load(root, cfg, seeds):
    """({(seed, arm, lang): {"bert": mean, "sids": [...], "bert_list": [...]} }, {(seed, arm, lang): score_row})."""
    root, per, rows = Path(root), {}, {}
    md = driver.model_dir(cfg)
    for seed in seeds:
        for arm, lang in driver.expected_cells(cfg):
            d = root / f"seed{seed}" / md / arm / lang
            try:
                ps = json.loads((d / "persent.json").read_text(encoding="utf-8"))
                per[(seed, arm, lang)] = {"bert": mean(ps["bert"]), "bert_list": ps["bert"], "sids": ps["sids"]}
                rows[(seed, arm, lang)] = json.loads((d / "score_row.json").read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError):
                continue
    return per, rows


def sentence_pool(per, arm, langs, seeds):
    """{(lang, sid): [bert per seed in which the sentence was drawn]} for the sentence-level bootstrap."""
    out = {}
    for s in seeds:
        for l in langs:
            v = per.get((s, arm, l))
            if v:
                for sid, b in zip(v["sids"], v["bert_list"]):
                    out.setdefault((l, sid), []).append(b)
    return out


def _lang_val(per, seed, arm, lang, control):
    """Value of `arm` on `lang`; an arm that is not run on a language inherits the control's value there."""
    v = per.get((seed, arm, lang))
    return v["bert"] if v else (per[(seed, control, lang)]["bert"] if (seed, control, lang) in per else NAN)


def summarize(root, cfg, seeds, reps=2000, control=CONTROL):
    seeds = [int(s) for s in seeds]
    comp = driver.completeness(root, cfg, seeds)
    per, rows = load(root, cfg, seeds)
    langs, weak = cfg["langs"], [l for l in cfg.get("weak_langs", []) if l in cfg["langs"]]
    ok_seeds = [s for s in seeds if comp[s]["status"] == "complete"]
    out = {"seeds_planned": seeds, "seeds_complete": ok_seeds,
           "incomplete_seeds": {str(s): comp[s] for s in seeds if comp[s]["status"] == "incomplete"},
           "not_started_seeds": [s for s in seeds if comp[s]["status"] == "not_started"],
           "control": control, "weak_langs": weak, "arms": {}, "per_language": {}, "decision": {}}
    arms = [control] + [a for a in cfg["arms"] if a != control]
    for arm in arms:
        cov = config.arm_langs(cfg, arm)
        wl = [l for l in weak if l in cov]
        arm_seeds = [s for s in ok_seeds]
        macro = {s: mean([_lang_val(per, s, arm, l, control) for l in langs]) for s in arm_seeds}
        weakm = {s: mean([_lang_val(per, s, arm, l, control) for l in wl]) for s in arm_seeds}
        entry = {"languages": cov, "macro13_per_seed": macro, "weak_per_seed": weakm,
                 "macro13_mean": mean(macro.values()), "macro13_sd": sd(macro.values()),
                 "weak_mean": mean(weakm.values()), "weak_sd": sd(weakm.values())}
        side = {}
        for c in SIDE:
            side[c] = mean([rows[(s, arm, l)].get(c, NAN) for s in arm_seeds for l in cov if (s, arm, l) in rows
                            and isinstance(rows[(s, arm, l)].get(c, NAN), (int, float))])
        entry["side"] = side
        if arm != control:
            dm = [macro[s] - out["arms"][control]["macro13_per_seed"][s] for s in arm_seeds]
            dw = [weakm[s] - out["arms"][control]["weak_per_seed"][s] for s in arm_seeds]
            m_est, m_lo, m_hi, n = seed_ci(dm)
            w_est, w_lo, w_hi, _ = seed_ci(dw)
            # secondary: sentence-level bootstrap on the languages the arm was run on
            try:
                bs = paired.bootstrap(paired.cluster_diffs(sentence_pool(per, arm, cov, arm_seeds),
                                                           sentence_pool(per, control, cov, arm_seeds)), reps=reps)
            except Exception:
                bs = (NAN, NAN, NAN, 0, 0)
            entry["vs_control"] = {
                "macro13": {"diff": m_est, "lo": m_lo, "hi": m_hi, "n_seeds": n, "beats": beats(m_lo)},
                "weak_mean": {"diff": w_est, "lo": w_lo, "hi": w_hi, "n_seeds": n, "beats": beats(w_lo)},
                "sentence_bootstrap_on_arm_languages": {"diff": bs[0], "lo": bs[1], "hi": bs[2], "n_sentences": bs[3],
                                                        "beats": paired.verdict(bs[1])},
                "survives": (beats(w_lo) if set(cov) != set(langs) else (beats(m_lo) and beats(w_lo)))}  # partial coverage dilutes macro13 by construction: judge on the weak mean only
            # per language
            for l in cov:
                dl = [_lang_val(per, s, arm, l, control) - _lang_val(per, s, control, l, control) for s in arm_seeds]
                e, lo, hi, nn = seed_ci(dl)
                out["per_language"].setdefault(l, {})[arm] = {"mean": mean([_lang_val(per, s, arm, l, control) for s in arm_seeds]),
                                                              "diff": e, "lo": lo, "hi": hi, "n_seeds": nn}
        else:
            for l in cov:
                out["per_language"].setdefault(l, {})[arm] = {"mean": mean([_lang_val(per, s, arm, l, control) for s in arm_seeds]),
                                                              "sd": sd([_lang_val(per, s, arm, l, control) for s in arm_seeds])}
        out["arms"][arm] = entry
    cands = {a: e for a, e in out["arms"].items() if a != control}
    surv = [a for a, e in cands.items() if e["vs_control"]["survives"]]
    if control not in out["arms"] or not ok_seeds:
        out["decision"] = {"status": "undetermined", "why": f"no complete seed with control {control}"}
    elif len(ok_seeds) < 2:
        out["decision"] = {"status": "undetermined", "why": "fewer than 2 complete seeds: no CI over seeds"}
    elif surv:
        best = max(surv, key=lambda a: cands[a]["vs_control"]["weak_mean"]["diff"])
        out["decision"] = {"status": "continue", "survivors": surv, "best": best,
                           "why": f"{best} beats {control} on macro13 and on the weak-language mean (95% CI over seeds excludes 0)"}
    else:
        out["decision"] = {"status": "kill", "survivors": [],
                           "why": f"no arm beats {control} on macro13 AND the weak-language mean by more than the paired CI over seeds: "
                                  f"park prompt work and write the best z3 config as the candidate"}
    if out["incomplete_seeds"]:
        out["decision"]["warning"] = f"INCOMPLETE seeds {sorted(out['incomplete_seeds'])}: excluded from every number above"
    return out


def to_markdown(s):
    f = lambda x, p=2: "-" if x != x else f"{x:.{p}f}"
    L = ["# C1c summary", ""]
    if s["incomplete_seeds"]:
        L += [f"**WARNING: INCOMPLETE SEEDS {sorted(s['incomplete_seeds'])}** (excluded from all numbers): " +
              "; ".join(f"seed {k}: missing {len(v['missing'])} of {v['n_expected']} cells ({', '.join(v['missing'][:6])}...)"
                        for k, v in s["incomplete_seeds"].items()), ""]
    if s["not_started_seeds"]:
        L += [f"Seeds not started (budget or earlier failure): {s['not_started_seeds']}", ""]
    L += [f"Seeds planned {s['seeds_planned']}, complete {s['seeds_complete']}. Control `{s['control']}`; weak languages "
          f"{s['weak_langs']}. Arms that are not run on a language inherit the control's value there (macro13). "
          "CI = paired t interval over seeds (df = seeds - 1, very wide with 3 seeds); each seed draws its own sentences, "
          "the arms of one seed share them.", "",
          "| arm | macro13 mean +- sd | weak mean +- sd | macro13 diff [CI] | weak diff [CI] | sentence-bootstrap diff [CI] (arm languages) | survives |",
          "|---|---|---|---|---|---|---|"]
    for a, e in s["arms"].items():
        v = e.get("vs_control")
        if v:
            L.append(f"| {a} | {f(e['macro13_mean'])} +- {f(e['macro13_sd'])} | {f(e['weak_mean'])} +- {f(e['weak_sd'])} | "
                     f"{f(v['macro13']['diff'])} [{f(v['macro13']['lo'])}, {f(v['macro13']['hi'])}] | "
                     f"{f(v['weak_mean']['diff'])} [{f(v['weak_mean']['lo'])}, {f(v['weak_mean']['hi'])}] | "
                     f"{f(v['sentence_bootstrap_on_arm_languages']['diff'])} [{f(v['sentence_bootstrap_on_arm_languages']['lo'])}, "
                     f"{f(v['sentence_bootstrap_on_arm_languages']['hi'])}] | {v['survives']} |")
        else:
            L.append(f"| {a} (control) | {f(e['macro13_mean'])} +- {f(e['macro13_sd'])} | {f(e['weak_mean'])} +- {f(e['weak_sd'])} | - | - | - | - |")
    arms = list(s["arms"])
    L += ["", "## Per language (mean gated BERTScore over complete seeds; difference to control with CI over seeds)", "",
          "| lang | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for l, d in s["per_language"].items():
        cells = []
        for a in arms:
            x = d.get(a)
            cells.append("-" if not x else (f"{f(x['mean'])}" if "diff" not in x else
                                            f"{f(x['mean'])} ({'+' if x['diff'] >= 0 else ''}{f(x['diff'])} [{f(x['lo'])}, {f(x['hi'])}])"))
        L.append(f"| {l} | " + " | ".join(cells) + " |")
    L += ["", "## Side metrics (mean over complete seeds and the arm's languages)", "",
          "| arm | " + " | ".join(SIDE) + " |", "|---|" + "---|" * len(SIDE)]
    for a, e in s["arms"].items():
        L.append(f"| {a} | " + " | ".join(f(e["side"][c], 3) for c in SIDE) + " |")
    d = s["decision"]
    L += ["", f"## Kill criterion: {d['status']}", "", d["why"] + (("  " + d["warning"]) if d.get("warning") else ""), ""]
    return "\n".join(L) + "\n"


def write(root, cfg, seeds, out, reps=2000):
    s = summarize(root, cfg, seeds, reps)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "c1c_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "c1c_summary.md").write_text(to_markdown(s), encoding="utf-8")
    return s
