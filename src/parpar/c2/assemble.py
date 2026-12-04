"""Pure-python assembly steps the session driver runs after jobs: out-of-fold tagger spans (+ the train-fold lexicon
variant) and their span metrics, and the fold-wise SFT predictions into the usual <arm>/<lang>/test.system.json."""
import json
import os
from pathlib import Path

from .. import data
from ..c1 import common, config, idiom
from ..c1.config import DEFAULTS, LANGS13
from . import folds, spans

BAN = DEFAULTS["ban"]


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def draw_sids(scfg, draws=None):
    """{lang: set of sids} drawn in the evaluation samples (seeds = draws, n_per_lang each)."""
    out = {}
    for lang in LANGS13:
        pool = data.usable(data.read_json(data.split_paths(lang, "train")[0]))
        s = set()
        for d in (draws or scfg["draws"]):
            s |= {it["source_sent_id"] for it in data.sample(pool, scfg.get("n_per_lang", 25), d)}
        out[lang] = s
    return out


def tagger_dir(root, tname, seed):
    return Path(root) / "tagger" / tname / f"seed{seed}"


def tagger_ready(root, tname, seed):
    return (tagger_dir(root, tname, seed) / "spans.json").exists()


def tagger(root, scfg, tname, seed, items=None):
    """If all fold files exist: write spans.json (tagger), spans_lex.json (lexicon first, tagger otherwise) and
    span_eval.json. Returns True when written (or already there)."""
    d = tagger_dir(root, tname, seed)
    k = scfg.get("n_folds", 5)
    if (d / "spans.json").exists():
        return True
    if not all((d / f"fold{f}.json").exists() for f in range(k)):
        return False
    items = items or folds.all_items()
    pred, metas = {}, []
    for f in range(k):
        x = json.loads((d / f"fold{f}.json").read_text(encoding="utf-8"))
        pred.update(x["pred"])
        metas.append(x["meta"])
    out_t, out_l, rows = {}, {}, {"tagger": {}, "lex_tagger": {}}
    drawn = draw_sids(scfg)
    lex_cov = {}
    for lang, its in items.items():
        # ORACLE lexicon = gold idioms of every OTHER train sentence (leave-one-sentence-out). Folds are grouped by idiom,
        # so every hit is another gold annotation of the same idiom from the held-out fold: an upper bound for "seen
        # idiom" lookup (arm oracle_lex_tagger), never a system. A train-FOLD lexicon never fires (0/95 FR).
        full = spans.build_lexicon(its, lang)
        for it in its:
            sid, raw = it["source_sent_id"], it["raw_text"]
            key = folds.key(lang, sid)
            p = pred.get(key)
            if p is None:
                continue
            units = [tuple(u) for u in p["units"]]
            t_chars = spans.chars_of(units, p["chosen"])
            out_t[key] = {"span": p["span"], "forms": p["forms"], "source": "tagger"}
            loo = dict(full)
            own = spans.gold_entry(it, lang)
            if own in loo:
                loo[own] -= 1
                if loo[own] <= 0:
                    del loo[own]
            m = spans.lexicon_match(raw, loo, lang)
            if m is None:
                out_l[key], l_chars = dict(out_t[key]), t_chars
            elif lang in spans.CJK:
                l_chars = set(m)
                runs = _runs(raw, l_chars)
                out_l[key] = {"span": " ... ".join(runs), "forms": idiom.content_forms(runs, lang, BAN), "source": "lex"}
            else:
                wu = spans.word_units(raw)
                out_l[key] = {"span": spans.span_text(raw, wu, m, lang), "forms": spans.forms_of(raw, wu, m, lang, BAN),
                              "source": "lex"}
                l_chars = spans.chars_of(wu, m)
            lex_cov.setdefault(lang, []).append(m is not None)
            mask = spans.gold_char_mask(it["text"], raw)
            for name, ch in (("tagger", t_chars), ("lex_tagger", l_chars)):
                r = spans.sentence_eval(raw, mask, ch, lang)
                r["drawn"] = sid in drawn[lang]
                rows[name].setdefault(lang, []).append(r)
    _write(d / "spans_lex.json", out_l)
    ev = {"tagger": tname, "seed": seed, "folds": metas and [{k2: m.get(k2) for k2 in
                                                               ("fold", "best_epoch", "inner_dev_f1", "retried", "collapsed",
                                                                "elapsed_s", "s_per_step", "lr")} for m in metas],
          "collapsed_folds": [m.get("fold") for m in metas if m.get("collapsed")], "sources": {}}
    for name, by_lang in rows.items():
        src = {"all": {}, "draws": {}}
        for lang, rs in by_lang.items():
            src["all"][lang] = spans.aggregate(rs)
            src["draws"][lang] = spans.aggregate([r for r in rs if r["drawn"]])
        for part in ("all", "draws"):
            ls = [v for v in src[part].values() if v.get("n")]
            src[part]["MACRO"] = {m: sum(v[m] for v in ls) / len(ls) for m in ("micro_f1", "hit", "exact", "mean_f1")} if ls else {}
        ev["sources"][name] = src
    ev["lexicon_coverage"] = {l: sum(v) / len(v) for l, v in lex_cov.items()}
    ev["spans_sha256"] = spans_hash(out_t)
    ev["train_seed"] = metas[0].get("train_seed", seed) if metas else seed
    _write(d / "span_eval.json", ev)
    (d / "spans.sha256").write_text(ev["spans_sha256"] + "\n", encoding="utf-8")
    _write(d / "spans.json", out_t)  # last: its existence means 'ready'
    print(f"[assemble] {tname} seed {seed} (train seed {ev['train_seed']}) spans.json sha256 {ev['spans_sha256']}", flush=True)
    return True


def spans_hash(spans_by_key):
    """sha256 of the canonical (sorted) span/forms content: identical across sessions iff the spans are identical."""
    import hashlib
    canon = json.dumps({k: [v["span"], v["forms"]] for k, v in sorted(spans_by_key.items())}, ensure_ascii=False,
                       sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _runs(raw, chars):
    runs, cur = [], ""
    for j, ch in enumerate(raw):
        if j in chars and not ch.isspace():
            cur += ch
        elif cur:
            runs.append(cur.lower()); cur = ""
    if cur:
        runs.append(cur.lower())
    return runs


def gold_spans_file(path, items_by_lang):
    """Span file built from the gold marks (smoke gates only: exercises the span-file code path)."""
    out = {}
    for lang, its in items_by_lang.items():
        for it in its:
            toks = idiom.gold_span_tokens(it["text"])
            out[folds.key(lang, it["source_sent_id"])] = {"span": idiom.gold_span_text(it["text"], lang),
                                                          "forms": idiom.content_forms(toks, lang, BAN), "source": "gold"}
    _write(path, out)
    return path


def load_spans(path):
    """{lang|sid: {"span", "forms", "source"}} (cached by the caller)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ SFT folds

def sft_fold_path(draw_dir, model_slug, arm, lang, fold):
    return Path(draw_dir) / model_slug / arm / lang / f"fold{fold}.json"


def sft(draw_dir, scfg, model_slug, arms, draw, items=None):
    """Assemble <arm>/<lang>/test.system.json from the fold partials once all folds exist. Returns the number of
    (arm, lang) cells written now."""
    k = scfg.get("n_folds", 5)
    n = 0
    cfg = {"split": "train", "n_per_lang": scfg.get("n_per_lang", 25), "seed": draw}
    for arm in arms:
        for lang in LANGS13:
            d = Path(draw_dir) / model_slug / arm / lang
            if common.done(d):
                continue
            fs = [sft_fold_path(draw_dir, model_slug, arm, lang, f) for f in range(k)]
            if not all(f.exists() for f in fs):
                continue
            its, _ = common.sample_items(cfg, lang)
            by_sid, per, el = {}, [], 0.0
            for f in fs:
                x = json.loads(f.read_text(encoding="utf-8"))
                if not (x.get("train") or {}).get("training_ok", False):
                    raise SystemExit(f"sft assemble {arm}/{lang}: {f.name} has no passed training check "
                                     f"(FAILED_TRAINING or pre-c2-r2 fold); cell not assembled")
                by_sid.update(dict(zip(x["sids"], x["preds"])))
                per += x.get("per", [])
                el += x.get("elapsed_s", 0.0)
            missing = [it["source_sent_id"] for it in its if it["source_sent_id"] not in by_sid]
            if missing:
                raise SystemExit(f"sft assemble {arm}/{lang}: {len(missing)} drawn sentences missing from the folds")
            order = {it["source_sent_id"]: i for i, it in enumerate(its)}
            per.sort(key=lambda p: order.get(p.get("sid"), 1e9))
            common.write_arm(d, its, [by_sid[it["source_sent_id"]] for it in its],
                             {"model": model_slug, "arm": arm, "lang": lang, "n": len(its), "elapsed_s": el,
                              "per_sentence": per, "assembled_from_folds": k})
            n += 1
    return n
