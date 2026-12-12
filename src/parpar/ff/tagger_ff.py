"""FF tagger: the c2 XLM-R-large idiom tagger recipe (tagger.train_once: 10 epochs max, lr 2e-5, batch 16, max_len 160,
fp16 autocast, patience 3, 10% of the idiom groups held out as the inner dev set for the epoch choice and the collapse
check, one retry at lr/2 if collapsed) fitted ONCE on all labelled data (13 train languages + the organizers' labelled
trial sentences), seed 42 (D6). Saved as fp16 safetensors + tokenizer (about 1.1 GB) for the private HF repo.

At test time the saved tagger is loaded in fp32 (strict: no missing / unexpected / mismatched weight, every
parameter fp32 after loading, finite probe) and predicts the spans with the same predict() as c2."""
import json
import os
import shutil
import time
from pathlib import Path

from .. import data
from ..c1.config import DEFAULTS
from ..c2 import folds, spans, tagger
from . import inputs

BAN = DEFAULTS["ban"]
INFO = "ff_tagger.json"


def _enc(tok, pairs, mlen, labels=True):
    out = []
    for lang, it in pairs:
        e = tagger.encode(tok, it, lang, mlen, with_labels=labels)
        e["item"] = it
        out.append(e)
    return out


def fit(scfg, out_dir, smoke=False, log=print):
    """Train on all labelled data (smoke: the 160 longest sentences, one short epoch). Returns (model, tok, info, rc)."""
    import torch
    from transformers import AutoTokenizer
    tcfg = dict(scfg["taggers"]["xlmr"])
    seed = int(scfg.get("tagger_seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rev = {"revision": tcfg["revision"]} if tcfg.get("revision") else {}
    tok = AutoTokenizer.from_pretrained(tcfg["hf"], use_fast=True, **rev)
    if not tok.is_fast:
        raise SystemExit(f"{tcfg['hf']}: no fast tokenizer (offsets needed)")
    mlen = tcfg.get("max_len", 160)
    pairs = inputs.labelled_items(scfg.get("train_langs") or inputs.LANGS13, scfg.get("trial_langs", ["EN", "FR"]))
    digest = inputs.labelled_digest(pairs)
    if smoke:  # LONGEST inputs at the real max length and batch (train mode), 160 sentences = 9 optimizer steps
        pairs = sorted(pairs, key=lambda p: -len(tok(p[1]["raw_text"])["input_ids"]))[:160]
    tr_raw, dv_raw = tagger.inner_split(pairs, tcfg.get("inner_dev", 0.1), seed, "all")
    tr, dv = _enc(tok, tr_raw, mlen), _enc(tok, dv_raw, mlen)
    lr = float(tcfg.get("lr", 2e-5))
    t0 = time.time()
    try:
        model, info = tagger.train_once(tcfg, seed, tr, dv, tok, device, lr, smoke, log=log)
    except tagger.LoadCheckError as e:
        log(f"[ff-tagger] !!!!!! LOAD CHECK FAILED: {e}")
        return None, tok, {"failed": True, "fail_reason": str(e)}, 14
    retried = False
    if not smoke and info["nonfinite_steps"] == 0 and info["inner_dev_f1"] < tcfg.get("collapse_f1", 0.2):
        log(f"[ff-tagger] COLLAPSE: inner-dev F1 {info['inner_dev_f1']:.3f}; retrying with lr {lr / 2}")
        del model
        torch.cuda.empty_cache()
        model, info2 = tagger.train_once(tcfg, seed, tr, dv, tok, device, lr / 2, smoke, log=log)
        info2["first_attempt"] = info
        info, retried = info2, True
    probe = tagger.predict(model, dv[:64] or tr[:64], 32, tok.pad_token_id, device, info["fp16"])
    info.update(retried=retried, elapsed_s=time.time() - t0, hf=tcfg["hf"], revision=tcfg.get("revision"), seed=seed,
                collapsed=info["inner_dev_f1"] < tcfg.get("collapse_f1", 0.2), n_labelled=len(pairs),
                labelled_sha256=digest, per_lang={l: sum(1 for x, _ in pairs if x == l) for l in sorted({x for x, _ in pairs})},
                smoke=smoke)
    rc, why = tagger.fold_problems(info, probe, smoke)
    info.update(failed=bool(rc), fail_reason=why)
    log(f"[ff-tagger] {'SMOKE ' if smoke else ''}fit: {len(tr)} train / {len(dv)} inner dev, inner-dev F1 "
        f"{info['inner_dev_f1']:.3f} best epoch {info['best_epoch']} ({info['elapsed_s']:.0f}s)"
        f"{' RETRIED' if retried else ''}{' FAILED (' + why + ')' if rc else ''}")
    return model, tok, info, rc


def save(model, tok, info, dest):
    """fp16 safetensors + tokenizer + ff_tagger.json into dest (emptied first)."""
    import torch
    dest = Path(dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    model.to(torch.float16).save_pretrained(str(dest))  # safetensors is the default in transformers 4.x and 5.x
    tok.save_pretrained(str(dest))
    (dest / INFO).write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    model.to(torch.float32)
    return dest


def load(folder, device):
    """Strict fp32 load of a saved FF tagger. Returns (model, tok, info). Raises tagger.LoadCheckError."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from ..hfload import kernel_kwargs
    folder = str(folder)
    tok = AutoTokenizer.from_pretrained(folder, use_fast=True)
    model, li = AutoModelForTokenClassification.from_pretrained(folder, dtype=torch.float32, output_loading_info=True,
                                                                **kernel_kwargs())
    model = model.to(device).eval()
    li = {k: (sorted(map(str, v)) if isinstance(v, (set, list, tuple)) else v) for k, v in (li or {}).items()}
    dt = {}
    for prm in model.parameters():
        dt[str(prm.dtype)] = dt.get(str(prm.dtype), 0) + prm.numel()
    probs = tagger.load_problems(li, dt)
    if li.get("missing_keys"):  # a fine-tuned checkpoint must hold every weight, the head included
        probs.append(f"missing weights: {li['missing_keys'][:8]}")
    if li.get("unexpected_keys"):
        probs.append(f"unexpected weights: {li['unexpected_keys'][:8]}")
    if model.config.num_labels != 2:
        probs.append(f"num_labels {model.config.num_labels} != 2")
    enc = tok(["Probe sentence one.", "Une phrase de test."], return_tensors="pt", padding=True)
    with torch.no_grad():
        lg = model(**{k: v.to(device) for k, v in enc.items()}).logits.float()
    if not bool(torch.isfinite(lg).all()):
        probs.append("probe logits not finite")
    if probs:
        raise tagger.LoadCheckError("; ".join(probs))
    info_f = Path(folder) / INFO
    info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {}
    return model, tok, info


def predict_spans(model, tok, staged_inputs, tcfg, device, fp16=True):
    """{lang|sid: {span, forms, source, units, probs, chosen}} for every sentence of a staged input dir."""
    exs = []
    for folder, (lang, items) in staged_inputs.items():
        for it in items:
            exs.append(tagger.encode(tok, it, lang, tcfg.get("max_len", 160), with_labels=False))
    pred = tagger.predict(model, exs, 32, tok.pad_token_id, device, fp16)
    return {k: {"span": v["span"], "forms": v["forms"], "source": "tagger", "units": v["units"], "probs": v["probs"],
                "chosen": v["chosen"]} for k, v in pred.items()}


def agreement(a, b):
    """fp32-in-memory vs reloaded-fp16 check: share of the common keys whose chosen units are identical, and the
    largest absolute difference of a unit probability (the gate's barely trained model sits near 0.5, where a tiny
    numeric change flips a unit, so the gate judges max_prob_diff; the rehearsal judges the identical-span rate)."""
    keys = sorted(set(a) & set(b))
    same = sum(1 for k in keys if a[k]["chosen"] == b[k]["chosen"])
    diffs = [abs(x - y) for k in keys if "probs" in a[k] and "probs" in b[k] and len(a[k]["probs"]) == len(b[k]["probs"])
             for x, y in zip(a[k]["probs"], b[k]["probs"])]
    return {"n_common": len(keys), "n_a": len(a), "n_b": len(b), "identical": same,
            "rate": same / len(keys) if keys else 0.0, "max_prob_diff": max(diffs) if diffs else None}


def span_stats(sp, staged_inputs):
    """Per folder: sentences, spans with no ban form (span_missing), mean chosen units."""
    out = {}
    for folder, (lang, items) in staged_inputs.items():
        rows = [sp.get(folds.key(lang, it["source_sent_id"])) for it in items]
        out[folder] = {"n": len(items), "no_span": sum(1 for r in rows if not r),
                       "no_forms": sum(1 for r in rows if r and not r["forms"]),
                       "mean_units": sum(len(r["chosen"]) for r in rows if r) / max(1, sum(1 for r in rows if r))}
    return out


def write_spans(path, sp):
    """Span file in the c2 format read by gen.span_for ({lang|sid: {span, forms, source}}) + the full file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: {"span": v["span"], "forms": v["forms"], "source": v["source"]} for k, v in sp.items()}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    (path.with_name(path.stem + "_full.json")).write_text(json.dumps(sp, ensure_ascii=False), encoding="utf-8")
    return path
