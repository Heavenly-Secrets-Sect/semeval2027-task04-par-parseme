"""Idiom tagger: token classification (idiom / other) with a multilingual encoder (XLM-R-large, mDeBERTa-v3-base) on
the gold [[ ]] spans of all 13 languages jointly. One job = one (seed, fold): train on the other 4 folds (10% of
their idiom groups held out as an inner dev set for epoch choice and collapse detection), predict the held-out fold
(out-of-fold), write <root>/tagger/<name>/seed<S>/fold<F>.json. No weights are saved.
Seeding: python, numpy, torch and CUDA seeded before the head is built; full determinism flags are OFF (4x slower).

c2-r5 fix (mDeBERTa NaN in c2-r2 s12, also with "fp16": false): transformers 5.x from_pretrained defaults to
dtype="auto", i.e. the checkpoint's dtype (config.dtype, else the first floating tensor of the state dict).
microsoft/mdeberta-v3-base has no dtype in its config and a 1.33 GB pytorch_model.bin (278 M parameters: fp32 would
be 1.11 GB for the backbone alone, so most tensors are stored in fp16); the model was therefore trained with fp16
PARAMETERS, no autocast and no GradScaler, and AdamW in fp16 (eps 1e-8 rounds to 0) turns the weights NaN within a
few steps (smoke nonfinite_steps 2 of 3, every fold NaN from epoch 1). XLM-R-large ships fp32 safetensors, so it was
never affected. Every tagger is now loaded with dtype=torch.float32 explicitly (the "fp16" switch only controls
autocast + GradScaler, as intended), and a load check fails the job before training if any parameter is not fp32,
any weight other than the new classifier head is missing, or one forward pass gives non-finite logits / loss.
Exit codes: 0 ok; 3 smoke failed (non-finite step, NaN probability, no predictions); 12 collapsed twice (the fold is
written as fold<F>.failed.json, never assembled into spans); 13 non-finite training step or NaN probability in a
real fold; 14 load check failed."""
import json
import math
import os
import random
import time
from pathlib import Path

from .. import data
from ..c1.config import DEFAULTS
from . import folds, spans

BAN = DEFAULTS["ban"]


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cheap determinism only (no torch.use_deterministic_algorithms: ~4x slower in Task 10); atomics in the backward
    # still make GPU runs not bit-identical, so every session logs the sha256 of its spans (assemble.spans_hash)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def encode(tok, item, lang, max_len, with_labels=True):
    """Token ids, offsets and labels (1 = token overlaps the gold span, -100 = special) for one sentence."""
    raw = item["raw_text"]
    enc = tok(raw, return_offsets_mapping=True, truncation=True, max_length=max_len)
    offs = [tuple(o) for o in enc["offset_mapping"]]
    ex = {"input_ids": enc["input_ids"], "offsets": offs, "lang": lang, "sid": item["source_sent_id"], "raw": raw}
    if with_labels:
        mask = spans.gold_char_mask(item["text"], raw)
        ex["labels"] = [-100 if e <= s else int(any(mask[s:e])) for s, e in offs]
    return ex


def inner_split(train, frac, seed, fold):
    """Hold out `frac` of the idiom groups (per language) of the training folds as the inner dev set."""
    groups = {}
    for lang, it in train:
        groups.setdefault((lang, folds.group_key(it)), []).append((lang, it))
    keys = sorted(groups)
    random.Random(f"inner-{seed}-{fold}").shuffle(keys)
    n_dev = max(1, int(round(frac * len(keys))))
    dev_keys = set(keys[:n_dev])
    tr = [x for k in keys if k not in dev_keys for x in groups[k]]
    dv = [x for k in keys if k in dev_keys for x in groups[k]]
    return tr, dv


def batches(exs, bs, pad_id, shuffle_seed=None):
    import torch
    idx = list(range(len(exs)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        part = [exs[j] for j in idx[i:i + bs]]
        L = max(len(e["input_ids"]) for e in part)
        ids = torch.full((len(part), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(part), L), dtype=torch.long)
        lab = torch.full((len(part), L), -100, dtype=torch.long)
        for r, e in enumerate(part):
            n = len(e["input_ids"])
            ids[r, :n] = torch.tensor(e["input_ids"])
            att[r, :n] = 1
            if "labels" in e:
                lab[r, :n] = torch.tensor(e["labels"])
        yield part, ids, att, lab


def predict(model, exs, bs, pad_id, device, fp16):
    """{key: {"units", "probs", "chosen", "span", "forms", "chars"}} for each example."""
    import torch
    model.eval()
    out = {}
    with torch.no_grad():
        for part, ids, att, _ in batches(exs, bs, pad_id):
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device == "cuda"):
                logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float()
            probs = torch.softmax(logits, -1)[..., 1].cpu().tolist()
            for r, e in enumerate(part):
                n = len(e["input_ids"])
                tp = probs[r][:n]
                units = spans.token_units(e["raw"], e["offsets"]) if e["lang"] in spans.CJK else spans.word_units(e["raw"])
                up = spans.unit_probs(units, e["offsets"], tp)
                ch = spans.select(up)
                out[folds.key(e["lang"], e["sid"])] = {
                    "lang": e["lang"], "sid": e["sid"], "units": units, "probs": [round(p, 4) for p in up], "chosen": ch,
                    "span": spans.span_text(e["raw"], units, ch, e["lang"]),
                    "forms": spans.forms_of(e["raw"], units, ch, e["lang"], BAN)}
    return out


def dev_f1(pred, items_by_key):
    rows = []
    for k, p in pred.items():
        lang, it = items_by_key[k]
        mask = spans.gold_char_mask(it["text"], it["raw_text"])
        rows.append(spans.sentence_eval(it["raw_text"], mask, spans.chars_of(p["units"], p["chosen"]), lang))
    return spans.aggregate(rows)


class LoadCheckError(RuntimeError):
    pass


HEAD_PREFIXES = ("classifier.",)  # the only weights a token-classification load may initialise from scratch


def load_problems(loading_info, param_dtypes):
    """Problems of a tagger load (pure python, unit-tested): missing weights outside the new head, shape
    mismatches, conversion errors, parameters that are not fp32."""
    probs = []
    li = loading_info or {}
    miss = sorted(k for k in li.get("missing_keys", []) if not k.startswith(HEAD_PREFIXES))
    if miss:
        probs.append(f"weights missing from the checkpoint (randomly initialised): {miss[:8]}")
    if li.get("mismatched_keys"):
        probs.append(f"shape-mismatched weights: {sorted(map(str, li['mismatched_keys']))[:8]}")
    if li.get("error_msgs"):
        probs.append(f"load errors: {str(li['error_msgs'])[:300]}")
    if li.get("conversion_errors"):
        probs.append(f"conversion errors: {str(li['conversion_errors'])[:300]}")
    bad = {d: n for d, n in param_dtypes.items() if d != "torch.float32"}
    if bad:
        probs.append(f"parameters not fp32 after loading: {bad}")
    return probs


def load_model(tcfg, device, probe_batch=None, fp16=False):
    """fp32 load (explicit: transformers 5.x defaults to the checkpoint dtype) + load check + one finite forward pass
    on `probe_batch` (ids, att, lab) in eval mode under the training autocast setting. Raises LoadCheckError."""
    import torch
    from transformers import AutoModelForTokenClassification
    from ..hfload import kernel_kwargs
    kw = dict(num_labels=2, dtype=torch.float32, output_loading_info=True)
    if tcfg.get("revision"):  # FF: pinned Hub commit of the encoder
        kw["revision"] = tcfg["revision"]
    model, li = AutoModelForTokenClassification.from_pretrained(tcfg["hf"], **kw, **kernel_kwargs(tcfg))
    model = model.to(device)
    dt = {}
    for prm in model.parameters():
        dt[str(prm.dtype)] = dt.get(str(prm.dtype), 0) + prm.numel()
    li = {k: (sorted(map(str, v)) if isinstance(v, (set, list, tuple)) else v) for k, v in (li or {}).items()}
    info = {"param_dtypes": dt, "unexpected_keys": li.get("unexpected_keys", [])[:20],
            "missing_keys": li.get("missing_keys", [])}
    probs = load_problems(li, dt)
    if not probs and probe_batch is not None:
        ids, att, lab = probe_batch
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and device == "cuda"):
            out = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device))
        fin_logits = bool(torch.isfinite(out.logits.float()).all())
        fin_loss = bool(torch.isfinite(out.loss.float()))
        info["probe_loss"] = float(out.loss.float())
        if not (fin_logits and fin_loss):
            probs.append(f"forward pass not finite (logits finite {fin_logits}, loss {info['probe_loss']})")
        model.train()
    print(f"[tagger] load check {tcfg['hf']}: dtypes {dt}, missing {info['missing_keys']}, "
          f"unexpected {info['unexpected_keys'][:6]}, probe loss {info.get('probe_loss')}: "
          f"{'FAIL ' + '; '.join(probs) if probs else 'ok'}", flush=True)
    if probs:
        raise LoadCheckError("; ".join(probs))
    return model, info


def train_once(tcfg, seed, tr, dv, tok, device, lr, smoke=False, log=print):
    """Train one model; returns (model with the best inner-dev state, info)."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    seed_all(seed)  # before the head is built
    fp16 = bool(tcfg.get("fp16", True)) and device == "cuda"
    _, pids, patt, plab = next(batches(tr, tcfg.get("batch", 16), tok.pad_token_id))
    model, load_info = load_model(tcfg, device, (pids, patt, plab), fp16)  # eval-mode probe: consumes no RNG
    bs, epochs = tcfg.get("batch", 16), (1 if smoke else tcfg.get("epochs", 10))
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    pad = tok.pad_token_id
    dev_items = {folds.key(e["lang"], e["sid"]): (e["lang"], e["item"]) for e in dv}
    best, best_f1, best_ep, bad, hist, nonfinite, step_s = None, -1.0, -1, 0, [], 0, []
    for ep in range(epochs):
        model.train()
        t_ep, losses = time.time(), []
        for _, ids, att, lab in batches(tr, bs, pad, shuffle_seed=seed * 1000 + ep):
            t = time.time()
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                loss = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
            if not torch.isfinite(loss):  # fail fast (c2-r5): the job fails with exit 13 / smoke 3 anyway
                nonfinite += 1
                opt.zero_grad(set_to_none=True)
                log(f"[tagger] !!!!!! non-finite loss at epoch {ep} step {len(losses)}: stopping this training")
                break
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sch.step()
            losses.append(float(loss.detach()))
            step_s.append(time.time() - t)
            if smoke and len(losses) >= 30:
                break
        ev = dev_f1(predict(model, dv, 32, pad, device, fp16), dev_items) if dv else {"micro_f1": 0.0}
        fin = [x for x in losses if math.isfinite(x)]
        hist.append({"epoch": ep, "loss": sum(fin) / len(fin) if fin else float("nan"), "dev_f1": ev.get("micro_f1", 0.0),
                     "dev_hit": ev.get("hit"), "s": time.time() - t_ep})
        log(f"[tagger] seed {seed} epoch {ep} loss {hist[-1]['loss']:.4f} inner-dev F1 {hist[-1]['dev_f1']:.3f} "
            f"({hist[-1]['s']:.0f}s)")
        if nonfinite:
            break
        if ev.get("micro_f1", 0.0) > best_f1:
            best_f1, best_ep, bad = ev.get("micro_f1", 0.0), ep, 0
            best = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tcfg.get("patience", 3):
                break
    if best is not None:
        model.load_state_dict(best)
    info = {"lr": lr, "best_epoch": best_ep, "inner_dev_f1": best_f1, "history": hist, "nonfinite_steps": nonfinite,
            "s_per_step": sum(step_s) / len(step_s) if step_s else None, "n_train": len(tr), "n_dev": len(dv), "fp16": fp16,
            "n_steps": len(step_s), "load": load_info}
    return model, info


def nan_probs(pred):
    """Number of NaN unit probabilities in a predict() result."""
    return sum(1 for p in pred.values() for x in p["probs"] if x != x)


def fold_problems(info, pred, smoke):
    """Exit code and reason for a finished tagger job (pure python, unit-tested): non-finite training or NaN
    probabilities fail the job (smoke and real), a twice-collapsed real fold fails the arm."""
    n_nan = nan_probs(pred)
    if info.get("nonfinite_steps", 0) > 0 or n_nan or not pred:
        why = (f"non-finite training steps {info.get('nonfinite_steps', 0)}, NaN probabilities {n_nan}, "
               f"predictions {len(pred)}")
        return (3 if smoke else 13), why
    if not smoke and info.get("collapsed"):
        return 12, f"collapsed twice (inner-dev F1 {info.get('inner_dev_f1', 0):.3f} < collapse threshold)"
    return 0, ""


def run(scfg, tname, seed, fold, root, smoke=False):
    """One (tagger, seed, fold) job. Writes fold<F>.json (or smoke.json). Exit codes: 0 ok, 3 collapsed twice."""
    import torch
    from transformers import AutoTokenizer
    tcfg = scfg["taggers"][tname]
    root = Path(root)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = folds.all_items()
    fmap = folds.fold_map(items, scfg.get("n_folds", 5), scfg.get("fold_seed", 0))
    if smoke:  # FR + HE, 40 training sentences, 1 short epoch
        items = {l: items[l] for l in ("FR", "HE")}
    tok = AutoTokenizer.from_pretrained(tcfg["hf"], use_fast=True)
    if not tok.is_fast:
        raise SystemExit(f"{tcfg['hf']}: no fast tokenizer (offsets needed)")
    mlen = tcfg.get("max_len", 160)
    train, test = [], []
    for lang, its in items.items():
        for it in its:
            (test if fmap[lang][it["source_sent_id"]] == fold else train).append((lang, it))
    if smoke:  # 160 sentences (~144 after the inner dev split) = 9 optimizer steps at batch 16 (c2-r2: 3)
        train, test = train[:160], test[:10]
    tr_raw, dv_raw = inner_split(train, tcfg.get("inner_dev", 0.1), seed, fold)

    def enc(pairs):
        out = []
        for lang, it in pairs:
            e = encode(tok, it, lang, mlen)
            e["item"] = it
            out.append(e)
        return out

    tr, dv, te = enc(tr_raw), enc(dv_raw), enc(test)
    lr = float(tcfg.get("lr", 2e-5))
    # files stay keyed by the draw seed (pairing rule); s5 trains with seed + offset for the explicit noise rerun
    seed_draw, seed = seed, seed + int(tcfg.get("train_seed_offset", 0))
    try:
        model, info = train_once(tcfg, seed, tr, dv, tok, device, lr, smoke)
    except LoadCheckError as e:
        print(f"[tagger] !!!!!! LOAD CHECK FAILED {tname} ({tcfg['hf']}): {e}", flush=True)
        return 14
    retried = False
    if (not smoke and info["nonfinite_steps"] == 0
            and info["inner_dev_f1"] < tcfg.get("collapse_f1", 0.2)):  # collapsed (e.g. all-O): retry once, lr / 2
        print(f"[tagger] COLLAPSE seed {seed} fold {fold}: inner-dev F1 {info['inner_dev_f1']:.3f}; retrying with lr {lr / 2}",
              flush=True)
        del model
        torch.cuda.empty_cache()
        try:
            model, info2 = train_once(tcfg, seed, tr, dv, tok, device, lr / 2, smoke)
        except LoadCheckError as e:
            print(f"[tagger] !!!!!! LOAD CHECK FAILED {tname} ({tcfg['hf']}) on retry: {e}", flush=True)
            return 14
        info2["first_attempt"] = info
        info, retried = info2, True
    pred = predict(model, te, 32, tok.pad_token_id, device, info["fp16"])
    info.update(retried=retried, elapsed_s=time.time() - t0, hf=tcfg["hf"], seed=seed_draw, train_seed=seed, fold=fold,
                n_test=len(te),
                collapsed=info["inner_dev_f1"] < tcfg.get("collapse_f1", 0.2))
    rc, why = fold_problems(info, pred, smoke)
    info.update(failed=bool(rc), fail_reason=why)
    # a failed real fold is kept for diagnosis under another name, so assemble.tagger never builds spans from it
    name = "smoke.json" if smoke else (f"fold{fold}.json" if rc == 0 else f"fold{fold}.failed.json")
    f = root / "tagger" / tname / f"seed{seed_draw}" / name
    tmp = f.with_suffix(".json.tmp")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"meta": info, "pred": pred}, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)
    print(f"[tagger] {tname} seed {seed} fold {fold}: inner-dev F1 {info['inner_dev_f1']:.3f} best epoch {info['best_epoch']}"
          f" ({info['elapsed_s']:.0f}s, {info['s_per_step'] or 0:.3f}s/step){' RETRIED' if retried else ''}", flush=True)
    if rc:
        print(f"[tagger] !!!!!! {'SMOKE ' if smoke else ''}FAILED {tname} seed {seed} fold {fold} (exit {rc}): {why}",
              flush=True)
    return rc
