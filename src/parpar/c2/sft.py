"""QLoRA-SFT of an instruct model on the gold paraphrase pairs (both references as separate targets, blank ones
dropped), one job = one (seed, fold): train on the other folds of ALL 13 languages, then decode the sentences of
evaluation draw <seed> that fall in the held-out fold (out-of-fold), arms sft_zs (plain zero-shot prompt, as trained,
greedy, no ban) and sft_ban_tagger (same prompt + hard ban on the tagger span of that seed). Fold partials go to
<draw_dir>/<model>/<arm>/<lang>/fold<F>.json and are assembled by assemble.sft.

T4: 4-bit nf4 base with fp16 compute, LoRA weights in fp32, fp16 autocast + GradScaler, gradient checkpointing.
The adapter lives in scratch outside the result folder and is deleted after decoding."""
import json
import math
import os
import random
import time
from pathlib import Path

from .. import data
from ..c1 import common, config, gen, prompts
from ..c1.config import LANGS13, SFT_BAN, SFT_ZS
from . import assemble, folds, tagger as tagmod


def pairs(items_by_lang, fmap, fold, style="creative"):
    """[(lang, item, reference)] from the training folds: every non-blank reference is one example."""
    out = []
    for lang, its in items_by_lang.items():
        for it in its:
            if fmap[lang][it["source_sent_id"]] == fold:
                continue
            for lab in it["label"]:
                k, v = lab.split(":", 1)
                if v.strip():
                    out.append((lang, it, v.strip()))
    return out


def build_example(tok, lang, item, ref, max_len):
    """(input_ids, labels) with the loss on the assistant tokens only; None if longer than max_len."""
    conv = prompts.rewrite_conv(lang, item, [], "creative")
    prompt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(conv + [{"role": "assistant", "content": ref}], tokenize=False)
    if not full.startswith(prompt):  # template adds something before the answer: fall back to concatenation
        full = prompt + ref + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > max_len or len(f_ids) <= len(p_ids):
        return None
    return f_ids, [-100] * len(p_ids) + f_ids[len(p_ids):]


def load_model(spec, lcfg):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(spec["hf"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": torch.float16, "device_map": {"": 0}}
    if spec.get("quant") == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    from ..hfload import kernel_kwargs
    model = AutoModelForCausalLM.from_pretrained(spec["hf"], **kw, **kernel_kwargs(spec))
    model.config.use_cache = False
    # no prepare_model_for_kbit_training: it upcasts embeddings and lm_head to fp32 (+4.4 GB on a 7B, too much for a
    # 14.5 GB T4); Qwen2 RMSNorm already computes in fp32 and the forward runs under fp16 autocast
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lc = LoraConfig(r=lcfg.get("r", 16), lora_alpha=lcfg.get("alpha", 32), lora_dropout=lcfg.get("dropout", 0.05),
                    target_modules="all-linear", task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(model, lc)
    for p in model.parameters():  # LoRA weights in fp32 (fp16 master weights underflow with GradScaler)
        if p.requires_grad:
            p.data = p.data.float()
    return model, tok


def train(model, tok, exs, lcfg, seed, max_steps=None, log=print, pad_first_to=0):
    """Plain loop: AdamW, linear warmup/decay, fp16 autocast, GradScaler, grad clip 1.0. Returns info."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    mb, acc = lcfg.get("micro_batch", 4), lcfg.get("grad_accum", 4)
    epochs = lcfg.get("epochs", 1)
    order = []
    for ep in range(epochs):
        idx = list(range(len(exs)))
        random.Random(seed * 100 + ep).shuffle(idx)
        order += idx
    micro = [order[i:i + mb] for i in range(0, len(order), mb)]
    if max_steps:
        micro = micro[:max_steps * acc]
    n_opt = math.ceil(len(micro) / acc)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lcfg.get("lr", 2e-4)), weight_decay=0.0)
    sch = get_linear_schedule_with_warmup(opt, max(1, int(0.03 * n_opt)), n_opt)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    pad = tok.pad_token_id
    losses, nonfinite, t0, skipped = [], 0, time.time(), 0
    for i, mbi in enumerate(micro):
        part = [exs[j] for j in mbi]
        L = max(len(x[0]) for x in part)
        if i == 0 and pad_first_to:  # smoke: the first micro-batch at the REAL max length (memory, train mode)
            L = max(L, int(pad_first_to))
        ids = torch.full((len(part), L), pad, dtype=torch.long)
        lab = torch.full((len(part), L), -100, dtype=torch.long)
        att = torch.zeros((len(part), L), dtype=torch.long)
        for r, (a, b) in enumerate(part):  # right padding for training
            ids[r, :len(a)] = torch.tensor(a); lab[r, :len(b)] = torch.tensor(b); att[r, :len(a)] = 1
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss / acc
        if not torch.isfinite(loss):
            nonfinite += 1
        scaler.scale(loss).backward()
        losses.append(float(loss.detach()) * acc)
        if (i + 1) % acc == 0 or i == len(micro) - 1:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += scaler.get_scale() < before  # overflow: optimizer step skipped
            opt.zero_grad(set_to_none=True)
            sch.step()
        if (i + 1) % (acc * 20) == 0:
            fin = [x for x in losses[-acc * 20:] if math.isfinite(x)]
            el = time.time() - t0
            log(f"[sft] micro {i + 1}/{len(micro)} loss {sum(fin) / max(1, len(fin)):.4f} "
                f"{el / (i + 1):.2f}s/micro eta {(len(micro) - i - 1) * el / (i + 1) / 60:.1f} min")
    fin = [x for x in losses if math.isfinite(x)]
    tail = [x for x in losses[-50:] if math.isfinite(x)]
    return {"n_micro": len(micro), "n_opt_steps": n_opt, "s_per_micro": (time.time() - t0) / max(1, len(micro)),
            "loss_first": sum(fin[:20]) / max(1, len(fin[:20])) if fin else float("nan"),
            "loss_last": sum(tail) / len(tail) if tail else float("nan"), "nonfinite_micro": nonfinite,
            "skipped_opt_steps": int(skipped), "train_s": time.time() - t0}


def training_ok(info, lcfg, smoke):
    """(ok, reason). Finite loss everywhere that matters; a full run must end below `loss_ratio_max` x its start
    (c2-r1: 1.02 -> 0.30, i.e. 0.29) and below `loss_abs_max`; the smoke (2 steps) only needs finite losses."""
    if not math.isfinite(info["loss_last"]) or info["nonfinite_micro"] > max(5, 0.2 * info["n_micro"]):
        return False, f"non-finite loss ({info['nonfinite_micro']} micro-batches)"
    if smoke:
        return True, "smoke: finite"
    r, a = float(lcfg.get("loss_ratio_max", 0.7)), float(lcfg.get("loss_abs_max", 0.8))
    if not (info["loss_last"] <= r * info["loss_first"] and info["loss_last"] <= a):
        return False, f"loss {info['loss_first']:.3f} -> {info['loss_last']:.3f} (need <= {r} x start and <= {a})"
    return True, "ok"


def run(scfg, seed, fold, root, spec, smoke=False):
    """One (seed, fold) job. Exit codes: 0 ok, 11 non-finite training loss (smoke gate: the session switches to the
    fallback model)."""
    import torch
    lcfg = scfg["sft"]
    root = Path(root)
    t0 = time.time()
    tagmod.seed_all(seed)
    items = folds.all_items()
    fmap = folds.fold_map(items, scfg.get("n_folds", 5), scfg.get("fold_seed", 0))
    span_file0 = assemble.tagger_dir(root, lcfg.get("tagger", "xlmr"), seed) / "spans.json"
    if not smoke and SFT_BAN in lcfg.get("arms", [SFT_ZS, SFT_BAN]) and not span_file0.exists():
        print(f"[sft] !!!!!! FAILED: tagger spans missing ({span_file0}); {SFT_BAN} cannot be decoded", flush=True)
        return 10
    model, tok = load_model(spec, lcfg)
    load_s = time.time() - t0
    ex_items = pairs({"FR": items["FR"]} if smoke else items, fmap, fold)
    exs, dropped = [], 0
    for lang, it, ref in ex_items:
        e = build_example(tok, lang, it, ref, lcfg.get("max_len", 256))
        if e is None:
            dropped += 1
        else:
            exs.append(e)
    print(f"[sft] seed {seed} fold {fold}: {len(exs)} examples ({dropped} over max_len dropped), model load {load_s:.0f}s",
          flush=True)
    smoke_steps = int(lcfg.get("smoke_steps", 2))
    attempts = []
    for attempt in range(1 if smoke else 2):  # hardening rule 5: a run whose loss does not fall is retried once
        if attempt:
            del model
            torch.cuda.empty_cache()
            model, tok = load_model(spec, lcfg)
        info = train(model, tok, exs, lcfg, seed + 7 * attempt, max_steps=(smoke_steps if smoke else None),
                     pad_first_to=(lcfg.get("max_len", 256) if smoke else 0))
        info.update(n_examples=len(exs), dropped_long=dropped, load_s=load_s, hf=spec["hf"], seed=seed, fold=fold,
                    attempt=attempt, seed_offset=7 * attempt)
        print(f"[sft] trained: loss {info['loss_first']:.3f} -> {info['loss_last']:.3f}, {info['s_per_micro']:.2f}s/micro, "
              f"non-finite {info['nonfinite_micro']}, skipped steps {info['skipped_opt_steps']}", flush=True)
        info["training_ok"], info["training_check"] = training_ok(info, lcfg, smoke)
        attempts.append(dict(info))
        if info["training_ok"]:
            break
        print(f"[sft] !!!!!! training check failed ({info['training_check']}); "
              f"{'retrying with seed offset 7' if attempt == 0 and not smoke else 'FAILED_TRAINING'}", flush=True)
    info["attempts"] = attempts
    bad = not info["training_ok"]
    if bad:  # FAILED_TRAINING: nothing is decoded or written as a result (checker review of c2-r2)
        meta_f = root / "sft" / config.slug(spec["name"]) / f"seed{seed}" / ("smoke.json" if smoke else f"fold{fold}.json")
        meta_f.parent.mkdir(parents=True, exist_ok=True)
        meta_f.write_text(json.dumps({"train": info, "status": "FAILED_TRAINING"}, indent=1), encoding="utf-8")
        print(f"[sft] !!!!!! FAILED_TRAINING: {info['training_check']}", flush=True)
        return 11
    # ---- decode the held-out sentences of draw <seed> (out-of-fold) ----
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    chat = gen.Chat.wrap(model, tok, spec)
    slug = config.slug(spec["name"])
    draw_dir = root / "draws" / f"seed{seed}"
    span_file = assemble.tagger_dir(root, lcfg.get("tagger", "xlmr"), seed) / "spans.json"
    from .jobs import gen_budget
    cfg = config.merge(config.DEFAULTS, {"seed": seed, "n_per_lang": scfg.get("n_per_lang", 25), "gen_batch": 8,
                                         **gen_budget(lcfg), "models": [spec],
                                         "span_files": {SFT_BAN: str(span_file)} if span_file.exists() else {}})
    arms = list(lcfg.get("arms", [SFT_ZS, SFT_BAN]))
    if smoke:  # the gate exercises the span-file code path with gold spans (the tagger may not have run yet)
        gf = root / "smoke" / "sft_gold_spans.json"
        assemble.gold_spans_file(gf, {"FR": items["FR"]})
        cfg["span_files"] = {SFT_BAN: str(gf)}
    langs = ["FR"] if smoke else LANGS13
    dec = {}
    for lang in langs:
        its, pool = common.sample_items(cfg, lang)
        sub = its[:3] if smoke else [it for it in its if fmap[lang][it["source_sent_id"]] == fold]
        for arm in arms:
            t = time.time()
            preds, per = gen.run_simple(chat, cfg, arm, lang, sub, pool, {}) if sub else ([], [])
            out = {"sids": [it["source_sent_id"] for it in sub], "preds": preds, "per": per, "elapsed_s": time.time() - t,
                   "fold": fold, "seed": seed, "train": info}
            if smoke:
                dec[f"{arm}/{lang}"] = out
                continue
            f = assemble.sft_fold_path(draw_dir, slug, arm, lang, fold)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f.name + ".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, f)
    info["elapsed_s"] = time.time() - t0
    meta_f = root / "sft" / slug / f"seed{seed}" / ("smoke.json" if smoke else f"fold{fold}.json")
    meta_f.parent.mkdir(parents=True, exist_ok=True)
    meta_f.write_text(json.dumps({"train": info, "arms": arms, "smoke_outputs": dec}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    del chat, model
    torch.cuda.empty_cache()
    if bad:
        print(f"[sft] !!!!!! FAILED_TRAINING: {info['training_check']}", flush=True)
        return 11
    if smoke and not all(o["preds"] and all(p.strip() for p in o["preds"]) for o in dec.values()):
        print("[sft] SMOKE FAILED: empty decoded outputs", flush=True)
        return 12
    if smoke:  # the REAL scorer and validator on the smoke outputs (c2-r1: SFT sessions met the scorer after 2.8 h)
        probs = smoke_score(root, slug, items, dec)
        if probs:
            print("[sft] SMOKE FAILED: " + "; ".join(probs), flush=True)
            return 12
    return 0


def smoke_score(root, slug, items, dec):
    """BERTScore (official evaluate.py) + validator + truncation check on the smoke outputs of every arm (FR)."""
    import tempfile
    from .. import metrics
    from .jobs import MAX_SMOKE_TRUNC, validator_problems
    probs, res = [], {}
    by = {it["source_sent_id"]: it for it in items["FR"]}
    tmp = Path(tempfile.mkdtemp(prefix="c2_sft_smoke_"))
    for key, o in dec.items():
        its = [by[s] for s in o["sids"]]
        gp, pp = tmp / "gold.json", tmp / "pred.json"
        data.write_json(gp, its)
        data.write_predictions(pp, data.to_blind(its), o["preds"])
        probs += [f"{key}: {p}" for p in validator_problems(pp, its)]
        r = metrics.evaluate(gp, pp, False, per_sentence=True)
        res[key] = r["bertscore"]
        if not math.isfinite(r["bertscore"]):
            probs.append(f"{key}: non-finite BERTScore")
        fl = [p.get("truncated") for p in o["per"] if p.get("truncated") is not None]
        if fl and sum(fl) / len(fl) > MAX_SMOKE_TRUNC:
            probs.append(f"{key}: {sum(fl)}/{len(fl)} outputs truncated")
    f = Path(root) / "smoke" / f"sft_{slug}_score.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"bertscore": res, "problems": probs}, indent=1), encoding="utf-8")
    print(f"[sft] smoke BERTScore {res}", flush=True)
    return probs
