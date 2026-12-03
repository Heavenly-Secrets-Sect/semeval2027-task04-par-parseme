"""Shared helpers: paths, deterministic samples, gating check, timing."""
import json
import os
import time
import urllib.request
from pathlib import Path

from .. import data
from . import config


def sample_items(cfg, lang):
    """(eval items, full usable pool) for a language; same sample for every model and arm."""
    gold_path, _ = data.split_paths(lang, cfg["split"])
    pool = data.usable(data.read_json(gold_path))
    return data.sample(pool, cfg["n_per_lang"], cfg["seed"]), pool


def arm_dir(out, model, arm, lang):
    return Path(out) / config.slug(model["name"]) / arm / lang


def done(d):
    return (d / "test.system.json").exists() and (d / "meta.json").exists()


def write_arm(d, items, preds, meta):
    blind = data.to_blind(items)
    data.write_predictions(d / "test.system.json", blind, preds)
    errors = data.validate_predictions(data.read_json(d / "test.system.json"), blind)
    if errors:
        raise SystemExit(f"{d}: invalid output: {errors}")
    data.write_json(d / "meta.json", meta)


def gating(models):
    """HF gating per model id via the public API (the Kaggle session has no HF token)."""
    res = {}
    for m in models:
        info = {"hf": m["hf"], "gated": None, "license": None}
        try:
            with urllib.request.urlopen(f"https://huggingface.co/api/models/{m['hf']}", timeout=20) as r:
                d = json.load(r)
            info["gated"] = d.get("gated") or False
            info["license"] = next((t[8:] for t in d.get("tags", []) if t.startswith("license:")), None)
        except Exception as e:
            info["error"] = f"{type(e).__name__}: {e}"
        res[m["name"]] = info
    return res


def has_token():
    return bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))


def cached(hf):
    """True if the model's config is in the local Hugging Face cache (C2: gated models are downloaded once by the
    session driver with the token, then loaded without it)."""
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(hf, "config.json"), str)
    except Exception:
        return False


def past_deadline(env):
    """True if the epoch-seconds deadline in os.environ[env] has passed (unset or invalid: never)."""
    try:
        return time.time() > float(os.environ[env])
    except (KeyError, ValueError):
        return False


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
