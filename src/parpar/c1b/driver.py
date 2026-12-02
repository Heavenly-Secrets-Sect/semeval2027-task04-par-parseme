"""Helpers the Kaggle shell script calls: candidate generators, per-seed overrides, smoke-gate check."""
import csv
import json
from pathlib import Path

from .. import data
from ..c1 import config


def candidates(cfg):
    """Generator candidates in order of preference (primary first, then fallbacks)."""
    return cfg.get("generator_candidates") or cfg["models"]


def override(cfg, idx, seed, shard_by="lang", extra=None):
    """JSON for `--set`: the idx-th candidate as the only generator, the seed, language sharding."""
    ov = {"seed": int(seed), "shard_by": shard_by, "models": [candidates(cfg)[idx]]}
    if extra:
        ov.update(extra)
    return ov


def smoke_check(cfg, out):
    """Problems (empty list = gate passed) in a finished smoke run: every arm scored, per-sentence scores,
    judge scores and flags written, valid prediction files."""
    out = Path(out)
    problems = []
    f = out / "metrics.csv"
    if not f.exists():
        return ["metrics.csv missing"]
    with open(f, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    macro = {(r["model"], r["arm"]): r for r in rows if r["lang"] == "MACRO"}
    if not macro:
        return ["no MACRO rows"]
    for model in {m for m, _ in macro}:
        for arm in cfg["arms"]:
            r = macro.get((model, arm))
            if r is None:
                problems.append(f"{model}/{arm}: no scored rows")
                continue
            try:
                if not (0 <= float(r["gated_bertscore"]) <= 100):
                    problems.append(f"{model}/{arm}: gated_bertscore out of range")
            except ValueError:
                problems.append(f"{model}/{arm}: gated_bertscore not a number")
            bad = lambda v: v in (None, "", "nan")
            if bad(r.get("judge_manual")):
                problems.append(f"{model}/{arm}: no judge manual score")
            if cfg.get("judge_flags") and bad(r.get("judge_wrong_lang")):
                problems.append(f"{model}/{arm}: no judge wrong-language/MWE flags")
    for p in out.glob("*/*/*/test.system.json"):
        errs = data.validate_predictions(data.read_json(p))
        if errs:
            problems.append(f"{p}: {errs[:2]}")
        ps = p.parent / "persent.json"
        if not ps.exists() or "bert" not in data.read_json(ps):
            problems.append(f"{p.parent}: persent.json without per-sentence bert")
    return problems
