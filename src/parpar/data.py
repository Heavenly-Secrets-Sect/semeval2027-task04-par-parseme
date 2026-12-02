"""Loading task files, writing predictions, validating the output format."""
import json
import os
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("PARPAR_DATA", REPO / "data/task-repo/par-parseme"))
TRAIN_LANGS = "FR KA EL HE JA LV FA PL PT RO SL SV UK".split()  # PT folder = PT-BR
SCHEMA = DATA / "tools/test.system.schema.json"


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def split_paths(lang, split):
    """(gold, blind) paths for split 'train' (13 langs) or 'trial' (FR, EN)."""
    d = DATA / lang if split == "train" else DATA / "trial" / lang
    return d / ("train.json" if split == "train" else "test.json"), \
        d / ("train.blind.json" if split == "train" else "test.blind.json")


def sample(items, n, seed=42):
    """Deterministic subset of n items (all if n is None or too big)."""
    if not n or n >= len(items):
        return list(items)
    idx = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in idx]


def to_blind(gold):
    return [{"source_sent_id": g["source_sent_id"], "raw_text": g["raw_text"]} for g in gold]


def write_predictions(path, blind, texts):
    """Official format: list of {source_sent_id, prediction}, same order as blind."""
    assert len(blind) == len(texts)
    write_json(path, [{"source_sent_id": b["source_sent_id"], "prediction": t}
                      for b, t in zip(blind, texts)])


def validate_predictions(pred, blind=None):
    """Return a list of error strings (empty = valid). Checks the official JSON
    schema plus alignment with the blind file (same ids, same order, non-empty)."""
    errors = []
    if not isinstance(pred, list):
        return ["top level must be a list"]
    try:
        import jsonschema
        jsonschema.validate(pred, read_json(SCHEMA))
    except ImportError:
        errors.append("jsonschema not installed; schema check skipped")
    except jsonschema.ValidationError as e:
        return [f"schema: {e.message}"]
    ids = [p["source_sent_id"] for p in pred]
    if len(set(ids)) != len(ids):
        errors.append("duplicate source_sent_id")
    errors += [f"empty prediction: {p['source_sent_id']}" for p in pred if not p["prediction"].strip()]
    if blind is not None:
        want = [b["source_sent_id"] for b in blind]
        if ids != want:
            missing, extra = set(want) - set(ids), set(ids) - set(want)
            errors.append(f"ids differ from blind file: {len(missing)} missing, {len(extra)} extra"
                          + ("" if missing or extra else ", order differs"))
    return errors


def usable(gold):
    """Drop gold items with both references blank (official evaluate.py raises on them)."""
    return [g for g in gold if any(l.split(":", 1)[1].strip() for l in g["label"])]
