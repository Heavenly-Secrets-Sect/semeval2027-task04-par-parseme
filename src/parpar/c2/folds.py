"""Grouped K-fold assignment shared by EVERY trained component of C2 (idiom tagger and SFT): one fold per sentence,
grouped by idiom (lowercased gold span words) within language, so no idiom is seen in training and in its own
held-out fold. Deterministic from the data alone (fold_seed fixed, independent of the training seeds), so every
session recomputes the same folds."""
import random

from .. import data
from ..c1 import idiom
from ..c1.config import LANGS13


def group_key(item):
    k = idiom.idiom_key(item["text"])
    return k or f"__sid__{item['source_sent_id']}"


def assign(items, k=5, seed=0, lang=""):
    """{sid: fold} for one language. Groups are shuffled with a fixed seed, then placed largest first into the
    currently smallest fold (ties: lowest fold index)."""
    groups = {}
    for it in items:
        groups.setdefault(group_key(it), []).append(it["source_sent_id"])
    keys = sorted(groups)
    random.Random(f"folds-{seed}-{lang}").shuffle(keys)
    keys.sort(key=lambda g: -len(groups[g]))  # stable: shuffled order kept among equal sizes
    size, out = [0] * k, {}
    for g in keys:
        f = min(range(k), key=lambda i: (size[i], i))
        for sid in groups[g]:
            out[sid] = f
        size[f] += len(groups[g])
    return out


def all_items(langs=LANGS13):
    """{lang: usable train items} (1,601 sentences on disk for the 13 languages)."""
    return {l: data.usable(data.read_json(data.split_paths(l, "train")[0])) for l in langs}


def fold_map(items_by_lang, k=5, seed=0):
    """{lang: {sid: fold}}."""
    return {l: assign(its, k, seed, l) for l, its in items_by_lang.items()}


def key(lang, sid):
    return f"{lang}|{sid}"
