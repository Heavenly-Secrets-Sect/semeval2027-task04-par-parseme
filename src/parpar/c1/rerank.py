"""Candidate reranking (pure functions): filters, then a weighted score with a diversity term."""
import re
from collections import Counter

from . import idiom


def novel_words(text, source, lang):
    """Words (characters for JA) of `text` that are absent from `source`."""
    if lang in idiom.CJK:
        return set(re.sub(r"\s+", "", text)) - set(re.sub(r"\s+", "", source))
    return set(idiom.words(text)) - set(idiom.words(source))


def degenerate(text, source):
    """Cheap garbage test: empty, no letters, replacement char, word loop, extreme length."""
    t = text.strip()
    letters = sum(ch.isalpha() for ch in t)
    if not t or letters < 0.4 * max(1, len(t.replace(" ", ""))) or "�" in t:
        return True
    w = t.split()
    if len(w) >= 8 and len(set(w)) / len(w) < 0.35:
        return True
    r = len(t) / max(1, len(source.strip()))
    return r > 3.5 or r < 0.3


def diversity_bonus(text, source, lang, used):
    nov = novel_words(text, source, lang)
    return (sum(1 for w in nov if used[w] == 0) / len(nov)) if nov else 0.0


def select(cands, source, lang, used, cfg, use_bt=True, use_div=True):
    """cands: dicts with text, sim, bt (or None), lang_ok, absent. Returns (index, info).
    Filters: language ok, not degenerate, not a copy, ALL idiom content forms absent, sim >= floor,
    bt >= floor. If nothing survives, fall back to the best score over everything (info["fallback"])."""
    rc = cfg["rerank"]
    rows = []
    for i, c in enumerate(cands):
        ok = (c["lang_ok"] and c["absent"] and not degenerate(c["text"], source)
              and c["text"].strip() != source.strip() and c["sim"] >= rc["sim_floor"]
              and (not use_bt or c.get("bt") is None or c["bt"] >= rc["bt_floor"]))
        score = rc["w_sim"] * c["sim"]
        if use_bt and c.get("bt") is not None:
            score += rc["w_bt"] * c["bt"]
        if use_div:
            score += rc["w_div"] * diversity_bonus(c["text"], source, lang, used)
        # a candidate with the idiom still present can never beat one without it, even in fallback
        rows.append((ok, c["absent"] and c["lang_ok"], score, -i, i))
    pool = [r for r in rows if r[0]] or [r for r in rows if r[1]] or rows
    best = max(pool)
    info = {"fallback": not best[0], "n_pass": sum(r[0] for r in rows), "score": best[2]}
    return best[4], info


def update_used(used, text, source, lang):
    used.update(novel_words(text, source, lang))


def new_used():
    return Counter()
