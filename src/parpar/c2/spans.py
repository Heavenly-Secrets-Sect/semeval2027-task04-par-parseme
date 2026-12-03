"""Idiom spans on the RAW sentence (what the blind file gives): gold character mask from the [[ ]] marks of the
tokenised `text` field, word units, span selection from tagger probabilities, ban forms, span metrics, and the
train-fold idiom lexicon. Pure python (no torch).

Units: whitespace words for every language except JA, where the units are the tagger's subword pieces (JA has no
spaces); JA metrics are computed on characters."""
import difflib
import re

from ..c1 import idiom

CJK = idiom.CJK


# ------------------------------------------------------------------ gold mask

def gold_char_mask(text, raw):
    """[bool per char of raw]: True for characters inside the gold [[ ]] span. `text` is tokenised (spaces around
    punctuation, FR/PT contractions split: "du" -> "de le"), so non-space characters are aligned with difflib."""
    chars, inside, i = [], False, 0
    while i < len(text):
        if text.startswith("[[", i):
            inside, i = True, i + 2
            continue
        if text.startswith("]]", i):
            inside, i = False, i + 2
            continue
        if not text[i].isspace():
            chars.append((text[i], inside))
        i += 1
    ridx = [j for j, ch in enumerate(raw) if not ch.isspace()]
    a = "".join(c for c, _ in chars)
    b = "".join(raw[j] for j in ridx)
    mask = [False] * len(raw)
    if a == b:
        for (c, ins), j in zip(chars, ridx):
            mask[j] = ins
        return mask
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for blk in sm.get_matching_blocks():
        for t in range(blk.size):
            if chars[blk.a + t][1]:
                mask[ridx[blk.b + t]] = True
    return mask


def word_units(raw):
    """[(start, end)] of whitespace-separated words."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", raw)]


def token_units(raw, offsets):
    """JA units: tokenizer offsets trimmed of whitespace, empty ones dropped, duplicates merged."""
    out = []
    for s, e in offsets:
        if e <= s:
            continue
        while s < e and raw[s].isspace():
            s += 1
        while e > s and raw[e - 1].isspace():
            e -= 1
        if e > s and (not out or (s, e) != out[-1]):
            out.append((s, e))
    return out


def units_from_mask(units, mask):
    return [i for i, (s, e) in enumerate(units) if any(mask[s:e])]


# ------------------------------------------------------------------ selection

def unit_probs(units, tok_offsets, tok_probs):
    """Probability of each unit = max over the tokens that overlap it (0 if truncated away)."""
    out = []
    for us, ue in units:
        ps = [p for (s, e), p in zip(tok_offsets, tok_probs) if e > s and s < ue and e > us]
        out.append(max(ps) if ps else 0.0)
    return out


def select(probs, thr=0.5):
    """Indices of units predicted as idiom: every unit above thr; if none, the single most probable unit (each
    sentence has exactly one idiom, so the tagger never returns an empty span)."""
    if not probs:
        return []
    chosen = [i for i, p in enumerate(probs) if p > thr]
    return chosen or [max(range(len(probs)), key=lambda i: (probs[i], -i))]


def span_text(raw, units, chosen, lang):
    """Chosen units in order; gaps become ' ... ' (discontinuous idioms), JA pieces are concatenated."""
    out, prev = "", None
    for i in sorted(chosen):
        s, e = units[i]
        if prev is None:
            out = raw[s:e]
        elif i == prev + 1:
            out += ("" if lang in CJK else " ") + raw[s:e]
        else:
            out += " ... " + raw[s:e]
        prev = i
    return out


def forms_of(raw, units, chosen, lang, ban_cfg):
    """Normalised content forms for the hard ban (same filter as the gold and LLM paths)."""
    return idiom.content_forms([raw[units[i][0]:units[i][1]] for i in sorted(chosen)], lang, ban_cfg)


def chars_of(units, chosen):
    s = set()
    for i in chosen:
        a, b = units[i]
        s.update(range(a, b))
    return s


# ------------------------------------------------------------------ metrics

def prf(pred, gold):
    """(precision, recall, f1, tp, n_pred, n_gold) of two sets."""
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, len(pred), len(gold)


def sentence_eval(raw, mask, pred_chars, lang):
    """Per-sentence span metrics. Non-JA: word level (a word is idiom if any of its characters is); JA: non-space
    characters. hit = any overlap with gold (the 'span-hit' of PAPER_PLAN fact 2)."""
    if lang in CJK:
        gold = {j for j, m in enumerate(mask) if m and not raw[j].isspace()}
        pred = {j for j in pred_chars if not raw[j].isspace()}
    else:
        units = word_units(raw)
        gold = set(units_from_mask(units, mask))
        pred = {i for i, (s, e) in enumerate(units) if any(j in pred_chars for j in range(s, e))}
    p, r, f, tp, npred, ngold = prf(pred, gold)
    return {"p": p, "r": r, "f1": f, "tp": tp, "n_pred": npred, "n_gold": ngold, "hit": tp > 0,
            "exact": pred == gold and bool(gold)}


def aggregate(rows):
    """Micro P/R/F1 over units plus mean hit / exact rates of a list of sentence_eval rows."""
    if not rows:
        return {"n": 0}
    tp, npred, ngold = (sum(r[k] for r in rows) for k in ("tp", "n_pred", "n_gold"))
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    return {"n": len(rows), "micro_p": p, "micro_r": r, "micro_f1": 2 * p * r / (p + r) if p + r else 0.0,
            "hit": sum(x["hit"] for x in rows) / len(rows), "exact": sum(x["exact"] for x in rows) / len(rows),
            "mean_f1": sum(x["f1"] for x in rows) / len(rows)}


def chars_from_forms(raw, forms, lang):
    """Characters of raw covered by an LLM/lexicon span given as normalised forms (to score every source with the
    same metric): non-JA words whose form (or stem) matches; JA substrings."""
    out = set()
    if not forms:
        return out
    if lang in CJK:
        low = raw.lower()
        for f in forms:
            for m in re.finditer(re.escape(f), low):
                out.update(range(m.start(), m.end()))
        return out
    for s, e in word_units(raw):
        if idiom.present(raw[s:e], forms, lang):
            out.update(range(s, e))
    return out


# ------------------------------------------------------------------ lexicon

def gold_entry(item, lang):
    """Lexicon entry of a training sentence: the normalised gold words (non-JA) or the gold character runs (JA)."""
    raw = item["raw_text"]
    mask = gold_char_mask(item["text"], raw)
    if lang in CJK:
        runs, cur = [], ""
        for ch, m in zip(raw, mask):
            if m and not ch.isspace():
                cur += ch
            elif cur:
                runs.append(cur.lower()); cur = ""
        if cur:
            runs.append(cur.lower())
        return tuple(runs)
    units = word_units(raw)
    return tuple(w for w in (idiom.norm(raw[s:e]) for s, e in (units[i] for i in units_from_mask(units, mask))) if w)


def build_lexicon(train_items, lang):
    """{entry: count} from training-fold sentences. Non-JA entries need >= 2 words (single words over-match)."""
    lex = {}
    for it in train_items:
        e = gold_entry(it, lang)
        if not e:
            continue
        if lang not in CJK and len(e) < 2:
            continue
        if lang in CJK and len("".join(e)) < 2:
            continue
        lex[e] = lex.get(e, 0) + 1
    return lex


def lexicon_match(raw, lex, lang):
    """Chosen unit indices (word units; JA: characters as a set) of the best matching lexicon entry, or None.
    Non-JA: every entry word occurs among the sentence words (surface form, case-insensitive). JA: every run occurs
    as a substring, in order. Best = most words, then most frequent, then lexicographic."""
    best = None
    if lang in CJK:
        low = raw.lower()
        for e, c in lex.items():
            pos, ok, chars = 0, True, set()
            for run in e:
                j = low.find(run, pos)
                if j < 0:
                    ok = False
                    break
                chars.update(range(j, j + len(run)))
                pos = j + len(run)
            if ok:
                cand = (len("".join(e)), c, e, chars)
                if best is None or cand[:2] > best[:2] or (cand[:2] == best[:2] and cand[2] < best[2]):
                    best = cand
        return None if best is None else best[3]
    units = word_units(raw)
    normed = [idiom.norm(raw[s:e]) for s, e in units]
    present = set(normed)
    for e, c in lex.items():
        if all(w in present for w in e):
            cand = (len(e), c, e)
            if best is None or cand[:2] > best[:2] or (cand[:2] == best[:2] and cand[2] < best[2]):
                best = cand
    if best is None:
        return None
    words = set(best[2])
    return [i for i, w in enumerate(normed) if w in words]
