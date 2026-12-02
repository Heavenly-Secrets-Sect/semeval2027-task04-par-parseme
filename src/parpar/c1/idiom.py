"""Idiom span handling: gold span from [[ ]], LLM-extracted span, surface forms, presence check."""
import json
import re
import unicodedata

import regex

CJK = {"JA"}  # no whitespace word boundaries; match by substring
ARMS_WITH_SPAN = ("a3_ban", "a4_rerank")


def norm(tok):
    """Lowercase, strip non-letter edges (keeps inner apostrophes/hyphens)."""
    tok = unicodedata.normalize("NFC", tok).lower()
    return regex.sub(r"^[^\p{L}\p{N}\p{M}]+|[^\p{L}\p{N}\p{M}]+$", "", tok)


def words(text):
    return [w for w in (norm(t) for t in re.split(r"\s+", text.strip())) if w]


def gold_span_tokens(text):
    """Tokens inside the [[ ]] marks of a train/trial `text` field."""
    toks = []
    for m in re.findall(r"\[\[(.*?)\]\]", text):
        toks.extend(m.strip().split())
    return toks


def gold_span_text(text, lang):
    segs = [m.strip() for m in re.findall(r"\[\[(.*?)\]\]", text)]
    sep = "" if lang in CJK else " "
    return " ... ".join(sep.join(s.split()) for s in segs)


def idiom_key(text):
    return " ".join(w for w in words(" ".join(gold_span_tokens(text))))


def min_len(lang, cfg):
    return cfg.get("min_len_cjk", 2) if lang in CJK else cfg.get("min_len", 3)


def content_forms(raw_words, lang, cfg):
    """Normalised surface forms long enough to count as content words."""
    out = []
    for w in raw_words:
        for piece in re.split(r"\s+", str(w).strip()):
            n = norm(piece)
            if len(n) >= min_len(lang, cfg) and n not in out:
                out.append(n)
    return out


def parse_extraction(text):
    """Parse the extraction reply: {"idiom": str, "words": [str]}; None if unusable."""
    m = re.search(r"\{.*?\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    idiom = d.get("idiom")
    ws = d.get("words") or []
    if not isinstance(idiom, str) or not idiom.strip() or not isinstance(ws, list):
        return None
    return {"idiom": idiom.strip(), "words": [str(w) for w in ws if isinstance(w, (str, int))]}


def extracted_forms(parsed, lang, cfg):
    if not parsed:
        return []
    raw = [w for w in re.split(r"\s*\.\.\.\s*|\s+", parsed["idiom"]) if w] + parsed["words"]
    return content_forms(raw, lang, cfg)


def stem(form, lang):
    if lang in CJK or len(form) < 5:
        return form
    return form[:max(4, len(form) - 3)]


def present(candidate, forms, lang):
    """True if any content form (or its stem / inflection) occurs in the candidate."""
    if not forms:
        return False
    text = unicodedata.normalize("NFC", candidate).lower()
    toks = words(candidate)
    for f in forms:
        if lang in CJK:
            if f in text:
                return True
            continue
        if f in toks:
            return True
        s = stem(f, lang)
        if len(s) >= 4 and any(s in t for t in toks):  # substring also catches attached clitics (HE/FA)
            return True
    return False


def all_absent(candidate, forms, lang):
    """MWE-absence on ALL content lemmas: no form may occur."""
    return not present(candidate, forms, lang)


def span_f1(pred_forms, gold_tokens, lang):
    """Token (char for JA) overlap F1 between extracted forms and the gold span."""
    g = [n for n in (norm(t) for t in gold_tokens) if n]
    p = list(pred_forms)
    if lang in CJK:
        g, p = list("".join(g)), list("".join(p))
    if not g or not p:
        return 0.0
    gc = {}
    for x in g:
        gc[x] = gc.get(x, 0) + 1
    hit = 0
    for x in p:
        if gc.get(x, 0) > 0:
            gc[x] -= 1
            hit += 1
    if hit == 0:
        return 0.0
    pr, rc = hit / len(p), hit / len(g)
    return 2 * pr * rc / (pr + rc)
