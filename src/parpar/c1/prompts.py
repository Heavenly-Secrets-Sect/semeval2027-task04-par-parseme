"""All prompts (English instructions, task text in the target language)."""
import json
import random

from ..generate import LANG_NAMES
from . import idiom

REWRITE = (
    "The following {language} sentence contains exactly one idiomatic multiword expression (an expression "
    "whose meaning is not the sum of its words). Rewrite the sentence so that the idiom no longer appears: "
    "express the same meaning with different, plain words, keep the meaning of the whole sentence and the "
    "grammar natural. Do not reuse the words of the idiom. Write only in {language}. "
    "Output only the rewritten sentence.{hint}\n\nSentence: {text}")
HINT = "\nIdiom to remove: {span}"
EXTRACT = (
    "The following {language} sentence contains exactly one idiomatic multiword expression (it may be "
    "discontinuous). Reply with one line of JSON: {{\"idiom\": \"<the idiom's words exactly as written in the "
    "sentence, in order>\", \"words\": [<every content word of the idiom, including other inflected forms "
    "it could take>]}}.\n\nSentence: {text}")
TRANSLATE = ("Translate the following {language} sentence into English. Output only the translation."
             "\n\nSentence: {text}")
FLIP = ("Rewrite the following {language} sentence so that it says something clearly different, e.g. the "
        "opposite (negate the main claim or swap the key facts), with similar wording and length, staying in "
        "{language}. Output only the rewritten sentence.\n\nSentence: {text}")
JUDGE = (
    "You are grading a paraphrase of a {language} sentence. The original sentence contains the idiom "
    "\"{span}\". A good paraphrase no longer contains the idiom but keeps the meaning.\n\n"
    "Original: {src}\nParaphrase: {pred}\n\n{question}\n"
    "Answer with a single digit from 0 to 3 (0 = not at all, 1 = poorly, 2 = mostly, 3 = fully).")
JUDGE_Q = {
    "I": "Question: does the paraphrase keep the meaning of the removed idiom?",
    "S": "Question: does the paraphrase keep the meaning of the rest of the sentence unchanged?",
    "G": "Question: is the paraphrase grammatical, natural and in the same register as the original?",
}


def lang_name(lang):
    return LANG_NAMES.get(lang, lang)


def rewrite(lang, text, span=None):
    return REWRITE.format(language=lang_name(lang), text=text, hint=HINT.format(span=span) if span else "")


def ref_of(item, style):
    """Gold paraphrase text of the preferred style, falling back to the other one."""
    labs = {}
    for l in item["label"]:
        k, v = l.split(":", 1)
        if v.strip():
            labs.setdefault(k.strip().lower(), v.strip())
    for k in (style, "minimal" if style == "creative" else "creative"):
        if k in labs:
            return labs[k]
    return None


def pick_shots(item, pool, k, seed, style):
    """k same-language examples with a reference, never the item itself nor one with the same idiom."""
    key = idiom.idiom_key(item["text"])
    cands = [g for g in pool if g["source_sent_id"] != item["source_sent_id"]
             and idiom.idiom_key(g["text"]) != key and ref_of(g, style)]
    return random.Random(f"{seed}-{item['source_sent_id']}").sample(cands, min(k, len(cands)))


def rewrite_conv(lang, item, shots, style, span=None, use_gold_span_in_shots=False):
    """Chat as a message list: k (user, assistant) example turns, then the query."""
    conv = []
    for g in shots:
        sp = idiom.gold_span_text(g["text"], lang) if span is not None else None
        conv += [{"role": "user", "content": rewrite(lang, g["raw_text"], sp)},
                 {"role": "assistant", "content": ref_of(g, style)}]
    conv.append({"role": "user", "content": rewrite(lang, item["raw_text"], span)})
    return conv


def extract_conv(lang, item, shots):
    conv = []
    for g in shots:
        toks = idiom.gold_span_tokens(g["text"])
        sep = "" if lang in idiom.CJK else " "
        conv += [{"role": "user", "content": EXTRACT.format(language=lang_name(lang), text=g["raw_text"])},
                 {"role": "assistant", "content": json.dumps(
                     {"idiom": sep.join(toks), "words": [t for t in toks if len(idiom.norm(t)) > 2]},
                     ensure_ascii=False)}]
    conv.append({"role": "user", "content": EXTRACT.format(language=lang_name(lang), text=item["raw_text"])})
    return conv


def translate_conv(lang, text):
    return [{"role": "user", "content": TRANSLATE.format(language=lang_name(lang), text=text)}]


def flip_conv(lang, text):
    return [{"role": "user", "content": FLIP.format(language=lang_name(lang), text=text)}]


def judge_conv(lang, src, pred, span, dim):
    return [{"role": "user", "content": JUDGE.format(language=lang_name(lang), span=span or "(unmarked)",
                                                     src=src, pred=pred, question=JUDGE_Q[dim])}]
