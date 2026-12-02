"""Hard-ban layer: logit ban on the first subword of every idiom form (and inflection)."""
from . import idiom


def _variants(form):
    base = {form, form.capitalize(), form.title()}
    return base | {" " + v for v in base}


def build_ban(tok, forms, protect_text, lang, cfg):
    """Return {"single": set(token ids), "pair": {first_id: set(second_ids)}}.
    A form whose first piece is shorter than min_first_piece letters (e.g. "mu" + "sique") is banned only
    after that piece, so a short stem does not wipe out a large part of the vocabulary. First pieces of words
    that occur outside the idiom in the source are protected (the paraphrase may legitimately reuse them)."""
    min_first = 1 if lang in idiom.CJK else cfg["min_first_piece"]
    single, pair = set(), {}
    for f in forms:
        for v in _variants(f):
            ids = tok.encode(v, add_special_tokens=False)
            if not ids:
                continue
            first = tok.decode([ids[0]]).strip()
            if len(first) >= min_first or len(ids) == 1:
                single.add(ids[0])
            elif len(ids) > 1:
                pair.setdefault(ids[0], set()).add(ids[1])
    if cfg.get("protect_source_words", True):
        keep = set()
        for w in idiom.words(protect_text):
            if w in forms:
                continue
            for v in _variants(w):
                ids = tok.encode(v, add_special_tokens=False)
                if ids:
                    keep.add(ids[0])
        single -= keep
    return {"single": single, "pair": pair}


class BanProcessor:
    """transformers LogitsProcessor; row r uses bans[r // n_return]."""

    def __init__(self, bans, n_return=1):
        self.bans, self.n = bans, n_return

    def __call__(self, input_ids, scores):
        import torch
        neg = torch.finfo(scores.dtype).min
        for r in range(scores.shape[0]):
            b = self.bans[r // self.n]
            if not b:
                continue
            if b["single"]:
                scores[r, list(b["single"])] = neg
            last = int(input_ids[r, -1])
            if last in b["pair"]:
                scores[r, list(b["pair"][last])] = neg
        return scores
