"""Official Par-PARSEME metrics.

Gate + BERTScore: the organizers' tools/evaluate.py is imported and its functions
are reused unchanged. Diversity: the organizers use `diversutils` (a C extension
that does not compile on Apple Silicon), so a pure-python stand-in with the same
API is injected before importing evaluate.py. Formulas (checked against the
numbers in tools/README.md: H = -sum p ln p, richness = S, evenness = H / ln S).
"""
import copy
import importlib.util
import math
import sys
import types

from .data import DATA, read_json

# c2-r1 lesson: the legacy alias `bert-base-multilingual-cased` 404s under huggingface_hub 2.x (Xet path). Same
# weights under the namespaced id; num_layers 9 is bert_score's own layer choice for this model, made explicit.
BERT_MODEL = "google-bert/bert-base-multilingual-cased"
BERT_LAYERS = 9

DF_ENTROPY_SHANNON_WEAVER, DF_INDEX_RICHNESS, DF_INDEX_SHANNON_EVENNESS = 0, 1, 2


def _make_shim():
    graphs = []
    m = types.ModuleType("diversutils")
    m.DF_ENTROPY_SHANNON_WEAVER = DF_ENTROPY_SHANNON_WEAVER
    m.DF_INDEX_RICHNESS = DF_INDEX_RICHNESS
    m.DF_INDEX_SHANNON_EVENNESS = DF_INDEX_SHANNON_EVENNESS
    m.create_empty_graph = lambda *_: graphs.append([]) or len(graphs) - 1
    m.add_node = lambda g, count: graphs[g].append(count)
    m.compute_relative_proportion = lambda g: None

    def individual_measure(g, kind):
        counts = graphs[g]
        total = sum(counts)
        h = -sum(c / total * math.log(c / total) for c in counts) if total else 0.0
        if kind == DF_ENTROPY_SHANNON_WEAVER:
            return h, math.exp(h)
        if kind == DF_INDEX_RICHNESS:
            return len(counts), None
        return (h / math.log(len(counts)) if len(counts) > 1 else 0.0), None

    m.individual_measure = individual_measure
    return m


_official = None


def official():
    """The organizers' evaluate.py as a module (loaded once)."""
    global _official
    if _official is None:
        if importlib.util.find_spec("diversutils") is None:
            sys.modules["diversutils"] = _make_shim()
        spec = importlib.util.spec_from_file_location("par_evaluate", DATA / "tools/evaluate.py")
        _official = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_official)
    return _official


def evaluate(gold_path, pred_path, is_ja=False, per_sentence=False):
    """Scores as the official evaluate.py computes them (macro over sentences).
    per_sentence=True adds "per_sentence": gated BERTScore (0-100) of each sentence in gold order, 0 if the gate
    removed it; its mean equals "bertscore"."""
    ev = official()
    merged = ev.merge_gold_and_predictions(copy.deepcopy(read_json(gold_path)), read_json(pred_path))
    preds, crea, mini, orig, mask = ev.extract_references_and_predictions(merged, is_ja)
    kept = [i for i, ok in enumerate(mask) if ok]
    best = []
    if kept:  # same calls as ev.evaluate_performance, but returning numbers
        sel = lambda xs: [xs[i] for i in kept]
        f_c = ev.score(sel(preds), sel(crea), model_type=BERT_MODEL, num_layers=BERT_LAYERS)[2]
        f_m = ev.score(sel(preds), sel(mini), model_type=BERT_MODEL, num_layers=BERT_LAYERS)[2]
        best = [max(float(a), float(b)) for a, b in zip(f_c, f_m)]
    ent, var, bal = ev.compute_diversities(preds, orig)
    res = {"n": len(preds), "n_gate_zero": len(preds) - len(kept),
           "bertscore": 100 * sum(best) / len(preds), "entropy": ent, "variety": var, "balance": bal}
    if per_sentence:
        per = [0.0] * len(preds)
        for i, b in zip(kept, best):
            per[i] = 100 * b
        res["per_sentence"] = per
    return res


def reference_diversity(gold_path):
    """Diversity of the gold minimal/creative references (for context)."""
    ev = official()
    merged = ev.merge_gold_and_predictions(copy.deepcopy(read_json(gold_path)),
                                           [{"source_sent_id": g["source_sent_id"], "prediction": g["raw_text"]}
                                            for g in read_json(gold_path)])
    _, crea, mini, orig, _ = ev.extract_references_and_predictions(merged, False)
    return {"minimal": ev.compute_diversities(mini, orig), "creative": ev.compute_diversities(crea, orig)}
