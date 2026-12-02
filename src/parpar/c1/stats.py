"""AUC, garbage heuristics, judge-score arithmetic."""
from . import rerank


def auc(pos, neg):
    """P(score_pos > score_neg), ties count 1/2 (Mann-Whitney)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def manual_score(i, s, g):
    """Organizers' manual score: (2*I + S + G) / 4, each 0..3, normalised to 0..100."""
    return (2 * i + s + g) / 4 / 3 * 100


def garbage(pred, src):
    """True if the output is unusable text regardless of what BERTScore says."""
    return rerank.degenerate(pred, src)
