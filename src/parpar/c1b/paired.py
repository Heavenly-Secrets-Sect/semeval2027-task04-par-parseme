"""Paired comparison of two arms on the same sentences (pure Python, no numpy).

Unit of resampling = one sentence id within a language (a cluster): its per-arm scores are averaged over the
seeds in which it was sampled, so a sentence drawn under two seeds counts once. The statistic is the macro over
languages of the mean paired difference (the official ranking is a macro over languages)."""
import random


def cluster_diffs(a, b):
    """a, b: {(lang, sid): [score per seed]}. Returns {lang: [mean paired difference per sentence]}
    over sentences present in both arms."""
    out = {}
    for key in sorted(set(a) & set(b)):
        lang = key[0]
        out.setdefault(lang, []).append(sum(a[key]) / len(a[key]) - sum(b[key]) / len(b[key]))
    return out


def macro(per_lang):
    vals = [sum(v) / len(v) for v in per_lang.values() if v]
    return sum(vals) / len(vals) if vals else float("nan")


def bootstrap(per_lang, reps=2000, seed=0, alpha=0.05):
    """(mean, lo, hi, n_sentences, n_langs): percentile CI of the macro difference, resampling sentences
    within each language."""
    per_lang = {l: v for l, v in per_lang.items() if v}
    if not per_lang:
        return float("nan"), float("nan"), float("nan"), 0, 0
    rng = random.Random(seed)
    est = macro(per_lang)
    boots = []
    for _ in range(reps):
        res = {}
        for l, v in per_lang.items():
            n = len(v)
            res[l] = [v[rng.randrange(n)] for _ in range(n)]
        boots.append(macro(res))
    boots.sort()
    lo = boots[int(reps * alpha / 2)]
    hi = boots[min(reps - 1, int(reps * (1 - alpha / 2)))]
    return est, lo, hi, sum(len(v) for v in per_lang.values()), len(per_lang)


def verdict(lo):
    """Kill rule helper: the candidate beats the reference only if the paired CI excludes 0 on the positive side."""
    return lo == lo and lo > 0
