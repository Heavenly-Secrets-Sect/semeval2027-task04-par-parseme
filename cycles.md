# Cycles: semeval2027-task04-par-parseme
One card per cycle (one hypothesis, one release/round). Append only. The paper's ablation table is built from these.

```
## C<n> · <date> · release <tag>
H: <one sentence> | kill if: <criterion>
Run: <config diff vs C<n-1>>, seeds=<n>, GPU-h=<x> (ledger: <spent>/<envelope>)
Result: dev <metric> mean±CI vs baseline <b> and vs best-so-far <c>
Why: <1-2 lines: error slice or critic finding; write "unexplained" if so>
Decision: continue | pivot | park | promote   -> next H: <one line>
Needs user: none | <exact question>
```

## C0 · 2026-11-28 · release none (local Mac, MPS)
H: A prompted Qwen2.5-1.5B-Instruct produces valid output files and clears the idiom gate more often than the copy baseline | kill if: pipeline cannot emit schema-valid files or the gate-pass rate is 0
Run: copy baseline vs `Qwen/Qwen2.5-1.5B-Instruct` zero-shot greedy, fp32/eager attention on MPS; FR, PL, JA, 10 train sentences each (sample seed 42), GPU-h=0 (ledger: 0/-)
Result: gated BERTScore (n=10 per lang, single deterministic run, no CI): copy 0.00 (gate 0 by construction); LLM FR 71.9, PL 61.3, JA 30.8, macro 54.7. Gate zeros 2/2/6 of 10. Smoke only, not a dev estimate.
Why: JA drifts to Chinese on some outputs; PL/FR sometimes change meaning (e.g. "Większa" became "Mniejsza") or leave the idiom; BERTScore does not penalise this. Gate counts a token removal anywhere in the MWE, so small unrelated edits pass. First attempt with fp16 on MPS returned NaN ("!!!!") and scored 47 on garbage: discarded, shows the metric rewards even gibberish that passes the gate.
Decision: continue -> next H: few-shot prompting plus a larger open model on a Kaggle T4 (see report), 50 sentences per language, 3 seeds of the sample.
Needs user: none
