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

## C1 · planned 2026-12-02 · release none yet (needs the user's go; kaggle-run.yml stays STAGE=smoke)
H: On 13 languages, 5-shot prompting from train (arm 2), a hard logit ban on the idiom's first subwords (arm 3) and generate-8 + rerank (arm 4) each raise the gate pass rate and the calibrated-judge manual score over prompted zero-shot (arm 1), without raising wrong-language or garbage rates | kill if: steering dropped when the hard ban passes the gate at least as often; verifier dropped if judge AUC < 0.85; a model dropped if KA/HE/FA wrong-language > 20%
Run: stage `c1_fewshot_ban_rerank`, config `configs/c1_fewshot_ban_rerank.json`; 3 open-weight ungated models in 4-bit (Qwen2.5-7B-Instruct, unsloth mirror of Gemma-3-12B-it, Qwen3-8B), 13 languages x 50 train sentences (seed 42), arms a1_zeroshot, a2_fewshot, a3_ban, a4_rerank (+ ablations a4_nobt, a4_nodiv); steering (a5_steer_a<alpha>) off by default, `C1_SET='{"steering":{"enabled":true}}'`; judge from another family (Gemma-3 mirror, else Mistral-7B-v0.3, else Qwen2.5-7B); 1 sample of the train data, single seed; GPU-h estimate 3-4 on 2xT4 (ledger: 0 spent)
Result: not run. Local smoke only (Qwen2.5-0.5B, 2 languages x 4 sentences, SmolLM2-360M judge): pipeline, validator, scoring, judge, calibration and report run end to end; numbers meaningless.
Why: -
Decision: pending the user's go -> next H: after C1, keep the best arm per model, then consider LoRA on train paraphrases (grouped CV) or a two-stage gloss-then-paraphrase.
Needs user: approval to publish a release for the C1 run and change kaggle-run.yml to `run: "STAGE=c1_fewshot_ban_rerank bash run_kaggle.sh {session}"` with `budget_hours: 5`.

