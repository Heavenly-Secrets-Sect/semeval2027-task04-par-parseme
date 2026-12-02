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

## C1 · 2026-12-02 · release c1-bakeoff-004 (session v3, 10,569 s on 2xT4) · RESULT
H: On 13 languages, 5-shot prompting (arm 2), a hard logit ban on the idiom's first subwords (arm 3) and sampled candidates + rerank (arm 4) each raise the gate pass rate and the judge manual score over prompted zero-shot (arm 1), without raising wrong-language or garbage rates | kill if: steering dropped when the hard ban passes the gate at least as often; verifier dropped if judge AUC < 0.85; a model dropped if KA/HE/FA wrong-language > 20%
Run: stage `c1_fewshot_ban_rerank`; ONE generator, Qwen2.5-7B-Instruct 4-bit (Gemma-3 removed after OOM; Qwen3-8B not run in this session); judge Mistral-7B-Instruct-v0.3; 13 languages x 25 train sentences (seed 42, n=325 per arm), 4 sampled candidates per sentence in arm 4 (protocol said 8), single seed, steering arm NOT run (disabled by default). Commit fd7fd41. GPU time 10,569 s (about 2.9 h of session time).
Result (macro over 13 languages, gated MWE-BERTScore; gate pass rate; source: metrics.csv, runs.csv):
- a1_zeroshot 59.19; gate 0.69
- a2_fewshot 45.31; gate 0.51
- a3_ban 56.42; gate 0.65
- a4_rerank 57.21; gate 0.65
- a4_nobt (rerank without back-translation) 57.09; a4_nodiv (without diversity term) 57.26 (gate 0.65 for both; same candidate pool as a4_rerank)
Per language gated BERTScore a1 / a2 / a3 / a4:
| Lang | a1 zero-shot | a2 5-shot | a3 ban | a4 rerank |
|---|---|---|---|---|
| EL | 71.2 | 57.6 | 72.9 | 70.7 |
| FA | 54.5 | 41.5 | 59.9 | 57.8 |
| FR | 58.2 | 33.3 | 42.2 | 40.2 |
| HE | 42.9 | 27.5 | 27.6 | 28.5 |
| JA | 66.8 | 37.9 | 57.1 | 58.5 |
| KA | 36.8 | 37.8 | 72.5 | 71.6 |
| LV | 59.3 | 60.2 | 55.0 | 65.2 |
| PL | 63.9 | 61.6 | 59.5 | 60.7 |
| PT | 36.5 | 26.4 | 39.4 | 42.4 |
| RO | 60.1 | 28.7 | 43.9 | 43.7 |
| SL | 68.2 | 53.5 | 71.4 | 67.9 |
| SV | 75.0 | 58.5 | 67.1 | 67.8 |
| UK | 76.0 | 64.7 | 65.0 | 68.8 |
Mandatory side metrics (macro, from metrics.csv): wrong-language (lid218) a1 0.018, a2 0.009, a3 0.015, a4 0.003; garbage 0.006 / 0.003 / 0.009 / 0.003; copy rate 0.003 / 0.022 / 0.000 / 0.000; similarity to source 0.88 / 0.93 / 0.88 / 0.91. Judge manual score is saturated (about 96 for every arm: 96.9 / 95.8 / 95.6 / 95.8), so it does not discriminate and is NOT used for selection.
Kill criteria outcome (decisions.json): (1) wrong-language on KA/HE/FA = 0.004 for Qwen2.5-7B (source text 0.000, lid_backend lid218) -> keep the model. (2) Judge (Mistral-7B) calibration AUC 0.875 (min 0.85) -> keep the judge. (3) Back-translation verifier AUC 0.564: the rule only checks the judge's AUC, so the verifier is "kept", but an AUC of 0.56 is barely above chance and the verifier should be treated as weak; the ablation a4_nobt (57.09 vs 57.21) shows it adds nothing measurable. (4) Steering was not run, so its kill rule (drop if the ban passes at least as often) was not evaluated; it stays off.
Why (interpretation, exploratory, no p-values):
- Zero-shot is best on the automatic metric (59.19) and has the highest gate pass rate (0.69).
- The 5-shot arm is worse than zero-shot (45.31, gate 0.51 vs 0.69). A probable cause is that the few-shot prompt makes the model keep the idiom (or stay closer to the source) more often: a2 has the highest copy rate (0.022) and similarity to source (0.93). This is indirect; the outputs have NOT yet been read to confirm it.
- The hard ban lifts its 5-shot base by +11.1 points (45.31 -> 56.42) and is hugely helpful on Georgian (36.8 / 37.8 -> 72.5), but it is still below zero-shot overall and is worse than zero-shot on FR, RO and JA.
- Rerank adds only +0.8 over the ban (57.21 vs 56.42); the ablations differ by 0.1-0.2, within noise. Ban and rerank are built on the 5-shot base that underperforms.
- Wrong-language is not a problem for this model (0.4 % on KA/HE/FA); garbage is at most 0.9 %. HE is the weakest language in every arm (27.5-42.9).
Caveats: n=25 sentences per language (n=325 per arm), one seed, one model, 4 sampled candidates instead of 8, automatic metric only (BERTScore plus gate) and a saturated judge, no native speakers, no reading of outputs for meaning drift yet. fastText lid218 was available (lid_backend lid218), but glotlid and fasttext-wheel failed to install in the earlier sessions, so the GlotLID column may be a fallback and should not be relied on. Per-language differences of a few points are not distinguishable from noise at n=25.
Decision: continue -> next H: build ban + rerank on the zero-shot base, and repair the few-shot prompt, before spending more GPU on new models.
Needs user: go for the next Kaggle session (a zero-shot-based ban+rerank arm; Qwen3-8B in its own session).

## C1b · 2026-12-03 · release pending (stage `c1b_night`, 2 sessions) · Result: pending
H: On Qwen2.5-7B-Instruct, a zero-shot prompt with a hard idiom ban and judge-free candidate rerank (z4) beats the C1 5-shot arm on macro gated MWE-BERTScore by more than the paired 95% CI, and a repaired few-shot prompt (a2b) closes part of the zero-shot/few-shot gap seen in C1 | kill if: z4_zs_rerank does not beat a2_fewshot by more than the paired CI (lower bound <= 0) -> keep the C1 arm and park prompt work (per session; session 2 has its own verdict)
Run: stage `c1b_night`, 2 sessions on 2xT4, budget 10 h each. Session 1 = Qwen2.5-7B-Instruct 4-bit; session 2 = Qwen3-8B 4-bit, thinking off (fallbacks if its smoke gate fails: unsloth/Meta-Llama-3.1-8B-Instruct, NousResearch/Hermes-3-Llama-3.1-8B, availability unverified). Judge Mistral-7B-Instruct-v0.3. 13 languages x 25 sentences per seed, seeds 42/123/2024 (42 = the C1 sample), 4 sampled candidates (+ greedy), back-translation off. Arms: a1_zeroshot, a2_fewshot (control), a2b_fewshot_fixed, z3_zs_ban, z4_zs_rerank, z4_nodiv. Steering not run. Each session: smoke gate (real generator and judge, FR/KA, 3 sentences, every arm) then per seed generate (languages split over the 2 GPUs) -> score -> judge -> report -> summary -> rolling zip. Planned GPU-h (unmeasured for the new arms; C1 took 2.9 h for 4 arms + ablations, one seed): about 5-7 h per session, about 12 total (session hours on 2xT4).
Result: pending
Why: pending
Decision: pending
Needs user: release go; note the task has no training (prompt-only), which does not meet the usual preference for training-based work, but the round is prepared as asked.

