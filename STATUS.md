# STATUS: semeval2027-task04-par-parseme
Last updated: 2026-12-04. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 4: Par-PARSEME: https://unidive.lisn.upsaclay.fr/doku.php?id=other-events:par-parseme
- Platform: Codabench PARSEME space (link not yet published); expression-of-interest form and mailing list
- Data: GitLab parseme/sharedtask-data (par-parseme folder); local sparse copy in data/task-repo (gitignored). 13 training languages (FR, KA, EL, HE, JA, LV, FA, PL, PT-BR, RO, SL, SV, UK); EN and IT test only; ~100 blind test sentences per language
- Metric: Main ranking: manual native-expert score. Automatic: MWE-gated BERTScore plus diversity (richness, evenness, entropy).
- Rules: Commercial LLMs discouraged; prefer locally runnable open-weight models. Resources used for corpus annotation must not be reused in the system.
- Dates: Blind test (test.blind.json) in the GitLab repo in early January 2027; evaluation 10-31 Jan (31 Jan primary, 22 Jan possible for manual evaluation); workshop 18-19 Aug 2027. Codabench link not yet published ("in a few weeks").

## Current state
- Phase: C2 ran as c2-r1 (commit 98ca4de) on 2026-12-03 and ALL 8 sessions FAILED on one scorer bug (BERTScore model `bert-base-multilingual-cased` 404 under huggingface-hub 2.5.0); taggers and SFT predictions completed but no arm is scored. Waiting for fixes and c2-r2. C0-C1c done (C1c kill rule fired, prompt work parked)
- C0 done: loader, validator, organizers' metrics wired, small-LLM generation on Mac. fp16 on MPS gave garbage that still scored 47 (BERTScore does not penalise it): fp32 + eager attention is required. 1,601 train sentences on disk vs 1,742 on the page.
- C1 done (release c1-bakeoff-004, session v3, 10,569 s on 2xT4): one generator Qwen2.5-7B-Instruct 4-bit, judge Mistral-7B-Instruct-v0.3, 13 languages x 25 train sentences (seed 42), 4 sampled candidates, steering not run. Kill criteria: wrong-language on KA/HE/FA 0.004 -> keep model; judge AUC 0.875 -> keep judge; back-translation verifier AUC 0.564 (kept by the rule but weak; a4_nobt shows no gain); steering off.
- Exploratory reading (n=25 per language, one seed, one model, automatic metric only): zero-shot is best; the 5-shot arm is worse than zero-shot, probably because the few-shot prompt makes the model keep the idiom more (indirect evidence: highest copy rate and similarity to source; outputs not yet read); the ban recovers +11 points over its 5-shot base and fixes Georgian; rerank adds only +0.8 over ban. HE is weakest in every arm. Judge manual scores are saturated (~96) and not discriminative.

## Numbers
- C0: gated BERTScore on 10 train sentences per language: Qwen2.5-1.5B-Instruct FR 71.9, PL 61.3, JA 30.8 (mean 54.7); copy baseline 0.
- C1 macro over 13 languages, gated MWE-BERTScore (gate pass rate): a1_zeroshot 59.19 (0.69); a2_fewshot 45.31 (0.51); a3_ban 56.42 (0.65); a4_rerank 57.21 (0.65); a4_nobt 57.09; a4_nodiv 57.26. Per-language table in cycles.md; raw files in metrics.csv and runs.csv (C1 rows).

- C1b done (release c1b-night-001, commit 438e69b; s1 Qwen2.5-7B 5.1 h, s2 Qwen3-8B 4.0 h; both exit 0): kill criterion not triggered in either session. Qwen2.5 macro gated BERTScore (3 seeds): a1 59.32, a2 43.91, a2b 46.81, z3 60.56, z4_nodiv 60.50, z4 60.69. z4 - a2 +17.66 (CI 14.44..20.81); z4 - a1 +1.41 (-1.68..4.39), z3 - a1 +0.87 (-2.21..3.64), z4 - z4_nodiv +0.17 (-0.56..0.92): the gain is "no 5-shot", rerank and diversity add nothing measurable. Qwen3-8B (loaded fine; 2 seeds only, seed 2024 hit CUDA OOM in the generate shard but the session still exited 0): a1 39.84 (copies source 11.8%), z4 55.22, z4 - a2 +10.35 (6.52..14.19); below Qwen2.5, not promoted. HE is weakest everywhere (z4 35 / 20), KA is fixed by the ban (44 -> 71). fasttext-wheel failed again: wrong-language is a script check only (lower bound for Latin-script languages). CI resamples sentences, not seeds. Details: cycles.md C1b.

- C1c done (release c1c-night-001, commit d9353bd; s1 0.98 h, s2 0.84 h wall; both exit 0, all 3 seeds complete, no OOM, lingua+langid in use): KILL. z3 control reproduces 60.56 (weak HE/RO/FR 46.97). No arm beats it: h1_hint_local 59.07 (weak -6.46, CI excludes 0, worse), h2 59.45, c2_n4 59.90, c1_n8 59.60, c3_n8_simfilter 60.16, f1_zs_simfilter 60.39 (-0.17 [-1.21, 0.87]). HE drops in every arm. Meaning filter (e5-base, tau 0.91-0.95 from train) halves drift (mp_below_tau 0.236 -> 0.137) at no measurable proxy cost. Details: cycles.md C1c.

- C2 / c2-r1 (2026-12-03, commit 98ca4de, 8 sessions, about 9.2 session-h): ALL FAILED. Root cause: `src/parpar/metrics.py:70-71` loads BERTScore with the legacy id `bert-base-multilingual-cased`; `run_kaggle.sh` upgrades huggingface_hub to 2.5.0, whose Xet path returns 404 for that alias; the prefetch failure is not fatal (`driver.py:100-108`). Decode sessions (s1/s3/s4/s5/s8) aborted at their first smoke gate (exit 7, 6-12 min); SFT sessions (s2/s6/s7) trained for 2.8 h and failed at scoring (exit 6). Usable partial results: XLM-R tagger span-hit on the draws 84.6 +- 0.6 (LLM span 53; HE 0.76 vs 0.20), token F1 77.6 +- 0.4, 3 seeds x 5 folds; SFT predictions complete for 3 seeds x 2 arms (unscored; sft_zs copy 0.06-0.08 > rule (c) limit 0.02; sft_ban_tagger copy 0.003-0.006, gold idiom kept 0.11-0.13 vs z3 0.30-0.34). Latent bug: `max_new_tokens` 96 truncates KA (56-76%) and EL (36-40%) outputs in every arm since C1, z3 included. Aya-Expanse-8B is gated without access (403). Details and fix list: cycles.md C2.

## Next step
- c2-r1 failed (see above). Next: builder applies the fix list (cycles.md C2: namespaced BERTScore id with num_layers=9, fatal prefetch, scorer check in every first gate, pin huggingface_hub, score-only job; owner decides on the 96-token cap), then c2-r0 smoke (0.3 h) and c2-r2. The SFT predictions of c2-r1 can be scored without retraining.
- C2 BUILT (2026-12-03): stage `c2`, 8 sessions (see cycles.md C2 for the session -> arms table, about 29 session-hours planned): XLM-R tagger + ban, oracle gold-span ban, QLoRA-SFT (3 sessions, one training seed each), Qwen2.5-14B / Llama-3.1-8B / Aya-Expanse-8B / gpt-oss-20b generators (each compared with a same-session Qwen2.5-7B ban_tagger), mDeBERTa tagger, noise rerun (tagger seed + 1000), organizers' baseline rescored; oracle rows ban_gold and oracle_lex_tagger (review fix: the lexicon leaks gold under idiom-grouped folds). Mandatory harness in run_kaggle.sh + `src/parpar/c2/driver.py` (HARD_STOP, partial zip per job, timeout). Release as `c2-r1` (optional smoke `c2-r0` with `STAGE=c2_smoke`) after the owner's go. Decision rules: PROTOCOL C2.
- Earlier plan (before the big round):
- C1c ingested; kill rule fired -> prompt work parked, no further GPU cycles planned on this task (no training component; remaining gains are not visible to the automatic proxy).
- Candidate: z3_zs_ban on Qwen2.5-7B-Instruct 4-bit. User decision: freeze z3 alone, or z3 + f1 meaning filter (equal on proxy, less drift; decide by reading ~30 paired HE/RO/FR outputs, no GPU).
- Submission pipeline: script that reads test.blind.json (GitLab, early January 2027), runs the frozen config in one Kaggle session (13 languages + EN/IT test-only languages, ~100 sentences each), validates the output format with the organizers' validator, zips for Codabench (link not yet published); system description draft.
- Unit tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` (pure Python, no downloads).

## Open questions and unverified items
- Native-speaker evaluation source (none; LLM judge from another family is only trusted at calibration AUC >= 0.85); submission limit; guideline PDFs and data wiki not fully read.
- Gemma-3 in fp16 on T4 may overflow (Google recommends bf16): the start-up probe skips the model if logits are not finite. Official google/gemma-3-* and Aya-Expanse are gated on Hugging Face (no token on Kaggle): C1 uses the ungated unsloth Gemma-3-12B mirror (Gemma terms still apply) and does not use Aya.
- fastText lid218 is CC-BY-NC and GlotLID licence is `other`: used only to measure, not to train.

## Kaggle runs (2026-12-02; see ../KAGGLE-RUNBOOK.md)
- c1-smoke-001: done (pipeline works on 2xT4; numbers meaningless, tiny models).
- c1-bakeoff-001 failed after 53 min (exit 4) and -002 failed: CUDA OOM with gemma-3-12b (262k vocabulary) in the ban/rerank arms. Gemma was removed from the model and judge lists.
- c1-bakeoff-003 ran out of memory holding two 4-bit models on one T4; v4 changed to one generator per session, 25 sentences x 4 candidates.
- c1-bakeoff-004 (session v3): done, Qwen2.5-7B only; results merged into runs.csv and cycles.md.
- fasttext-wheel and glotlid failed to install on Kaggle; in c1-bakeoff-004 lid218 (fastText) was still available (decisions.json lid_backend: lid218), but the GlotLID column may be a fallback.
