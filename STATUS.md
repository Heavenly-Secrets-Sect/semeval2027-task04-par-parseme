# STATUS: semeval2027-task04-par-parseme
Last updated: 2026-12-03. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 4: Par-PARSEME: https://unidive.lisn.upsaclay.fr/doku.php?id=other-events:par-parseme
- Platform: Codabench PARSEME space (link not yet published); expression-of-interest form and mailing list
- Data: GitLab parseme/sharedtask-data (par-parseme folder); local sparse copy in data/task-repo (gitignored). 13 training languages (FR, KA, EL, HE, JA, LV, FA, PL, PT-BR, RO, SL, SV, UK); EN and IT test only; ~100 blind test sentences per language
- Metric: Main ranking: manual native-expert score. Automatic: MWE-gated BERTScore plus diversity (richness, evenness, entropy).
- Rules: Commercial LLMs discouraged; prefer locally runnable open-weight models. Resources used for corpus annotation must not be reused in the system.
- Dates: Blind test (test.blind.json) in the GitLab repo in early January 2027; evaluation 10-31 Jan (31 Jan primary, 22 Jan possible for manual evaluation); workshop 18-19 Aug 2027. Codabench link not yet published ("in a few weeks").

## Current state
- Phase: Khởi động (C0 and C1 done; C1b prepared for the night, result pending)
- C0 done: loader, validator, organizers' metrics wired, small-LLM generation on Mac. fp16 on MPS gave garbage that still scored 47 (BERTScore does not penalise it): fp32 + eager attention is required. 1,601 train sentences on disk vs 1,742 on the page.
- C1 done (release c1-bakeoff-004, session v3, 10,569 s on 2xT4): one generator Qwen2.5-7B-Instruct 4-bit, judge Mistral-7B-Instruct-v0.3, 13 languages x 25 train sentences (seed 42), 4 sampled candidates, steering not run. Kill criteria: wrong-language on KA/HE/FA 0.004 -> keep model; judge AUC 0.875 -> keep judge; back-translation verifier AUC 0.564 (kept by the rule but weak; a4_nobt shows no gain); steering off.
- Exploratory reading (n=25 per language, one seed, one model, automatic metric only): zero-shot is best; the 5-shot arm is worse than zero-shot, probably because the few-shot prompt makes the model keep the idiom more (indirect evidence: highest copy rate and similarity to source; outputs not yet read); the ban recovers +11 points over its 5-shot base and fixes Georgian; rerank adds only +0.8 over ban. HE is weakest in every arm. Judge manual scores are saturated (~96) and not discriminative.

## Numbers
- C0: gated BERTScore on 10 train sentences per language: Qwen2.5-1.5B-Instruct FR 71.9, PL 61.3, JA 30.8 (mean 54.7); copy baseline 0.
- C1 macro over 13 languages, gated MWE-BERTScore (gate pass rate): a1_zeroshot 59.19 (0.69); a2_fewshot 45.31 (0.51); a3_ban 56.42 (0.65); a4_rerank 57.21 (0.65); a4_nobt 57.09; a4_nodiv 57.26. Per-language table in cycles.md; raw files in metrics.csv and runs.csv (C1 rows).

## Next step
- C1b (night round) is PREPARED, not run: stage `c1b_night` in run_kaggle.sh, configs/c1b_qwen25.json (session 1) and configs/c1b_qwen3.json (session 2), kaggle-run.yml set to 2 sessions, budget 10 h. Needs the orchestrator's push and release (a retry needs a new commit). Card: cycles.md C1b. Arms: a1, a2 (control), a2b (repaired few-shot), z3 (zero-shot + ban), z4 (zero-shot ban + rerank), z4_nodiv; seeds 42/123/2024; kill rule z4 vs a2 on the paired CI.
- After the zips come back: read `c1b_summary/c1b_summary.md` (paired table, kill decision, C1 reproduction check on seed 42), then read a sample of outputs per language (FR, PT, PL, RO) for meaning drift (no native speakers).
- Parked until C1b: steering stays off; Gemma not used; Qwen3-8B only inside C1b session 2.
- Unit tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` (40 pass; pure Python, no downloads).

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
