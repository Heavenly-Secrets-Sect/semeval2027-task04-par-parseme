# STATUS: semeval2027-task04-par-parseme
Last updated: 2026-12-02. Update this file at the end of every working session. Research details: RESEARCH.md.

## Task
- SemEval-2027 Task 4: Par-PARSEME: https://unidive.lisn.upsaclay.fr/doku.php?id=other-events:par-parseme
- Platform: Codabench PARSEME space (link not yet published); expression-of-interest form and mailing list
- Data: GitLab parseme/sharedtask-data (par-parseme folder); local sparse copy in data/task-repo (gitignored). 13 training languages (FR, KA, EL, HE, JA, LV, FA, PL, PT-BR, RO, SL, SV, UK); EN and IT test only; ~100 blind test sentences per language
- Metric: Main ranking: manual native-expert score. Automatic: MWE-gated BERTScore plus diversity (richness, evenness, entropy).
- Rules: Commercial LLMs discouraged; prefer locally runnable open-weight models. Resources used for corpus annotation must not be reused in the system.
- Dates: Blind test (test.blind.json) in the GitLab repo in early January 2027; evaluation 10-31 Jan (31 Jan primary, 22 Jan possible for manual evaluation); workshop 18-19 Aug 2027. Codabench link not yet published ("in a few weeks").

## Current state
- Phase: Khởi động (C0 done; C1 stage implemented and smoke-tested locally, not run on Kaggle)
- C0 done: loader, validator, organizers' metrics wired, small-LLM generation on Mac. fp16 on MPS gave garbage that still scored 47 (BERTScore does not penalise it): fp32 + eager attention is required. 1,601 train sentences on disk vs 1,742 on the page.
- Numbers: Gated BERTScore on 10 train sentences per language (one run, not a dev estimate): Qwen2.5-1.5B-Instruct FR 71.9, PL 61.3, JA 30.8 (mean 54.7); copy baseline 0.

## Next step
- C1 (stage `c1_fewshot_ban_rerank`, ~3-4 GPU-h on 2xT4) is ready and needs the user's go: publish a release after changing kaggle-run.yml to `run: "STAGE=c1_fewshot_ban_rerank bash run_kaggle.sh {session}"` and `budget_hours: 5` (still `STAGE=smoke` now). Then download the zip into `runs_inbox/`, merge `runs_rows.csv` into runs.csv, fill the C1 card from `metrics.csv` and `decisions.json`.
- Local check: `ALLOW_NO_GPU=1 SKIP_PIP=1 PYTHON=.venv/bin/python STAGE=c1_smoke bash run_kaggle.sh 1`; unit tests: `PYTHONPATH=src .venv/bin/python -m unittest discover -s tests` (25 pass).

## Open questions and unverified items
- Native-speaker evaluation source (none; LLM judge from another family is only trusted at calibration AUC >= 0.85); submission limit; guideline PDFs and data wiki not fully read.
- Gemma-3 in fp16 on T4 may overflow (Google recommends bf16): the start-up probe skips the model if logits are not finite. Official google/gemma-3-* and Aya-Expanse are gated on Hugging Face (no token on Kaggle): C1 uses the ungated unsloth Gemma-3-12B mirror (Gemma terms still apply) and does not use Aya.
- fastText lid218 is CC-BY-NC and GlotLID licence is `other`: used only to measure, not to train.

## Kaggle runs (2026-12-02; see ../KAGGLE-RUNBOOK.md)
- c1-smoke-001: done (pipeline works on 2xT4; numbers meaningless, tiny models).
- c1-bakeoff-001 failed after 53 min (exit 4) and -002 failed: CUDA OOM with gemma-3-12b (262k vocabulary) in the ban/rerank arms. Gemma was removed from the model and judge lists.
- c1-bakeoff-003 running: qwen2.5-7b and qwen3-8b, judges Mistral-7B then Qwen2.5-7B, 13 languages x 50 sentences. Next: download the zip with fetch-results.mjs, read decisions.json (kill criteria) and metrics.csv, then update this file and cycles.md.
- fasttext-wheel does not build on Kaggle: wrong-language detection falls back to script checks (cannot separate Latin-script languages).
