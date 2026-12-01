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
- Phase: Khởi động (C0 done)
- C0 done: loader, validator, organizers' metrics wired, small-LLM generation on Mac. fp16 on MPS gave garbage that still scored 47 (BERTScore does not penalise it): fp32 + eager attention is required. 1,601 train sentences on disk vs 1,742 on the page.
- Numbers: Gated BERTScore on 10 train sentences per language (one run, not a dev estimate): Qwen2.5-1.5B-Instruct FR 71.9, PL 61.3, JA 30.8 (mean 54.7); copy baseline 0.

## Next step
- Decide how to check meaning without native speakers. C1: few-shot from train with a 7-9B open model vs zero-shot 1.5B, 13 languages x 50 sentences, ~1-2 GPU-h (needs approval). PROTOCOL.md is still a draft.

## Open questions and unverified items
- Native-speaker evaluation source; submission limit; guideline PDFs and data wiki not fully read.
