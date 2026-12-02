# RESEARCH: semeval2027-task04-par-parseme
Last updated: 2026-12-02. Not imported by CLAUDE.md (long): read it when planning a cycle. Items marked [U] are unverified.

## Verified facts (task page last modified 2026-11-27; re-read 2026-12-02)
- Evaluation 10-31 Jan 2027 (31 Jan is primary; 22 Jan only possible for manual evaluation). Blind test (test.blind.json) in the GitLab repo in early January. Codabench link not yet published ("in a few weeks"). Submission limits not stated. Expression-of-interest form and mailing list requested. Workshop 18-19 Aug 2027 (Kyoto, with ACL).
- Commercial LLMs discouraged; prefer locally runnable open-weight models (organizers' baseline: gpt-oss-20b via Ollama, github.com/racai-ai/mwe_baseline).
- C0 numbers are a tiny sample (10 sentences per language): Qwen2.5-1.5B gated BERTScore FR 71.9, PL 61.3, JA 30.8. fp16 on MPS gives garbage that still scores ~47 (use fp32 + eager attention); 1,601 train sentences on disk vs 1,742 on the page.
## Candidate methods
1. Few-shot from train with a 7-9B open model (Qwen2.5-7B, Gemma, Llama) vs zero-shot 1.5B; 13 languages x 50 sentences, ~1-2 GPU-h (fp16 on T4, no bf16).
2. Generate-and-filter: sample N candidates, rerank with an MWE-absence check, a semantic-similarity check and diversity control (the automatic metrics are gated by MWE absence).
3. Two-stage: idiom gloss or literal-meaning first, then paraphrase.
4. LoRA on the 1,742 training paraphrases (minimal and creative).
## First cycle and kill criterion
C1 = method 1 on 13 languages. Kill if gated BERTScore does not beat zero-shot 1.5B by more than 1 SD AND the meaning-change rate (manual spot check) rises. Decide first how to check meaning without native speakers: BERTScore alone is a weak proxy for the manual ranking.
## Risks
Manual evaluation by native experts is the main ranking; low-resource languages (KA, HE, FA); idiom detection is not marked in the blind file; Codabench link not yet published.
## Model gating and licences (checked on the Hugging Face API, 2026-12-02)
- Ungated: Qwen/Qwen2.5-7B-Instruct (apache-2.0), Qwen/Qwen3-8B (apache-2.0), mistralai/Mistral-7B-Instruct-v0.3 (apache-2.0), unsloth/gemma-3-12b-it-bnb-4bit and unsloth/gemma-3-4b-it (mirrors, Gemma terms), LaBSE, bge-m3, facebook/fasttext-language-identification (cc-by-nc), cis-lmu/glotlid.
- Gated: google/gemma-3-12b-it and gemma-3-4b-it (manual), CohereLabs/aya-expanse-8b (auto, cc-by-nc), meta-llama/Llama-3.1-8B-Instruct (manual). The Kaggle session has no token, so these are not used.
- Known risk: Gemma-3 overflows in fp16 (bf16 recommended); T4 has no bf16.

