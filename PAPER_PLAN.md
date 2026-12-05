# PAPER PLAN: semeval2027-task04-par-parseme (system description paper)
Written 2026-12-03, before C2 runs. This is the research design: research questions, hypotheses, tables and remaining rounds are fixed here before the results come in. Changes after results go in the change log at the end. Numbers marked [U] are unverified.

## 0. Three facts found while writing this plan (no GPU used; they change the plan)
They come from files already on disk: the organizers' `baseline-results/*/*.csv` and the C1b z3 `meta.json`/`persent.json`.
1. **The organizers' baseline is ahead of our best system on the proxy.** The baseline is gpt-oss, zero-shot, with predictions on train. The folder README says 120b and the task page says 20b [U]. Its official per-sentence `score_auto` on our exact C1b draws (seeds 42/123/2024, 13 x 25 per seed) gives a macro of **72.24**. Our z3 gets **60.56** on the same draws. On the full train set the baseline gets 71.2, with gate pass of about 0.80, against 0.70 for z3. The same CSVs also hold **native-expert manual scores**: 47.6 on our draws and 46.6 on the full train set (0-100). The FR CSV comes from a buggy run in which the idioms were highlighted in the input, so the FR row is unreliable. Checking that the CSV metric equals our scorer still needs a rescore (CPU, in c2-r1).
2. **Idiom identification is the bottleneck of z3.** For z3, the share of sentences where the LLM-found span overlaps the gold `[[ ]]` idiom (span-hit) is 0.53 over 13 languages x 75 sentences. When the span is right, the ban passes the gate **0.99** of the time. When it is wrong, the gate passes only **0.37**. HE has span-hit 0.20, the lowest, which is why HE is weakest; RO 0.36 and FR 0.41 are next lowest (the "weak languages" of C1c). The LLM span is a real substring of the source 87% of the time, so the LLM mostly picks the wrong expression (for example, it does not follow the PARSEME convention: NIDs like "musique sacrée"); it rarely hallucinates, except in HE (25%). Learning an annotation convention from labelled spans is a supervised, encoder-shaped problem.
3. **The automatic proxy mostly measures the gate.** On the 1,601 human-scored baseline outputs, Spearman correlation between gated BERTScore and the manual score is 0.51 overall. It is **0.30 among outputs that pass the gate**, and 0.38 at the language level (13 language means). 91% of gate failures get a human score of 0. Gate pass is therefore the lever that the automatic and the manual ranking share; BERTScore differences between outputs that pass the gate say little.

## 1. Task
Input: one sentence with exactly one idiom (VID/NID/AdjID). The idiom is **not marked** in the blind file. Output: a paraphrase in the same language in which the idiom no longer occurs and the meaning is kept (`test.system.json`: `{source_sent_id, prediction}`). There are 13 training languages: EL FA FR HE JA KA LV PL PT RO SL SV UK, with 1,601 usable sentences on disk (the page says 1,742), each with a minimal and a creative gold paraphrase. EN and IT appear in the test set only, with about 100 blind sentences per language. Main ranking: the manual native-expert score, macro over languages: 0 if the idiom is kept, else (2I+S+G)/4 normalised to 0-100. Codabench general leaderboard: MWE-gated BERTScore (mBERT, max over the two references), macro over languages. Diversity (variety, balance, entropy of novel words) is reported but not aggregated. We enter all 15 languages. Rules: open-weight, locally runnable models are preferred. Resources used to annotate the corpus must not be reused. The page says the PARSEME corpus "can be used to train paraphrasing systems" [U: the exact scope is unclear].

## 2. Paper type and working title
**Primary: PROPOSE-lite with a paradigm comparison.** The method is a fine-tuned multilingual encoder that finds the idiom (XLM-R token tagging trained on the gold `[[ ]]` spans). Its spans drive a hard logit ban on a prompted 7B model. It is compared with LLM-found spans and with gold (oracle) spans. A second paradigm row, QLoRA-SFT of the same 7B model on the gold paraphrase pairs, answers "prompting vs fine-tuning" on the same protocol. Why: fact 2 shows a large, measurable, cheap-to-attack bottleneck. It fits the owner's preferences (BERT-family training plus one LoRA row) and costs only a few GPU-hours.
**Fallback: REUSE + analysis.** If neither the encoder nor SFT beats z3, the paper still stands on findings that are already measured: why few-shot hurts (-17), what the ban does, that the gate is identification-bound (oracle row), and that the proxy tracks human scores weakly. Negative rows stay in the table.
Working title: *"Find It, Then Ban It: Idiom Identification Is the Bottleneck of Constrained Idiom Paraphrasing at Par-PARSEME"*. We add a team prefix later.

## 3. Research questions, hypotheses, contributions
- **RQ1 (paradigms, Table 1).** On one protocol, how do zero-shot and few-shot prompting, constrained (ban) prompting and QLoRA-SFT of Qwen2.5-7B compare with each other and with the organizers' gpt-oss baseline?
  - H1: SFT on gold pairs beats z3 by >= 3 points macro (seed-level CI lower bound > 0), because it learns the annotators' edit size. Diversity will be lower.
- **RQ2 (method, Table 2).** How much of the gap is idiom identification, and does a fine-tuned encoder identifier close it under the same ban?
  - H2a: the oracle-span ban (gold span plus z3 decoding) reaches >= 70 macro with gate >= 0.95, near the organizers' baseline.
  - H2b: encoder span-hit >= 0.70 (vs 0.53 for the LLM), and the encoder-span ban beats z3 by >= 4 macro, with the largest gains on HE/RO/FR.
- **RQ3 (analysis, Table 3 + Figure 1).** Why does few-shot hurt, and how far can the automatic proxy stand in for the manual score?
  - H3 (already observed, exploratory): few-shot raises copy rate and idiom retention (judge idiom-present rate 0.57 vs 0.33). The proxy's correlation with humans comes mostly from the gate (0.30 among gate passes).
- Contributions:
  1. A diagnosis: identification, not generation, limits constrained idiom paraphrasing (span-hit vs gate, oracle upper bound).
  2. A small encoder identifier plus a hard ban, compared with an LLM identifier and with SFT on a single protocol.
  3. A meta-evaluation of the gated BERTScore proxy against the organizers' native-expert scores.
  4. A negative result: few-shot demonstrations hurt by about 17 points, and rerank, diversity, language-specific prompts and more candidates give no gain.

## 4. Related work positioning
- Pilot task and data: Scholivet et al. 2026, MWE workshop (https://aclanthology.org/2026.mwe-1.33/). We reuse their metric code and diversity measures unchanged.
- Organizers' baseline: racai-ai/mwe_baseline (https://github.com/racai-ai/mwe_baseline), generic gpt-oss through Ollama. We reuse its released predictions and human scores as a reference row and for the meta-evaluation; that analysis is new.
- PARSEME MWE identification (the shared tasks 1.0-1.3; the 2.0 subtask 1) supplies the tagging formulation (BIO over idiom tokens with a multilingual encoder). We reuse the formulation; applying it as the front end of constrained paraphrasing is the new part.
- Lexically constrained decoding (banned-word lists, `bad_words_ids`; Hokamp & Liu 2017; Post & Vilar 2018). We reuse a negative constraint; the new part is the analysis showing that the constraint is only as good as its span.
- Idiom paraphrasing and simplification with LLMs (e.g. idiomatic-to-literal paraphrasing; few-shot prompting studies). Our finding that few-shot hurts goes against the usual result. [U: pick 2 citations at writing time.]
- Parameter-efficient fine-tuning (QLoRA, Dettmers et al. 2023): we reuse it as is, as the fine-tuning paradigm row.

## 5. MAIN RESULTS TABLE (Table 1)
Protocol (PROTOCOL.md C1b/C1c): 13 languages x 25 train sentences per draw, draws 42/123/2024 (a 5-draw confirmation in c2-r2 for the final pair). Systems that are trained use **grouped K-fold out-of-fold (OOF) predictions**, grouped by lowercased idiom; the folds are shared by every trained component. Columns: macro13 gated BERTScore (mean ± sd over draws), weak mean (HE/RO/FR), gate pass, copy / garbage / wrong-language (lingua), entropy and variety; per-language numbers go in the appendix. Significance: paired t over draws (df 2, the C1c rule) plus a sentence-cluster bootstrap. Generation is greedy, so it is deterministic: z3 reproduced to the digit in C1b and C1c. Run-to-run noise therefore comes from training, so trained rows get 3 training seeds before any claim (c2-r2).

| # | System | Paradigm | macro13 | Status |
|---|---|---|---|---|
| 1 | copy source | trivial | 0.00 (gate 0) | DONE (C0) |
| 2 | organizers' gpt-oss baseline (official predictions; manual 47.6) | zero-shot, large LLM | 72.24 (CSV); 71.87 +- 0.85 rescored with our scorer (gate 0.809) | DONE (CSV + rescore c2-r2 s1) |
| 3 | Qwen2.5-7B zero-shot (a1) | prompting | 59.32 (gate 0.693) | DONE C1b |
| 4 | Qwen2.5-7B 5-shot (a2) | prompting | 43.91 (0.497) | DONE C1b |
| 5 | Qwen2.5-7B zero-shot + LLM-span ban (z3, current candidate) | constrained prompting | 59.63 +- 1.25 (0.687; weak 46.57) under the c2-r2 budget (60.56 at the old 96-token cap) | DONE c2-r2 s1 (rerun) |
| 6 | **+ encoder-span ban (enc_span_ban = `ban_tagger`)** | encoder + constrained prompting | **79.09 +- 0.45** (gate 0.896; weak 75.84); vs z3 +20.14 [17.16, 23.09]; vs row 2 +7.14 [4.32, 9.91]; span-hit 0.84 | DONE c2-r2 s1; noise rerun s12 78.86 (-0.04 n.s.); draws 7/99 s13 80.84 vs z3 57.13 |
| 7 | Qwen2.5-7B QLoRA-SFT (sft = `sft_zs`) | fine-tuning | 41.20 +- 1.71 (gate 0.444; copy 0.092) | DONE c2-r2 s2-s4 (negative row) |
| 8 | QLoRA-SFT + encoder-span ban (sft_enc_ban = `sft_ban_tagger`) | fine-tuning + constraint | 76.88 +- 1.08 (gate 0.845; copy 0.002); vs z3 +18.11; vs row 6 -2.03 [-3.93, -0.17] | DONE c2-r2 s2-s4 |
| 9 | oracle-span ban (gold span, z3 decoding; `ban_gold`) | upper bound, not a system | 89.22 +- 0.39 (gate 0.998); vs row 6 +10.00 [8.12, 12.03]; draws 7/99 88.70 | DONE c2-r2 s1, s13 |

Counts: DONE 9, BUILT 0, RUNNING 0, TODO 0 (c2-r2 ingested 2026-12-04; c2-r3/c2-r4 ingested 2026-12-05; exploratory rows BUILT in c2-r5: gpt-oss-20b-mxfp4 ban_tagger draw 42, mDeBERTa ban_tagger_mdeb). Exploratory status after c2-r3/c2-r4: Llama-3.1-8B QLoRA-SFT DONE (c2-r3 s5-s7): sft_ban_tagger 76.10 +- 0.41 (garbage 0.081 -> fails rule (c); -2.60 [-4.45, -0.73] vs row 6; -0.57 n.s. vs row 8, cross-round), sft_zs 40.64 (copy 0.098, negative); Aya-Expanse-8B rerun (c2-r3 s10, no hub kernels) 79.35 vs same-session Qwen 78.70, +0.22 [-1.53, 2.00] (rule d not met); Llama-3.1-8B rerun (s9) 76.03 vs 78.40, -2.32; gpt-oss-20b-mxfp4 + ban_tagger BUILT c2-r5 s15/s16 (draw 42 only, EXPLORATORY, split by language shards over 2 sessions with a same-shard Qwen2.5-7B ref; draws 123/2024 only if draw 42 >= ref - 2.0; fp16 candidate dropped, estimator fixed); mDeBERTa ban_tagger_mdeb BUILT c2-r5 s17 (cause found: transformers 5.x dtype "auto" loaded the mostly-fp16 checkpoint with fp16 parameters; taggers now load fp32 with a load check; c2-r2 s12 number void). Status after c2-r2: Qwen2.5-14B ban_tagger 77.55 / z3 62.86 DONE (s8); Llama-3.1-8B ban_tagger 76.08 / z3 55.93 DONE (s9, KA truncated up to 88%); Aya-Expanse-8B ban_tagger 78.86 / z3 69.03 DONE (s10); none replaces Qwen2.5-7B (rule d); ORACLE oracle_lex_tagger 79.63 DONE; mDeBERTa ban_tagger_mdeb FAILED (tagger collapsed, fp16 NaN; 50.17 is not a result); Llama-3.1-8B QLoRA-SFT FAILED (hub-kernel fetch offline, fixed b247bf8; pending c2-r3); gpt-oss-20b-mxfp4 ban_tagger FAILED (wrong MXFP4 guard, fixed 8f794ab; pending c2-r4-s11.14). Row 5 (z3) is rerun in c2-r2 under the new generation budget (C1b/C1c numbers used a 96-token cap). Exploratory rows BUILT in c2-r2: QLoRA-SFT Llama-3.1-8B-Instruct (sft_zs, sft_ban_tagger; s5-s7); gpt-oss-20b + encoder-span ban (headline comparison with row 2; s11/s14). Exploratory rows built in c2-r1 for the appendix: Qwen2.5-14B, Llama-3.1-8B (or Mistral-7B), Aya-Expanse-8B (or Qwen2.5-7B), gpt-oss-20b (if it loads), each with z3 and `ban_tagger`. The rows are kept to what a reviewer expects. Rerank z4 (60.69), the f1 meaning filter (60.39), Qwen3-8B (55.29) and the repaired few-shot a2b (46.81) move to the ablation and appendix tables. Note that row 2 is a different and much larger model whose predictions were made on train; we present it as a reference, not as an equal-compute baseline.

## 6. Ablation and analysis tables
- **Table 2 (RQ2), identifier ablation under the same z3 decoding.** Rows: no ban (a1 59.32, DONE); LLM span (z3 60.56, span-hit 0.53, gate 0.70; DONE, span-hit computed 2026-12-03 from the C1b zip); encoder span, train-only (BUILT c2-r1 s1: XLM-R-large `ban_tagger`; second encoder mDeBERTa-v3-base `ban_tagger_mdeb` BUILT s5, exploratory); ORACLE lexicon + encoder span (BUILT s1 as `oracle_lex_tagger`: lexicon of the other gold annotations of the same idiom, leave-one-sentence-out; an upper bound reported next to the oracle span, NOT a system row and in no selection rule, because under idiom-grouped folds every hit is gold from the held-out fold; a train-fold lexicon never fires); oracle span (BUILT s1 `ban_gold`). Run-to-run noise of the encoder row: s5 retrains the tagger (BUILT). Columns: span-hit and token F1 per language, gate, macro13, weak mean. Optional, c2-r2 only if the encoder wins: a leave-one-language-out encoder for HE, RO and FR, which simulates the test-only EN and IT.
- **Table 3 (RQ1/RQ3), prompting ablations already run (all DONE).** Columns: few-shot vs repaired few-shot (a2b 46.81), rerank z4 60.69 and z4_nodiv 60.50, language-specific prompts h1 59.07 and h2 59.45, n4/n8 candidates 59.90/59.60, meaning filter f1 60.39 with drift 0.236 -> 0.137, Qwen3-8B z3 55.29. One line each with its CI; the message is that nothing beats z3 on generation-side changes.
- **Table 4 (RQ3), proxy vs human (DONE, CPU, from the organizers' CSVs).** Spearman correlation of gated BERTScore with the manual total: 0.51 over all sentences, 0.30 among gate passes, 0.38 across language means; per-language rho from 0.35 (PT) to 0.76 (HE); 91% of gate failures get a manual score of 0; correlations with I/S/G are 0.43/0.51/0.48. Optional, drop if over budget: e5 cosine (the meaning-filter signal) against the human S and I scores, CPU in c2-r1.
- **Figure 1 (RQ2/RQ3, DONE).** Gate pass split by span hit or miss, per language (0.99 vs 0.37), with HE highlighted.
- **Analysis paragraph (RQ3, no GPU).** Read 30 paired a1/a2 outputs (FR/PT/RO, which we can read; HE with an LLM reading labelled exploratory) to confirm that few-shot copies the idiom, plus 30 enc-ban vs z3 outputs. Error taxonomy: wrong span, idiom kept, meaning drift, register.
- **Appendix.** Per-language tables, diversity (entropy/variety/balance) for every row, prompts, hyperparameters, compute.

## 7. Trial submission
No Codabench link yet (checked on the task page on 2026-12-03: "in a few weeks"). The submission limits have no numbers. There is no dev phase, only 2-3 EN/FR trial sentences. Plan:
1. Now, no GPU: write the submission script. It reads `test.blind.json` for 15 languages, runs the frozen system, writes `<LANG>/test.system.json`, checks the result with the organizers' schema and our `validate`, and zips it. Test it on `train.blind.json`, with the FR trial file as the smoke input.
2. When Codabench opens: if a practice phase exists, submit the z3 predictions on the trial/train.blind sample only to check the format. Never use it as a dev set.
3. The final file (the 10-31 Jan window; we plan as if the deadline were 22 Jan) is one submission of the system frozen before the blind test. The zip layout is [U] until the Codabench page appears.

## 8. Remaining experiment plan (cycle C2; tags per the runbook)
Budget: about 16 session-hours have been spent so far (C1 + C1b + C1c, including failed rounds). The ledger's 15 GPU-h envelope is stale. This plan needs about 9-11 more, inside the 15-25 per remaining cycle.

**c2-r0, smoke (about 0.3 h).** Real XLM-R-large on FR+HE, 2 folds x 1 epoch. Real Qwen2.5-7B QLoRA, 20 steps on FR, plus decoding of 3 sentences per arm. This checks fp16 loss scaling (no bf16 on T4) and the OOF file layout.

**c2-r1, one release with 2 parallel sessions (about 4.5 GPU-h; decide on it before 9 Dec).**
- **Session 1, identifier + decode-only arms (about 1.5 h).**
  - `span_xlmr`: xlm-roberta-large BIO tagger on the gold `[[ ]]` spans of all 13 languages jointly. Grouped 5-fold by idiom, 3 training seeds, fp16, about 10 epochs. It outputs one span per sentence: the highest-scoring contiguous run of idiom tokens, falling back to the LLM span if empty. Report span-hit and token F1 per language against the LLM (0.53).
  - `lex_span`: a lexicon of train idioms (lemma-free, lowercase surface forms) from the training folds only, checked before the encoder.
  - Decode arms on draws 42/123/2024, with z3 decoding unchanged except the span source: `z3_control`, `enc_span_ban`, `lexenc_span_ban`, `oracle_span_ban`.
  - CPU: rescore the organizers' baseline JSONs with our scorer, to confirm row 2.
- **Session 2, QLoRA-SFT (about 3 h).**
  - Qwen2.5-7B-Instruct with 4-bit nf4, fp16 compute, r=16, all linear layers, 2 epochs, lr 2e-4, max length 256, gradient checkpointing.
  - Training data: both references as separate pairs; blank references dropped.
  - Grouped 3-fold OOF with the same idiom grouping, one fold per GPU process, training seed 1.
  - Arms: `sft` (greedy, plain zero-shot instruction) and `sft_enc_ban` (span from session 1's fold files, which session 2 needs, so it runs after s1 or recomputes the encoder spans itself; the code decides).
  - Fallback if fp16 QLoRA gives NaN: Qwen2.5-3B fp16 LoRA, with the change recorded.
- Kill and decision rules, fixed now:
  - (a) The encoder survives if span-hit is > 0.60 AND `enc_span_ban` minus z3 has its draw-level CI lower bound > 0 on macro13. Otherwise Table 2 still reports it as negative, and z3 stays the candidate.
  - (b) If `oracle_span_ban` is < z3 + 5, identification is not the bottleneck after all: drop the PROPOSE frame and use the fallback.
  - (c) SFT goes to c2-r2 only if `sft` or `sft_enc_ban` is >= z3 with copy <= 0.02, garbage <= 0.01, and `mp_below_tau` not more than 0.05 above z3. Otherwise it is a single-seed negative paradigm row, labelled as such.
  - In every case, the mandatory side metrics go next to every score.

**c2-r2 (about 4-5 GPU-h, week of 14 Dec).**
- 3 training seeds for every trained row that survived. This covers the noise rule: greedy decoding is deterministic, so noise comes from training.
- 5-draw confirmation (42/123/2024/7/99) of the best system against z3.
- If the encoder wins: leave-one-language-out encoder for HE, RO and FR (the EN/IT proxy).
- If SFT survives: `sft_min` (minimal references only) as one target ablation.
- Freeze rule: the best system that passes the side-metric limits and beats z3 with CI lower bound > 0 over 5 draws. Otherwise freeze z3, plus f1 if the reading of 30 paired outputs favours it.

**c3-r1 (January, about 1.5 h).** Blind test, 15 languages, frozen system, one session plus a spare account.

## 9. Risks, fallback, owner decisions
- **R1.** The encoder does not beat the LLM span. 120 sentences per language is little, and 50% of test idioms are unseen. Mitigations: joint multilingual training, the lexicon arm, and the oracle row that still quantifies the bottleneck. Fallback: the REUSE + analysis paper (section 2).
- **R2.** The proxy can rise while the manual score does not: the proxy correlates with humans at only 0.30 among gate passes. The argument for the encoder rests on gate pass, which humans share (91% of gate failures get 0). SFT gains that come from the BERTScore style match are weaker evidence; we say so.
- **R3.** QLoRA fp16 instability on T4: there is a 3B fallback. The trained components are new code paths, so the smoke round is mandatory.
- **R4.** Row 2 makes our best system look weak. Row 2 is a far larger model; we present it as a reference and report the per-language numbers honestly.
- **R5.** The rules: (i) training the identifier on the train `[[ ]]` spans is ordinary use of the training data; (ii) the PARSEME corpus is the source of these sentences, so using it as extra identifier data (not planned) would need explicit OK and train-id exclusion. Using the organizers' human scores for analysis only is safe; using them to train a system is not planned [U whether allowed].
- **Owner must decide:**
  1. Launch c2-r1 (about 4.5 GPU-h, reversing the earlier "no more GPU" advice because of facts 0.1-0.2), or freeze z3 and write the REUSE paper on the free analyses only.
  2. Whether the QLoRA-SFT row is worth about 3 GPU-h. It is optional for the paper, since the encoder story stands without it, but it is the owner's preferred paradigm.
  3. Whether to ask the organizers on the mailing list: which baseline model was used (20b vs 120b), what the submission limits are, and whether using the PARSEME corpus to train the identifier is allowed.

## 10. Paper skeleton (5 pages + references)
- **Introduction (0.6 p).** The task, the finding that the gate depends on identification, and the contributions. Results headline: macro vs the organizers' baseline, and the manual rank when it is known.
- **Background (0.4 p).** Par-PARSEME data, the metric and the manual rubric, the pilot task.
- **System (1.0 p).** The z3 prompt plus the hard ban; the encoder identifier (BIO, XLM-R, span selection, lexicon); QLoRA-SFT; the EN/IT handling.
- **Experimental setup (0.6 p).** Draws, grouped OOF folds, seeds, statistics, side metrics, compute (2xT4, 4-bit, fp16).
- **Results (1.0 p).** Table 1 (paradigms), Table 2 (identifier ablation and oracle), official test results.
- **Analysis (0.9 p).** Why few-shot hurts; Table 4 (proxy vs human); Figure 1 (span-hit vs gate); per-language view with HE; error taxonomy.
- **Conclusion (0.2 p).**
- **Limitations (0.3 p, not counted).** No native speakers; the proxy is not the manual score; 25 sentences per draw; one generator family; EN/IT have no dev data; the organizers' baseline is not equal-compute.

## Change log
| Date | Change | Results seen? |
|---|---|---|
| 2026-12-03 | First plan. Facts 0.1-0.3 were computed from on-disk files: the organizers' CSVs and the C1b z3 meta.json. | C1/C1b/C1c seen; C2 not run |
| 2026-12-03 | C2 built for the owner's big round: c2-r1 now runs 5 folds and 3 training seeds for every trained row (the c2-r2 seed work folded in), adds exploratory generator rows (Qwen2.5-14B, Llama-3.1-8B/Mistral, Aya-Expanse-8B/Qwen, gpt-oss-20b), a second encoder (mDeBERTa) and a rerun of `ban_tagger`; the lexicon is leave-one-sentence-out; primary CI = sentence-cluster bootstrap (PROTOCOL C2). Row statuses TODO -> BUILT | No C2 result |
| 2026-12-03 | Review fixes before any C2 run: the lexicon row is an ORACLE (`oracle_lex_tagger`), not a system; generator rows are compared with a same-session Qwen2.5-7B `ban_tagger` (identical spans); s5 tagger seed + 1000 for the noise rerun | No C2 result |
| 2026-12-04 | c2-r1 ingested: all 8 sessions failed on the BERTScore model id (huggingface-hub 2.5.0, legacy alias 404). Rows 2, 6-9 FAILED; tagger span-hit 84.6 +- 0.6 (H2b span-hit part met); SFT predictions unscored, sft_zs copy 0.06-0.08. Found: `max_new_tokens` 96 truncates KA/EL outputs in every arm (z3 included). No change to RQs or rules | Partial (no scores) |
| 2026-12-04 | c2-r2 built: scorer fixed (namespaced mBERT, num_layers 9), generation budget raised for every arm (z3 rerun; absolute macro13 not comparable with C1-C1c), Llama-3.1-8B SFT exploratory row, draws 7/99 for the Qwen2.5-7B pair, gpt-oss-20b + tagger ban as headline comparison (exploratory). RQs and rules unchanged | No C2 score |
| 2026-12-04 | c2-r2 ingested (9/14 sessions): rows 2, 5-9 DONE. Rule (a) encoder survives, (b) oracle gain +30.15, (c) SFT passes vs z3 but is below row 6, (d) keep Qwen2.5-7B. Row 6 beats the organizers' rescored baseline by +7.14 on the proxy. No change to RQs or rules | ban_tagger 79.09, z3 59.63, org 71.87 |
| 2026-12-05 | c2-r3 + c2-r4 ingested: Llama-3.1-8B SFT exploratory row DONE (fails rule (c) on garbage); Aya/Llama decode reruns confirm rule (d) (no replacement); gpt-oss-20b row still TODO (deadline skip on T4, sharding needed); mDeBERTa fp16 diagnosis withdrawn. No change to RQs or rules | Llama SFT 76.10, Aya 79.35 vs ref 78.70 |
| 2026-12-05 | c2-r5 built: gpt-oss-20b-mxfp4 ban_tagger on draw 42 only (exploratory; two sessions by language shards, same-shard Qwen ref; continuation rule draws 123/2024 iff draw 42 >= ref - 2.0, PROTOCOL change log); mDeBERTa rerun after the fp32 load fix (cause: transformers 5.x dtype auto + fp16 checkpoint). Table 2 encoder row mDeBERTa and the gpt-oss headline row stay exploratory. No change to RQs or rules | No gpt-oss score, no valid mDeBERTa score |
