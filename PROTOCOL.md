# PROTOCOL: semeval2027-task04-par-parseme
Version: v1 (set at Khởi động; bump to v2 at Chốt). Frozen: NOT YET. Draft filled at Khởi động from the task page; user confirms and sets date/commit before the first selection run.

## Frozen evaluation protocol (changes go in the log below, never silently)
- Primary metric and tie-break: macro-average over languages of the official MWE-gated BERTScore (max over minimal/creative, 0 if no idiom token removed; `bert-base-multilingual-cased`), as the Codabench general leaderboard does. Tie-break: novel-word entropy (diversity). CAVEAT: the real ranking is the manual score by native experts (I doubled, S, G), which we cannot reproduce; the automatic score favours small edits and is only a proxy. Exploratory sanity check by a human/LLM reading on a few sentences per language is allowed but not a selection metric.
- Selection data and grouping (group by target / document / painting / scenario, never by row): the 13 `train.json` files (1,601 sentences on disk; page says 1,742: unverified). Group by idiom (lowercased text inside `[[ ]]`) within language, because the organizers state at most 50% of test idioms are seen in training. Sentences whose two references are both blank are dropped.
- Dev use: repeated grouped CV on train+dev for selection; the official dev is a second check only (yes/no): NO official dev exists. Only `train` (labelled) and a 2-3 sentence EN/FR `trial`. Use grouped CV on train only; a prompt-only system uses no training, so scoring the whole train set is allowed for it, but anything fine-tuned must be CV-ed.
- Seeds: exploration 3; candidates 5 (42, 123, 2024, 7, 99). Same seeds for every compared arm.
- Selection rule: adopt a change only if the mean gain exceeds 1 SD of the reference AND the paired CI excludes 0, on grouped CV and on official dev, same direction.
- Variant budget before Chốt: 8 (count every variant tried, failures included).
- Confirmatory hypotheses (at most 3): none yet (C0 is exploratory). Candidates: H1 few-shot examples from train beat zero-shot on gated BERTScore; H2 a stronger open model (7-9B) beats 1.5B; H3 idiom-aware prompting (identify idiom first) beats direct rewriting.
- Final-submission rule (which system, chosen how, fixed before any test score is seen): PROPOSED: the system with the best macro gated BERTScore on grouped CV, provided a native-speaker/LLM-free spot check on the languages we can read (FR, PT, EN, maybe PL/RO) shows no meaning drift; fixed before the blind test (early Jan 2027, unverified exact day). Open-weight, locally runnable models only (organizers discourage commercial LLMs).
- Official submission limits for this task: the page says there is a limit of submissions per system and of public submissions per system, but gives no numbers (UNVERIFIED). Submission is on Codabench (link not yet published on the page). Evaluation window 10-31 Jan 2027, possibly ending 22 Jan (page).
- Exploratory work is labelled exploratory and gets no p-values. Never use a leaderboard as a dev set.

## Change log (append only)
| Date | What changed | Why | Had results been seen? | Effect on conclusions |
|---|---|---|---|---|
| 2026-11-28 | Initial fill of empty fields (draft) | Khởi động | No (only C0 smoke numbers on 10 sentences x 3 languages) | none |
