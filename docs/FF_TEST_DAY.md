# Par-PARSEME test day (FF round 2, stage `ff_test`)

System (frozen, PROTOCOL 2026-12-12): Qwen2.5-7B-Instruct nf4 + XLM-R-large `ban_tagger`, tagger fitted in ff-r1 and
stored in the private HF repo `kietnt0603/semeval2027-task04-par-parseme-finalfit` (`tagger_xlmr_s42/`).

## 0. Before the release (once ff-r1 is ingested)
- ff-r1 passed the PROTOCOL sanity rule: exit 0, `ff/tagger_fit/upload.json` ok, `ff/rehearsal/spans_report.json`
  agreement >= 0.95, `ff/rehearsal/report.md` (valid zip; garbage/copy <= 0.02; truncation <= 0.05),
  `ff/rehearsal/eval/metrics.csv` MACRO >= 75 (in-sample, sanity only).
- Note the rehearsal seconds per sentence (`report.md`, last column): test decode hours per shard is about
  (sentences per shard) x (s/sentence) / 3600. If that is over about 6 h, use the split (step 3b).

## 1. Where the blind test must be
The session takes the FIRST source that holds at least one `<LANG>/test.blind.json` (configs/ff_test.json `test_input.order`):
1. `env`: `FF_TEST_DIR` (manual runs only, the bot cannot set it).
2. `hf`: the PRIVATE Hugging Face **dataset** `kietnt0603/semeval2027-task04-par-parseme-test`. Use it when the
   test is NOT in the GitLab repo (e.g. a Codabench download): create it private, upload one folder per language with
   the organizers' file unchanged, e.g. `FR/test.blind.json`, `PT-BR/test.blind.json`, `EN/test.blind.json`.
   Folder names are kept in the submission; `PT-BR` is mapped to the PT prompts (other aliases: `ALIASES` in
   src/parpar/ff/inputs.py). Upload all languages before releasing (a partly filled dataset wins over GitLab).
   ```
   hf repo create kietnt0603/semeval2027-task04-par-parseme-test --repo-type dataset --private
   hf upload kietnt0603/semeval2027-task04-par-parseme-test <folder with LANG/test.blind.json> . --repo-type dataset
   ```
3. `gitlab`: nothing to do if the organizers push `par-parseme/<LANG>/test.blind.json` to
   gitlab.com/parseme/sharedtask-data (announced for early January): every session clones it fresh. Files up to three
   folders deep are found (e.g. `par-parseme/test/<LANG>/`); `trial/` and `tools/` are ignored.

Check locally first (seconds, no model): `git -C data/task-repo pull` (or download the files into a folder), then
`ls <dir>/*/test.blind.json`.

## 2. If the organizers published a format
Edit the `submission` block of `configs/ff_test.json` (no code change):
- `path_template`: member path in the zip (`{folder}`, `{folder_lower}`, `{lang}`, `{lang_lower}`), default
  `{folder}/test.system.json` (PARSEME 2.0 layout, UNVERIFIED for 2027).
- `zip_name`, `extra_files` (e.g. a description file), `require_all` (missing language = error).
- `org_validator`: their checker as a command, e.g. `["python", "{tools}/validate.py", "{file}"]`
  (`{tools}` = the clone's `par-parseme/tools`, `{file}` = one member, `{blind}` = its blind file).
Then `PYTHONPATH=src .venv/bin/python -m unittest tests/test_ff.py` (seconds).

## 3. Launch (owner)
a. One session (default): `cp configs/kaggle-run.ff_test.yml kaggle-run.yml`, commit, push, release `ff-r2`.
b. Split over two notebooks in parallel (slow queue or long estimate): same, but `sessions: [3, 4]` (language
   halves in `session_langs`); each session exits 0 with its half.
A session without any blind file exits 7 within minutes (nothing else runs). A rerun needs a new commit and the next
round number (`ff-r3`).

## 4. Package and validate locally (Mac, no model)
```
cd ~/Desktop/Workspace/message-talisman/bot && node --env-file=../.env scripts/fetch-results.mjs par-parseme --out <repo>/runs_inbox
cd <repo>
PYTHONPATH=src .venv/bin/python -m parpar ff package --from runs_inbox/.../ff_test_s2.zip \
    [--from runs_inbox/.../ff_test_s3.zip --from runs_inbox/.../ff_test_s4.zip] \
    --blind-dir <folder holding LANG/test.blind.json> --layout configs/ff_test.json --out outputs/ff/submission.zip
unzip -Z1 outputs/ff/submission.zip
```
Exit 0 = valid and all 15 languages present; 3 = valid but languages missing (decode them in another session and
add its zip with another `--from`); 1 = invalid. Read `ff/test/report.md` in the session zip (copy, garbage,
truncation, span missing, banned form left, wrong language per language) before uploading.

## 5. Fallbacks (PROTOCOL FF)
- Tagger download failed: the session refits it (job `tag_refit`, about 0.3 GPU-h); `report.json` says `refit`.
- Generator gate failed or the session stays queued 48 h after the release: same code off Kaggle (D5), no other model.
