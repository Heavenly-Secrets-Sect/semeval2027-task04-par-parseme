# semeval2027-task04-par-parseme

System for **SemEval-2027 Task 4: Par-PARSEME idiom paraphrasing**.

- Task page: https://unidive.lisn.upsaclay.fr/doku.php?id=other-events:par-parseme
- Protocol, cycles and runs: see `PROTOCOL.md`, `cycles.md`, `runs.csv`
- Run on Kaggle: publish a release (pre-release = dry run only); see `kaggle-run.yml`

Task data is not in this repo. Download it from the task page into `data/` (git-ignored).

## Quick start (Mac, Apple Silicon)
```
git clone --depth 1 https://gitlab.com/parseme/sharedtask-data.git /tmp/sd
mkdir -p data/task-repo && cp -r /tmp/sd/par-parseme data/task-repo/    # git-ignored
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download ja_core_news_sm
export PYTHONPATH=src
# copy baseline + prompted Qwen2.5-1.5B on 10 sentences x 3 languages, scored, rows appended to runs.csv
.venv/bin/python -m parpar run --system llm --langs FR PL JA -n 10 --out outputs/c0 --log-runs runs.csv
.venv/bin/python -m parpar validate outputs/c0/FR/test.system.json --blind data/task-repo/par-parseme/FR/train.blind.json
.venv/bin/python -m unittest discover -s tests
```
`run` writes `outputs/<name>/<LANG>/test.system.json` (official prediction format) plus `scores.json`.
Scoring reuses the organizers' `tools/evaluate.py` unchanged (gate + BERTScore). Their diversity library
`diversutils` does not compile on Apple Silicon, so `src/parpar/metrics.py` injects a pure-python stand-in
(verified against the numbers printed in the organizers' README). Only works on labelled splits
(`train`, `trial`); for the blind test, only generation + `validate` apply.

Kaggle (when a release is made; `kaggle-run.yml` stays on `STAGE=smoke` until you change it):
`STAGE=baseline BASE_N=50 bash run_kaggle.sh <session>` (resume-safe, one zip in `$CI_OUTPUT_DIR`).

## Results
C0 smoke only (10 sentences per language, one deterministic run, not a dev estimate): see `cycles.md`.
