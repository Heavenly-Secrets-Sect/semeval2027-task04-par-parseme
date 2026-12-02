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

## C1 bake-off (stage `c1_fewshot_ban_rerank`)
Arms per model and language (13 languages x 50 train sentences, seed 42): `a1_zeroshot`, `a2_fewshot` (5 same-language shots),
`a3_ban` (5-shot + logit ban on the first subword of every idiom component and inflection; the idiom is found by a first LLM pass),
`a4_rerank` (arm 3 + 8 sampled candidates, reranked by an MWE-absence check on all content forms, LaBSE similarity floor,
back-translation-to-English verifier and a diversity term), ablations `a4_nobt`, `a4_nodiv`; optional `a5_steer_a<alpha>`
(MWE-suppression steering, off by default). Models and judges are set in `configs/c1_fewshot_ban_rerank.json`
(Qwen2.5-7B-Instruct, Gemma-3-12B mirror, Qwen3-8B; all ungated; official Gemma-3 and Aya-Expanse are gated).
```
export PYTHONPATH=src
# local smoke on a tiny ungated model (Mac, no GPU): generate -> score -> judge -> report
ALLOW_NO_GPU=1 SKIP_PIP=1 PYTHON=.venv/bin/python STAGE=c1_smoke bash run_kaggle.sh 1
# phases one by one
.venv/bin/python -m parpar c1 generate --config configs/c1_smoke.json --out outputs/c1_smoke   # also: score, judge, report, all
# Kaggle (2xT4, after a release and with kaggle-run.yml changed by hand; resume-safe, one zip):
STAGE=c1_fewshot_ban_rerank bash run_kaggle.sh <session>    # C1_SET='{"n_per_lang": 10}' shrinks it, C1_SHARDS=1 uses one GPU
```
Outputs in the zip (`c1/`): `<model>/<arm>/<LANG>/test.system.json` (schema-valid), `metrics.csv` (per model, arm, language and
MACRO: gated BERTScore, gate pass, diversity, garbage/copy/wrong-language rates, judge I/S/G and manual, extraction F1),
`calibration.csv` (judge and verifier AUC per corruption), `decisions.json` (kill criteria), `runs_rows.csv`, `gating*.json`.
Always read the gate, garbage and wrong-language columns next to BERTScore. Code: `src/parpar/c1/`.

## Results
C0 smoke only (10 sentences per language, one deterministic run, not a dev estimate): see `cycles.md`. C1 is implemented and smoke-tested locally; not yet run on Kaggle.
