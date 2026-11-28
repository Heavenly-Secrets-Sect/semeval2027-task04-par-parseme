#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"

nvidia-smi -L | grep -q GPU || { echo "no GPU" >&2; exit 2; }

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ;;
  baseline)
    # Prompted open model on a labelled train sample; resume-safe (finished languages are reused).
    # Knobs: BASE_MODEL, BASE_N (sentences/lang, 0=all), BASE_SYSTEM (llm|copy), BASE_LANGS.
    REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
    export PARPAR_DATA="${PARPAR_DATA:-$WORK/par-parseme}"
    if [ ! -f "$PARPAR_DATA/tools/evaluate.py" ]; then   # task data is not in this repo
      rm -rf "$WORK/sharedtask-data"
      git clone --depth 1 https://gitlab.com/parseme/sharedtask-data.git "$WORK/sharedtask-data"
      rm -rf "$PARPAR_DATA"; cp -r "$WORK/sharedtask-data/par-parseme" "$PARPAR_DATA"
    fi
    pip install -q bert-score regex jsonschema spacy sudachipy sudachidict_core
    python -m spacy download ja_core_news_sm
    cd "$REPO_DIR"
    PYTHONPATH=src python -m parpar run --system "${BASE_SYSTEM:-llm}" \
      --model "${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" -n "${BASE_N:-50}" --resume \
      --langs ${BASE_LANGS:-FR KA EL HE JA LV FA PL PT RO SL SV UK} --out "$WORK/baseline" --cycle C0
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . -x 'sharedtask-data/*' 'par-parseme/*' )
ls -l "$OUT"
