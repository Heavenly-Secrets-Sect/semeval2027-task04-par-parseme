#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
mkdir -p "$OUT" "$WORK"
# keep everything the session prints, and on ANY failure leave a zip with it (the first bake-off died with exit 4 and no artifact)
exec > >(tee -a "$WORK/session.log") 2>&1
trap 'rc=$?; if [ $rc -ne 0 ] && ! ls "$OUT"/*.zip >/dev/null 2>&1; then ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . ) || true; fi' EXIT

# c1_smoke may run without a GPU only when ALLOW_NO_GPU=1 (local check on a tiny model); everything else needs one.
if ! nvidia-smi -L 2>/dev/null | grep -q GPU; then
  if [ "$STAGE" = "c1_smoke" ] && [ "${ALLOW_NO_GPU:-0}" = "1" ]; then echo "no GPU (allowed for local c1_smoke)"; else echo "no GPU" >&2; exit 2; fi
fi
PY="${PYTHON:-python}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
export PARPAR_DATA="${PARPAR_DATA:-$WORK/par-parseme}"
get_data() {  # task data is not in this repo: clone it into $PARPAR_DATA unless it is already there
  if [ ! -f "$PARPAR_DATA/tools/evaluate.py" ]; then
    rm -rf "$WORK/sharedtask-data"
    git clone --depth 1 https://gitlab.com/parseme/sharedtask-data.git "$WORK/sharedtask-data"
    rm -rf "$PARPAR_DATA"; cp -r "$WORK/sharedtask-data/par-parseme" "$PARPAR_DATA"
  fi
}

case "$STAGE" in
  smoke)
    nvidia-smi > "$WORK/gpu.txt"
    echo "session=$SESSION stage=$STAGE sha=${CI_SHA:-unknown}" > "$WORK/info.txt"
    ;;
  baseline)
    # Prompted open model on a labelled train sample; resume-safe (finished languages are reused).
    # Knobs: BASE_MODEL, BASE_N (sentences/lang, 0=all), BASE_SYSTEM (llm|copy), BASE_LANGS.
    get_data
    pip install -q bert-score regex jsonschema spacy sudachipy sudachidict_core
    python -m spacy download ja_core_news_sm
    cd "$REPO_DIR"
    PYTHONPATH=src python -m parpar run --system "${BASE_SYSTEM:-llm}" \
      --model "${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" -n "${BASE_N:-50}" --resume \
      --langs ${BASE_LANGS:-FR KA EL HE JA LV FA PL PT RO SL SV UK} --out "$WORK/baseline" --cycle C0
    ;;
  c1_fewshot_ban_rerank|c1_smoke)
    # C1 bake-off (see cycles.md C1). Resume-safe per model/language/arm: rerun the same stage to continue.
    # Knobs: C1_CONFIG, C1_SET (JSON merged over the config, e.g. '{"n_per_lang": 10}'), C1_SHARDS (1|2), SKIP_PIP=1.
    get_data
    if [ "$STAGE" = "c1_smoke" ]; then CFG="${C1_CONFIG:-configs/c1_smoke.json}"; else CFG="${C1_CONFIG:-configs/c1_fewshot_ban_rerank.json}"; fi
    C1OUT="$WORK/c1"
    if [ "${SKIP_PIP:-0}" != "1" ]; then
      # keep Kaggle's torch; transformers >= 4.51 is needed for Qwen3 and Gemma-3
      $PY -m pip install -q -U "transformers>=4.51" accelerate "bitsandbytes>=0.45" sentence-transformers \
        huggingface_hub bert-score regex jsonschema spacy sudachipy sudachidict_core
      $PY -m pip install -q fasttext-wheel || echo "fasttext unavailable: language-ID falls back to the script check" >&2
      $PY -m spacy download ja_core_news_sm
    fi
    cd "$REPO_DIR"
    export PYTHONPATH=src
    SETARGS=(); [ -n "${C1_SET:-}" ] && SETARGS=(--set "$C1_SET")
    NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU || true)
    if [ "${C1_SHARDS:-2}" = "2" ] && [ "$NGPU" -ge 2 ]; then   # 2 x T4: one process per GPU, models split by index
      for phase in generate judge; do
        [ "$phase" = "judge" ] && { CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 score --config "$CFG" --out "$C1OUT" ${SETARGS[@]+"${SETARGS[@]}"}; }
        CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 $phase --config "$CFG" --out "$C1OUT" --shard 0/2 ${SETARGS[@]+"${SETARGS[@]}"} & p0=$!
        CUDA_VISIBLE_DEVICES=1 $PY -m parpar c1 $phase --config "$CFG" --out "$C1OUT" --shard 1/2 ${SETARGS[@]+"${SETARGS[@]}"} & p1=$!
        wait $p0 || { echo "c1 $phase shard 0 failed" >&2; exit 4; }
        wait $p1 || { echo "c1 $phase shard 1 failed" >&2; exit 4; }
      done
    else
      $PY -m parpar c1 generate --config "$CFG" --out "$C1OUT" ${SETARGS[@]+"${SETARGS[@]}"}
      $PY -m parpar c1 score --config "$CFG" --out "$C1OUT" ${SETARGS[@]+"${SETARGS[@]}"}
      $PY -m parpar c1 judge --config "$CFG" --out "$C1OUT" ${SETARGS[@]+"${SETARGS[@]}"}
    fi
    $PY -m parpar c1 report --config "$CFG" --out "$C1OUT" ${SETARGS[@]+"${SETARGS[@]}"}
    [ -f "$C1OUT/metrics.csv" ] || { echo "no metrics.csv produced" >&2; exit 5; }
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . -x 'sharedtask-data/*' 'par-parseme/*' )
ls -l "$OUT"
