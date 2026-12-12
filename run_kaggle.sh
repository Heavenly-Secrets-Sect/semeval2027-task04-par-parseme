#!/usr/bin/env bash
# One Kaggle session. Contract: resume-safe, exactly one zip in $CI_OUTPUT_DIR, non-zero exit on failure.
# Launcher clones the repo into /kaggle/temp/repo; nothing is installed yet.
set -euo pipefail
# ---- harness (mandatory since Task 12 c2-r2): absolute session clock taken FIRST ----
SESSION_T0="${SESSION_T0:-$(date +%s)}"; export SESSION_T0
BUDGET_HOURS="${BUDGET_HOURS:-11.5}"; export BUDGET_HOURS      # the bot sets Kaggle's hard limit to budget + 0.5 h (12 h cap)
HARD_STOP=$(awk -v t="$SESSION_T0" -v b="$BUDGET_HOURS" 'BEGIN{printf "%d", t + (b - 1.25) * 3600}'); export HARD_STOP
SESSION="${1:?session}"
STAGE="${STAGE:-smoke}"
OUT="${CI_OUTPUT_DIR:-/kaggle/working}"
WORK="${CI_WORK_DIR:-/kaggle/temp/work}"
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT" "$WORK"
# keep everything the session prints, and on ANY failure leave a zip with it (the first bake-off died with exit 4 and no artifact)
exec > >(tee -a "$WORK/session.log") 2>&1
echo "== session $SESSION stage $STAGE t0 $SESSION_T0 budget ${BUDGET_HOURS}h HARD_STOP in $(( HARD_STOP - $(date +%s) ))s"
final_zip() {  # $1 = zip name: results/logs only (no data, weights, caches), written atomically
  PYTHONPATH="$REPO_DIR/src" "${PYTHON:-python}" -m parpar.c2.harness zip "$WORK" "$OUT/$1" >/dev/null 2>&1 ||
    ( cd "$WORK" && zip -qr "$OUT/.$1.tmp" . -x 'sharedtask-data/*' 'par-parseme/*' '*.safetensors' '*.bin' '*.pt' && mv -f "$OUT/.$1.tmp" "$OUT/$1" ) || true
}
finish() {
  local rc=$?
  trap - EXIT
  case "$STAGE" in
    c2|c2_smoke|ff_fit|ff_test|ff_smoke)  # final zip replaces the partial one: <stage>_s<k>.zip on success, <stage>_s<k>_FAILED.zip otherwise
      if [ "$rc" -eq 0 ]; then final_zip "${STAGE}_s${SESSION}.zip"; else final_zip "${STAGE}_s${SESSION}_FAILED.zip"; fi
      [ -n "$(ls "$OUT"/"${STAGE}_s${SESSION}"*.zip 2>/dev/null | grep -v _partial)" ] && rm -f "$OUT/${STAGE}_s${SESSION}_partial.zip"
      ls -l "$OUT" || true ;;
    *)  # older stages: c1b_night and c1c_night keep a rolling zip named like the final one; on failure it is replaced
      if [ "$rc" -ne 0 ]; then
        case "$STAGE" in c1b_night|c1c_night) rm -f "$OUT/${STAGE}_s${SESSION}.zip" ;; esac
        if ! ls "$OUT"/*.zip >/dev/null 2>&1; then ( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}_FAILED.zip" . -x "sharedtask-data/*" "par-parseme/*" ) || true; fi
      fi ;;
  esac
  exit "$rc"
}
trap finish EXIT
on_term() {  # forward to the driver (it kills its job groups and writes the partial zip), wait at most 60 s, then zip
  echo "!!!!!! TERM/INT received by run_kaggle.sh: stopping the driver and zipping what exists" >&2
  if [ -n "${DRV:-}" ]; then
    kill -TERM "$DRV" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$DRV" 2>/dev/null || break; sleep 1; done
  fi
  exit 143
}
trap on_term TERM INT

# c1_smoke may run without a GPU only when ALLOW_NO_GPU=1 (local check on a tiny model); everything else needs one.
if ! nvidia-smi -L 2>/dev/null | grep -q GPU; then
  if [ "$STAGE" = "c1_smoke" ] && [ "${ALLOW_NO_GPU:-0}" = "1" ]; then echo "no GPU (allowed for local c1_smoke)"; else echo "no GPU" >&2; exit 2; fi
fi
PY="${PYTHON:-python}"
export PARPAR_DATA="${PARPAR_DATA:-$WORK/par-parseme}"
get_data() {  # task data is not in this repo: clone it into $PARPAR_DATA unless it is already there
  if [ ! -f "$PARPAR_DATA/tools/evaluate.py" ]; then
    rm -rf "$WORK/sharedtask-data"
    git clone --depth 1 https://gitlab.com/parseme/sharedtask-data.git "$WORK/sharedtask-data"
    rm -rf "$PARPAR_DATA"; cp -r "$WORK/sharedtask-data/par-parseme" "$PARPAR_DATA"
  fi
}

# c2 environment (also used by the FF stages, pinned to the last good round c2-r4/c2-r5): HF cache on /kaggle/temp,
# task data, exact pins (never -U), pip freeze in the zip, torch unchanged, pins and image packages checked (exit 5)
c2_env() {
    # Hugging Face cache on the large scratch disk, outside $WORK (never zipped); the driver deletes big snapshots
    # as soon as no pending job needs them
    if [ -d /kaggle/temp ]; then export HF_HOME="${HF_HOME:-/kaggle/temp/hf}"; fi
    if [ -n "${HF_HOME:-}" ]; then export HF_HUB_CACHE="$HF_HOME/hub"; mkdir -p "$HF_HUB_CACHE"; fi
    echo "== HF cache: ${HF_HUB_CACHE:-default}; free disk: $(df -h "${HF_HOME:-$HOME}" 2>/dev/null | tail -1)"
    get_data
    if [ "${SKIP_PIP:-0}" != "1" ]; then
      # hardening: exact pins, never -U (c2-r1 died on an -U upgrade of huggingface_hub); a failed install stops the
      # session at once; the full `pip freeze` goes into the result zip
      PIPLOG="$WORK/pip_install.log"
      TORCH_BEFORE=$($PY -c "import torch; print(torch.__version__)" 2>/dev/null || echo none)
      echo "== torch before pip: $TORCH_BEFORE"
      $PY -m pip install -q -r "$REPO_DIR/requirements-kaggle-c2.txt" >"$PIPLOG" 2>&1 || {
        tail -30 "$PIPLOG" >&2; echo "!!!!!! pip install of requirements-kaggle-c2.txt failed" >&2; exit 5; }
      grep -iE "error|incompatible" "$PIPLOG" || true
      $PY -m spacy download ja_core_news_sm >>"$PIPLOG" 2>&1 || { echo "!!!!!! ja_core_news_sm download failed" >&2; exit 5; }
      $PY -c "import google.protobuf, sentencepiece" 2>/dev/null || echo "WARN protobuf/sentencepiece missing in the image: the mDeBERTa gate will show it" >&2
      if grep -q gpt-oss "$REPO_DIR/$CFG"; then  # gpt-oss MXFP4 kernels need triton >= 3.4 (log; pinned install only if older)
        TRV=$($PY -c "import triton; print(triton.__version__)" 2>/dev/null || echo "0")
        echo "== triton $TRV"
        if ! $PY -c "import sys; v=tuple(int(x) for x in '$TRV'.split('.')[:2]); sys.exit(0 if v >= (3, 4) else 1)"; then
          $PY -m pip install -q "triton==3.5.0" >>"$PIPLOG" 2>&1 || echo "WARN triton==3.5.0 not installed: the gpt-oss gate will fail" >&2
          $PY -c "import torch; (torch.ones(2, device='cuda') * 2).sum().item()" >/dev/null 2>&1 || {
            echo "!!!!!! torch broken after the triton install: restoring triton $TRV" >&2; $PY -m pip install -q "triton==$TRV" || true; }
        fi
      fi
    fi
    $PY -m pip freeze > "$WORK/pip_freeze.txt" 2>/dev/null || true
    if [ -n "${TORCH_BEFORE:-}" ]; then  # the image's torch must survive the pinned install untouched
      TORCH_AFTER=$($PY -c "import torch; print(torch.__version__)" 2>/dev/null || echo none)
      [ "$TORCH_AFTER" = "$TORCH_BEFORE" ] || { echo "!!!!!! pip changed torch $TORCH_BEFORE -> $TORCH_AFTER" >&2; exit 5; }
    fi
    # every pin must be what is installed (a resolver side effect would otherwise go unnoticed)
    $PY - "$REPO_DIR/requirements-kaggle-c2.txt" <<'PYEOF' || { echo "!!!!!! installed versions differ from the pins" >&2; exit 5; }
import sys, re
from importlib.metadata import version
bad = []
for line in open(sys.argv[1]):
    m = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s#]+)", line)
    if m:
        got = version(m.group(1))
        print(f"== pin {m.group(1)}=={m.group(2)} installed {got}")
        if got != m.group(2):
            bad.append(m.group(1))
sys.exit(1 if bad else 0)
PYEOF
    # c2-r5: the image packages the stage depends on (torch/triton for gpt-oss MXFP4, sentencepiece/protobuf for
    # mDeBERTa) must be what c2-r4 ran (requirements-kaggle-image.txt); a changed image stops the session at once
    $PY - "$REPO_DIR/requirements-kaggle-image.txt" <<'PYEOF' || { [ "${ALLOW_IMAGE_DRIFT:-0}" = "1" ] && echo "WARN image drift allowed (ALLOW_IMAGE_DRIFT=1)" >&2; } || { echo "!!!!!! Kaggle image differs from c2-r4 (requirements-kaggle-image.txt)" >&2; exit 5; }
import sys, re
from importlib.metadata import version, PackageNotFoundError
bad = []
for line in open(sys.argv[1]):
    m = re.match(r"\s*([A-Za-z0-9_.-]+)==([^\s#]+)", line)
    if m:
        try:
            got = version(m.group(1))
        except PackageNotFoundError:
            got = "missing"
        print(f"== image {m.group(1)}=={m.group(2)} installed {got}")
        if got != m.group(2):
            bad.append(m.group(1))
sys.exit(1 if bad else 0)
PYEOF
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
      $PY -m pip install -q -U "transformers>=4.56" accelerate "bitsandbytes>=0.45" sentence-transformers \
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
  c1b_night)
    # C1b night round (see cycles.md C1b). Session 1 = Qwen2.5-7B (zero-shot + ban + rerank vs few-shot arms),
    # session 2 = Qwen3-8B (same protocol, own session; falls back to another ungated 8B if its smoke gate fails).
    # Per seed: generate (one 4-bit generator per GPU process, languages split over the 2 GPUs) -> score -> judge -> report
    # -> summary -> rolling zip. Resume-safe: finished arm/language folders are reused. Knobs: C1B_SEEDS, SKIP_PIP=1.
    case "$SESSION" in
      1) CFG="configs/c1b_qwen25.json" ;;
      2) CFG="configs/c1b_qwen3.json" ;;
      *) echo "c1b_night: unknown session $SESSION (1 = Qwen2.5-7B, 2 = Qwen3-8B)" >&2; exit 3 ;;
    esac
    T0=$(date +%s)
    BUDGET_S=$($PY -c "import os;print(int(float(os.environ.get('BUDGET_HOURS','9'))*3600))")
    END=$((T0 + BUDGET_S - 600))                       # 10 min margin before the budget
    export C1B_GEN_DEADLINE=$((END - 2400))            # stop starting new arms 40 min before the end (score/judge/zip need it)
    export C1B_JUDGE_DEADLINE=$((END - 600))
    NEW_SEED_BEFORE=$((END - 7200))                    # a seed needs about 1.5 h: do not start one with less than 2 h left
    SEEDS="${C1B_SEEDS:-42 123 2024}"
    get_data
    if [ "${SKIP_PIP:-0}" != "1" ]; then
      $PY -m pip install -q -U "transformers>=4.56" accelerate "bitsandbytes>=0.45" sentence-transformers \
        huggingface_hub bert-score regex jsonschema spacy sudachipy sudachidict_core
      $PY -m pip install -q fasttext-wheel || echo "fasttext unavailable: language-ID falls back to the script check" >&2
      $PY -m spacy download ja_core_news_sm
    fi
    cd "$REPO_DIR"
    export PYTHONPATH=src
    NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU || true)
    C1B="$WORK/c1b"; mkdir -p "$C1B"
    pack() {  # rolling zip: write beside, then move over the previous one
      local tmp; tmp="$(dirname "$WORK")/_pack_${SESSION}.tmp"
      rm -f "$tmp"
      ( cd "$WORK" && zip -qr "$tmp" . -x 'sharedtask-data/*' 'par-parseme/*' ) || true
      [ -f "$tmp" ] && mv -f "$tmp" "$OUT/${STAGE}_s${SESSION}.zip"
      return 0
    }
    # ---- smoke gate: the real generator and judge on 3 sentences x FR/KA, every arm; fails fast ----
    SMOKE_X='{"langs":["FR","KA"],"n_per_lang":3,"n_candidates":2,"calib":{"enabled":true,"n_per_lang":3}}'
    smoke_one() {
      local SET; SET=$($PY -m parpar c1b override --config "$CFG" --idx "$1" --seed 42 --shard-by model --extra "$SMOKE_X") || return 1
      rm -rf "$WORK/smoke"
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 generate --config "$CFG" --out "$WORK/smoke" --set "$SET" &&
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 score --config "$CFG" --out "$WORK/smoke" --set "$SET" &&
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 judge --config "$CFG" --out "$WORK/smoke" --set "$SET" &&
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 report --config "$CFG" --out "$WORK/smoke" --set "$SET" &&
      $PY -m parpar c1b smoke-check --config "$CFG" --out "$WORK/smoke" --set "$SET"
    }
    NC=$($PY -m parpar c1b n-candidates --config "$CFG")
    CHOSEN=""
    for ((i = 0; i < NC; i++)); do
      HFID=$($PY -m parpar c1b hf-id --config "$CFG" --idx "$i")
      echo "== smoke gate: candidate $i $HFID"
      if smoke_one "$i"; then CHOSEN="$i"; echo "== smoke gate passed with $HFID"; break; fi
      echo "== smoke gate FAILED for $HFID" >&2
      mv "$WORK/smoke" "$WORK/smoke_failed_$i" 2>/dev/null || true
      rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${HFID//\//--}"   # free disk before the next candidate
    done
    [ -n "$CHOSEN" ] || { echo "no generator candidate passed the smoke gate" >&2; exit 7; }
    echo "$CHOSEN" > "$WORK/chosen_candidate.txt"
    # ---- seeds ----
    for SEED in $SEEDS; do
      if [ "$(date +%s)" -gt "$NEW_SEED_BEFORE" ]; then echo "== not enough budget left, skipping seed $SEED and later"; break; fi
      OUTS="$C1B/seed$SEED"
      SET=$($PY -m parpar c1b override --config "$CFG" --idx "$CHOSEN" --seed "$SEED" --shard-by lang)
      echo "== seed $SEED (set $SET)"
      seed_ok=1
      if [ "$NGPU" -ge 2 ]; then
        CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 generate --config "$CFG" --out "$OUTS" --shard 0/2 --set "$SET" & p0=$!
        CUDA_VISIBLE_DEVICES=1 $PY -m parpar c1 generate --config "$CFG" --out "$OUTS" --shard 1/2 --set "$SET" & p1=$!
        wait $p0 || { echo "generate shard 0 failed (seed $SEED)" >&2; seed_ok=0; }
        wait $p1 || { echo "generate shard 1 failed (seed $SEED)" >&2; seed_ok=0; }
      else
        $PY -m parpar c1 generate --config "$CFG" --out "$OUTS" --shard 0/1 --set "$SET" || { echo "generate failed (seed $SEED)" >&2; seed_ok=0; }
      fi
      if [ "$seed_ok" = 1 ]; then
        CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 score --config "$CFG" --out "$OUTS" --set "$SET" || { echo "score failed (seed $SEED)" >&2; seed_ok=0; }
      fi
      if [ "$seed_ok" = 1 ]; then   # judge is secondary: a judge failure keeps the automatic metrics
        CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 judge --config "$CFG" --out "$OUTS" --set "$SET" || echo "WARN judge failed (seed $SEED)" >&2
        CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 report --config "$CFG" --out "$OUTS" --set "$SET" || { echo "report failed (seed $SEED)" >&2; seed_ok=0; }
      fi
      $PY -m parpar c1b summary --root "$C1B" --out "$WORK/c1b_summary" --reps 1000 || echo "WARN summary failed" >&2
      pack
      if [ "$seed_ok" != 1 ]; then
        if [ "$SEED" = "${SEEDS%% *}" ]; then echo "first seed failed" >&2; exit 4; fi
        echo "seed $SEED failed; keeping earlier seeds and finishing" >&2; break
      fi
    done
    $PY -m parpar c1b summary --root "$C1B" --out "$WORK/c1b_summary" --reps 2000 || true
    [ -f "$WORK/c1b_summary/c1b_summary.json" ] || { echo "no summary produced" >&2; exit 5; }
    pack
    ls -l "$OUT"
    exit 0
    ;;
  c1c_night)
    # C1c night round (see cycles.md C1c). Session 1 = control z3 on 13 languages + language-specific prompts and more
    # candidates on the weak languages (HE, RO, FR); session 2 = control z3 + meaning-preservation filter on 13 languages.
    # Qwen2.5-7B 4-bit, no judge phase. Per seed: generate (languages split over the 2 GPUs) -> score -> report -> summary
    # -> rolling zip. Resume-safe: finished arm/language folders are reused. A seed whose generation fails (e.g. CUDA OOM) is
    # retried with smaller batches; a seed still incomplete at the end makes the session FAIL LOUDLY (exit 6, FAILED zip with
    # everything) unless the time budget stopped it. Knobs: C1C_SEEDS, SKIP_PIP=1.
    case "$SESSION" in
      1) CFG="configs/c1c_s1.json" ;;
      2) CFG="configs/c1c_s2.json" ;;
      *) echo "c1c_night: unknown session $SESSION (1 = prompts/candidates on weak languages, 2 = meaning filter)" >&2; exit 3 ;;
    esac
    T0=$(date +%s)
    BUDGET_S=$($PY -c "import os;print(int(float(os.environ.get('BUDGET_HOURS','8'))*3600))")
    END=$((T0 + BUDGET_S - 600))
    export C1B_GEN_DEADLINE=$((END - 1800))            # stop starting new arms 30 min before the end (score and zip need it)
    export C1_DEADLINE_MARK="$WORK/DEADLINE_HIT"      # gen.py touches it when the budget (not a failure) stopped generation
    NEW_SEED_BEFORE=$((END - 5400))                    # a seed needs about 1 h: do not start one with less than 1.5 h left
    SEEDS="${C1C_SEEDS:-42 123 2024}"
    get_data
    if [ "${SKIP_PIP:-0}" != "1" ]; then
      $PY -m pip install -q -U "transformers>=4.56" accelerate "bitsandbytes>=0.45" sentence-transformers \
        huggingface_hub bert-score regex jsonschema spacy sudachipy sudachidict_core
      # pure-python language ID (fasttext-wheel does not build on Python 3.13); each is optional, the code falls back to the script check
      $PY -m pip install -q lingua-language-detector || echo "lingua unavailable: trying langid" >&2
      $PY -m pip install -q langid || echo "langid unavailable: language-ID may fall back to the script check" >&2
      $PY -m spacy download ja_core_news_sm
    fi
    cd "$REPO_DIR"
    export PYTHONPATH=src
    NGPU=$(nvidia-smi -L 2>/dev/null | grep -c GPU || true)
    C1C="$WORK/c1c"; mkdir -p "$C1C"
    MPF="$C1C/mp_threshold.json"
    BASE_X="{\"mp\":{\"threshold_file\":\"$MPF\"}}"
    pack() {  # rolling zip: write beside, then move over the previous one
      local tmp; tmp="$(dirname "$WORK")/_pack_${SESSION}.tmp"
      rm -f "$tmp"
      ( cd "$WORK" && zip -qr "$tmp" . -x 'sharedtask-data/*' 'par-parseme/*' ) || true
      [ -f "$tmp" ] && mv -f "$tmp" "$OUT/${STAGE}_s${SESSION}.zip"
      return 0
    }
    # ---- meaning-filter thresholds, chosen on TRAIN sentences outside every evaluation sample (fails fast) ----
    CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1c thresholds --config "$CFG" --set "$BASE_X" || { echo "thresholds failed" >&2; exit 7; }
    # ---- smoke gate: the real generator, every arm, FR + HE, 3 sentences; fails fast ----
    SMOKE_X="{\"langs\":[\"FR\",\"HE\"],\"n_per_lang\":3,\"n_candidates\":2,\"mp\":{\"threshold_file\":\"$MPF\"}}"
    SSET=$($PY -m parpar c1c override --config "$CFG" --seed 42 --extra "$SMOKE_X") || exit 7
    rm -rf "$WORK/smoke"
    { CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 generate --config "$CFG" --out "$WORK/smoke" --set "$SSET" &&
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 score --config "$CFG" --out "$WORK/smoke" --set "$SSET" &&
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 report --config "$CFG" --out "$WORK/smoke" --set "$SSET" &&
      $PY -m parpar c1c smoke-check --config "$CFG" --out "$WORK/smoke" --set "$SSET"; } || { echo "smoke gate FAILED" >&2; exit 7; }
    echo "== smoke gate passed"
    gen_seed_once() {  # $1 seed, $2 JSON extra (batch sizes): one generation pass over both GPUs; returns non-zero if any shard failed
      local seed="$1" extra="$2" sset outs ok=1 p0 p1
      outs="$C1C/seed$seed"
      sset=$($PY -m parpar c1c override --config "$CFG" --seed "$seed" --extra "$extra") || return 1
      if [ "$NGPU" -ge 2 ]; then
        CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 generate --config "$CFG" --out "$outs" --shard 0/2 --set "$sset" & p0=$!
        CUDA_VISIBLE_DEVICES=1 $PY -m parpar c1 generate --config "$CFG" --out "$outs" --shard 1/2 --set "$sset" & p1=$!
        wait $p0 || { echo "generate shard 0 failed (seed $seed)" >&2; ok=0; }
        wait $p1 || { echo "generate shard 1 failed (seed $seed)" >&2; ok=0; }
      else
        $PY -m parpar c1 generate --config "$CFG" --out "$outs" --shard 0/1 --set "$sset" || { echo "generate failed (seed $seed)" >&2; ok=0; }
      fi
      [ "$ok" = 1 ]
    }
    RETRY_X=("$BASE_X"
             "{\"gen_batch\":4,\"cand_batch\":1,\"mp\":{\"threshold_file\":\"$MPF\"}}"
             "{\"gen_batch\":2,\"cand_batch\":1,\"max_new_tokens\":80,\"mp\":{\"threshold_file\":\"$MPF\"}}")
    STARTED=""
    for SEED in $SEEDS; do
      if [ "$(date +%s)" -gt "$NEW_SEED_BEFORE" ]; then echo "== not enough budget left, not starting seed $SEED and later"; break; fi
      STARTED="$STARTED $SEED"
      for attempt in 0 1 2; do
        echo "== seed $SEED attempt $((attempt + 1)) (batch overrides: ${RETRY_X[$attempt]})"
        gen_seed_once "$SEED" "${RETRY_X[$attempt]}" || echo "WARN seed $SEED attempt $((attempt + 1)): generation failed, resume-safe retry with smaller batches" >&2
        if $PY -m parpar c1c check --stage gen --config "$CFG" --root "$C1C" --seeds "$SEED"; then break; fi
        if [ "$(date +%s)" -gt "$C1B_GEN_DEADLINE" ]; then echo "== deadline reached, no more retries for seed $SEED"; break; fi
      done
      SET0=$($PY -m parpar c1c override --config "$CFG" --seed "$SEED" --extra "$BASE_X")
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 score --config "$CFG" --out "$C1C/seed$SEED" --set "$SET0" || echo "WARN score failed (seed $SEED)" >&2
      CUDA_VISIBLE_DEVICES=0 $PY -m parpar c1 report --config "$CFG" --out "$C1C/seed$SEED" --set "$SET0" || echo "WARN report failed (seed $SEED)" >&2
      $PY -m parpar c1c summary --config "$CFG" --root "$C1C" --seeds "$SEEDS" --out "$WORK/c1c_summary" --reps 1000 || echo "WARN summary failed" >&2
      pack
    done
    $PY -m parpar c1c summary --config "$CFG" --root "$C1C" --seeds "$SEEDS" --out "$WORK/c1c_summary" --reps 2000 || echo "WARN final summary failed" >&2
    pack
    [ -n "$STARTED" ] || { echo "no seed started" >&2; exit 4; }
    echo "== completeness of started seeds:$STARTED"
    if $PY -m parpar c1c check --config "$CFG" --root "$C1C" --seeds "${STARTED# }"; then
      ls -l "$OUT"
      exit 0
    fi
    if [ -f "$WORK/DEADLINE_HIT" ]; then
      echo "!!!!!! INCOMPLETE SEEDS after the time budget stopped generation (listed above and in c1c_summary.md); exiting 0" >&2
      ls -l "$OUT"
      exit 0
    fi
    echo "!!!!!! INCOMPLETE SEEDS (see the lines above and c1c_summary.md): failing loudly, the FAILED zip holds all partial results" >&2
    exit 6
    ;;
  c2|c2_smoke)
    # C2 (see cycles.md C2, configs/c2_s<k>.json): idiom tagger + ban, oracle span, QLoRA-SFT, other generators.
    # One Python driver runs the session's job list on the two T4s (smoke gates first, fail fast), never starts a job
    # that would cross HARD_STOP = T0 + (BUDGET_HOURS - 1.25) h, rewrites $OUT/<stage>_s<k>_partial.zip after every job,
    # and is itself wrapped in `timeout` (TERM at HARD_STOP + 30 min, KILL 5 min later). c2_smoke = smoke gates only.
    # HF_TOKEN (if injected by the bot) is read once by the driver for gated downloads and never passed to a job.
    CFG="configs/c2_s${SESSION}.json"
    [ -f "$REPO_DIR/$CFG" ] || { echo "c2: no config $CFG" >&2; exit 3; }
    c2_env
    cd "$REPO_DIR"
    export PYTHONPATH=src
    SMOKE=(); [ "$STAGE" = "c2_smoke" ] && SMOKE=(--smoke-only)
    TL=$(( HARD_STOP - $(date +%s) + 1800 ))
    [ "$TL" -gt 900 ] || { echo "c2: no time left after setup (${TL}s)" >&2; exit 4; }
    echo "== c2 driver: timeout ${TL}s (HARD_STOP + 30 min), config $CFG"
    rc=0
    # background + wait: a TERM to this script interrupts `wait` at once and on_term forwards it to the driver
    timeout --signal=TERM --kill-after=300 "$TL" $PY -m parpar c2 run --config "$CFG" --root "$WORK/c2" --work "$WORK" \
      --partial "$OUT/${STAGE}_s${SESSION}_partial.zip" ${SMOKE[@]+"${SMOKE[@]}"} &
    DRV=$!
    wait "$DRV" || rc=$?
    DRV=""
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
    [ "$rc" -eq 124 ] && echo "!!!!!! c2 driver hit the outer timeout (HARD_STOP + 30 min)" >&2
    echo "== c2 driver exit $rc"
    exit "$rc"
    ;;
  ff_fit|ff_test|ff_smoke)
    # FF final fit (cycles.md "FF", PROTOCOL FF): ff_fit = fit the XLM-R tagger on all labelled data, upload it to the
    # private HF repo + verify, rehearse the test-time path; ff_test = the blind test run (docs/FF_TEST_DAY.md);
    # ff_smoke = the gates of ff_fit only. Same harness as c2 (src/parpar/ff/driver_ff.py = c2 driver: HARD_STOP,
    # partial zip after every job, TERM forwarding, exit codes). HF_TOKEN stays in the driver; only the jobs that
    # touch the private repo / dataset get it. Weights go to $FF_ART_DIR (outside $WORK, never zipped).
    case "$STAGE" in ff_test) CFG="configs/ff_test.json" ;; *) CFG="configs/ff_fit.json" ;; esac
    echo "== FF stage $STAGE session $SESSION config $CFG"
    c2_env
    export FF_ART_DIR="${FF_ART_DIR:-/kaggle/temp/ff_art}"; mkdir -p "$FF_ART_DIR"
    export FF_SESSION="$SESSION"   # ff_test: configs/ff_test.json session_langs (2 = all; 3 + 4 = the two halves)
    cd "$REPO_DIR"
    export PYTHONPATH=src
    SMOKE=(); [ "$STAGE" = "ff_smoke" ] && SMOKE=(--smoke-only)
    TL=$(( HARD_STOP - $(date +%s) + 1800 ))
    [ "$TL" -gt 900 ] || { echo "ff: no time left after setup (${TL}s)" >&2; exit 4; }
    echo "== ff driver: timeout ${TL}s (HARD_STOP + 30 min), config $CFG"
    rc=0
    timeout --signal=TERM --kill-after=300 "$TL" $PY -m parpar ff run --config "$CFG" --root "$WORK/ff" --work "$WORK" \
      --partial "$OUT/${STAGE}_s${SESSION}_partial.zip" ${SMOKE[@]+"${SMOKE[@]}"} &
    DRV=$!
    wait "$DRV" || rc=$?
    DRV=""
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN || true
    [ "$rc" -eq 124 ] && echo "!!!!!! ff driver hit the outer timeout (HARD_STOP + 30 min)" >&2
    echo "== ff driver exit $rc"
    exit "$rc"
    ;;
  *)
    echo "unknown STAGE=$STAGE" >&2; exit 3 ;;
esac

( cd "$WORK" && zip -qr "$OUT/${STAGE}_s${SESSION}.zip" . -x 'sharedtask-data/*' 'par-parseme/*' )
ls -l "$OUT"
