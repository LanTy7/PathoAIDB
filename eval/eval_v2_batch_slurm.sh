#!/bin/bash
# ============================================================================
# Slurm 作业 - v2 批量评测（多个 run 顺序推理 → 统一 Scorecard 对比 + 基座 zero-shot）
#
# 用法（项目根目录）:
#   OUTROOTS="output/v2_baseline output/v2_bal_floor1200" sbatch eval/eval_v2_batch_slurm.sh
#   SKIP_EXISTING=1 OUTROOTS="..." sbatch eval/eval_v2_batch_slurm.sh   # 已推理过的跳过 infer
#
# 主要环境变量:
#   OUTROOTS     训练输出目录（空格分隔；每个目录用 pick_best_ckpt.sh 选 best ckpt）
#   OUT_DIR      汇总目录（默认 ./output/eval_batch；预测存 preds/，scorecard 存根目录）
#   BASE_PRED    基座 zero-shot 预测（默认 output/eval_v2_baseline_base/test_pred.jsonl，存在则纳入对比，名 base_zero_shot）
#   BASELINE     对比基线 run 名（默认 OUTROOTS 第一个 run 的 basename）
#   TEST_DATA/META 默认 ./data_v2/test.jsonl / ./data_v2/test_meta.jsonl
#   BATCH_SIZE   infer 批大小（默认 8；OOM 时改 1~4）
#   SKIP_INFER=1 全部跳过推理（仅重算 scorecard）
# ============================================================================
#SBATCH --job-name=pathoaidb_v2_eval_batch
#SBATCH --partition=a800-8
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/eval_v2_batch_%j.log

set -euo pipefail

_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch eval/eval_v2_batch_slurm.sh）" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p logs output

PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "$HOME/miniconda3/envs/qwen/bin/python" \
         "$HOME/miniforge3/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python，请先运行 bash env/setup.sh"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
OUTROOTS="${OUTROOTS:-output/v2_baseline}"
OUT_DIR="${OUT_DIR:-./output/eval_batch}"
BASE_PRED="${BASE_PRED:-output/eval_v2_baseline_base/test_pred.jsonl}"
TEST_DATA="${TEST_DATA:-./data_v2/test.jsonl}"
META="${META:-./data_v2/test_meta.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SKIP_INFER="${SKIP_INFER:-0}"

[ -d "$MODEL_DIR" ] || { echo "[ERROR] 模型目录不存在: $MODEL_DIR"; exit 1; }
[ -f "$TEST_DATA" ] || { echo "[ERROR] 测试集不存在: $TEST_DATA"; exit 1; }
mkdir -p "$OUT_DIR/preds"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"

RUN_ARGS=()
FIRST_NAME=""
for OUTROOT in $OUTROOTS; do
    [ -d "$OUTROOT" ] || { echo "[ERROR] run 目录不存在: $OUTROOT"; exit 1; }
    RUN_NAME="$(basename "$OUTROOT")"
    [ -n "$FIRST_NAME" ] || FIRST_NAME="$RUN_NAME"
    PRED="${OUT_DIR}/preds/${RUN_NAME}_test_pred.jsonl"
    if [ "$SKIP_INFER" = "1" ] || { [ "${SKIP_EXISTING:-0}" = "1" ] && [ -s "$PRED" ]; }; then
        [ -s "$PRED" ] || { echo "[ERROR] SKIP_INFER/SKIP_EXISTING 但预测不存在: $PRED"; exit 1; }
        echo "[INFO] 复用已有预测: $PRED"
    else
        ADAPTER_DIR="$(bash scripts/pick_best_ckpt.sh "$OUTROOT")"
        echo "[INFO] === $RUN_NAME: 推理 (adapter=$ADAPTER_DIR) ==="
        swift infer \
          --model "$MODEL_DIR" \
          --adapters "$ADAPTER_DIR" \
          --load_data_args false \
          --val_dataset "$TEST_DATA" \
          --stream false \
          --enable_thinking false \
          --max_new_tokens 64 \
          --temperature 0 \
          --max_batch_size "$BATCH_SIZE" \
          --result_path "$PRED"
    fi
    RUN_ARGS+=(--run "${RUN_NAME}=${PRED}")
done

if [ -s "$BASE_PRED" ]; then
    RUN_ARGS+=(--run "base_zero_shot=${BASE_PRED}")
    echo "[INFO] 纳入基座 zero-shot 对比: $BASE_PRED"
fi
BASELINE_NAME="${BASELINE:-$FIRST_NAME}"

META_ARGS=(--meta "")
if [ -n "$META" ] && [ -f "$META" ]; then
    META_ARGS=(--meta "$META")
fi

"$PY" scripts/eval_scorecard.py \
  --test "$TEST_DATA" \
  "${META_ARGS[@]}" \
  "${RUN_ARGS[@]}" \
  --baseline "$BASELINE_NAME" \
  --out-md "$OUT_DIR/scorecard.md" \
  --out-json "$OUT_DIR/scorecard.json" \
  --detail-dir "$OUT_DIR/details"

echo
echo "[INFO] 批量评测完成：$OUT_DIR/scorecard.md"
