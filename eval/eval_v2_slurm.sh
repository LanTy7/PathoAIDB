#!/bin/bash
# ============================================================================
# Slurm 作业 - PathoAIDB v2 评测（swift infer + eval_scorecard：Acc/Macro-F1/CI/McNemar/分层）
#
# 用法（项目根目录）:
#   sbatch eval/eval_v2_slurm.sh                                  # 评估 output/v2_baseline 最优 ckpt（v2 test）
#   OUTROOT=output/v2_xxx sbatch eval/eval_v2_slurm.sh            # 评估其他 run 的最优 ckpt
#   ADAPTER_DIR=./output/.../checkpoint-200 sbatch eval/eval_v2_slurm.sh   # 指定 ckpt
#   BASE_ONLY=1 sbatch eval/eval_v2_slurm.sh                      # 未训练基座 zero-shot 评估（无 adapter）
#   TEST_DATA=./data/gold_test.jsonl META="" sbatch eval/eval_v2_slurm.sh
#       legacy 对照：旧 gold_test 无 meta，仍可算主表/分类别/混淆（分层评测跳过）
#   EXTRA_RUNS="base=output/eval_v2_baseline_base/test_pred.jsonl" BASELINE=base sbatch ...  # 同表对比
#
# 说明:
#   - 默认在 data_v2/test.jsonl（6,039 条，锁死只读）上评测，输出 scorecard.md/json 与逐条明细
#   - 推理用 --max_batch_size 8 加速（可用 BATCH_SIZE 覆盖；OOM 时改小为 1~4）
# ============================================================================
#SBATCH --job-name=pathoaidb_v2_eval
#SBATCH --partition=a800-8
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_v2_%j.log

set -euo pipefail

# ---- 定位项目根目录 ----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch eval/eval_v2_slurm.sh）" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p logs output

# ---- 定位 qwen 环境 ----
PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "$HOME/miniconda3/envs/qwen/bin/python" \
         "$HOME/miniforge3/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python，请先运行 bash env/setup.sh"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

# ---- 配置 ----
MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
OUTROOT="${OUTROOT:-./output/v2_baseline}"
BASE_ONLY="${BASE_ONLY:-0}"
TEST_DATA="${TEST_DATA:-./data_v2/test.jsonl}"
META="${META:-./data_v2/test_meta.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-8}"

if [ "$BASE_ONLY" = "1" ]; then
    ADAPTER_DIR=""
    RUN_NAME="${RUN_NAME:-$(basename "$OUTROOT")_base}"
else
    if [ -z "${ADAPTER_DIR:-}" ]; then
        ADAPTER_DIR="$(bash scripts/pick_best_ckpt.sh "$OUTROOT")"
    fi
    [ -d "$ADAPTER_DIR" ] || { echo "[ERROR] adapter 目录不存在: $ADAPTER_DIR"; exit 1; }
    RUN_NAME="${RUN_NAME:-$(basename "$OUTROOT")}"
fi
EVAL_DIR="${EVAL_DIR:-./output/eval_${RUN_NAME}}"
RESULT="${RESULT:-${EVAL_DIR}/test_pred.jsonl}"

[ -d "$MODEL_DIR" ] || { echo "[ERROR] 模型目录不存在: $MODEL_DIR"; exit 1; }
[ -f "$TEST_DATA" ] || { echo "[ERROR] 测试集不存在: $TEST_DATA"; exit 1; }
mkdir -p "$EVAL_DIR"

echo "[INFO] RUN_NAME=$RUN_NAME"
echo "[INFO] adapter  : ${ADAPTER_DIR:-（无，基座 zero-shot）}"
echo "[INFO] test     : $TEST_DATA ($(wc -l < "$TEST_DATA") 条)"
echo "[INFO] result   : $RESULT"
echo "[INFO] eval_dir : $EVAL_DIR"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"

# ---- 1) 批量推理 ----
ADAPTER_ARGS=()
if [ -n "$ADAPTER_DIR" ]; then
    ADAPTER_ARGS=(--adapters "$ADAPTER_DIR")
fi
swift infer \
  --model "$MODEL_DIR" \
  "${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"}" \
  --load_data_args false \
  --val_dataset "$TEST_DATA" \
  --stream false \
  --enable_thinking false \
  --max_new_tokens 64 \
  --temperature 0 \
  --max_batch_size "$BATCH_SIZE" \
  --result_path "$RESULT"

# ---- 2) Scorecard（主表/分类别/混淆/分层/CI/McNemar 对比）----
RUN_ARGS=(--run "${RUN_NAME}=${RESULT}")
if [ -n "${EXTRA_RUNS:-}" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=($EXTRA_RUNS)
    for r in "${EXTRA_ARR[@]}"; do RUN_ARGS+=(--run "$r"); done
fi
META_ARGS=(--meta "")
if [ -n "$META" ] && [ -f "$META" ]; then
    META_ARGS=(--meta "$META")
fi
BASELINE_ARGS=()
if [ -n "${BASELINE:-}" ]; then
    BASELINE_ARGS=(--baseline "$BASELINE")
fi

"$PY" scripts/eval_scorecard.py \
  --test "$TEST_DATA" \
  "${META_ARGS[@]}" \
  "${RUN_ARGS[@]}" \
  "${BASELINE_ARGS[@]+"${BASELINE_ARGS[@]}"}" \
  --out-md "$EVAL_DIR/scorecard.md" \
  --out-json "$EVAL_DIR/scorecard.json" \
  --detail-dir "$EVAL_DIR/details"

echo
echo "[INFO] 评测完成：$EVAL_DIR/scorecard.md"
