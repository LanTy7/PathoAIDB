#!/bin/bash
# ============================================================================
# Slurm 作业 - 评估 LoRA checkpoint 在测试集上的精度（新集群适配版，原 eval_1008_slurm.sh）
#
# 默认行为:
#   - adapter: 自动选 output/Qwen3.8-27B-lora-mix 中 eval_loss 最低的 checkpoint
#   - 测试集: data/gold_test.jsonl（3,680 条金标准，PMID 切分防泄漏）
#   - 输出: output/eval_pred.jsonl + output/eval_pred_detail.jsonl + 指标打印
#
# 用法（均可环境变量覆盖）:
#   sbatch eval/eval_slurm.sh
#   OUTROOT=./output/Qwen3.8-27B-lora sbatch eval/eval_slurm.sh      # 评估基线模型
#   ADAPTER_DIR=./output/.../checkpoint-XXX TEST_DATA=./data/test.jsonl \
#     RESULT=./output/test_pred.jsonl sbatch eval/eval_slurm.sh       # 评估旧测试集
#   TEST_DATA=./data/test_fixed.jsonl sbatch eval/eval_slurm.sh       # 评估修正版测试集
#
# 对比基准（旧集群，重训后按新结果重新建立）: 基线 90.76% / mix 91.58%（gold_test）
# ============================================================================
#SBATCH --job-name=qwen38_eval
#SBATCH --partition=a800-8
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch eval/eval_slurm.sh）" >&2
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
OUTROOT="${OUTROOT:-./output/Qwen3.8-27B-lora-mix}"
if [ -z "${ADAPTER_DIR:-}" ]; then
    ADAPTER_DIR="$(bash scripts/pick_best_ckpt.sh "$OUTROOT")"
fi
TEST_DATA="${TEST_DATA:-./data/gold_test.jsonl}"
RESULT="${RESULT:-./output/eval_pred.jsonl}"

[ -n "$ADAPTER_DIR" ] || { echo "[ERROR] 找不到 checkpoint"; exit 1; }
[ -d "$ADAPTER_DIR" ] || { echo "[ERROR] adapter 目录不存在: $ADAPTER_DIR"; exit 1; }
[ -f "$TEST_DATA" ] || { echo "[ERROR] 测试集不存在: $TEST_DATA"; exit 1; }

echo "[INFO] adapter : $ADAPTER_DIR"
echo "[INFO] test    : $TEST_DATA ($(wc -l < "$TEST_DATA") 条)"
echo "[INFO] result  : $RESULT"

export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128

# ---- 批量推理 ----
swift infer \
  --model "$MODEL_DIR" \
  --adapters "$ADAPTER_DIR" \
  --load_data_args false \
  --val_dataset "$TEST_DATA" \
  --stream false \
  --enable_thinking false \
  --max_new_tokens 64 \
  --temperature 0 \
  --result_path "$RESULT"

# ---- 统计准确率 / 类召回 / 混淆矩阵 + 逐条明细 ----
"$PY" scripts/calc_acc.py "$TEST_DATA" "$RESULT"

echo
echo "[INFO] 完整指标（P/R/F1、macro/weighted）:"
echo "       python scripts/calc_full_metrics.py <name>:${RESULT%.jsonl}_detail.jsonl"
