#!/bin/bash
# ============================================================================
# Slurm 作业 - 未训练基座（Qwen3.8-27B-FP8，不挂 LoRA adapter）在测试集上的评估
# 用法: sbatch eval/infer_gold_base_slurm.sh
#   - 用于对照微调后收益（与 LoRA 模型使用同一份测试集、同一套解码参数）
#   - 产出: output/test_pred_gold_base.jsonl + 准确率报告
# ============================================================================
#SBATCH --job-name=qwen38_basegold
#SBATCH --partition=a800-8
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/qwen38_basegold_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch eval/infer_gold_base_slurm.sh）" >&2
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
TEST_DATA="${TEST_DATA:-./data/gold_test.jsonl}"
RESULT="${RESULT:-./output/test_pred_gold_base.jsonl}"

[ -d "$MODEL_DIR" ] || { echo "[ERROR] 模型目录不存在: $MODEL_DIR"; exit 1; }
[ -f "$TEST_DATA" ] || { echo "[ERROR] 测试集不存在: $TEST_DATA"; exit 1; }
echo "[INFO] 未训练基座 (无 adapter): $MODEL_DIR"
echo "[INFO] test    : $TEST_DATA ($(wc -l < "$TEST_DATA") 条)"
echo "[INFO] result  : $RESULT"

export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128

# ---- 批量推理（与微调版完全一致的解码参数） ----
swift infer \
  --model "$MODEL_DIR" \
  --load_data_args false \
  --val_dataset "$TEST_DATA" \
  --stream false \
  --enable_thinking false \
  --max_new_tokens 64 \
  --temperature 0 \
  --result_path "$RESULT"

# ---- 统计准确率 ----
"$PY" scripts/calc_acc.py "$TEST_DATA" "$RESULT"
