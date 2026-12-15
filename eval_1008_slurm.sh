#!/bin/bash
# ============================================================================
# Slurm 作业 - 评估 1008 继续训练后的新 LoRA 在原始测试集上的精度
#
# 对比基准: 基线 checkpoint-1200 在 data/test.jsonl 上 = 93.1% (2392/2569)
# 用法 (可环境变量覆盖 ADAPTER_DIR / RESULT):
#   sbatch eval_1008_slurm.sh
#   ADAPTER_DIR=./output/Qwen3.8-27B-lora-1008/checkpoint-90 sbatch eval_1008_slurm.sh
# ============================================================================
#SBATCH --job-name=qwen38_eval1008
#SBATCH --partition=hp_a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval1008_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# ---- 定位 qwen 环境 ----
PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "/data/home/$USER/run/qwen_conda/envs/qwen/bin/python" \
         "/data/run01/$USER/qwen_conda/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

# ---- 配置 ----
MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
# 默认: 选 best_model_checkpoint (checkpoint-30, eval_loss 最低); 找不到再回退到最后一个
if [ -z "${ADAPTER_DIR:-}" ]; then
    ADAPTER_DIR=$(ls -d ./output/Qwen3.8-27B-lora-1008/v0-*/checkpoint-30 2>/dev/null | head -n 1)
    if [ -z "$ADAPTER_DIR" ]; then
        ADAPTER_DIR=$(ls -d ./output/Qwen3.8-27B-lora-1008/v0-*/checkpoint-* 2>/dev/null | sort -V | tail -n 1)
    fi
fi
TEST_DATA="${TEST_DATA:-./data/test.jsonl}"
RESULT="${RESULT:-./output/test_pred_1008.jsonl}"

[ -n "$ADAPTER_DIR" ] || { echo "[ERROR] 找不到 1008 训练出的 checkpoint"; exit 1; }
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

# ---- 统计准确率 (与基线 93.1% 对比) ----
"$PY" scripts/calc_acc.py "$TEST_DATA" "$RESULT"
