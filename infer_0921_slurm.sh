#!/bin/bash
# ============================================================================
# Slurm 作业 - Qwen3.8-27B-FP8 LoRA 批量推理 (05_result_0921_01..06)
#
# 输入: data/infer_0921_{FILE_ID}.jsonl   (或切分后 _shard{K}of{N})
# 输出: output/infer_0921_{FILE_ID}_pred.jsonl
# 模型: 基线生产模型 (checkpoint-1200, 金标准 90.76% / 旧测试集 93.1%)
#
# 用法:
#   # 单独推理 06 号文件 (44 万对, 单卡约 25-30 小时)
#   FILE_ID=06 sbatch infer_0921_slurm.sh
#   # 大文件切分后并行推理 (如 02 号切 10 片)
#   for i in $(seq 0 9); do FILE_ID=02 SHARD_ID=$i SHARD_TOTAL=10 sbatch infer_0921_slurm.sh; done
#
# 各文件规模与单卡估算 (约 500 token/对, ~2000 token/s):
#   06:  44万对 ~25-30h   05: 126万对 ~70-80h   04: 117万对 ~65-75h
#   03: 123万对 ~70-80h   01: 120万对 ~68-78h   02: 169万对 ~95-110h
#   => 01-05 单卡超 72h, 必须分片 (建议 8-16 片) 或加卡
# ============================================================================
#SBATCH --job-name=qwen38_infer0921
#SBATCH --partition=hp_a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=72:00:00
#SBATCH --output=logs/infer0921_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "/data/home/$USER/run/qwen_conda/envs/qwen/bin/python" \
         "/data/run01/$USER/qwen_conda/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

# ---------- 参数 ----------
FILE_ID="${FILE_ID:?用法: FILE_ID=01..06 sbatch infer_0921_slurm.sh}"
SHARD_ID="${SHARD_ID:-}"
SHARD_TOTAL="${SHARD_TOTAL:-}"

MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
ADAPTER_DIR="${ADAPTER_DIR:-./output/Qwen3.8-27B-lora/v0-20260913-222846/checkpoint-1200}"

if [ -n "$SHARD_ID" ] && [ -n "$SHARD_TOTAL" ]; then
    VAL_DATA="${VAL_DATA:-./data/infer_0921_${FILE_ID}_shard${SHARD_ID}of${SHARD_TOTAL}.jsonl}"
    RESULT="${RESULT:-./output/infer_0921_${FILE_ID}_shard${SHARD_ID}of${SHARD_TOTAL}_pred.jsonl}"
else
    VAL_DATA="${VAL_DATA:-./data/infer_0921_${FILE_ID}.jsonl}"
    RESULT="${RESULT:-./output/infer_0921_${FILE_ID}_pred.jsonl}"
fi

[ -d "$ADAPTER_DIR" ] || { echo "[ERROR] adapter 目录不存在: $ADAPTER_DIR"; exit 1; }
[ -f "$VAL_DATA" ] || { echo "[ERROR] 推理输入不存在: $VAL_DATA"; exit 1; }
echo "[INFO] FILE_ID=${FILE_ID}${SHARD_ID:+ shard ${SHARD_ID}/${SHARD_TOTAL}}"
echo "[INFO] adapter : $ADAPTER_DIR"
echo "[INFO] input   : $VAL_DATA"
echo "[INFO] result  : $RESULT"

export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128

swift infer \
  --model "$MODEL_DIR" \
  --adapters "$ADAPTER_DIR" \
  --load_data_args false \
  --val_dataset "$VAL_DATA" \
  --stream false \
  --enable_thinking false \
  --max_new_tokens 64 \
  --temperature 0 \
  --result_path "$RESULT"

echo "[INFO] 推理完成: $RESULT"
echo "[INFO] 下一步: python scripts/parse_infer_result.py --pred $RESULT --pairs <对应 _pairs.csv> --out <结果 csv>"
