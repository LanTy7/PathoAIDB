#!/bin/bash
# ============================================================================
# Slurm 作业 - Qwen3.8-27B-FP8 LoRA 批量分类推理（生产 01–06 号文件，支持分片）
#
# 输入: data/infer_0921_{FILE_ID}.jsonl（或切分后的 _shard{K}of{N}）
#       ⚠️ 这些推理输入需先用 scripts/convert_cartesian_infer.py 从 05 原始 CSV 生成；
#          本仓库未随附 infer_0921_*.jsonl（体积大，历史产物）。
# 输出: output/infer_0921_{FILE_ID}_pred.jsonl（分片则带 _shard 后缀）
# 模型: 默认取 output/Qwen3.8-27B-lora-mix 中最优 checkpoint；可用 ADAPTER_DIR 覆盖
#
# 用法:
#   FILE_ID=06 sbatch infer/infer_0921_slurm.sh
#   for i in $(seq 0 9); do FILE_ID=02 SHARD_ID=$i SHARD_TOTAL=10 sbatch infer/infer_0921_slurm.sh; done
#
# 规模参考（单卡 A800，约 500 token/对、~2000 token/s；新集群单作业上限 7 天）:
#   06: 44万对 ~25-30h；05: 126万对；04: 117万对；03: 123万对；01: 120万对；02: 169万对
#   => 01-05 必须分片（建议 8-16 片）或加卡
# ============================================================================
#SBATCH --job-name=qwen38_infer0921
#SBATCH --partition=a800-8
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=72:00:00
#SBATCH --output=logs/infer0921_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch infer/infer_0921_slurm.sh）" >&2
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

# ---------- 参数 ----------
FILE_ID="${FILE_ID:?用法: FILE_ID=01..06 sbatch infer/infer_0921_slurm.sh}"
SHARD_ID="${SHARD_ID:-}"
SHARD_TOTAL="${SHARD_TOTAL:-}"

MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
OUTROOT="${OUTROOT:-./output/Qwen3.8-27B-lora-mix}"
if [ -z "${ADAPTER_DIR:-}" ]; then
    ADAPTER_DIR="$(bash scripts/pick_best_ckpt.sh "$OUTROOT")"
fi

if [ -n "$SHARD_ID" ] && [ -n "$SHARD_TOTAL" ]; then
    VAL_DATA="${VAL_DATA:-./data/infer_0921_${FILE_ID}_shard${SHARD_ID}of${SHARD_TOTAL}.jsonl}"
    RESULT="${RESULT:-./output/infer_0921_${FILE_ID}_shard${SHARD_ID}of${SHARD_TOTAL}_pred.jsonl}"
else
    VAL_DATA="${VAL_DATA:-./data/infer_0921_${FILE_ID}.jsonl}"
    RESULT="${RESULT:-./output/infer_0921_${FILE_ID}_pred.jsonl}"
fi

[ -d "$ADAPTER_DIR" ] || { echo "[ERROR] adapter 目录不存在: $ADAPTER_DIR"; exit 1; }
[ -f "$VAL_DATA" ] || { echo "[ERROR] 推理输入不存在: $VAL_DATA（需先用 convert_cartesian_infer.py 从 05 CSV 生成）"; exit 1; }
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
