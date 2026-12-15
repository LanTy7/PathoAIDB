#!/bin/bash
# ============================================================================
# Slurm 作业 - 混合训练（原训练集全量 + 1008 批 998 条 ×3）
#
# 用法: sbatch train/train_lora_mix_slurm.sh
# 重训流程: ① train/train_lora_slurm.sh 训出基线 → ② 本脚本从基线继续训 mix
# 输入: data/finetune_mix_train.jsonl (23,712 条)
# 起点: 自动选 output/Qwen3.8-27B-lora 中 eval_loss 最低的 checkpoint
#       （也可显式 ADAPTERS=... 覆盖）
# 验证: data/dev.jsonl（监控遗忘）
# 输出: output/Qwen3.8-27B-lora-mix/
#
# 关键设定（沿用已验证配方）:
#   - 原 20,718 条全量保留，无明确定论 62.1% 兜底防灾难性遗忘
#   - LR 5e-5，1 epoch，纯 DDP 2×A800 80GB，max_length 1024
# ============================================================================
#SBATCH --job-name=qwen38_mix
#SBATCH --partition=a800-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/mix_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch train/train_lora_mix_slurm.sh）" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p logs output

# ---------- 定位/激活 qwen 环境 ----------
PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "$HOME/miniconda3/envs/qwen/bin/python" \
         "$HOME/miniforge3/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python，请先运行 bash env/setup.sh"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

# ---------- 路径 ----------
MODEL_DIR="./Qwen3.8-27B-FP8"
START_ROOT="${START_ROOT:-./output/Qwen3.8-27B-lora}"
ADAPTERS="${ADAPTERS:-$(bash scripts/pick_best_ckpt.sh "$START_ROOT")}"
TRAIN_DATA="./data/finetune_mix_train.jsonl"
VAL_DATA="./data/dev.jsonl"
OUTPUT_DIR="./output/Qwen3.8-27B-lora-mix"

[ -d "$MODEL_DIR" ]  || { echo "[ERROR] 模型目录不存在: $MODEL_DIR"; exit 1; }
[ -d "$ADAPTERS" ]   || { echo "[ERROR] 起点 checkpoint 不存在: $ADAPTERS"; exit 1; }
[ -f "$TRAIN_DATA" ] || { echo "[ERROR] 训练数据不存在: $TRAIN_DATA"; exit 1; }
[ -f "$VAL_DATA" ]   || { echo "[ERROR] 验证数据不存在: $VAL_DATA"; exit 1; }

echo "[INFO] model    : $MODEL_DIR"
echo "[INFO] adapters : $ADAPTERS (继续训练起点，来自 $START_ROOT)"
echo "[INFO] train    : $TRAIN_DATA ($(wc -l < "$TRAIN_DATA") 条)"
echo "[INFO] val      : $VAL_DATA"
echo "[INFO] output   : $OUTPUT_DIR"

# ---------- 环境 ----------
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128
export NPROC_PER_NODE=2
export MASTER_PORT=29518

# ---------- 混合训练（从基线最优 checkpoint 继续，1 epoch） ----------
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
NPROC_PER_NODE=2 \
swift sft \
  --model "$MODEL_DIR" \
  --adapters "$ADAPTERS" \
  --tuner_type lora \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --dataset "$TRAIN_DATA" \
  --val_dataset "$VAL_DATA" \
  --load_from_cache_file true \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --gradient_checkpointing true \
  --use_liger_kernel true \
  --add_non_thinking_prefix true \
  --loss_scale ignore_empty_think \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 5e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --max_length 1024 \
  --group_by_length true \
  --save_steps 200 \
  --save_total_limit 3 \
  --eval_steps 200 \
  --logging_steps 5 \
  --report_to tensorboard \
  --dataset_num_proc 4 \
  --dataloader_num_workers 4 \
  --output_dir "$OUTPUT_DIR" \
  --model_name my-model \
  --model_author my-team

echo
echo "[INFO] 训练完成。输出目录: $OUTPUT_DIR"
echo "[INFO] 评估: OUTROOT=$OUTPUT_DIR sbatch eval/eval_slurm.sh"
