#!/bin/bash
# ============================================================================
# Slurm 作业 - 混合训练 (原训练集全量 + 998 新数据 x3) 从 checkpoint-1200 继续
#
# 目标: 学会 998 条人工标注, 同时不遗忘无明确定论(54.3% 仍为最大类)
# 输入: data/finetune_mix_train.jsonl (23712 条, build_mix_train.py 生成)
# 起点: output/Qwen3.8-27B-lora/v0-20260913-222846/checkpoint-1200 (基线 90.76% 金标准)
# 验证: data/dev.jsonl (原验证集, 监控遗忘)
# 输出: output/Qwen3.8-27B-lora-mix/
#
# 与纯 998 继续训练 (train_lora_1008) 的区别:
#   - 训练集含原 20718 条, 无明确定论有 12875 条兜底, 不再遗忘
#   - LR 5e-5 (原 1e-4 减半), 1 epoch, 防过拟合
# ============================================================================
#SBATCH --job-name=qwen38_mix
#SBATCH --partition=hp_a800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/mix_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs output

# ---------- 定位 qwen conda 环境 ----------
PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "/data/home/$USER/run/qwen_conda/envs/qwen/bin/python" \
         "/data/run01/$USER/qwen_conda/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

# ---------- 路径 ----------
MODEL_DIR="./Qwen3.8-27B-FP8"
ADAPTERS="./output/Qwen3.8-27B-lora/v0-20260913-222846/checkpoint-1200"
TRAIN_DATA="./data/finetune_mix_train.jsonl"
VAL_DATA="./data/dev.jsonl"
OUTPUT_DIR="./output/Qwen3.8-27B-lora-mix"

[ -d "$MODEL_DIR" ]  || { echo "[ERROR] 模型目录不存在: $MODEL_DIR"; exit 1; }
[ -d "$ADAPTERS" ]   || { echo "[ERROR] 起点 checkpoint 不存在: $ADAPTERS"; exit 1; }
[ -f "$TRAIN_DATA" ] || { echo "[ERROR] 训练数据不存在: $TRAIN_DATA"; exit 1; }
[ -f "$VAL_DATA" ]   || { echo "[ERROR] 验证数据不存在: $VAL_DATA"; exit 1; }

echo "[INFO] model    : $MODEL_DIR"
echo "[INFO] adapters : $ADAPTERS (继续训练起点)"
echo "[INFO] train    : $TRAIN_DATA ($(wc -l < "$TRAIN_DATA") 条)"
echo "[INFO] val      : $VAL_DATA"
echo "[INFO] output   : $OUTPUT_DIR"

# ---------- 显存/环境 (与原训练一致) ----------
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128
export NPROC_PER_NODE=2
export MASTER_PORT=29518   # 同节点多训练作业时保证唯一 (1008 用过 29517)

# ---------- 混合训练 (从 checkpoint-1200 继续, 1 epoch) ----------
CUDA_VISIBLE_DEVICES=0,1 \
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
echo "[INFO] 评估: TEST_DATA=./data/gold_test.jsonl sbatch eval_1008_slurm.sh (先改 ADAPTER 指向新 checkpoint)"
