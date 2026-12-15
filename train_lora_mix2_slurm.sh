#!/bin/bash
# ============================================================================
# Slurm 作业 - 第二批混合训练 (原训练集 + 1101 清洗后 333 条 x6)
# 从当前最优 checkpoint-737 继续, 强化低频弱类
#
# 输入: data/finetune_mix2_train.jsonl (22716 条)
# 起点: output/Qwen3.8-27B-lora-mix/v0-20261012-143722/checkpoint-737 (金标准 91.58%)
# 验证: data/dev.jsonl (监控遗忘)
# 输出: output/Qwen3.8-27B-lora-mix2/
# ============================================================================
#SBATCH --job-name=qwen38_mix2
#SBATCH --partition=hp_a800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --time=12:00:00
#SBATCH --output=logs/mix2_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs output

# ---------- 定位 qwen 环境 ----------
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
ADAPTERS="./output/Qwen3.8-27B-lora-mix/v0-20261012-143722/checkpoint-737"
TRAIN_DATA="./data/finetune_mix2_train.jsonl"
VAL_DATA="./data/dev.jsonl"
OUTPUT_DIR="./output/Qwen3.8-27B-lora-mix2"

[ -d "$MODEL_DIR" ]  || { echo "[ERROR] 模型目录不存在: $MODEL_DIR"; exit 1; }
[ -d "$ADAPTERS" ]   || { echo "[ERROR] 起点 checkpoint 不存在: $ADAPTERS"; exit 1; }
[ -f "$TRAIN_DATA" ] || { echo "[ERROR] 训练数据不存在: $TRAIN_DATA"; exit 1; }
[ -f "$VAL_DATA" ]   || { echo "[ERROR] 验证数据不存在: $VAL_DATA"; exit 1; }

echo "[INFO] model    : $MODEL_DIR"
echo "[INFO] adapters : $ADAPTERS (继续训练起点)"
echo "[INFO] train    : $TRAIN_DATA ($(wc -l < "$TRAIN_DATA") 条)"
echo "[INFO] val      : $VAL_DATA"
echo "[INFO] output   : $OUTPUT_DIR"

# ---------- 环境 ----------
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128
export NPROC_PER_NODE=2
export MASTER_PORT=29519   # 与 1008(29517)/mix(29518) 区分

# ---------- 混合训练 (从 checkpoint-737 继续, 1 epoch) ----------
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
echo "[INFO] 评估: ADAPTER_DIR=<新checkpoint> TEST_DATA=./data/gold_test.jsonl sbatch eval_1008_slurm.sh"
