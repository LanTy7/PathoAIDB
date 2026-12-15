#!/usr/bin/env bash
# ============================================================================
# Qwen3.8-27B-FP8 LoRA 微调启动脚本 (ms-swift / transformers 后端)
#
# 用法 (先 conda activate qwen；在项目根目录或任意目录均可):
#   bash train/train_lora.sh
#
# 所有参数均可用环境变量覆盖, 例如:
#   NPROC_PER_NODE=4 DEEPSPEED=zero3 MAX_LENGTH=4096 bash train/train_lora.sh
#
# 显存参考 (LoRA, bfloat16):
#   FP8 权重训练时反量化为 BF16 计算, 27B 权重约 54.8 GB:
#   A800 上 FP8 反量化加载路径不参与 ZeRO-3 分片 (实测每卡驻留完整权重),
#   因此默认不用 DeepSpeed, 走纯 DDP: 每卡 54.8GB 权重 + ~6GB 激活 + 缓冲 ≈ 62-64GB
#   注意: *_offload 变体会触发 DeepSpeedCPUAdam JIT 编译, 需计算节点有 nvcc (本集群没有)
# ============================================================================
set -euo pipefail

# ---- 定位项目根目录（以脚本位置为准，任意 cwd 均可运行）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

# ---------------- 可调参数 (环境变量可覆盖) ----------------
MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"        # 模型目录
TRAIN_DATA="${TRAIN_DATA:-./data/train.jsonl}"      # 训练数据 (格式见 data/train_example.jsonl)
VAL_DATA="${VAL_DATA:-./data/dev.jsonl}"            # 验证数据 (不存在则自动从训练集切 1%)
OUTPUT_DIR="${OUTPUT_DIR:-./output/Qwen3.8-27B-lora}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"               # 单节点 GPU 卡数
DEEPSPEED="${DEEPSPEED:-}"                            # 留空 = 纯 DDP (A800+FP8 下 zero3 不分片, 已实测弃用); 可选 zero2/zero3/zero2_offload/zero3_offload
ATTN_IMPL="${ATTN_IMPL:-sdpa}"                      # sdpa(稳) / flash_attention_2(需已装 flash-attn)
MAX_LENGTH="${MAX_LENGTH:-1536}"                    # 单样本最大 token 数
BS="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"              # 每卡 batch size
GRAD_ACC="${GRAD_ACC_STEPS:-16}"                    # 梯度累积 (全局 batch = NPROC*BS*GRAD_ACC)
LR="${LR:-1e-4}"                                    # LoRA 学习率
EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-32}"
SAVE_STEPS="${SAVE_STEPS:-100}"
MODEL_NAME="${MODEL_NAME:-my-model}"                # 自我认知用, 可改成你的模型名
MODEL_AUTHOR="${MODEL_AUTHOR:-my-team}"

# ---------------- 前置检查 ----------------
[ -d "$MODEL_DIR" ] || { echo "[ERROR] 模型目录不存在: $MODEL_DIR (可用 MODEL_DIR=... 覆盖)"; exit 1; }
[ -f "$TRAIN_DATA" ] || { echo "[ERROR] 训练数据不存在: $TRAIN_DATA (格式参考 data/train_example.jsonl)"; exit 1; }

# ---------------- 多模态预处理限制 (节省显存, 按需调整) ----------------
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-12}"

# ---------------- NCCL / IB 网络 (超算多卡通信慢或报错时按超算文档调整) ----------------
# export NCCL_IB_HCA=mlx5_0,mlx5_1
# export NCCL_SOCKET_IFNAME=ib0
# export NCCL_DEBUG=INFO

# ---------------- 启动训练 ----------------
if [ -f "$VAL_DATA" ]; then
    VAL_ARGS=(--val_dataset "$VAL_DATA")
else
    VAL_ARGS=(--split_dataset_ratio 0.01)
fi

# ---------------- DeepSpeed (可选; DEEPSPEED 留空则纯 DDP) ----------------
if [ -n "$DEEPSPEED" ]; then
    DS_ARGS=(--deepspeed "$DEEPSPEED")
else
    DS_ARGS=()
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}" \
NPROC_PER_NODE="$NPROC_PER_NODE" \
swift sft \
  --model "$MODEL_DIR" \
  --tuner_type lora \
  --lora_rank "$LORA_RANK" \
  --lora_alpha "$LORA_ALPHA" \
  --target_modules all-linear \
  --dataset "$TRAIN_DATA" \
  "${VAL_ARGS[@]}" \
  --load_from_cache_file true \
  --torch_dtype bfloat16 \
  --attn_impl "$ATTN_IMPL" \
  ${DS_ARGS[@]+"${DS_ARGS[@]}"} \
  --gradient_checkpointing true \
  --use_liger_kernel true \
  --add_non_thinking_prefix true \
  --loss_scale ignore_empty_think \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size "$BS" \
  --gradient_accumulation_steps "$GRAD_ACC" \
  --learning_rate "$LR" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --max_length "$MAX_LENGTH" \
  --group_by_length true \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit 3 \
  --eval_steps "$SAVE_STEPS" \
  --logging_steps 5 \
  --report_to tensorboard \
  --dataset_num_proc 4 \
  --dataloader_num_workers 4 \
  --output_dir "$OUTPUT_DIR" \
  --model_name "$MODEL_NAME" \
  --model_author "$MODEL_AUTHOR"

echo
echo "[INFO] 训练完成。输出目录: $OUTPUT_DIR"
echo "[INFO] 断点续训: 在上方 swift sft 追加 --resume_from_checkpoint <checkpoint路径>"
echo "[INFO] 合并 LoRA: bash infer/merge_lora.sh"
echo "[INFO] 查看曲线: tensorboard --logdir $OUTPUT_DIR"
