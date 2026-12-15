#!/bin/bash
# ============================================================================
# Slurm 作业提交脚本 - Qwen3.8-27B-FP8 LoRA 微调
#
# 用法:
#   sbatch train_lora_slurm.sh
#
# 注意: 分区名/模块名/卡数请按你的超算中心实际文档修改 (标有 <== 的行)
# ============================================================================
#SBATCH --job-name=qwen38_sft
#SBATCH --partition=hp_a800             # gpu_a800(152卡) / hp_a800 / gpu_h100 / gpu_h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8               # <== 核卡比限制: 每卡最多 4 核
#SBATCH --gres=gpu:2                    # <== 申请 GPU 卡数 (与 NPROC_PER_NODE 一致)
#SBATCH --time=72:00:00                 # <== 最长运行时间
#SBATCH --output=logs/%x_%j.log
#SBATCH --error=logs/%x_%j.log

set -euo pipefail
mkdir -p logs

# ---------- 超算模块加载 (按实际环境取消注释/修改) ----------
# module purge
# module load cuda/12.8                 # <== 仅 *_offload 模式需要 (DeepSpeedCPUAdam 编译); zero3 不需要
# module load anaconda3/2024.10         # <== 若超算用 module 提供 conda

# ---------- 激活 conda 环境 ----------
if ! command -v conda >/dev/null 2>&1; then
    for c in "$HOME/qwen_conda" "$HOME/run/qwen_conda" "/data/run01/$USER/qwen_conda" "$HOME/miniconda3" "$HOME/miniforge3" /opt/conda; do
        [ -x "$c/bin/conda" ] && export PATH="$c/bin:$PATH" && break
    done
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate qwen

# ---------- 训练参数 (与 train_lora.sh 相同的变量, 此处可覆盖) ----------
export NPROC_PER_NODE=2
# export DEEPSPEED=zero3   # 弃用: A800+FP8 下 zero3 不分片(每卡仍驻留完整权重), 改纯 DDP
export MODEL_DIR=./Qwen3.8-27B-FP8     # 不做 FP8->bf16 转换了 (50GiB 磁盘配额放不下 54GB), 直接用 FP8
export SAVE_STEPS=400
export MAX_LENGTH=1024                 # 纯 DDP 下每卡 54.8GB 权重 + 激活; 1024 留足余量, 跑通后可回调 1536
export GRAD_ACC_STEPS=16               # 全局 batch = 2×1×16 = 32

# Slurm 把本脚本拷贝到计算节点 /var/spool 下执行, $0 指向拷贝路径,
# 不能用 $(dirname "$0") 定位训练脚本; SLURM_SUBMIT_DIR = sbatch 时的目录
cd "${SLURM_SUBMIT_DIR:-$PWD}"
srun bash ./train_lora.sh
