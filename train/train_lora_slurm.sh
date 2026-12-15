#!/bin/bash
# ============================================================================
# Slurm 作业 - Qwen3.8-27B-FP8 LoRA 微调（基线重训，新集群适配版）
#
# 用途: 从零训练基线 LoRA 模型（data/train.jsonl 20,718 条，2 epoch）
# 用法:
#   sbatch train/train_lora_slurm.sh
#   若 a800-2 排队较久，可换 8 卡节点申请 2 卡:
#   sbatch -p a800-8 --gres=gpu:a800:2 train/train_lora_slurm.sh
#
# 新集群说明:
#   - GPU 分区: a800-2 (gpu6, 2×A800 80GB) / a800-8 (gpu1,3,4, 每节点 8×A800 80GB)
#   - 环境: ~/run/qwen_conda/envs/qwen (Python 3.12 + torch 2.6.0+cu124)，先 bash env/setup.sh
#   - 纯 DDP：FP8 反量化后每卡约 54.8GB 权重，ZeRO-3 不参与分片，单卡必须 80GB
#   - 基线 1,288 步，旧集群 2×A800 约 6.4h，本作业预留 24h
#   - 输出: output/Qwen3.8-27B-lora/v0-<时间戳>/checkpoint-*
# ============================================================================
#SBATCH --job-name=qwen38_sft
#SBATCH --partition=a800-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:2
#SBATCH --time=24:00:00
#SBATCH --output=logs/qwen38_sft_%j.log
#SBATCH --error=logs/qwen38_sft_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch train/train_lora_slurm.sh）" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p logs output

# ---------- 激活 conda 环境（无需 module load） ----------
if ! command -v conda >/dev/null 2>&1; then
    for c in "$HOME/run/qwen_conda" "$HOME/qwen_conda" "$HOME/miniconda3" "$HOME/miniforge3" "/opt/app/anaconda3"; do
        if [ -x "$c/bin/conda" ]; then export PATH="$c/bin:$PATH"; break; fi
    done
fi
command -v conda >/dev/null 2>&1 || { echo "[ERROR] 找不到 conda，请先运行 bash env/setup.sh"; exit 1; }
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate qwen

# ---------- 训练参数（与 train_lora.sh 同名变量，可在此覆盖） ----------
export NPROC_PER_NODE=2
# export DEEPSPEED=zero3   # 弃用：A800+FP8 下 zero3 不分片（每卡仍驻留完整权重），纯 DDP 即可
export MODEL_DIR=./Qwen3.8-27B-FP8
export OUTPUT_DIR=./output/Qwen3.8-27B-lora
export SAVE_STEPS=400
export MAX_LENGTH=1024                 # 纯 DDP 下每卡 54.8GB 权重 + 激活；1024 留足余量
export GRAD_ACC_STEPS=16               # 全局 batch = 2×1×16 = 32

# Slurm 把本脚本拷贝到计算节点 /var/spool 下执行，$0 指向拷贝路径，
# 不能用 $(dirname "$0") 定位训练脚本；SLURM_SUBMIT_DIR = sbatch 时的目录
srun bash ./train/train_lora.sh
