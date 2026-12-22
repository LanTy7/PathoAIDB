#!/bin/bash
# ============================================================================
# Slurm 作业 - PathoAIDB v2 训练（YAML 配置驱动；val Macro-F1 选模 + 早停）
#
# 用法（项目根目录）:
#   sbatch train/train_v2_slurm.sh                                # 默认 configs/v2_baseline.yaml，a800-2 ×2 卡
#   CONFIG=configs/v2_balanced.yaml sbatch train/train_v2_slurm.sh
#   # 用整机 8×A800 加速（a800-8 分区；需同时给 NPROC_PER_NODE）:
#   NPROC_PER_NODE=8 sbatch -p a800-8 --gres=gpu:a800:8 train/train_v2_slurm.sh
#
# 说明:
#   - 启动器 scripts/sft_with_metrics.py = 等价 `swift sft <config.yaml>` + 注册 macro_f1 指标 + 写 run_meta.json
#   - 早停/选模：config 中 predict_with_generate=true、eval_metric=macro_f1、metric_for_best_model=macro_f1、
#     load_best_model_at_end=true、early_stop_interval=2；eval_steps 与 save_steps 必须一致
#   - 输出目录由 config 的 output_dir 指定（swift 会追加 v0-<时间戳>/checkpoint-*；
#     run_meta.json 写在 output_dir 根目录）
# ============================================================================
#SBATCH --job-name=pathoaidb_v2_train
#SBATCH --partition=a800-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:2
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_v2_%j.log
#SBATCH --error=logs/train_v2_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch train/train_v2_slurm.sh）" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p logs output

# ---- 定位 qwen 环境（torchrun / swift 均在环境 bin 中）----
PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "$HOME/miniconda3/envs/qwen/bin/python" \
         "$HOME/miniforge3/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python，请先运行 bash env/setup.sh"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"

# ---- 配置与前置检查 ----
CONFIG="${CONFIG:-configs/v2_baseline.yaml}"
[ -f "$CONFIG" ] || { echo "[ERROR] 配置文件不存在: $CONFIG"; exit 1; }
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
export NPROC_PER_NODE
export MASTER_PORT="${MASTER_PORT:-29531}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"

[ -d "./Qwen3.8-27B-FP8" ] || { echo "[ERROR] 模型目录不存在: ./Qwen3.8-27B-FP8"; exit 1; }
[ -f "./data_v2/train.jsonl" ] && [ -f "./data_v2/val.jsonl" ] || {
    echo "[ERROR] data_v2 缺失：请先运行 python scripts/build_data_v2.py"; exit 1; }

echo "[INFO] ROOT=$ROOT"
echo "[INFO] CONFIG=$CONFIG  NPROC_PER_NODE=$NPROC_PER_NODE  MASTER_PORT=$MASTER_PORT"
echo "[INFO] python=$PY"
echo "[INFO] SLURM_JOB_ID=${SLURM_JOB_ID:-none}  node=$(hostname)"
which torchrun || { echo "[ERROR] 未找到 torchrun"; exit 1; }

# 可选额外参数（覆盖 YAML 中的同名参数；空格分隔）
EXTRA_ARGS="${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
torchrun --nproc_per_node="$NPROC_PER_NODE" --master_port="$MASTER_PORT" \
  scripts/sft_with_metrics.py "$CONFIG" $EXTRA_ARGS

echo
echo "[INFO] 训练完成。查看输出目录: $(grep -E '^output_dir' "$CONFIG" | head -1)"
echo "[INFO] 评估: OUTROOT=<output_dir> sbatch eval/eval_v2_slurm.sh"
