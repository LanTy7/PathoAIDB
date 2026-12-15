#!/usr/bin/env bash
# ============================================================================
# 从 ModelScope 下载模型 (可选, 直接在超算上下载通常比本地上传快)
#
# 用法 (先 conda activate qwen):
#   bash download_model.sh                       # 默认 Qwen/Qwen3.8-27B-FP8
#   MODEL_ID=Qwen/Qwen3.8-27B bash download_model.sh
#
# 注: MODEL_ID 以 ModelScope 模型页为准 (HF 侧同名仓库可用 huggingface-cli)
# ============================================================================
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B-FP8}"
LOCAL_DIR="${LOCAL_DIR:-./Qwen3.8-27B-FP8}"

pip show modelscope >/dev/null 2>&1 || pip install -U modelscope

modelscope download --model "$MODEL_ID" --local_dir "$LOCAL_DIR"
echo "[INFO] 下载完成: $LOCAL_DIR"
