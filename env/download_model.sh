#!/usr/bin/env bash
# ============================================================================
# 从 ModelScope 下载基座模型权重 Qwen/Qwen3.8-27B-FP8（需登录节点可联网）
#
# 用法（在项目根目录或任意目录均可）:
#   bash env/download_model.sh
#   MODEL_ID=Qwen/Qwen3.8-27B-FP8 LOCAL_DIR=./Qwen3.8-27B-FP8 bash env/download_model.sh
#
# 建议: 大数据量下载优先使用 env/download_model_local.py（直连 resolve URL、
#       断点续传、不经过 SDK 缓存）；若网络走慢代理，先 unset http_proxy https_proxy all_proxy
# 下载后请校验: python scripts/verify_model.py
# ============================================================================
set -euo pipefail

# ---- 定位项目根目录（以脚本位置为准，任意 cwd 均可运行）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B-FP8}"
LOCAL_DIR="${LOCAL_DIR:-./Qwen3.8-27B-FP8}"

pip show modelscope >/dev/null 2>&1 || pip install -U modelscope
modelscope download --model "$MODEL_ID" --local_dir "$LOCAL_DIR"
echo "[INFO] 下载完成: $LOCAL_DIR"
echo "[INFO] 校验: python scripts/verify_model.py"
