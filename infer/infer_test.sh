#!/usr/bin/env bash
# ============================================================================
# 推理测试 (训练前后均可使用, 验证环境/模型/adapter 是否正常)
#
# 用法 (先 conda activate qwen):
#   bash infer/infer_test.sh                      # 只测基座模型
#   ADAPTER_DIR=./output/.../checkpoint-xxx bash infer/infer_test.sh   # 测 LoRA 效果
# ============================================================================
set -euo pipefail

# ---- 定位项目根目录（以脚本位置为准，任意 cwd 均可运行）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
EXTRA_ARGS=()
if [ -n "${ADAPTER_DIR:-}" ]; then
    EXTRA_ARGS+=(--adapters "$ADAPTER_DIR")
    echo "[INFO] 加载 LoRA adapter: $ADAPTER_DIR"
fi

export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"

swift infer \
  --model "$MODEL_DIR" \
  "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" \
  --stream true \
  --enable_thinking false \
  --max_new_tokens 512 \
  --temperature 0
