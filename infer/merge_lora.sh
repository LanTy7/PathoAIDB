#!/usr/bin/env bash
# ============================================================================
# 合并 LoRA 权重到基座模型 (训练完成后使用)
#
# 用法 (先 conda activate qwen):
#   ADAPTER_DIR=./output/Qwen3.8-27B-lora/vx-xxx/checkpoint-xxx bash infer/merge_lora.sh
#   (ADAPTER_DIR 省略时自动选取 output 目录下最新的 checkpoint)
#
# 说明: 27B 模型合并后为 BF16 完整权重 (~55GB), 确认磁盘空间充足。
#       若只是用 LoRA 推理, 无需合并, 直接用 infer/infer_test.sh 加载 adapter。
# ============================================================================
set -euo pipefail

# ---- 定位项目根目录（以脚本位置为准，任意 cwd 均可运行）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./output}"

# 自动查找最新 checkpoint (也可显式指定 ADAPTER_DIR)
if [ -z "${ADAPTER_DIR:-}" ]; then
    ADAPTER_DIR="$(find "$OUTPUT_ROOT" -type d -name 'checkpoint-*' | sort -t- -k2 -n | tail -n1 || true)"
    [ -n "$ADAPTER_DIR" ] || { echo "[ERROR] 未找到 checkpoint, 请设置 ADAPTER_DIR=..."; exit 1; }
fi
echo "[INFO] 使用 adapter: $ADAPTER_DIR"

swift export \
  --model "$MODEL_DIR" \
  --adapters "$ADAPTER_DIR" \
  --merge_lora true \
  --output_path "${MERGED_DIR:-./output/Qwen3.8-27B-merged}"

echo "[INFO] 合并完成: ${MERGED_DIR:-./output/Qwen3.8-27B-merged}"
