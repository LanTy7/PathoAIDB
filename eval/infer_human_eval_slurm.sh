#!/bin/bash
# ============================================================================
# 人工审核集 (100 条, 无标签) 批量推理（用法: sbatch eval/infer_human_eval_slurm.sh）
#   - 输入: data/human_eval_100.jsonl (由 scripts/human_eval_to_jsonl.py 生成)
#   - 输出: output/human_eval_pred.jsonl (每行含 response)
#   - 无真值标签, 不做准确率计算, 对错由人工判断（审核表用 scripts/make_review_csv.py 生成）
#   - 默认使用当前最优 mix LoRA；可用 ADAPTER_DIR 覆盖
# ============================================================================
#SBATCH --job-name=qwen38_heval
#SBATCH --partition=a800-8
#SBATCH --gres=gpu:a800:1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/qwen38_heval_%j.log

set -euo pipefail

# ---- 定位项目根目录（支持在项目根目录或子目录执行 sbatch）----
_sd="${SLURM_SUBMIT_DIR:-$PWD}"
if [ -d "$_sd/data" ] && [ -d "$_sd/scripts" ]; then
    ROOT="$_sd"
elif [ -d "$_sd/../data" ] && [ -d "$_sd/../scripts" ]; then
    ROOT="$(cd "$_sd/.." && pwd)"
else
    echo "[ERROR] 请在项目根目录执行 sbatch（例如: sbatch eval/infer_human_eval_slurm.sh）" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p logs output

# ---- 定位 qwen 环境 (不依赖 conda 命令) ----
PY=""
for c in "$HOME/run/qwen_conda/envs/qwen/bin/python" \
         "$HOME/miniconda3/envs/qwen/bin/python" \
         "$HOME/miniforge3/envs/qwen/bin/python"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "[ERROR] 找不到 qwen 环境 python，请先运行 bash env/setup.sh"; exit 1; }
export PATH="$(dirname "$PY"):$PATH"
echo "[INFO] python: $PY"

# ---- 配置 ----
MODEL_DIR="${MODEL_DIR:-./Qwen3.8-27B-FP8}"
OUTROOT="${OUTROOT:-./output/Qwen3.8-27B-lora-mix}"
if [ -z "${ADAPTER_DIR:-}" ]; then
    ADAPTER_DIR="$(bash scripts/pick_best_ckpt.sh "$OUTROOT")"
fi
EVAL_DATA="${EVAL_DATA:-./data/human_eval_100.jsonl}"
RESULT="${RESULT:-./output/human_eval_pred.jsonl}"

[ -d "$ADAPTER_DIR" ] || { echo "[ERROR] adapter 目录不存在: $ADAPTER_DIR"; exit 1; }
[ -f "$EVAL_DATA" ] || { echo "[ERROR] 数据不存在: $EVAL_DATA (用 scripts/human_eval_to_jsonl.py 生成)"; exit 1; }
echo "[INFO] adapter: $ADAPTER_DIR"
echo "[INFO] data   : $EVAL_DATA"

export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
export IMAGE_MAX_TOKEN_NUM=1024
export VIDEO_MAX_TOKEN_NUM=128

# ---- 批量推理 (ms-swift 4.5.2 批量路径只认 --val_dataset; 占位 assistant 使其走批处理) ----
swift infer \
  --model "$MODEL_DIR" \
  --adapters "$ADAPTER_DIR" \
  --load_data_args false \
  --val_dataset "$EVAL_DATA" \
  --stream false \
  --enable_thinking false \
  --max_new_tokens 64 \
  --temperature 0 \
  --result_path "$RESULT"

# ---- 结果自检 (条数 + 前 5 条预测) ----
"$PY" - "$RESULT" <<'PYEOF'
import json
import sys

n = 0
responses = []
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        r = d.get("response")
        if isinstance(r, list):
            r = r[0] if r else ""
        responses.append(r or "")
        n += 1
print(f"[INFO] 推理完成: {n} 条 (预期 100)")
for i, r in enumerate(responses[:5], 1):
    print(f"  [{i}] {r}")
if n != 100:
    print(f"[WARN] 条数与 100 不符, 请检查数据或结果对齐")
PYEOF
