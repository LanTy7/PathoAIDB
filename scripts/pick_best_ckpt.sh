#!/usr/bin/env bash
# ============================================================
# 从训练输出目录中选出 eval_loss 最低且磁盘上仍存在的 checkpoint
# 用法: bash scripts/pick_best_ckpt.sh ./output/Qwen3.8-27B-lora-data-all-1
# 输出: stdout = 最优 checkpoint 目录路径; stderr = 选择过程信息
# ============================================================
set -euo pipefail

ROOT="${1:?用法: pick_best_ckpt.sh <训练输出根目录>}"
[ -d "$ROOT" ] || { echo "[ERROR] 目录不存在: $ROOT" >&2; exit 1; }

PY="$(command -v python3 || command -v python)"
[ -n "$PY" ] || { echo "[ERROR] 找不到 python" >&2; exit 1; }

"$PY" - "$ROOT" <<'EOF'
import glob
import json
import os
import sys

root = sys.argv[1]
ckpts = {}
for p in glob.glob(os.path.join(root, "v*", "checkpoint-*")):
    tail = p.rsplit("checkpoint-", 1)[-1]
    if tail.isdigit():
        ckpts[int(tail)] = p
if not ckpts:
    print(f"[ERROR] {root} 下没找到 checkpoint-*", file=sys.stderr)
    sys.exit(1)

last_step = max(ckpts)
state_path = os.path.join(ckpts[last_step], "trainer_state.json")
evals = {}
if os.path.isfile(state_path):
    with open(state_path) as f:
        for h in json.load(f).get("log_history", []):
            if "eval_loss" in h:
                evals[h["step"]] = h["eval_loss"]

pick = last_step
if evals:
    cand = [s for s in evals if s in ckpts]
    if cand:
        pick = min(cand, key=lambda s: evals[s])
    else:
        print("[WARN] eval 最优 step 的 checkpoint 已被删除, 回退到最后一个", file=sys.stderr)

if evals:
    hist = ", ".join(f"{s}={evals[s]:.4f}" for s in sorted(evals))
    print(f"[INFO] eval_loss 历史: {hist}", file=sys.stderr)
print(f"[INFO] 选中 checkpoint-{pick}", file=sys.stderr)
print(ckpts[pick])
EOF
