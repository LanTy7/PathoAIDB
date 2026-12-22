#!/usr/bin/env bash
# ============================================================================
# 从训练输出目录中选出最佳 checkpoint 并输出其路径（供 eval / infer 脚本使用）
#
# 选择规则（v2：按 val Macro-F1 选模；兼容旧版按 eval_loss）：
#   1) 优先 trainer_state.json 中的 best_model_checkpoint（若磁盘上仍存在）；
#   2) 否则取 log_history 中 eval_macro_f1 最高的 step 对应 checkpoint；
#   3) 再否则取 eval_loss 最低的 step；
#   4) 都没有则取最后一个 checkpoint；
#   5) 若没有任何 checkpoint-* 但输出根目录包含 adapter_config.json，则返回该目录。
#
# 用法: bash scripts/pick_best_ckpt.sh ./output/v2_baseline
# 输出: stdout = 最优 checkpoint 目录路径; stderr = 选择过程信息
# ============================================================================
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
cwd = os.getcwd()

ckpts = {}
for p in glob.glob(os.path.join(root, "**", "checkpoint-*"), recursive=True):
    if not os.path.isdir(p):
        continue
    tail = os.path.basename(p).rsplit("checkpoint-", 1)[-1]
    if tail.isdigit():
        step = int(tail)
        # 若存在多个 v* 目录且 step 相同，优先 mtime 最新的
        if step in ckpts and os.path.getmtime(ckpts[step]) > os.path.getmtime(p):
            continue
        ckpts[step] = p

if not ckpts:
    if os.path.isfile(os.path.join(root, "adapter_config.json")):
        print(f"[INFO] 未找到 checkpoint-*，但根目录含 adapter_config.json，直接使用根目录", file=sys.stderr)
        print(root)
        sys.exit(0)
    print(f"[ERROR] {root} 下没找到 checkpoint-* 或 adapter", file=sys.stderr)
    sys.exit(1)

last_step = max(ckpts)
state_path = os.path.join(ckpts[last_step], "trainer_state.json")
state = {}
if os.path.isfile(state_path):
    try:
        state = json.load(open(state_path, encoding="utf-8"))
    except Exception:
        state = {}

# ---- 1) best_model_checkpoint ----
best = state.get("best_model_checkpoint") or state.get("best_model_checkpoint_path")
if best:
    cands = [best, os.path.join(cwd, best), os.path.join(root, os.path.basename(best))]
    # 去掉可能的 "./" 前缀
    cands += [os.path.normpath(c) for c in list(cands)]
    for c in cands:
        if c and os.path.isdir(c) and os.path.isfile(os.path.join(c, "adapter_config.json")) or \
                (c and os.path.isdir(c) and os.path.isfile(os.path.join(c, "adapter_model.safetensors"))):
            print(f"[INFO] 使用 trainer_state.best_model_checkpoint: {c}", file=sys.stderr)
            print(c)
            sys.exit(0)
    # 路径失效：尝试按 step 匹配本地 ckpt
    tail = os.path.basename(str(best)).rsplit("checkpoint-", 1)[-1]
    if tail.isdigit() and int(tail) in ckpts:
        print(f"[INFO] best_model_checkpoint 路径失效，按 step 匹配到 checkpoint-{tail}", file=sys.stderr)
        print(ckpts[int(tail)])
        sys.exit(0)
    print(f"[WARN] best_model_checkpoint 指向的目录不存在: {best}；回退到指标选择", file=sys.stderr)

# ---- 2/3) log_history 指标选择 ----
hist = state.get("log_history", [])
evals = {}
for h in hist:
    if "eval_macro_f1" in h or "eval_accuracy" in h:
        evals[h.get("step")] = (
            h.get("eval_macro_f1", float("-inf")),
            h.get("eval_accuracy", float("-inf")),
            h.get("eval_loss", float("inf")),
        )

pick = last_step
reason = "最后一个 checkpoint"
if evals:
    cand = [s for s in evals if s in ckpts]
    if cand:
        pick = max(cand, key=lambda s: (evals[s][0], evals[s][1], -evals[s][2]))
        reason = "eval_macro_f1 最高"
        print("[INFO] eval_macro_f1 历史: " +
              ", ".join(f"{s}={evals[s][0]:.4f}" for s in sorted(evals)), file=sys.stderr)
    else:
        print("[WARN] eval 最优 step 的 checkpoint 已被删除, 回退到最后一个", file=sys.stderr)
else:
    losses = {}
    for h in hist:
        if "eval_loss" in h:
            losses[h.get("step")] = h["eval_loss"]
    cand = [s for s in losses if s in ckpts]
    if cand:
        pick = min(cand, key=lambda s: losses[s])
        reason = "eval_loss 最低（旧口径）"
        print("[INFO] eval_loss 历史: " + ", ".join(f"{s}={losses[s]:.4f}" for s in sorted(losses)),
              file=sys.stderr)
print(f"[INFO] 选中 checkpoint-{pick}（{reason}）", file=sys.stderr)
print(ckpts[pick])
EOF
