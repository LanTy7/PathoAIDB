#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总 v2 实验运行：训练期 val 曲线（Macro-F1 选模） + 测试集 Scorecard 结果。

读取：
  - output/<run>/run_meta.json（配置/git/seed/GPU）
  - output/<run>/v*/logging.jsonl（每 200 step 的 val 指标）
  - output/eval_<run>/scorecard.json（eval_v2_slurm.sh 产出，可选）
输出：
  - Markdown 汇总（默认 reports/v2/summary.md）与 JSON

用法（项目根目录）：
  python scripts/summarize_runs.py --runs output/v2_baseline output/v2_bal_floor1200
  python scripts/summarize_runs.py --runs output/v2_* --out-md reports/v2/summary.md
"""
import argparse
import glob
import io
import json
import os
from collections import OrderedDict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_jsonl(path):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def load_run(run_dir):
    name = os.path.basename(os.path.normpath(run_dir))
    info = {"name": name, "dir": run_dir}
    meta_p = os.path.join(run_dir, "run_meta.json")
    if os.path.isfile(meta_p):
        try:
            m = json.load(open(meta_p, encoding="utf-8"))
            info["meta"] = {
                "config": m.get("config_path"), "seed": m.get("seed"),
                "nproc": m.get("nproc_per_node"), "gpu": m.get("gpu"),
                "git_commit": m.get("git_commit"), "slurm_job_id": m.get("slurm_job_id"),
                "lr": m.get("learning_rate"), "rank": m.get("lora_rank"),
                "max_length": m.get("max_length"),
            }
            info["argv"] = m.get("argv", [])
        except Exception:
            pass
    # 训练 val 曲线：优先最新 checkpoint 的 trainer_state.json（含 step）；回退 logging.jsonl
    evals = []
    ckpt_dirs = [p for p in glob.glob(os.path.join(run_dir, "**", "checkpoint-*"), recursive=True)
                 if os.path.isdir(p) and os.path.basename(p).rsplit("-", 1)[-1].isdigit()]
    ckpt_dirs.sort(key=lambda p: int(os.path.basename(p).rsplit("-", 1)[-1]))
    state_used = False
    for ckpt in reversed(ckpt_dirs):
        st_p = os.path.join(ckpt, "trainer_state.json")
        if not os.path.isfile(st_p):
            continue
        try:
            st = json.load(open(st_p, encoding="utf-8"))
        except Exception:
            continue
        for h in st.get("log_history", []):
            if "eval_macro_f1" in h:
                evals.append({
                    "step": h.get("step"), "macro_f1": h["eval_macro_f1"],
                    "accuracy": h.get("eval_accuracy"), "weighted_f1": h.get("eval_weighted_f1"),
                    "parse_fail_rate": h.get("eval_parse_fail_rate"),
                    "eval_loss": h.get("eval_loss"), "runtime": h.get("eval_runtime"),
                })
        if evals:
            info["state"] = st_p
            info["best_model_checkpoint"] = st.get("best_model_checkpoint")
            info["best_metric"] = st.get("best_metric")
            state_used = True
            break
    if not state_used:
        logs = sorted(glob.glob(os.path.join(run_dir, "v*", "logging.jsonl")))
        if logs:
            info["logging"] = logs[-1]
            for h in read_jsonl(logs[-1]):
                if "eval_macro_f1" in h:
                    step = None
                    gs = h.get("global_step/max_steps")
                    if isinstance(gs, str) and "/" in gs:
                        try:
                            step = int(gs.split("/")[0])
                        except Exception:
                            step = None
                    evals.append({
                        "step": step if step is not None else h.get("step"),
                        "macro_f1": h["eval_macro_f1"],
                        "accuracy": h.get("eval_accuracy"), "weighted_f1": h.get("eval_weighted_f1"),
                        "parse_fail_rate": h.get("eval_parse_fail_rate"),
                        "eval_loss": h.get("eval_loss"), "runtime": h.get("eval_runtime"),
                    })
    info["evals"] = evals
    if evals:
        best = max(evals, key=lambda e: (e["macro_f1"], e["accuracy"] or 0))
        info["best_val"] = best
    # 测试集 scorecard
    sc_p = os.path.join(ROOT, "output", f"eval_{name}", "scorecard.json")
    if os.path.isfile(sc_p):
        try:
            sc = json.load(open(sc_p, encoding="utf-8"))
            info["scorecard_path"] = sc_p
            for r in sc.get("runs", []):
                if r["name"] in (name, name + "_base") or True:
                    info["test"] = r["metrics"]
                    info["test_run_name"] = r["name"]
                    break
            info["comparisons"] = sc.get("comparisons", [])
            info["baseline"] = sc.get("baseline")
        except Exception:
            pass
    return info


def fmt_pct(x):
    return f"{x*100:.2f}%" if isinstance(x, (int, float)) else "-"


def fmt_ci_pp(ci):
    if not ci:
        return "-"
    return f"[{ci[0]*100:.2f}, {ci[1]*100:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["output/v2_baseline", "output/v2_bal_floor1200"])
    ap.add_argument("--out-md", default=os.path.join(ROOT, "reports", "v2", "summary.md"))
    ap.add_argument("--out-json", default=os.path.join(ROOT, "reports", "v2", "summary.json"))
    args = ap.parse_args()

    run_dirs = []
    for pat in args.runs:
        g = sorted(glob.glob(pat)) or [pat]
        run_dirs.extend(g)
    runs = []
    for d in run_dirs:
        if os.path.isdir(d):
            runs.append(load_run(d))
        else:
            print(f"[WARN] run 目录不存在，跳过: {d}")
    if not runs:
        raise SystemExit("[ERROR] 未找到任何 run 目录")

    md = ["# PathoAIDB v2 实验汇总（自动生成）\n"]
    md.append("> 由 `scripts/summarize_runs.py` 生成；训练选模指标 = val Macro-F1；测试指标来自 `output/eval_<run>/scorecard.json`。\n")
    md.append("\n## 1. 运行与结果总表\n")
    md.append("| run | 配置 | seed | GPU | best step | val Macro-F1 | val Acc | test Acc [95% CI] | test Macro-F1 [95% CI] | Weighted-F1 | MCC | parse 失败 |")
    md.append("|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|")
    for r in runs:
        meta = r.get("meta", {})
        bv = r.get("best_val") or {}
        t = r.get("test") or {}
        ci = t.get("ci", {})
        md.append(
            f"| {r['name']} | {os.path.basename(str(meta.get('config', '-')))} | {meta.get('seed', '-')} | "
            f"{meta.get('nproc', '-')}×A800 | {bv.get('step', '-')} | {fmt_pct(bv.get('macro_f1'))} | "
            f"{fmt_pct(bv.get('accuracy'))} | "
            f"{fmt_pct(t.get('accuracy'))} {fmt_ci_pp(ci.get('accuracy_ci'))} | "
            f"**{fmt_pct(t.get('macro_f1'))}** {fmt_ci_pp(ci.get('macro_f1_ci'))} | "
            f"{fmt_pct(t.get('weighted_f1'))} | "
            f"{t.get('mcc', 0):.4f} | {t.get('parse_fail', '-')} |"
            if t else
            f"| {r['name']} | {os.path.basename(str(meta.get('config', '-')))} | {meta.get('seed', '-')} | "
            f"{meta.get('nproc', '-')}×A800 | {bv.get('step', '-')} | {fmt_pct(bv.get('macro_f1'))} | "
            f"{fmt_pct(bv.get('accuracy'))} | 待评测 | 待评测 | 待评测 | 待评测 | 待评测 |")

    md.append("\n## 2. 训练期 val 曲线（每 200 step 生成式评估；按 Macro-F1 选模/早停）\n")
    for r in runs:
        evals = r.get("evals") or []
        if not evals:
            continue
        md.append(f"### {r['name']}\n")
        md.append("| step | val Macro-F1 | val Acc | Weighted-F1 | parse 失败率 | eval_loss |")
        md.append("|---:|---:|---:|---:|---:|---:|")
        for e in evals:
            loss = f"{e['eval_loss']:.4f}" if e.get("eval_loss") is not None else "-"
            md.append(f"| {e['step']} | {fmt_pct(e['macro_f1'])} | {fmt_pct(e['accuracy'])} | "
                      f"{fmt_pct(e['weighted_f1'])} | {fmt_pct(e['parse_fail_rate'])} | {loss} |")
        md.append("")

    md.append("\n## 3. 测试集对比（vs baseline；McNemar + 配对 bootstrap）\n")
    any_comp = False
    for r in runs:
        for c in r.get("comparisons", []):
            any_comp = True
            mc = c["mcnemar"]
            b = c["boot"]
            md.append(f"- `{r['name']}` vs `{c['vs']}`: ΔAcc={b['delta_accuracy']['point']*100:+.2f}pp "
                      f"[{b['delta_accuracy']['ci'][0]*100:+.2f}, {b['delta_accuracy']['ci'][1]*100:+.2f}], "
                      f"McNemar p={mc['p_exact']:.4g} (b/c={mc['b']}/{mc['c']}); "
                      f"ΔMacro-F1={b['delta_macro_f1']['point']*100:+.2f}pp "
                      f"[{b['delta_macro_f1']['ci'][0]*100:+.2f}, {b['delta_macro_f1']['ci'][1]*100:+.2f}]")
    if not any_comp:
        md.append("（尚无同表对比结果；用 `EXTRA_RUNS=... BASELINE=...` 生成 scorecard 后重跑本脚本）")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with io.open(args.out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    with io.open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(runs, f, ensure_ascii=False, indent=1, default=str)
    print("\n".join(md))
    print(f"\n[OK] {args.out_md}\n[OK] {args.out_json}")


if __name__ == "__main__":
    main()
