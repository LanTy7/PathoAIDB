# -*- coding: utf-8 -*-
"""从 calc_acc.py 生成的 detail jsonl (逐条 gold/pred) 算完整分类指标并对比多版。

用法 (超算 python3 或本地均可, 无第三方依赖):
    python3 scripts/calc_full_metrics.py \
        baseline:output/test_pred_gold_base_detail.jsonl \
        pure998:output/test_pred_1008_gold_detail.jsonl \
        mix:output/test_pred_mix_gold_detail.jsonl

每个参数格式: 名称:detail文件路径
输出: 每版 accuracy + 每类 P/R/F1 + macro/weighted 汇总对比表。
"""
import json
import sys
from collections import Counter, defaultdict

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS



def load(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def metrics(items):
    """返回 dict: accuracy, per-class {P,R,F1,support}, macro/weighted 汇总."""
    golds, preds = [], []
    for d in items:
        g = (d.get("gold") or "").strip()
        p = (d.get("pred") or "__解析失败__").strip()
        golds.append(g)
        preds.append(p)

    n = len(golds)
    correct = sum(1 for g, p in zip(golds, preds) if g == p)

    # 混淆矩阵: cm[gold][pred]
    cm = Counter(zip(golds, preds))

    per = {}
    for lab in LABELS:
        tp = cm.get((lab, lab), 0)
        fn = sum(cm.get((lab, p), 0) for p in LABELS if p != lab)
        fp = sum(cm.get((g, lab), 0) for g in LABELS if g != lab)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / support if support else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per[lab] = {"P": prec, "R": rec, "F1": f1, "support": support}

    # 宏观 (各类等权)
    macro_p = sum(per[l]["P"] for l in LABELS) / len(LABELS)
    macro_r = sum(per[l]["R"] for l in LABELS) / len(LABELS)
    macro_f1 = sum(per[l]["F1"] for l in LABELS) / len(LABELS)

    # 加权 (按 support 加权, 即 micro 口径)
    total_support = sum(per[l]["support"] for l in LABELS)
    w_p = sum(per[l]["P"] * per[l]["support"] for l in LABELS) / total_support
    w_r = sum(per[l]["R"] * per[l]["support"] for l in LABELS) / total_support
    w_f1 = sum(per[l]["F1"] * per[l]["support"] for l in LABELS) / total_support

    return {
        "accuracy": correct / n if n else 0.0,
        "n": n,
        "correct": correct,
        "per": per,
        "macro": {"P": macro_p, "R": macro_r, "F1": macro_f1},
        "weighted": {"P": w_p, "R": w_r, "F1": w_f1},
    }


def main():
    args = [a for a in sys.argv[1:] if ":" in a]
    if not args:
        print("用法: python3 calc_full_metrics.py name:detail.jsonl [name2:detail2.jsonl ...]")
        sys.exit(1)

    results = []
    for a in args:
        name, path = a.split(":", 1)
        try:
            items = load(path)
            m = metrics(items)
            m["name"] = name
            results.append(m)
        except FileNotFoundError:
            print(f"[WARN] 找不到 {path}, 跳过 {name}")
            continue

    if not results:
        print("[ERROR] 没有可用的 detail 文件")
        sys.exit(1)

    # ---- 汇总对比表 ----
    print("=" * 78)
    print(f"{'指标':<16}" + "".join(f"{r['name']:>20}" for r in results))
    print("=" * 78)
    print(f"{'样本数':<16}" + "".join(f"{r['n']:>20}" for r in results))
    print(f"{'正确数':<16}" + "".join(f"{r['correct']:>20}" for r in results))
    print(f"{'准确率 Accuracy':<16}" + "".join(f"{r['accuracy']*100:>19.2f}%" for r in results))
    print(f"{'宏平均P (macro-P)':<16}" + "".join(f"{r['macro']['P']*100:>19.2f}%" for r in results))
    print(f"{'宏平均R (macro-R)':<16}" + "".join(f"{r['macro']['R']*100:>19.2f}%" for r in results))
    print(f"{'宏平均F1 (macro-F1)':<16}" + "".join(f"{r['macro']['F1']*100:>19.2f}%" for r in results))
    print(f"{'加权P (weighted-P)':<16}" + "".join(f"{r['weighted']['P']*100:>19.2f}%" for r in results))
    print(f"{'加权R (weighted-R)':<16}" + "".join(f"{r['weighted']['R']*100:>19.2f}%" for r in results))
    print(f"{'加权F1 (weighted-F1)':<16}" + "".join(f"{r['weighted']['F1']*100:>19.2f}%" for r in results))
    print("-" * 78)

    # ---- 每类 F1 ----
    print("\n各类别 F1 (以及 P / R):")
    for lab in LABELS:
        line = f"{lab:<16}"
        for r in results:
            d = r["per"].get(lab, {})
            f1 = d.get("F1", 0.0) * 100
            p = d.get("P", 0.0) * 100
            r_ = d.get("R", 0.0) * 100
            sup = d.get("support", 0)
            line += f"{f1:>8.2f} | P{p:5.1f} R{r_:5.1f} (n={sup})".ljust(24)
        print(line)

    print("\n注: 每格格式 = F1% | P(precision) R(recall) (n=该类样本数)")


if __name__ == "__main__":
    main()
