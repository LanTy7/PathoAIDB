#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对比 swift infer 批量推理结果与测试集真值, 输出总体/分类别准确率。

用法:
    python scripts/calc_acc.py data/test.jsonl output/test_pred.jsonl
"""
import json
import re
import sys
from collections import Counter

LABELS = ["无明确定论", "转述结论", "共存案例", "人群统计", "提示性关联",
          "机制研究", "否定", "益生菌", "无法判定", "干预验证"]


def read_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def clean(resp):
    if not resp:
        return ""
    s = str(resp)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = re.sub(r"<\|.*?\|>", "", s)
    return s.strip().strip("\"'「」『』` ").strip()


def map_label(resp):
    s = clean(resp)
    if s in LABELS:
        return s
    hits = [l for l in LABELS if l in s]
    if hits:
        return max(hits, key=len)
    return "__解析失败__"


def main():
    test_path = sys.argv[1] if len(sys.argv) > 1 else "data/test.jsonl"
    pred_path = sys.argv[2] if len(sys.argv) > 2 else "output/test_pred.jsonl"

    golds = [d["messages"][-1]["content"].strip() for d in read_jsonl(test_path)]
    raw_items = read_jsonl(pred_path)

    preds = []
    for d in raw_items:
        r = None
        for k in ("response", "prediction", "output", "answer"):
            v = d.get(k)
            if isinstance(v, list):
                v = v[0] if v else None
            if v:
                r = v
                break
        preds.append(r or "")

    n = min(len(golds), len(preds))
    if len(golds) != len(preds):
        print(f"[警告] 真值 {len(golds)} 条, 预测 {len(preds)} 条, 按前 {n} 条对齐")

    gold = golds[:n]
    mapped = [map_label(p) for p in preds[:n]]

    correct = sum(1 for g, p in zip(gold, mapped) if g == p)
    parse_fail = sum(1 for p in mapped if p == "__解析失败__")

    print(f"样本数: {n}, 正确: {correct}, 准确率: {correct / n:.4f}")
    if parse_fail:
        print(f"[警告] {parse_fail} 条预测未能解析出类别 (计入错误)")

    print("\n各类别召回率:")
    cm = Counter(zip(gold, mapped))
    for lab in LABELS:
        sup = sum(1 for g in gold if g == lab)
        if sup:
            ok = cm.get((lab, lab), 0)
            print(f"  {lab}: {ok}/{sup} = {ok / sup:.4f}")
        else:
            print(f"  {lab}: 测试集无此类样本")

    print("\n混淆情况 (真实 -> 预测, 仅错误):")
    for (g, p), c in sorted(cm.items(), key=lambda x: -x[1]):
        if g != p and c:
            print(f"  {g} -> {p}: {c}")

    out_path = pred_path.rsplit(".", 1)[0] + "_detail.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for g, p, raw in zip(gold, mapped, preds[:n]):
            f.write(json.dumps({"gold": g, "pred": p, "raw": (raw or "")[:200]},
                               ensure_ascii=False) + "\n")
    print(f"\n逐条明细: {out_path}")


if __name__ == "__main__":
    main()
