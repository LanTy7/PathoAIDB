#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把超算推理结果与原始 100 条审核数据合并, 生成人工审核表 (CSV, Excel 可直接打开)。

用法 (本地 BigModel 目录, 下载 human_eval_pred.jsonl 到 data/ 后):
    python scripts/make_review_csv.py
默认输入:
    data/随机抽样_未入数据集_100条.json
    data/human_eval_pred.jsonl
输出:
    output/人工审核_模型预测_100条.csv
    含空的「人工判断」「备注」两列, 供审核人填写 对/错/存疑。
"""
import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "随机抽样_未入数据集_100条.json")
PRED = os.path.join(ROOT, "data", "human_eval_pred.jsonl")
OUT = os.path.join(ROOT, "output", "人工审核_模型预测_100条.csv")

LABELS = ["无明确定论", "转述结论", "共存案例", "人群统计", "提示性关联",
          "机制研究", "否定", "益生菌", "无法判定", "干预验证"]


def clean(resp):
    if not resp:
        return ""
    s = str(resp)
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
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


def read_preds(path):
    preds = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            r = d.get("response")
            if isinstance(r, list):
                r = r[0] if r else ""
            msgs = d.get("messages")
            preds.append({"raw": r or "", "messages": msgs})
    return preds


def main():
    if not os.path.isfile(SRC):
        sys.exit(f"[ERROR] 原始数据不存在: {SRC}")
    if not os.path.isfile(PRED):
        sys.exit(f"[ERROR] 预测结果不存在: {PRED}\n        先从超算下载 output/human_eval_pred.jsonl 到 data/")

    items = json.load(open(SRC, encoding="utf-8"))
    preds = read_preds(PRED)

    if len(items) != len(preds):
        sys.exit(f"[ERROR] 原始 {len(items)} 条 vs 预测 {len(preds)} 条, 数量不一致, 请检查")

    # 对齐策略: 若结果含 messages 且能按摘要前缀唯一匹配则按内容对齐, 否则按顺序
    order = list(range(len(items)))
    matched_by_content = False
    if preds and preds[0]["messages"]:
        blob_to_idx = {}
        ok = True
        for i, p in enumerate(preds):
            blob = json.dumps(p["messages"], ensure_ascii=False)
            blob_to_idx[blob] = i
        order = []
        for it in items:
            key = json.dumps({"role": "user"}, ensure_ascii=False)  # 占位, 实际用摘要匹配
            hit = None
            for blob, idx in blob_to_idx.items():
                if (it.get("摘要") or "")[:40] in blob:
                    hit = idx
                    break
            if hit is None:
                ok = False
                break
            order.append(hit)
        matched_by_content = ok and len(set(order)) == len(items)

    if not matched_by_content:
        order = list(range(len(items)))
        print("[INFO] 按顺序对齐 (结果未含可匹配的原文信息), 请核对下方抽查行")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    parse_fail = 0
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["序号", "PMID", "标题", "病原体", "疾病", "模型预测",
                    "摘要", "人工判断", "备注"])
        for i, (it, pi) in enumerate(zip(items, [preds[k] for k in order]), 1):
            label = map_label(pi["raw"])
            if label == "__解析失败__":
                parse_fail += 1
            w.writerow([
                i,
                it.get("PMID", ""),
                it.get("标题", ""),
                it.get("提取的微生物名称", ""),
                it.get("matched_disease", ""),
                label,
                it.get("摘要", ""),
                "",
                "",
            ])

    print(f"[OK] {len(items)} 条 -> {OUT}")
    if parse_fail:
        print(f"[WARN] {parse_fail} 条预测未能解析出类别, 请看 CSV 中「模型预测」列")
    print("\n抽查前 3 行 (人工核对摘要与预测是否对应):")
    for i, (it, pi) in enumerate(list(zip(items, [preds[k] for k in order]))[:3], 1):
        print(f"  [{i}] PMID {it.get('PMID')}: {map_label(pi['raw'])}")
        print(f"      摘要: {(it.get('摘要') or '')[:60]}...")
    print("\n审核完成后统计: 人工判断列填 对/错, 可用 Excel 筛选计数")


if __name__ == "__main__":
    main()
