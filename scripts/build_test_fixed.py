#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建修正版测试集: 用 02_split_4000(人工修正) 覆盖 ten_class_test 中对应样本的标签。

匹配口径:
  A. 实体对级 (病原+疾病, lower 归一化)  — 反映"人工对该病原-疾病组合的关系判断"
  B. 完整 key (PMID+病原+疾病)           — 严格同摘要匹配

本脚本按口径 A 构建 test_fixed.jsonl, 同时打印两种口径的统计供参考。
"""
import csv
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)
sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

LABELS = ["无明确定论", "转述结论", "共存案例", "人群统计", "提示性关联",
          "机制研究", "否定", "益生菌", "无法判定", "干预验证"]

SYSTEM = "你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。"

USER_TMPL = (
    "请判断以下文献摘要中，病原体与疾病之间的关系类型。\n\n"
    "病原体：{pathogen}\n"
    "疾病：{disease}\n"
    "文献摘要：{text}\n\n"
    "关系类型从以下10类中选择：{labels}\n\n"
    "只输出一个类别名称，不要输出任何其他内容。"
)


def read(path):
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_items(v):
    if not v:
        return []
    s = str(v).strip()
    parts = re.split(r"\s*\d+\.\s*", s)
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else ([s] if s else [])


def norm(s):
    return (s or "").strip().lower()


def expand(rows):
    """展开 02 的聚合式行为一行一对。"""
    out = []
    for r in rows:
        pmid = (r.get("PMID") or "").strip()
        text = (r.get("摘要") or "").strip()
        paths = split_items(r.get("病原") or "")
        dises = split_items(r.get("疾病") or "")
        labels = split_items(r.get("关系") or "")
        n = max(len(paths), len(dises), len(labels))
        for i in range(n):
            p = paths[i] if i < len(paths) else ""
            d = dises[i] if i < len(dises) else ""
            l = labels[i] if i < len(labels) else ""
            out.append({"pmid": pmid, "pathogen": p, "disease": d, "label": l})
    return out


test = read(os.path.join(DATA, "ten_class_test.csv"))
SUP_CSV = os.environ.get("TEST_FIXED_SUP_CSV", os.path.join(DATA, "02_split_4000.csv"))
if not os.path.isfile(SUP_CSV):
    sys.exit(f"[ERROR] 缺少人工修正源 CSV: {SUP_CSV}\n"
             f"        该文件来自 02 批人工标注；请放到 data/ 或设置 TEST_FIXED_SUP_CSV 指向它")
sup = expand(read(SUP_CSV))
print(f"ten_class_test: {len(test)} 条")
print(f"02 展开: {len(sup)} 对")

# ---- 口径 A: 实体对级 (病原+疾病) 多数标签 ----
pair_labels = defaultdict(Counter)
for r in sup:
    if r["label"] in LABELS:
        pair_labels[(norm(r["pathogen"]), norm(r["disease"]))][r["label"]] += 1

# ---- 口径 B: 完整 key (PMID+病原+疾病) ----
full_labels = defaultdict(Counter)
for r in sup:
    if r["label"] in LABELS:
        full_labels[(r["pmid"], norm(r["pathogen"]), norm(r["disease"]))][r["label"]] += 1

# 统计两种口径的修正数
def stats(mode):
    changed = 0
    change_dir = Counter()
    for r in test:
        old = r["label"]
        if mode == "pair":
            key = (norm(r["pathogen"]), norm(r["disease"]))
            tbl = pair_labels
        else:
            key = (r["pmid"], norm(r["pathogen"]), norm(r["disease"]))
            tbl = full_labels
        if key in tbl:
            new = tbl[key].most_common(1)[0][0]
            if new != old:
                changed += 1
                change_dir[(old, new)] += 1
    return changed, change_dir

for mode, label in [("pair", "口径A(病原+疾病)"), ("full", "口径B(PMID+病原+疾病)")]:
    n, d = stats(mode)
    print(f"\n{label}: 可修正 {n} 条")
    print("  改标方向 top8:", dict(d.most_common(8)))

# ---- 按口径 A 构建修正测试集 ----
changed_rows = []
for r in test:
    key = (norm(r["pathogen"]), norm(r["disease"]))
    old = r["label"]
    new = old
    if key in pair_labels:
        candidate = pair_labels[key].most_common(1)[0][0]
        if candidate != old:
            new = candidate
    if new != old:
        changed_rows.append({"pmid": r["pmid"], "pathogen": r["pathogen"],
                             "disease": r["disease"], "old": old, "new": new})

# 输出修正明细 CSV
with io.open(os.path.join(DATA, "test_fixed_changes.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["pmid", "pathogen", "disease", "old", "new"])
    w.writeheader()
    for r in changed_rows:
        w.writerow(r)
print(f"\n修正明细已写: test_fixed_changes.csv ({len(changed_rows)} 条)")

# 输出 test_fixed.jsonl (messages 格式, 与基线一致)
n_written = 0
dist = Counter()
with io.open(os.path.join(DATA, "test_fixed.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    for r in test:
        old = r["label"]
        key = (norm(r["pathogen"]), norm(r["disease"]))
        label = old
        if key in pair_labels:
            candidate = pair_labels[key].most_common(1)[0][0]
            if candidate != old:
                label = candidate
        rec = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER_TMPL.format(
                    pathogen=r["pathogen"], disease=r["disease"],
                    text=r["text"], labels="、".join(LABELS))},
                {"role": "assistant", "content": label},
            ]
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        dist[label] += 1
        n_written += 1

print(f"test_fixed.jsonl: {n_written} 条")
print("修正后标签分布:", dict(dist.most_common()))
print("修正前标签分布:", dict(Counter(r['label'] for r in test).most_common()))
