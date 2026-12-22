#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 ten_class_*.csv 转成 ms-swift messages 格式的 JSONL。

用法 (任意 Python3, 无第三方依赖):
    python scripts/csv2jsonl.py           # 在 BigModel 根目录执行
输出:
    data/train.jsonl  (来自 ten_class_train.csv, 20718 条)
    data/dev.jsonl    (来自 ten_class_dev.csv,   2595 条)
    data/test.jsonl   (来自 ten_class_test.csv,  2569 条, 训练后评估用)
"""
import csv
import json
import os
import sys
from collections import Counter

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, SYSTEM, USER_TMPL

csv.field_size_limit(10 ** 9)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")





def convert(src, dst):
    n = 0
    dist = Counter()
    bad = 0
    with open(src, encoding="utf-8-sig", newline="") as fin, \
         open(dst, "w", encoding="utf-8", newline="\n") as fout:
        for row in csv.DictReader(fin):
            text = (row.get("text") or "").strip()
            pathogen = (row.get("pathogen") or "").strip()
            disease = (row.get("disease") or "").strip()
            label = (row.get("label") or "").strip()
            if not text or label not in LABELS:
                bad += 1
                continue
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER_TMPL.format(
                        pathogen=pathogen, disease=disease, text=text,
                        labels="、".join(LABELS))},
                    {"role": "assistant", "content": label},
                ]
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dist[label] += 1
            n += 1
    return n, dist, bad


def main():
    jobs = [("ten_class_train.csv", "train.jsonl"),
            ("ten_class_dev.csv", "dev.jsonl"),
            ("ten_class_test.csv", "test.jsonl")]
    for src_name, dst_name in jobs:
        src = os.path.join(DATA, src_name)
        dst = os.path.join(DATA, dst_name)
        if not os.path.isfile(src):
            print(f"[WARN] 找不到 {src}, 跳过")
            continue
        n, dist, bad = convert(src, dst)
        print(f"[OK] {src_name} -> {dst_name}: {n} 条 (跳过无效 {bad} 条)")
        for k, v in dist.most_common():
            print(f"     {k}: {v}")
    print("\n完成。训练: data/train.jsonl  验证: data/dev.jsonl  测试: data/test.jsonl")


if __name__ == "__main__":
    main()
