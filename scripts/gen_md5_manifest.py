#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成核心数据文件的 md5 + 行数校验清单（data/data_md5.txt）。

用法:
    python scripts/gen_md5_manifest.py
校验:
    cd data && md5sum -c data_md5.txt
"""
import hashlib
import io
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

FILES = [
    "train.jsonl",
    "dev.jsonl",
    "test.jsonl",
    "gold_dev.jsonl",
    "gold_test.jsonl",
    "test_fixed.jsonl",
    "finetune_1008_train.jsonl",
    "finetune_1101_train.jsonl",
    "finetune_mix_train.jsonl",
    "finetune_mix2_train.jsonl",
    "finetune_mix3_train.jsonl",
]

lines = ["# PathoAIDB 核心数据文件校验清单（在 data/ 目录执行: md5sum -c data_md5.txt）"]
missing = []
for name in FILES:
    p = os.path.join(DATA, name)
    if not os.path.isfile(p):
        lines.append(f"# [MISSING] {name}")
        missing.append(name)
        continue
    h = hashlib.md5()
    n = 0
    with io.open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += chunk.count(b"\n")
    lines.append(f"# {name}: {n} 行")
    lines.append(f"{h.hexdigest()}  {name}")

out = os.path.join(DATA, "data_md5.txt")
with io.open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\n[OK] 写出 -> {out}")
if missing:
    print(f"[WARN] 缺失文件: {missing}")
