#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 data_all 数据集上传校验清单 (md5 + 行数)。"""
import hashlib
import io
import os

D = r"d:\Object\BigModel\data"
FILES = [
    ("data_all_1_train.jsonl", 29843),
    ("data_all_1_dev.jsonl", 2595),
    ("data_all_1_test.jsonl", 2569),
    ("data_all_2_train.jsonl", 24767),
    ("data_all_2_dev.jsonl", 2595),
    ("data_all_2_test.jsonl", 2569),
]

lines = ["# data_all_1 / data_all_2 数据集校验清单 (在 BigModel 根目录执行: md5sum -c data_all_md5.txt)"]
for name, expect_n in FILES:
    p = os.path.join(D, name)
    with io.open(p, "rb") as f:
        data = f.read()
    md5 = hashlib.md5(data).hexdigest()
    n = data.count(b"\n")
    status = "OK" if n == expect_n else f"MISMATCH(expect {expect_n})"
    lines.append(f"# {name}: {n} 行 {status}")
    lines.append(f"{md5}  data/{name}")

out = os.path.join(D, "data_all_md5.txt")
with io.open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
