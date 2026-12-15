# -*- coding: utf-8 -*-
"""生成第二批混合训练集: 原训练集全量 + 1101 清洗后新数据过采样。"""
import json
import random
from collections import Counter

import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ORIG = f"{ROOT}/train.jsonl"
NEW = f"{ROOT}/finetune_1101_train.jsonl"
OUT = f"{ROOT}/finetune_mix2_train.jsonl"
DUP = 6  # 新数据过采样倍数 (333 条较少, 适当提高权重)

orig = [json.loads(l) for l in open(ORIG, encoding="utf-8") if l.strip()]
new = [json.loads(l) for l in open(NEW, encoding="utf-8") if l.strip()]

mixed = orig + new * DUP
random.seed(123)
random.shuffle(mixed)

with open(OUT, "w", encoding="utf-8") as f:
    for r in mixed:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

dist = Counter(r["messages"][-1]["content"].strip() for r in mixed)
print(f"原训练集: {len(orig)} 条")
print(f"新数据  : {len(new)} 条 x {DUP} = {len(new) * DUP} 条")
print(f"混合后  : {len(mixed)} 条")
print(f"新数据占比: {len(new)*DUP/len(mixed)*100:.1f}%")
print("\n混合后标签分布:")
for k, v in dist.most_common():
    print(f"  {k}: {v} ({v/len(mixed)*100:.1f}%)")
print(f"\n[OK] -> {OUT}")
