# -*- coding: utf-8 -*-
"""第三版混合训练数据: 益生菌类不重复(×1), 其余类过采样 ×6。
针对 mix2 中益生菌过拟合(40条×6重复)导致 F1 下降的问题。
"""
import json
import random
from collections import Counter

import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ORIG = f"{ROOT}/train.jsonl"
NEW = f"{ROOT}/finetune_1101_train.jsonl"
OUT = f"{ROOT}/finetune_mix3_train.jsonl"
DUP = 6          # 其余类过采样倍数
PROBIOTIC_DUP = 1  # 益生菌不重复

orig = [json.loads(l) for l in open(ORIG, encoding="utf-8") if l.strip()]
new = [json.loads(l) for l in open(NEW, encoding="utf-8") if l.strip()]

def label_of(r):
    return r["messages"][-1]["content"].strip()

# 新数据按类别拆分过采样
new_probiotic = [r for r in new if label_of(r) == "益生菌"]
new_other = [r for r in new if label_of(r) != "益生菌"]

mixed = orig + new_probiotic * PROBIOTIC_DUP + new_other * DUP
random.seed(456)
random.shuffle(mixed)

with open(OUT, "w", encoding="utf-8") as f:
    for r in mixed:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

dist = Counter(label_of(r) for r in mixed)
print(f"原训练集: {len(orig)} 条")
print(f"新数据益生菌: {len(new_probiotic)} 条 x {PROBIOTIC_DUP} = {len(new_probiotic)*PROBIOTIC_DUP}")
print(f"新数据其余: {len(new_other)} 条 x {DUP} = {len(new_other)*DUP}")
print(f"混合后: {len(mixed)} 条")
print("\n混合后标签分布:")
for k, v in dist.most_common():
    print(f"  {k}: {v} ({v/len(mixed)*100:.2f}%)")
print(f"\n[OK] -> {OUT}")
