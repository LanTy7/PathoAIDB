# -*- coding: utf-8 -*-
"""生成「精度最高」混合训练集: 原训练集全量 + 998 新数据过采样。

策略:
  - 原 train.jsonl 全量保留 (20718 条, 无明确定论 62.1% 兜底防遗忘)
  - 998 新人工数据 × 3 倍 (强化转述结论/提示性关联/干预验证/益生菌等低频弱类)
  - 固定随机种子 shuffle, 让新数据均匀散布, 避免 group_by_length 聚堆

输出: data/finetune_mix_train.jsonl
"""
import json
import random

import os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ORIG = f"{ROOT}/train.jsonl"
NEW = f"{ROOT}/finetune_1008_train.jsonl"
OUT = f"{ROOT}/finetune_mix_train.jsonl"
DUP = 3  # 新数据过采样倍数

orig = [json.loads(l) for l in open(ORIG, encoding="utf-8") if l.strip()]
new = [json.loads(l) for l in open(NEW, encoding="utf-8") if l.strip()]

mixed = orig + new * DUP
random.seed(42)
random.shuffle(mixed)

with open(OUT, "w", encoding="utf-8") as f:
    for r in mixed:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

from collections import Counter
dist = Counter()
for r in mixed:
    dist[r["messages"][-1]["content"].strip()] += 1

print(f"原训练集: {len(orig)} 条")
print(f"新数据  : {len(new)} 条 x {DUP} = {len(new) * DUP} 条")
print(f"混合后  : {len(mixed)} 条")
print("\n混合后标签分布:")
for k, v in dist.most_common():
    print(f"  {k}: {v} ({v / len(mixed) * 100:.1f}%)")
print(f"\n[OK] 写出 -> {OUT}")
