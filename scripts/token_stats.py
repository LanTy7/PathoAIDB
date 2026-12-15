#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""统计 data/*.jsonl 的 token 长度分布, 用于选择训练 MAX_LENGTH。

优先用模型自带 tokenizer 精确编码; 若本地没有 tokenizers 库则退化为字符估算。
用法: python scripts/token_stats.py [train|dev|test]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "Qwen3.8-27B-FP8")

split = sys.argv[1] if len(sys.argv) > 1 else "train"
path = os.path.join(ROOT, "data", f"{split}.jsonl")


def cjk(ch):
    return "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f"


def heuristic_tokens(text):
    c = sum(1 for ch in text if cjk(ch))
    a = len(text) - c
    return int(c / 1.5 + a / 3.8)


texts = []
with open(path, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        texts.append("".join(m.get("content", "") for m in obj.get("messages", [])))

print(f"[{split}] samples: {len(texts)}")

tok = None
try:
    from tokenizers import Tokenizer
    tok_path = os.path.join(MODEL, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = Tokenizer.from_file(tok_path)
        print(f"tokenizer: {tok_path}")
except Exception as e:
    print(f"tokenizers unavailable ({e}), using heuristic")

if tok is not None:
    lens = [len(tok.encode(t).ids) for t in texts]
    mode = "exact"
else:
    lens = [heuristic_tokens(t) for t in texts]
    mode = "heuristic"

lens.sort()
n = len(lens)
p = lambda q: lens[min(n - 1, int(q * n))]
print(f"tokens ({mode}): min={lens[0]} p50={p(0.50)} p90={p(0.90)} "
      f"p95={p(0.95)} p99={p(0.99)} max={lens[-1]} mean={sum(lens)/n:.0f}")
for cap in (1024, 1280, 1536, 2048, 3072):
    over = sum(1 for L in lens if L > cap)
    print(f"  超过 {cap:4d} tokens 的样本: {over:6d} ({over/n*100:5.1f}%)")
