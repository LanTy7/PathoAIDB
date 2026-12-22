#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 随机抽样_未入数据集_100条.json (人工审核用, 无标签) 转成 ms-swift 推理格式。

用法 (本地, 无第三方依赖):
    python scripts/human_eval_to_jsonl.py
输出:
    data/human_eval_100.jsonl  (100 条, 仅 system+user, 供 swift infer 批量推理)
提示词与训练数据 (csv2jsonl.py) 完全一致, 保证分布不变。
"""
import json
import os

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, SYSTEM, USER_TMPL
from constants import PLACEHOLDER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC = os.path.join(ROOT, "data", "随机抽样_未入数据集_100条.json")
DST = os.path.join(ROOT, "data", "human_eval_100.jsonl")





def main():
    items = json.load(open(SRC, encoding="utf-8"))
    n = 0
    with open(DST, "w", encoding="utf-8", newline="\n") as fout:
        for it in items:
            pathogen = (it.get("提取的微生物名称") or "").strip()
            disease = (it.get("matched_disease") or "").strip()
            text = (it.get("摘要") or "").strip()
            if not (pathogen and disease and text):
                print(f"[WARN] 第 {n + 1} 条字段缺失, 仍写入 (保持对齐)")
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER_TMPL.format(
                        pathogen=pathogen, disease=disease, text=text,
                        labels="、".join(LABELS))},
                    {"role": "assistant", "content": PLACEHOLDER},
                ]
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"[OK] {n} 条 -> {DST} (assistant 为占位符, 仅让 swift 走批量路径)")


if __name__ == "__main__":
    main()
