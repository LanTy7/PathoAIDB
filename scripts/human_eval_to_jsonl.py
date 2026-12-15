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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC = os.path.join(ROOT, "data", "随机抽样_未入数据集_100条.json")
DST = os.path.join(ROOT, "data", "human_eval_100.jsonl")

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
                    {"role": "assistant", "content": "待人工判断"},
                ]
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"[OK] {n} 条 -> {DST} (assistant 为占位符, 仅让 swift 走批量路径)")


if __name__ == "__main__":
    main()
