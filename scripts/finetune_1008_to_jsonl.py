#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 1008整理结果.xlsx (998 条人工整理结果) 转成 ms-swift 继续训练用 JSONL。

用法 (本地, 需 pandas + openpyxl):
    python scripts/finetune_1008_to_jsonl.py --src <xlsx路径>

输出:
    data/finetune_1008_train.jsonl  (messages 三段式, assistant=去前缀后的标签)

提示词模板与 csv2jsonl.py / 推理格式逐字一致, 保证分布不变。
标签前缀剥离: '2 转述结论' -> '转述结论', '-1 否定' -> '否定', 'u 无法判定' -> '无法判定'。
"""
import argparse
import json
import os
import sys
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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


def strip_prefix(s):
    """去掉标签前的数字/字母前缀, 返回标准标签; 无法识别返回 None。"""
    s = str(s).strip()
    if s in LABELS:
        return s
    for lab in LABELS:
        if s.endswith(lab):
            prefix = s[: len(s) - len(lab)].strip()
            ok = prefix and len(prefix) <= 3 and all(
                c.isalnum() or c == "-" for c in prefix)
            if ok:
                return lab
    return None


def pick_col(cols, *keywords):
    """按关键字模糊匹配列名。"""
    for kw in keywords:
        for c in cols:
            if kw.lower() in str(c).lower():
                return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="1008整理结果.xlsx 路径")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "finetune_1008_train.jsonl"))
    args = ap.parse_args()

    df = pd.read_excel(args.src)
    cols = list(df.columns)
    print(f"[INFO] 读取 {args.src}: {len(df)} 行, 列: {cols}")

    c_pmid = pick_col(cols, "pmid")
    c_pat = pick_col(cols, "病原")
    c_dis = pick_col(cols, "疾病")
    c_lab = pick_col(cols, "类别", "标签")
    c_abs = pick_col(cols, "摘要")
    missing = [k for k, v in [("PMID", c_pmid), ("病原体", c_pat), ("疾病", c_dis),
                              ("类别", c_lab), ("摘要", c_abs)] if v is None]
    if missing:
        print(f"[ERROR] 缺少必要列: {missing}, 实际列名: {cols}")
        sys.exit(1)
    print(f"[INFO] 列映射: PMID={c_pmid}, 病原体={c_pat}, 疾病={c_dis}, "
          f"类别={c_lab}, 摘要={c_abs}")

    n, bad = 0, 0
    dist = Counter()
    pmids = set()
    dups = Counter()          # (pmid, 病原, 疾病) 重复
    conflicts = []            # 同 (pmid, 病原, 疾病) 不同标签
    seen = {}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fout:
        for i, row in df.iterrows():
            pathogen = str(row[c_pat]).strip()
            disease = str(row[c_dis]).strip()
            text = str(row[c_abs]).strip()
            pmid = str(row[c_pmid]).strip()
            label = strip_prefix(row[c_lab])
            if label is None:
                bad += 1
                print(f"[WARN] 第 {i + 2} 行标签无法识别: {row[c_lab]!r}, 跳过")
                continue
            if not (pathogen and disease and text):
                bad += 1
                print(f"[WARN] 第 {i + 2} 行字段缺失, 跳过")
                continue
            key = (pmid, pathogen.lower(), disease.lower())
            if key in seen:
                dups[key] += 1
                if seen[key] != label:
                    conflicts.append((key, seen[key], label))
            else:
                seen[key] = label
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
            pmids.add(pmid)
            n += 1

    print(f"\n[OK] 写出 {n} 条 -> {args.out} (跳过 {bad} 条)")
    print(f"     唯一 PMID: {len(pmids)}")
    print("     标签分布:")
    for k, v in dist.most_common():
        print(f"       {k}: {v} ({v / n * 100:.1f}%)")
    ndup = sum(dups.values())
    if ndup:
        print(f"[WARN] (PMID,病原,疾病) 重复行: {ndup} 条 (已全部保留)")
    if conflicts:
        print(f"[WARN] 同实体对不同标签冲突: {len(conflicts)} 组:")
        for (pmid, p, d), a, b in conflicts[:10]:
            print(f"       PMID={pmid} {p} | {d}: {a} vs {b}")


if __name__ == "__main__":
    main()
