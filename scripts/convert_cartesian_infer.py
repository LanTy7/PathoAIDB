#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 05 原始抽取 CSV 转成 ms-swift 推理格式 JSONL（笛卡尔积全配对）。

输入: 05_result_*.csv (标题/摘要/PMID/提取的微生物名称/matched_disease/...)
配对: 每行「提取的微生物名称」×「matched_disease」做笛卡尔积, 每个组合 = 一条待推理样本。
      微生物与疾病列表按分号(;)或全角分号(；)分隔。
提示词: SYSTEM / USER_TMPL 与训练数据 (csv2jsonl.py) 完全一致, 保证推理分布不变。

输出:
  <out_prefix>.jsonl       推理输入 (messages + index 溯源字段)
  <out_prefix>_pairs.csv   映射表 (index, pmid, pathogen, disease) 用于结果回写

用法 (本地 Windows, 任意 Python3, 无第三方依赖):
  # 完整转换 (约 44.4 万对)
  python scripts/convert_cartesian_infer.py \
      --csv data/infer_input_0921.csv --out data/infer_0921

  # 分片 (第 K 片, 共 N 片; 用于多作业并行推理)
  python scripts/convert_cartesian_infer.py \
      --csv data/infer_input_0921.csv --out data/infer_0921 \
      --shard-id 0 --shard-total 10
"""
import argparse
import csv
import io
import json
import os
import re
import sys

csv.field_size_limit(10 ** 9)
sys.stdout.reconfigure(encoding="utf-8")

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

PLACEHOLDER = "待人工判断"  # assistant 占位, 仅让 swift 走批量推理路径 (同 human_eval)


def split_list(v):
    """按分号/全角分号切分, 去空白与空串。"""
    return [x.strip() for x in re.split(r"[;；]", v or "") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="输入 CSV 路径")
    ap.add_argument("--out", required=True, help="输出前缀 (生成 <out>.jsonl 和 <out>_pairs.csv)")
    ap.add_argument("--shard-id", type=int, default=None, help="分片编号 (0-based)")
    ap.add_argument("--shard-total", type=int, default=None, help="分片总数")
    args = ap.parse_args()

    if (args.shard_id is None) != (args.shard_total is None):
        print("[ERROR] --shard-id 与 --shard-total 必须同时指定")
        sys.exit(1)
    if args.shard_total is not None and args.shard_id >= args.shard_total:
        print("[ERROR] --shard-id 必须 < --shard-total")
        sys.exit(1)

    jsonl_path = args.out + ".jsonl"
    pairs_path = args.out + "_pairs.csv"
    suffix = f"_shard{args.shard_id}of{args.shard_total}" if args.shard_total else ""
    if args.shard_total:
        jsonl_path = f"{args.out}_shard{args.shard_id}of{args.shard_total}.jsonl"
        pairs_path = f"{args.out}_shard{args.shard_id}of{args.shard_total}_pairs.csv"

    n_rows = 0
    n_pairs = 0
    n_skip = 0
    max_len = 0

    with io.open(args.csv, encoding="utf-8-sig", newline="") as fin, \
         io.open(jsonl_path, "w", encoding="utf-8", newline="\n") as fj, \
         io.open(pairs_path, "w", encoding="utf-8-sig", newline="") as fp:

        fw = csv.writer(fp)
        fw.writerow(["index", "pmid", "pathogen", "disease"])

        for row in csv.DictReader(fin):
            n_rows += 1
            pmid = (row.get("PMID") or "").strip()
            text = (row.get("摘要") or "").strip()
            if not (text and pmid):
                n_skip += 1
                continue
            mics = split_list(row.get("提取的微生物名称"))
            diss = split_list(row.get("matched_disease"))
            if not mics or not diss:
                n_skip += 1
                continue
            max_len = max(max_len, len(text))
            for m in mics:
                for d in diss:
                    if args.shard_total and (n_pairs % args.shard_total) != args.shard_id:
                        n_pairs += 1
                        continue
                    rec = {
                        "index": n_pairs,
                        "messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": USER_TMPL.format(
                                pathogen=m, disease=d, text=text,
                                labels="、".join(LABELS))},
                            {"role": "assistant", "content": PLACEHOLDER},
                        ],
                    }
                    fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fw.writerow([n_pairs, pmid, m, d])
                    n_pairs += 1

    shard_note = f" (分片 {args.shard_id}/{args.shard_total})" if args.shard_total else ""
    print(f"[OK] 输入 {n_rows:,} 行, 跳过 {n_skip:,} 行")
    print(f"[OK] 展开实体对{shard_note}: {n_pairs:,} 对")
    print(f"[OK] 推理输入 -> {jsonl_path}")
    print(f"[OK] 映射表   -> {pairs_path}")
    print(f"[INFO] 摘要最大长度 {max_len:,} 字符 (推理时若设 max_length 会截断超长摘要)")


if __name__ == "__main__":
    main()
