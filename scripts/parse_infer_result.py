#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""解析 swift infer 的推理结果, 回写为最终结果表。

输入:
  --pred   swift infer 输出 JSONL (含 response 字段)
  --pairs  转换脚本生成的映射表 CSV (index, pmid, pathogen, disease)

输出:
  --out    最终结果 CSV (pmid, pathogen, disease, 预测类别, 解析状态)
  可选 --with-text: 附带摘要 (文件会显著变大)

对齐策略:
  优先用 swift 输出中的 index 字段匹配映射表; 若无 index, 按行顺序对齐。

用法 (超算, 任意 Python3):
  python scripts/parse_infer_result.py \
      --pred output/infer_0921_shard0of10_pred.jsonl \
      --pairs data/infer_0921_shard0of10_pairs.csv \
      --out output/infer_0921_shard0of10_result.csv
"""
import argparse
import csv
import io
import json
import re
import sys
from collections import Counter

csv.field_size_limit(10 ** 9)
sys.stdout.reconfigure(encoding="utf-8")

LABELS = ["无明确定论", "转述结论", "共存案例", "人群统计", "提示性关联",
          "机制研究", "否定", "益生菌", "无法判定", "干预验证"]


def clean(resp):
    if not resp:
        return ""
    s = str(resp)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = re.sub(r"<\|.*?\|>", "", s)
    return s.strip().strip("\"'「」『』` ").strip()


def map_label(resp):
    s = clean(resp)
    if s in LABELS:
        return s
    hits = [l for l in LABELS if l in s]
    if hits:
        return max(hits, key=len)
    return "__解析失败__"


def read_pred(path):
    """读 swift 输出, 返回 [(index_or_None, response), ...]"""
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            idx = d.get("index")
            resp = d.get("response") or d.get("prediction") or d.get("output") or ""
            if isinstance(resp, list):
                resp = resp[0] if resp else ""
            out.append((idx, resp))
    return out


def read_pairs(path):
    """读映射表, 返回 [(index, pmid, pathogen, disease), ...] 按 index 升序。"""
    rows = []
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append((int(row["index"]), row["pmid"], row["pathogen"], row["disease"]))
    rows.sort(key=lambda x: x[0])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-text", action="store_true", help="结果中附带摘要 (需同时传 --src-csv)")
    ap.add_argument("--src-csv", default=None, help="原始 05 CSV, 用于按 PMID 回填摘要")
    args = ap.parse_args()

    preds = read_pred(args.pred)
    pairs = read_pairs(args.pairs)

    text_by_pmid = {}
    if args.with_text:
        if not args.src_csv:
            print("[ERROR] --with-text 需要 --src-csv 提供摘要来源")
            sys.exit(1)
        import csv as _csv
        with io.open(args.src_csv, encoding="utf-8-sig", newline="") as f:
            for row in _csv.DictReader(f):
                pmid = (row.get("PMID") or "").strip()
                if pmid and pmid not in text_by_pmid:
                    text_by_pmid[pmid] = (row.get("摘要") or "").strip()

    # 构建 index -> 映射 的字典 (若映射表 index 连续则等价于顺序)
    pair_by_index = {idx: (pmid, p, d) for idx, pmid, p, d in pairs}
    has_index = all(idx is not None for idx, _ in preds)

    if has_index and set(idx for idx, _ in preds) <= set(pair_by_index):
        mode = "index 对齐"
        aligned = []
        for idx, resp in preds:
            pmid, p, d = pair_by_index[idx]
            aligned.append((pmid, p, d, resp))
    else:
        mode = "顺序对齐"
        n = min(len(preds), len(pairs))
        aligned = [(pairs[i][1], pairs[i][2], pairs[i][3], preds[i][1]) for i in range(n)]
        if len(preds) != len(pairs):
            print(f"[WARN] 预测 {len(preds)} 条 vs 映射 {len(pairs)} 条不一致, 按前 {n} 条对齐")

    dist = Counter()
    n_fail = 0
    with io.open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        hdr = ["pmid", "pathogen", "disease", "预测类别", "解析状态"]
        if args.with_text:
            hdr.append("摘要")
        w.writerow(hdr)
        for pmid, p, d, resp in aligned:
            lab = map_label(resp)
            if lab == "__解析失败__":
                n_fail += 1
                status = "解析失败"
            else:
                status = "OK"
                dist[lab] += 1
            row = [pmid, p, d, lab, status]
            if args.with_text:
                row.append(text_by_pmid.get(pmid, ""))
            w.writerow(row)

    total = len(aligned)
    print(f"[OK] 对齐方式: {mode}")
    print(f"[OK] 共 {total:,} 条 -> {args.out}")
    print(f"[INFO] 解析失败 {n_fail:,} 条 ({n_fail / max(total, 1) * 100:.2f}%)")
    if dist:
        print("[INFO] 预测类别分布:")
        for k in LABELS:
            if dist[k]:
                print(f"    {k}: {dist[k]:,} ({dist[k] / (total - n_fail) * 100:.1f}%)")


if __name__ == "__main__":
    main()
