#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把转换好的完整推理 JSONL + 映射表按行切分成 N 片, 用于超算多作业并行推理。

单个文件笛卡尔积后体量很大 (如 infer_0921_02.jsonl 有 169 万对), 单卡推理
远超 Slurm 72h 上限, 需切分后并行。

用法 (本地, 任意 Python3):
  python scripts/split_infer_jsonl.py \
      --jsonl data/infer_0921_02.jsonl \
      --pairs data/infer_0921_02_pairs.csv \
      --shard-total 10
  输出:
      data/infer_0921_02_shard0of10.jsonl ... shard9of10.jsonl
      data/infer_0921_02_shard0of10_pairs.csv ... shard9of10_pairs.csv

切分按「行顺序」均分; index 保持原值, 解析脚本按 index 对齐, 不受影响。
"""
import argparse
import io
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")


def count_lines(path):
    n = 0
    with io.open(path, encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--shard-total", type=int, required=True)
    args = ap.parse_args()

    n_total = count_lines(args.jsonl)
    n_pairs = count_lines(args.pairs) - 1  # 减去 header
    if n_total != n_pairs:
        print(f"[WARN] JSONL {n_total:,} 行 vs 映射 {n_pairs:,} 条不一致, 仍按各自行数切分")
    per = (n_total + args.shard_total - 1) // args.shard_total
    print(f"[INFO] 总 {n_total:,} 行, 切 {args.shard_total} 片, 每片约 {per:,} 行")

    base = args.jsonl.rsplit(".", 1)[0]
    pbase = args.pairs.rsplit("_pairs.csv", 1)[0]

    # 切分 JSONL
    jsonl_files = []
    with io.open(args.jsonl, encoding="utf-8") as fin:
        for s in range(args.shard_total):
            out_path = f"{base}_shard{s}of{args.shard_total}.jsonl"
            jsonl_files.append(out_path)
            with io.open(out_path, "w", encoding="utf-8", newline="\n") as fo:
                for _ in range(per):
                    line = fin.readline()
                    if not line:
                        break
                    fo.write(line)

    # 切分 pairs.csv (header 单独复制)
    pair_files = []
    with io.open(args.pairs, encoding="utf-8-sig", newline="") as fin:
        header = fin.readline()
        for s in range(args.shard_total):
            out_path = f"{pbase}_shard{s}of{args.shard_total}_pairs.csv"
            pair_files.append(out_path)
            with io.open(out_path, "w", encoding="utf-8-sig", newline="") as fo:
                fo.write(header)
                for _ in range(per):
                    line = fin.readline()
                    if not line:
                        break
                    fo.write(line)

    print(f"[OK] JSONL 切分完成 -> {base}_shard{{0..{args.shard_total-1}}}of{args.shard_total}.jsonl")
    print(f"[OK] pairs 切分完成 -> {pbase}_shard{{0..{args.shard_total-1}}}of{args.shard_total}_pairs.csv")
    print(f"[INFO] 推理时: for i in $(seq 0 {args.shard_total-1}); do FILE_ID={os.path.basename(pbase).split('_')[-1]} SHARD_ID=$i SHARD_TOTAL={args.shard_total} sbatch infer/infer_0921_slurm.sh; done")


if __name__ == "__main__":
    main()
