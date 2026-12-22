#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""基于 data_v2 训练集构建类别平衡训练变体（E4：适度复制弱类，替代整批过度过采样）。

做法：
  - 只对 train 做重采样（val/test 不变，严格只读）；
  - 对每个类别 c，若 train 中 c 的数量 < floor，则从该类样本中有放回/循环复制补足到 floor；
  - 无明确定论等大类保持原样（不做下采样，避免丢信息）；
  - 固定 seed，可复现；输出 data_v2/train_<name>.jsonl + _meta.jsonl + variants_manifest.json。

变体（默认）：
  bal_floor900  : 各类补到 ≥900（轻度过采样；train ≈ 22.4k）
  bal_floor1200 : 各类补到 ≥1200（中度过采样；train ≈ 24.4k）
  bal_floor2000 : 各类补到 ≥2000（强平衡；train ≈ 30.2k）

用法（项目根目录）：
  python scripts/build_train_variants.py
  python scripts/build_train_variants.py --floors 900 1200 2000 --seed 42
"""
import argparse
import io
import json
import os
import random
from collections import Counter, defaultdict

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, build_messages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_V2 = os.path.join(ROOT, "data_v2")


def read_jsonl(path):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path, rows):
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_V2)
    ap.add_argument("--floors", nargs="+", type=int, default=[900, 1200, 2000])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-train", default="train.jsonl")
    args = ap.parse_args()

    d = args.data_dir
    split_manifest = json.load(open(os.path.join(d, "split_manifest.json"), encoding="utf-8"))
    train_pmids = set(split_manifest["pmid_lists"]["train"])
    pool = read_jsonl(os.path.join(d, "pool.jsonl"))
    base = [r for r in pool if r["pmid"] in train_pmids]
    # 与 data_v2/train.jsonl 顺序保持一致：按 split_manifest 中的 order（train.jsonl 原顺序）重排
    train_meta = read_jsonl(os.path.join(d, "train_meta.jsonl"))
    order = {(m["pmid"], m["pathogen"], m["disease"]): i for i, m in enumerate(train_meta)}
    base.sort(key=lambda r: order[(r["pmid"], r["pathogen"], r["disease"])])
    by_label = defaultdict(list)
    for r in base:
        by_label[r["label"]].append(r)

    print(f"[INFO] base train: {len(base)} pairs; label dist: "
          + ", ".join(f"{l}={len(by_label.get(l, []))}" for l in LABELS))
    manifest = {"base": "data_v2/train.jsonl", "seed": args.seed, "variants": {}}

    for floor in args.floors:
        rng = random.Random(args.seed + floor)
        name = f"bal_floor{floor}"
        rows = list(base)
        added = Counter()
        for lab in LABELS:
            src = by_label.get(lab, [])
            need = floor - len(src)
            if need <= 0 or not src:
                continue
            # 复制补足：按轮次循环复制（每轮打乱），保证每个样本最多比其它样本多复制 1 次
            picked = []
            while len(picked) < need:
                pool_round = src[:]
                rng.shuffle(pool_round)
                picked.extend(pool_round[: need - len(picked)])
            rows.extend(picked)
            added[lab] = len(picked)
        rng.shuffle(rows)
        out_jsonl = os.path.join(d, f"train_{name}.jsonl")
        out_meta = os.path.join(d, f"train_{name}_meta.jsonl")
        with io.open(out_jsonl, "w", encoding="utf-8", newline="\n") as f1, \
                io.open(out_meta, "w", encoding="utf-8", newline="\n") as f2:
            for r in rows:
                f1.write(json.dumps({"messages": build_messages(
                    r["pathogen"], r["disease"], r["text"], r["label"])}, ensure_ascii=False) + "\n")
                # meta 兼容 data_v2/{split}_meta.jsonl 字段
                f2.write(json.dumps({
                    "pmid": r["pmid"], "pathogen": r["pathogen"], "disease": r["disease"],
                    "label": r["label"], "source": r["source"], "priority": r["priority"],
                    "order": r["order"], "n_tokens": r["n_tokens"], "split": "train",
                    "unseen_pmid": False, "unseen_pair": False, "multi_pair": r["multi_pair"],
                    "evidence": r.get("evidence", ""), "level": r.get("level", ""),
                    "direction": r.get("direction", ""), "title": r.get("title", ""),
                }, ensure_ascii=False) + "\n")
        dist = Counter(r["label"] for r in rows)
        manifest["variants"][name] = {
            "file": os.path.basename(out_jsonl), "floor": floor,
            "pairs": len(rows), "added": dict(added),
            "label_dist": {l: dist[l] for l in LABELS},
        }
        print(f"[OK] {name}: pairs={len(rows)} (+{len(rows)-len(base)}); "
              + " ".join(f"{l}={dist[l]}" for l in LABELS))

    with io.open(os.path.join(d, "train_variants_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"[OK] manifest -> {os.path.join(d, 'train_variants_manifest.json')}")


if __name__ == "__main__":
    main()
