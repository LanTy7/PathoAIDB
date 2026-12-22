#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E3 对照：在 data_v2 冻结 val/test 不变的前提下，把银标"实体审核未通过"的样本对补进训练集。

目的：检验 §5.2 的"从严审核过滤"是否损失了有价值的训练数据（文档估算 4–5 万对 vs 实际 clean 池 29,097 对）。
做法：
  - 复用 scripts/build_data_v2.py 的 silver 读取/归一/过滤逻辑，取 audit != '是' 的对（证据句仍须通过校验）；
  - **排除**所有 val/test PMID 以及摘要文本出现在 val/test 的对（防止摘要泄漏）；
  - 与 clean pool 的键去重（clean pool 优先）；新增对按 (PMID,病原,疾病) 去重；
  - 输出 data_v2/train_audit_all.jsonl + meta + manifest；val/test 与基线完全一致。

用法：
  python scripts/build_train_audit_all.py
  python scripts/build_train_audit_all.py --seed 42
"""
import argparse
import io
import json
import os
import random
import sys
from collections import Counter

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, build_messages
from build_data_v2 import (DEFAULT_SILVER, load_silver, dedupe_and_resolve, norm_text,
                           write_jsonl)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_V2 = os.path.join(ROOT, "data_v2")
META_KEYS = ["pmid", "pathogen", "disease", "label", "source", "priority", "order",
             "n_tokens", "split", "unseen_pmid", "unseen_pair", "multi_pair",
             "evidence", "level", "direction", "title"]


def read_jsonl(path):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--silver-dir", default=DEFAULT_SILVER)
    ap.add_argument("--data-dir", default=DATA_V2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    d = args.data_dir

    split_manifest = json.load(open(os.path.join(d, "split_manifest.json"), encoding="utf-8"))
    pool = read_jsonl(os.path.join(d, "pool.jsonl"))
    val_pmids = set(split_manifest["pmid_lists"]["val"])
    test_pmids = set(split_manifest["pmid_lists"]["test"])
    holdout_pmids = val_pmids | test_pmids
    holdout_texts = {r["text"] for r in pool if r["pmid"] in holdout_pmids}
    clean_train = [r for r in pool if r["pmid"] in set(split_manifest["pmid_lists"]["train"])]

    # 读取银标全量（audit_policy='all'），取 audit != '是' 的对
    all_silver, st = load_silver(args.silver_dir, audit_policy="all")
    rejected = [r for r in all_silver if (r.get("audit") or "").strip() != "是"]
    raw_n = len(rejected)
    pool_keys = {(r["pmid"], r["pathogen"], r["disease"]) for r in pool}
    extra = []
    drop_pmid = drop_text = drop_in_pool = 0
    for r in rejected:
        if r["pmid"] in holdout_pmids:
            drop_pmid += 1
            continue
        if r["text"] in holdout_texts:
            drop_text += 1
            continue
        if (r["pmid"], r["pathogen"], r["disease"]) in pool_keys:
            drop_in_pool += 1
            continue
        extra.append(r)
    # 额外对内部去重与冲突仲裁（同优先级按来源顺序）
    extra_dedup, extra_conflicts, extra_stats = dedupe_and_resolve(extra)

    rng = random.Random(args.seed)
    combined = list(clean_train) + extra_dedup
    rng.shuffle(combined)
    for r in combined:
        r["split"] = "train"
        r["unseen_pmid"] = False
        r["unseen_pair"] = False
        r["multi_pair"] = r.get("multi_pair", False)

    out_jsonl = os.path.join(d, "train_audit_all.jsonl")
    out_meta = os.path.join(d, "train_audit_all_meta.jsonl")
    with io.open(out_jsonl, "w", encoding="utf-8", newline="\n") as f1, \
            io.open(out_meta, "w", encoding="utf-8", newline="\n") as f2:
        for r in combined:
            f1.write(json.dumps({"messages": build_messages(
                r["pathogen"], r["disease"], r["text"], r["label"])}, ensure_ascii=False) + "\n")
            f2.write(json.dumps({k: r.get(k) for k in META_KEYS}, ensure_ascii=False) + "\n")

    # 泄漏自检
    added_pmids = {r["pmid"] for r in extra_dedup}
    added_texts = {r["text"] for r in extra_dedup}
    leak = {
        "added_pmid_in_holdout": len(added_pmids & holdout_pmids),
        "added_text_in_holdout": len(added_texts & holdout_texts),
        "added_pmid_in_clean_train": len(added_pmids & set(split_manifest["pmid_lists"]["train"])),
    }
    assert leak["added_pmid_in_holdout"] == 0 and leak["added_text_in_holdout"] == 0, leak

    dist = Counter(r["label"] for r in combined)
    added_dist = Counter(r["label"] for r in extra_dedup)
    manifest = {
        "format": "pathoaidb_v2_train_audit_all",
        "base": "data_v2/train.jsonl",
        "holdout_pmids": len(holdout_pmids),
        "holdout_texts": len(holdout_texts),
        "silver_rejected_pairs_raw": raw_n,
        "dropped": {"holdout_pmid": drop_pmid, "holdout_text": drop_text,
                    "already_in_clean_pool": drop_in_pool},
        "extra_dedup": extra_stats,
        "extra_conflicts": len(extra_conflicts),
        "clean_train_pairs": len(clean_train),
        "extra_pairs_added": len(extra_dedup),
        "train_total_pairs": len(combined),
        "label_dist": {l: dist[l] for l in LABELS},
        "added_label_dist": {l: added_dist[l] for l in LABELS},
        "added_sources": dict(Counter(r["source"] for r in extra_dedup)),
        "leak_checks": leak,
        "note": "val/test 与 data_v2 完全一致；仅训练集加入银标审核未通过（audit!=是）且不与 val/test 共享 PMID/摘要的对",
    }
    with io.open(os.path.join(d, "train_audit_all_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f"[INFO] silver audit!=是 pairs raw: {raw_n}")
    print(f"[INFO] dropped: holdout_pmid={drop_pmid}, holdout_text={drop_text}, in_clean_pool={drop_in_pool}")
    print(f"[INFO] extra after dedup: {len(extra_dedup)} (conflicts={len(extra_conflicts)}); "
          f"train total: {len(clean_train)} + {len(extra_dedup)} = {len(combined)}")
    print("[INFO] added label dist: " + ", ".join(f"{l}={added_dist[l]}" for l in LABELS))
    print(f"[OK] {out_jsonl}\n[OK] {out_meta}\n[OK] {os.path.join(d, 'train_audit_all_manifest.json')}")


if __name__ == "__main__":
    main()
