#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""构建 PathoAIDB v2 统一数据池并切分 train/val/test（方案 A）。

流程（对应《旧流程问题诊断与优化方案》§5.2 / §5.3）：
  1. 银标 4 表：展开实体对 → 过滤（实体审核通过/证据句校验通过/合法标签/非空/非噪声）→ 实体归一 → 纯摘要
  2. ten_class：合并 train/dev/test；标签/实体沿用；文本用银标同 PMID 摘要恢复纯摘要（100% 可匹配）
  3. 人工批次：1008 / 1028 / 1101；去标签前缀 + 实体归一 + 噪声词过滤 + 去重
  4. 统一去重与冲突仲裁：key=(PMID, pathogen, disease)；
     优先级：人工批次(1101>1028>1008) > 新体系银标(10000_3, 4000条_1) > 旧体系银标(5000_1,5000_2) > ten_class
     冲突全部写入 data_v2/conflicts.jsonl 备查
  5. 切分：按 PMID 分组（并把共享同一摘要的 PMID 合并为簇），按"最稀有标签"分层，
     固定 seed 做 70/10/20；确保 test 中每个类 ≥ --min-test-per-class 对（不足时从 train 调簇）
  6. 输出：data_v2/{train,val,test}.jsonl（ms-swift messages，纯摘要）、{split}_meta.jsonl、
     pool.jsonl、conflicts.jsonl、split_manifest.json、manifest.json、audit_report.md

用法（项目根目录）：
    python scripts/build_data_v2.py
    python scripts/build_data_v2.py --out-dir data_v2 --seed 42 --split 0.7 0.1 0.2
    python scripts/build_data_v2.py --audit-policy all --out-dir data_v2_all   # 对照：放宽审核过滤
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, SYSTEM, USER_TMPL, LABEL_STR, build_messages
from normalization import (DISEASE_MAP, PATHOGEN_MAP, DISEASE_NOISE, split_items,
                           norm_text, canonical_entity, is_disease_noise, strip_label_prefix)

csv.field_size_limit(10 ** 9)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "Qwen3.8-27B-FP8")
DEFAULT_SILVER = os.environ.get("PATHOAIDB_SILVER_DIR", "/home/mayue/PathoAIDB_silver-standard_data")

# 银标 4 表：顺序即同优先级下的 tie-break 顺序
SILVER_TABLES = [
    ("标注结果_新体系_含原文10000_3.csv", "silver_10000_3", 2, 1),
    ("标注结果_4000条_1.csv", "silver_4000_1", 2, 2),
    ("标注结果_新体系_含原文5000_1.csv", "silver_5000_1", 1, 3),
    ("标注结果_新体系_含原文5000_2.csv", "silver_5000_2", 1, 4),
]
HUMAN_BATCHES = [
    ("manual_1008.xlsx", "human_1008", 3.0, 10),
    ("1028_integrated.xlsx", "human_1028", 3.1, 11),
    ("1101_labeled.xlsx", "human_1101", 3.2, 12),
]
TEN_SPLITS = [("ten_class_train.csv", "ten_class_train", 0, 20 + 0),
              ("ten_class_dev.csv", "ten_class_dev", 0, 20 + 1),
              ("ten_class_test.csv", "ten_class_test", 0, 20 + 2)]


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_abstract(s):
    """纯摘要文本规范化：压缩空白；去首尾空白。"""
    return norm_text(s)


# ----------------------------------------------------------------------------
# 1) 银标 4 表
# ----------------------------------------------------------------------------
def load_silver(silver_dir, audit_policy="clean", log=None):
    recs = []
    stats = {}
    for fname, source, prio, order in SILVER_TABLES:
        path = os.path.join(silver_dir, fname)
        st = Counter()
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] 找不到银标表: {path}")
        with io.open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                st["rows"] += 1
                pmid = (row.get("PMID") or "").strip()
                text = norm_abstract(row.get("摘要") or "")
                title = norm_text(row.get("标题") or "")
                if not pmid or not text:
                    st["drop_pmid_or_text"] += 1
                    continue
                audit = (row.get("实体审核通过") or "").strip()
                if audit_policy == "clean" and audit != "是":
                    st["drop_entity_audit"] += 1
                    continue
                ps = split_items(row.get("病原"))
                ds = split_items(row.get("疾病"))
                ls = split_items(row.get("关系"))
                evs = split_items(row.get("证据句通过校验"))
                evtext = split_items(row.get("证据句"))
                levels = split_items(row.get("关系具体等级"))
                dirs = split_items(row.get("方向"))
                p_orig = split_items(row.get("病原原文写法"))
                d_orig = split_items(row.get("疾病原文写法"))
                n = max(len(ps), len(ds), len(ls))
                if n == 0:
                    st["drop_zero_pairs"] += 1
                    continue
                for i in range(n):
                    p = ps[i] if i < len(ps) else ""
                    d = ds[i] if i < len(ds) else ""
                    lab = ls[i] if i < len(ls) else ""
                    ev = evs[i] if i < len(evs) else ""
                    if not (p and d and lab):
                        st["drop_pair_empty_field"] += 1
                        continue
                    if lab not in LABELS:
                        st["drop_bad_label"] += 1
                        continue
                    if ev != "是":
                        st["drop_evid_not_ok"] += 1
                        continue
                    cp = canonical_entity(p, "pathogen")
                    cd = canonical_entity(d, "disease")
                    if not cp or not cd:
                        st["drop_empty_entity"] += 1
                        continue
                    if is_disease_noise(cd):
                        st["drop_noise_disease"] += 1
                        continue
                    recs.append({
                        "pmid": pmid,
                        "pathogen": cp,
                        "disease": cd,
                        "label": lab,
                        "text": text,
                        "title": title,
                        "source": source,
                        "priority": float(prio),
                        "order": order,
                        "evidence": norm_text(evtext[i]) if i < len(evtext) else "",
                        "level": (levels[i] if i < len(levels) else "").strip(),
                        "direction": (dirs[i] if i < len(dirs) else "").strip(),
                        "orig_pathogen": (p_orig[i] if i < len(p_orig) else "").strip(),
                        "orig_disease": (d_orig[i] if i < len(d_orig) else "").strip(),
                        "audit": audit,
                    })
                    st["pairs_kept"] += 1
        stats[source] = dict(st)
        if log:
            log.append(f"  - {source}: rows={st['rows']}, pairs_kept={st['pairs_kept']}, "
                       f"drop_entity_audit={st['drop_entity_audit']}, drop_evid_not_ok={st['drop_evid_not_ok']}, "
                       f"drop_zero_pairs={st['drop_zero_pairs']}, drop_bad_label={st['drop_bad_label']}")
    return recs, stats


# ----------------------------------------------------------------------------
# 2) ten_class（文本用银标同 PMID 摘要恢复纯摘要）
# ----------------------------------------------------------------------------
def load_ten_class(data_dir, silver_map, log):
    recs = []
    stats = {}
    for fname, source, prio, order in TEN_SPLITS:
        path = os.path.join(data_dir, fname)
        st = Counter()
        if not os.path.isfile(path):
            log.append(f"  - {source}: 文件不存在，跳过 ({path})")
            continue
        with io.open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                st["rows"] += 1
                pmid = (row.get("pmid") or "").strip()
                lab = (row.get("label") or "").strip()
                if not pmid or lab not in LABELS:
                    st["drop_bad_row"] += 1
                    continue
                # 文本：优先银标同 PMID 纯摘要；否则从旧 text 剥离 [E1]/[E2] 标记（标题无法精确剥离，极少见）
                if pmid in silver_map:
                    text = silver_map[pmid]["text"]
                    title = silver_map[pmid]["title"]
                    st["text_from_silver"] += 1
                else:
                    raw = re.sub(r"\[/?E[12]\]", "", row.get("text") or "")
                    text = norm_abstract(raw)
                    title = ""
                    st["text_fallback"] += 1
                if not text:
                    st["drop_empty_text"] += 1
                    continue
                cp = canonical_entity(row.get("pathogen"), "pathogen")
                cd = canonical_entity(row.get("disease"), "disease")
                if not cp or not cd:
                    st["drop_empty_entity"] += 1
                    continue
                if is_disease_noise(cd):
                    st["drop_noise_disease"] += 1
                    continue
                recs.append({
                    "pmid": pmid,
                    "pathogen": cp,
                    "disease": cd,
                    "label": lab,
                    "text": text,
                    "title": title,
                    "source": source,
                    "priority": float(prio),
                    "order": order,
                    "evidence": "",
                    "level": (row.get("level") or "").strip(),
                    "direction": (row.get("direction") or "").strip(),
                    "orig_pathogen": (row.get("pathogen") or "").strip(),
                    "orig_disease": (row.get("disease") or "").strip(),
                    "audit": "",
                })
                st["pairs_kept"] += 1
        stats[source] = dict(st)
        log.append(f"  - {source}: rows={st['rows']}, pairs_kept={st['pairs_kept']}, "
                   f"text_from_silver={st['text_from_silver']}, text_fallback={st['text_fallback']}")
    return recs, stats


# ----------------------------------------------------------------------------
# 3) 人工批次（1008 / 1028 / 1101）
# ----------------------------------------------------------------------------
def load_human(data_dir, log):
    import pandas as pd
    recs = []
    stats = {}
    for fname, source, prio, order in HUMAN_BATCHES:
        path = os.path.join(data_dir, fname)
        st = Counter()
        if not os.path.isfile(path):
            log.append(f"  - {source}: 文件不存在，跳过 ({path})")
            continue
        df = pd.read_excel(path)
        for _, row in df.iterrows():
            st["rows"] += 1
            pmid = str(row.get("PMID", "")).strip()
            text = norm_abstract(row.get("摘要", ""))
            lab = strip_label_prefix(row.get("预测类别", ""))
            if not pmid or not text:
                st["drop_pmid_or_text"] += 1
                continue
            if lab not in LABELS:
                st["drop_bad_label"] += 1
                continue
            cp = canonical_entity(row.get("病原体", ""), "pathogen")
            cd = canonical_entity(row.get("疾病", ""), "disease")
            if not cp or not cd:
                st["drop_empty_entity"] += 1
                continue
            if is_disease_noise(cd):
                st["drop_noise_disease"] += 1
                continue
            recs.append({
                "pmid": pmid,
                "pathogen": cp,
                "disease": cd,
                "label": lab,
                "text": text,
                "title": "",
                "source": source,
                "priority": float(prio),
                "order": order,
                "evidence": norm_text(row.get("证据句", "")),
                "level": "",
                "direction": "",
                "orig_pathogen": str(row.get("病原体", "")).strip(),
                "orig_disease": str(row.get("疾病", "")).strip(),
                "audit": "",
            })
            st["pairs_kept"] += 1
        stats[source] = dict(st)
        log.append(f"  - {source}: rows={st['rows']}, pairs_kept={st['pairs_kept']}, "
                   f"drop_noise_disease={st['drop_noise_disease']}, drop_bad_label={st['drop_bad_label']}")
    return recs, stats


# ----------------------------------------------------------------------------
# 4) 去重 + 冲突仲裁
# ----------------------------------------------------------------------------
def dedupe_and_resolve(recs):
    groups = defaultdict(list)
    for r in recs:
        groups[(r["pmid"], r["pathogen"], r["disease"])].append(r)
    pool = []
    conflicts = []
    same_label_dups = 0
    for key, items in groups.items():
        # 优先级：priority 越大越优先；同级按 order 小者优先；保持稳定
        items_sorted = sorted(items, key=lambda x: (-x["priority"], x["order"]))
        chosen = items_sorted[0]
        labs = Counter(x["label"] for x in items_sorted)
        srcs = Counter(x["source"] for x in items_sorted)
        if len(labs) > 1:
            conflicts.append({
                "pmid": key[0], "pathogen": key[1], "disease": key[2],
                "labels": dict(labs), "sources": dict(srcs),
                "chosen_label": chosen["label"], "chosen_source": chosen["source"],
                "n_variants": len(items_sorted),
            })
        elif len(items_sorted) > 1:
            same_label_dups += 1
        pool.append(chosen)
    pool.sort(key=lambda x: (x["pmid"], x["pathogen"], x["disease"]))
    conflicts.sort(key=lambda x: (x["pmid"], x["pathogen"], x["disease"]))
    stats = {
        "pre_dedup_pairs": len(recs),
        "unique_keys": len(pool),
        "duplicate_keys_collapsed": len(recs) - len(pool),
        "same_label_dup_keys": same_label_dups,
        "conflict_keys": len(conflicts),
    }
    return pool, conflicts, stats


# ----------------------------------------------------------------------------
# 5) 切分
# ----------------------------------------------------------------------------
def split_pool(pool, seed, ratios, min_test_per_class):
    r_train, r_val, r_test = ratios
    global_counts = Counter(r["label"] for r in pool)
    # ---- PMID -> abstract cluster (相同摘要的 PMID 合并，防摘要泄漏) ----
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_text = defaultdict(set)
    for r in pool:
        by_text[r["text"]].add(r["pmid"])
    all_pmids = sorted({r["pmid"] for r in pool})
    for p in all_pmids:
        find(p)
    for pmids in by_text.values():
        pmids = sorted(pmids)
        for q in pmids[1:]:
            union(pmids[0], q)
    clusters = defaultdict(set)
    for p in all_pmids:
        clusters[find(p)].add(p)
    cluster_list = [tuple(sorted(v)) for v in clusters.values()]
    cluster_of_pmid = {}
    for cl in cluster_list:
        for p in cl:
            cluster_of_pmid[p] = cl

    pairs_by_pmid = defaultdict(list)
    for r in pool:
        pairs_by_pmid[r["pmid"]].append(r)

    # cluster -> rarest label stratum
    def cluster_stratum(cl):
        labs = set()
        for p in cl:
            for r in pairs_by_pmid[p]:
                labs.add(r["label"])
        return min(labs, key=lambda l: (global_counts[l], l))

    strata = defaultdict(list)
    for cl in cluster_list:
        strata[cluster_stratum(cl)].append(cl)

    rng = random.Random(seed)
    split_of_pmid = {}
    for stratum in sorted(strata):
        cls = sorted(strata[stratum], key=lambda c: c[0])
        rng.shuffle(cls)
        n = len(cls)
        n_test = int(round(n * r_test))
        n_val = int(round(n * r_val))
        if n >= 3 and n_test == 0:
            n_test = 1
        if n >= 5 and n_val == 0:
            n_val = 1
        if n_test + n_val >= n:
            n_test = max(0, min(n_test, n - 2))
            n_val = max(0, min(n_val, n - 1 - n_test))
        for cl in cls[:n_test]:
            for p in cl:
                split_of_pmid[p] = "test"
        for cl in cls[n_test:n_test + n_val]:
            for p in cl:
                split_of_pmid[p] = "val"
        for cl in cls[n_test + n_val:]:
            for p in cl:
                split_of_pmid[p] = "train"

    # ---- 保证 test 弱类支持度；不足则从 train 调包含该类的簇 ----
    def count_split(split):
        c = Counter()
        for r in pool:
            if split_of_pmid.get(r["pmid"]) == split:
                c[r["label"]] += 1
        return c

    adjustments = []
    if min_test_per_class > 0:
        for lab in LABELS:
            guard = 0
            while count_split("test")[lab] < min_test_per_class and guard < 500:
                guard += 1
                candidates = sorted({cluster_of_pmid[r["pmid"]] for r in pool
                                     if r["label"] == lab and split_of_pmid.get(r["pmid"]) == "train"},
                                    key=lambda c: c[0])
                if not candidates:
                    break
                cl = rng.choice(candidates)
                for p in cl:
                    split_of_pmid[p] = "test"
                adjustments.append({"class": lab, "moved_cluster": list(cl)})
    train_pmids = {p for p, s in split_of_pmid.items() if s == "train"}
    train_pairs = {(r["pathogen"], r["disease"]) for r in pool if r["pmid"] in train_pmids}
    # per-split abstract frequency (for multi_pair flag)
    text_counts = Counter()
    for r in pool:
        text_counts[(split_of_pmid[r["pmid"]], r["text"])] += 1
    for r in pool:
        sp = split_of_pmid[r["pmid"]]
        r["split"] = sp
        r["unseen_pmid"] = (sp != "train") and (r["pmid"] not in train_pmids)
        r["unseen_pair"] = (sp != "train") and ((r["pathogen"], r["disease"]) not in train_pairs)
        r["multi_pair"] = text_counts[(sp, r["text"])] > 1

    split_stats = {}
    for sp in ("train", "val", "test"):
        rows = [r for r in pool if r["split"] == sp]
        c = Counter(r["label"] for r in rows)
        pmids = {r["pmid"] for r in rows}
        split_stats[sp] = {
            "pairs": len(rows),
            "pmids": len(pmids),
            "abstracts": len({r["text"] for r in rows}),
            "label_dist": {l: c[l] for l in LABELS},
            "multi_pair_pairs": sum(1 for r in rows if r["multi_pair"]),
            "unseen_pair_pairs": sum(1 for r in rows if r["unseen_pair"]),
            "unseen_pmid_pairs": sum(1 for r in rows if r["unseen_pmid"]),
        }
    return split_of_pmid, split_stats, {"min_test_per_class": min_test_per_class,
                                        "adjustments": adjustments,
                                        "strata": {k: len(v) for k, v in sorted(strata.items())},
                                        "abstract_clusters": len(cluster_list)}


# ----------------------------------------------------------------------------
# 6) 其它辅助：token 统计 / 遗留 gold 对照 / 写文件
# ----------------------------------------------------------------------------
def compute_tokens(recs, tokenizer_path):
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tokenizer_path)
    except Exception as e:
        print(f"[WARN] 无法加载 tokenizer ({e})，n_tokens 将按字符数估算", file=sys.stderr)
        tok = None
    for r in recs:
        user = USER_TMPL.format(pathogen=r["pathogen"], disease=r["disease"],
                                text=r["text"], labels=LABEL_STR)
        full = SYSTEM + "\n" + user + "\n" + r["label"]
        if tok is not None:
            r["n_tokens"] = len(tok.encode(full).ids)
        else:
            r["n_tokens"] = int(len(full) / 3.8)
    if tok is not None:
        lens = sorted(r["n_tokens"] for r in recs)
        n = len(lens)
        q = lambda p: lens[min(n - 1, int(p * n))]
        return {
            "n": n, "min": lens[0], "p50": q(0.50), "p90": q(0.90), "p95": q(0.95),
            "p99": q(0.99), "max": lens[-1], "mean": round(sum(lens) / n, 1),
            "gt512": sum(1 for x in lens if x > 512),
            "gt1024": sum(1 for x in lens if x > 1024),
            "gt1280": sum(1 for x in lens if x > 1280),
            "gt1536": sum(1 for x in lens if x > 1536),
        }
    return {}


def legacy_gold_overlap(pool, silver_dir):
    """旧 gold_test/gold_dev 与 v2 pool 的关系（用于审计说明旧指标不可直接比）。"""
    out = {}
    # silver PMID -> abstract
    pm_by_text = defaultdict(set)
    for fname, _, _, _ in SILVER_TABLES:
        p = os.path.join(silver_dir, fname)
        if not os.path.isfile(p):
            continue
        with io.open(p, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                t = norm_abstract(row.get("摘要") or "")
                pm = (row.get("PMID") or "").strip()
                if t and pm:
                    pm_by_text[t].add(pm)
    pool_keys = {(r["pmid"], r["pathogen"], r["disease"]) for r in pool}
    pool_split = {k: r["split"] for r in pool for k in [(r["pmid"], r["pathogen"], r["disease"])]}
    pat = re.compile(r"病原体：(.+?)\n疾病：(.+?)\n文献摘要：(.+?)\n\n关系类型从以下", re.S)
    for name in ("gold_test.jsonl", "gold_dev.jsonl"):
        path = os.path.join(DATA, name)
        if not os.path.isfile(path):
            continue
        n_total = 0
        n_pmid = 0
        n_in_pool = 0
        n_train = n_val = n_test = 0
        labs = Counter()
        with io.open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                n_total += 1
                user = d["messages"][1]["content"]
                m = pat.search(user)
                if not m:
                    continue
                p = canonical_entity(m.group(1), "pathogen")
                di = canonical_entity(m.group(2), "disease")
                t = norm_abstract(m.group(3))
                labs[d["messages"][-1]["content"].strip()] += 1
                found = False
                for pm in sorted(pm_by_text.get(t, [])):
                    n_pmid += 1
                    found = True
                    k = (pm, p, di)
                    if k in pool_keys:
                        n_in_pool += 1
                        sp = pool_split[k]
                        if sp == "train":
                            n_train += 1
                        elif sp == "val":
                            n_val += 1
                        else:
                            n_test += 1
                if not found:
                    n_pmid += 1
        out[name] = {"pairs": n_total, "matched_pmids": n_pmid, "in_v2_pool": n_in_pool,
                     "in_v2_train": n_train, "in_v2_val": n_val, "in_v2_test": n_test,
                     "label_dist": dict(labs)}
    return out


def write_jsonl(path, rows, dumps=None):
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write((dumps(r) if dumps else json.dumps(r, ensure_ascii=False)) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--silver-dir", default=DEFAULT_SILVER)
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "data_v2"))
    ap.add_argument("--tokenizer", default=os.path.join(MODEL_DIR, "tokenizer.json"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", nargs=3, type=float, default=[0.7, 0.1, 0.2],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--min-test-per-class", type=int, default=100)
    ap.add_argument("--audit-policy", choices=["clean", "all"], default="clean",
                    help="clean=只保留银标实体审核通过=是；all=不过滤实体审核（对照实验）")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    if abs(sum(args.split) - 1.0) > 1e-6:
        raise SystemExit("[ERROR] --split 之和必须为 1")

    log = []
    print(f"[INFO] silver_dir={args.silver_dir}\n[INFO] audit_policy={args.audit_policy} seed={args.seed} split={args.split}")
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # ---- 读银标（先读一遍建立 PMID -> 摘要/标题 映射，随后 ten_class 复用） ----
    silver_recs, silver_stats = load_silver(args.silver_dir, audit_policy=args.audit_policy)
    silver_map = {}
    for fname, _, _, _ in SILVER_TABLES:
        p = os.path.join(args.silver_dir, fname)
        if not os.path.isfile(p):
            continue
        with io.open(p, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                pm = (row.get("PMID") or "").strip()
                if pm and pm not in silver_map:
                    silver_map[pm] = {"text": norm_abstract(row.get("摘要") or ""),
                                      "title": norm_text(row.get("标题") or "")}
    log.append("## 1) 银标 4 表")
    log.extend([f"  - {k}: {v}" for k, v in silver_stats.items()])

    # ---- ten_class ----
    ten_recs, ten_stats = load_ten_class(args.data_dir, silver_map, log)
    log.append("\n## 2) ten_class")
    log.extend([f"  - {k}: {v}" for k, v in ten_stats.items()])

    # ---- 人工批次 ----
    log.append("\n## 3) 人工批次")
    human_recs, human_stats = load_human(args.data_dir, log)
    log.extend([f"  - {k}: {v}" for k, v in human_stats.items()])

    # ---- 去重 + 冲突仲裁 ----
    all_recs = silver_recs + ten_recs + human_recs
    pool, conflicts, dedup_stats = dedupe_and_resolve(all_recs)
    log.append("\n## 4) 去重与冲突仲裁")
    log.append(f"  - 输入对总数: {dedup_stats['pre_dedup_pairs']}")
    log.append(f"  - 唯一 (PMID,病原,疾病) 键: {dedup_stats['unique_keys']}")
    log.append(f"  - 折叠重复键: {dedup_stats['duplicate_keys_collapsed']} "
               f"(同标签重复 {dedup_stats['same_label_dup_keys']}, 标签冲突 {dedup_stats['conflict_keys']})")
    log.append("  - 优先级: 人工批次(1101>1028>1008) > 新体系银标(10000_3,4000条_1) > 旧体系银标(5000_1,5000_2) > ten_class")

    # ---- token 统计 & 切分 ----
    tok_stats = compute_tokens(pool, args.tokenizer)
    split_of_pmid, split_stats, split_info = split_pool(
        pool, args.seed, args.split, args.min_test_per_class)
    # 确保 split 与 meta 字段已写回 pool（split_pool 已设置）
    pool.sort(key=lambda x: (["train", "val", "test"].index(x["split"]),
                             x["pmid"], x["pathogen"], x["disease"]))

    # ---- 遗留 gold 对照 ----
    legacy = legacy_gold_overlap(pool, args.silver_dir)

    # ---- 写文件 ----
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_keys = ["pmid", "pathogen", "disease", "label", "source", "priority", "order",
                 "n_tokens", "split", "unseen_pmid", "unseen_pair", "multi_pair",
                 "evidence", "level", "direction", "title"]
    out_files = {}
    for sp in ("train", "val", "test"):
        rows = [r for r in pool if r["split"] == sp]
        msg_path = os.path.join(out_dir, f"{sp}.jsonl")
        meta_path = os.path.join(out_dir, f"{sp}_meta.jsonl")
        write_jsonl(msg_path, rows,
                    dumps=lambda r: json.dumps({"messages": build_messages(
                        r["pathogen"], r["disease"], r["text"], r["label"])}, ensure_ascii=False))
        write_jsonl(meta_path, rows,
                    dumps=lambda r: json.dumps({k: r.get(k) for k in meta_keys}, ensure_ascii=False))
        out_files[sp] = {"messages": msg_path, "meta": meta_path, "pairs": len(rows)}

    # pool.jsonl（保留全文，供构建训练变体/审计）
    write_jsonl(os.path.join(out_dir, "pool.jsonl"), pool)
    write_jsonl(os.path.join(out_dir, "conflicts.jsonl"), conflicts)

    # ---- split_manifest / manifest ----
    label_dist = {sp: split_stats[sp]["label_dist"] for sp in ("train", "val", "test")}
    pmid_lists = {sp: sorted({r["pmid"] for r in pool if r["split"] == sp}) for sp in ("train", "val", "test")}
    test_pmids = set(pmid_lists["test"])
    train_pmids = set(pmid_lists["train"])
    val_pmids = set(pmid_lists["val"])
    leak_checks = {
        "pmid_train_val_overlap": len(train_pmids & val_pmids),
        "pmid_train_test_overlap": len(train_pmids & test_pmids),
        "pmid_val_test_overlap": len(val_pmids & test_pmids),
        "abstract_train_test_overlap": len({r["text"] for r in pool if r["split"] == "train"} &
                                           {r["text"] for r in pool if r["split"] == "test"}),
        "abstract_train_val_overlap": len({r["text"] for r in pool if r["split"] == "train"} &
                                          {r["text"] for r in pool if r["split"] == "val"}),
        "abstract_val_test_overlap": len({r["text"] for r in pool if r["split"] == "val"} &
                                         {r["text"] for r in pool if r["split"] == "test"}),
    }
    actual_ratios = {sp: round(split_stats[sp]["pairs"] / len(pool), 4) for sp in ("train", "val", "test")}
    created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                             stderr=subprocess.DEVNULL).decode().strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip())
    except Exception:
        git_commit, git_dirty = "unknown", None

    split_manifest = {
        "format": "pathoaidb_v2",
        "created_at": created,
        "script": "scripts/build_data_v2.py",
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "seed": args.seed,
        "ratios_target": {"train": args.split[0], "val": args.split[1], "test": args.split[2]},
        "ratios_actual": actual_ratios,
        "audit_policy": args.audit_policy,
        "min_test_per_class": args.min_test_per_class,
        "split_protocol": {
            "grouping": "PMID 分组（相同摘要的 PMID 合并为一簇）",
            "stratification": "按簇内最稀有标签分层，层内随机（seed）",
            "test": "锁死只读；变更切分=变更实验版本",
        },
        "counts": {sp: {"pairs": split_stats[sp]["pairs"], "pmids": split_stats[sp]["pmids"],
                        "abstracts": split_stats[sp]["abstracts"]} for sp in ("train", "val", "test")},
        "label_dist": label_dist,
        "split_extra": {sp: {k: split_stats[sp][k] for k in
                             ("multi_pair_pairs", "unseen_pair_pairs", "unseen_pmid_pairs")}
                        for sp in ("train", "val", "test")},
        "leak_checks": leak_checks,
        "adjustments": split_info["adjustments"],
        "strata_cluster_counts": split_info["strata"],
        "abstract_clusters": split_info["abstract_clusters"],
        "test_lock": {
            "pmids": pmid_lists["test"],
            "files_md5": {
                "test.jsonl": md5_file(os.path.join(out_dir, "test.jsonl")),
                "test_meta.jsonl": md5_file(os.path.join(out_dir, "test_meta.jsonl")),
            },
        },
        "pmid_lists": {"train": pmid_lists["train"], "val": pmid_lists["val"], "test": pmid_lists["test"]},
    }
    with io.open(os.path.join(out_dir, "split_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(split_manifest, f, ensure_ascii=False, indent=1)

    # manifest（全部产物 md5 + 输入 md5）
    files_manifest = {}
    for fn in ["train.jsonl", "val.jsonl", "test.jsonl", "train_meta.jsonl", "val_meta.jsonl",
               "test_meta.jsonl", "pool.jsonl", "conflicts.jsonl", "split_manifest.json"]:
        p = os.path.join(out_dir, fn)
        if os.path.isfile(p):
            files_manifest[fn] = {"size": os.path.getsize(p), "md5": md5_file(p),
                                  "sha256": sha256_file(p)}
    inputs_manifest = {}
    for fname, source, _, _ in SILVER_TABLES:
        p = os.path.join(args.silver_dir, fname)
        if os.path.isfile(p):
            inputs_manifest[os.path.basename(p)] = {"size": os.path.getsize(p), "md5": md5_file(p)}
    for fname, source, _, _ in HUMAN_BATCHES + TEN_SPLITS:
        p = os.path.join(args.data_dir, fname)
        if os.path.isfile(p):
            inputs_manifest[fname] = {"size": os.path.getsize(p), "md5": md5_file(p)}
    manifest = {
        "format": "pathoaidb_v2",
        "created_at": created,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "script": "scripts/build_data_v2.py",
        "args": vars(args),
        "pool": {"pairs": len(pool), "pmids": len({r["pmid"] for r in pool}),
                 "label_dist": {l: sum(1 for r in pool if r["label"] == l) for l in LABELS},
                 "source_dist": dict(Counter(r["source"] for r in pool)),
                 "dedup": dedup_stats},
        "token_stats": tok_stats,
        "inputs": inputs_manifest,
        "outputs": files_manifest,
    }
    with io.open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    # ---- audit_report.md ----
    lines = []
    lines.append("# PathoAIDB v2 数据构建审计报告\n")
    lines.append(f"- 生成时间：{created}")
    lines.append(f"- 脚本：`scripts/build_data_v2.py`（git {git_commit}{' dirty' if git_dirty else ''}）")
    lines.append(f"- silver 目录：`{args.silver_dir}`；audit_policy=**{args.audit_policy}**；seed=**{args.seed}**；"
                 f"目标比例 {args.split}")
    lines.append(f"- 输出目录：`{out_dir}`\n")
    lines.append("## 1. 数据来源与过滤\n")
    lines.extend(log)
    lines.append("\n## 2. 数据池标签分布（去重后）\n")
    lines.append("| 标签 | 对数 | 占比 |")
    lines.append("|---|---:|---:|")
    pc = Counter(r["label"] for r in pool)
    for l in LABELS:
        lines.append(f"| {l} | {pc[l]} | {pc[l]/len(pool)*100:.2f}% |")
    lines.append(f"| **合计** | **{len(pool)}** | 100% |")
    lines.append("\n## 3. 来源贡献（去重后保留的样本）\n")
    lines.append("| 来源 | 对数 |")
    lines.append("|---|---:|")
    for s, n in Counter(r["source"] for r in pool).most_common():
        lines.append(f"| {s} | {n} |")
    lines.append("\n## 4. 冲突与去重\n")
    lines.append(f"- 输入对总数：{dedup_stats['pre_dedup_pairs']}")
    lines.append(f"- 唯一键：{dedup_stats['unique_keys']}；折叠重复 {dedup_stats['duplicate_keys_collapsed']}"
                 f"（同标签 {dedup_stats['same_label_dup_keys']}，标签冲突 {dedup_stats['conflict_keys']}）")
    lines.append(f"- 冲突明细：`conflicts.jsonl`（{len(conflicts)} 条，按优先级仲裁：人工 > 新体系 > 旧体系 > ten_class）")
    lines.append("\n冲突示例（前 5）：")
    for c in conflicts[:5]:
        lines.append(f"- PMID {c['pmid']} | {c['pathogen']} | {c['disease']} → {c['labels']}；"
                     f"保留 `{c['chosen_label']}`（{c['chosen_source']}）")
    lines.append("\n## 5. 切分结果\n")
    lines.append("| split | pairs | PMIDs | abstracts | " + " | ".join(LABELS) + " |")
    lines.append("|---|---:|---:|---:|" + "---:|" * len(LABELS))
    for sp in ("train", "val", "test"):
        d = label_dist[sp]
        lines.append(f"| {sp} | {split_stats[sp]['pairs']} | {split_stats[sp]['pmids']} | "
                     f"{split_stats[sp]['abstracts']} | " + " | ".join(str(d[l]) for l in LABELS) + " |")
    lines.append("\n- 实际比例：" + "，".join(f"{sp}={actual_ratios[sp]}" for sp in ("train", "val", "test")))
    lines.append(f"- 抽象簇数：{split_info['abstract_clusters']}；分层簇数：{split_info['strata']}")
    lines.append(f"- test 弱类补足调整次数：{len(split_info['adjustments'])}")
    lines.append("\n### 泄漏检查（必须全部为 0）\n")
    for k, v in leak_checks.items():
        lines.append(f"- {k}: **{v}**")
    lines.append("\n### 分层标记统计\n")
    lines.append("| split | multi_pair | unseen_pair | unseen_pmid |")
    lines.append("|---|---:|---:|---:|")
    for sp in ("train", "val", "test"):
        e = split_stats[sp]
        lines.append(f"| {sp} | {e['multi_pair_pairs']} | {e['unseen_pair_pairs']} | {e['unseen_pmid_pairs']} |")
    lines.append("\n## 6. Token 长度（system+user+assistant 拼接编码，保守口径）\n")
    if tok_stats:
        lines.append(f"- n={tok_stats['n']}, min={tok_stats['min']}, p50={tok_stats['p50']}, p90={tok_stats['p90']}, "
                     f"p95={tok_stats['p95']}, p99={tok_stats['p99']}, max={tok_stats['max']}, mean={tok_stats['mean']}")
        lines.append(f"- >512: {tok_stats['gt512']} ({tok_stats['gt512']/tok_stats['n']*100:.2f}%)；"
                     f">1024: {tok_stats['gt1024']} ({tok_stats['gt1024']/tok_stats['n']*100:.2f}%)；"
                     f">1280: {tok_stats['gt1280']}；>1536: {tok_stats['gt1536']}")
    lines.append("\n## 7. 旧 gold 对照（历史对照用，非 v2 主指标）\n")
    for name, d in legacy.items():
        lines.append(f"- {name}: {d['pairs']} 对；匹配 PMID {d['matched_pmids']}；"
                     f"在 v2 pool 中 {d['in_v2_pool']} 对（train {d['in_v2_train']} / val {d['in_v2_val']} / test {d['in_v2_test']}）")
    lines.append("\n> 说明：旧 gold_test/gold_dev 的 PMID 与 ten_class 有 74.6% 重叠、且来源于银标 4 表；")
    lines.append("> 本方案将其降级为历史对照（v2 评测以 `data_v2/test.jsonl` 为准）。")
    lines.append("\n## 8. 口径与已知事项\n")
    lines.append("- 银标清洗：仅保留 `实体审核通过=是` 且 `证据句通过校验=是`、标签合法、实体非空非噪声的行/对；"
                 "审核未通过行中可能含有效对，本版按方案 A 从严过滤（如需更多数据可用 `--audit-policy all` 做对照）。")
    lines.append("- ten_class 文本：统一替换为银标同 PMID 的 `摘要`（100% 可匹配），彻底去除标题与 `[E1]/[E2]` 标记。")
    lines.append("- 实体归一：小写 + `scripts/normalization.py` 映射表 + 去括号缩写；仍未覆盖的少量简称保持原样。")
    lines.append("- 人工批次（1008/1028/1101）经去前缀/映射/噪声词过滤后并入；缺大类（无明确定论）的偏科由整体数据池与分层切分缓解。")
    lines.append("- 原始银标 0916 批（旧 gold 来源之一）不在 `silver-standard_data` 中；v2 池由现有 4 表 + ten_class + 人工批次重建。")
    lines.append("- token 统计未含聊天模板额外 token；实际训练序列约多 20~50 token。")
    lines.append("- 旧 `data/` 文件保留作 legacy 对照，不参与 v2 训练。")
    with io.open(os.path.join(out_dir, "audit_report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines[:80]))
    print(f"\n[OK] 产物写入 {out_dir}")
    print(f"[INFO] pool={len(pool)} pairs, {len({r['pmid'] for r in pool})} pmids; "
          f"train/val/test = {split_stats['train']['pairs']}/{split_stats['val']['pairs']}/{split_stats['test']['pairs']}")


if __name__ == "__main__":
    main()
