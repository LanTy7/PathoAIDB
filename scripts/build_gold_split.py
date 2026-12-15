#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 all2 金标准(10000_3 + 0916)切出 train/dev/test, 并生成重训用训练集。

金标准池 = 10000_3(16000条) + 0916(去简称), 均人工检查过。
按 PMID 切分: train 70% / dev 10% / test 20% (固定种子, 可复现)。
  - all2 训练集 = 金标准 train
  - all1 训练集 = (10000_3 + 02) - 金标准 dev/test 的 PMID (防泄漏)
  - 金标准 test 用于评估 base/all1/all2 三个模型
"""
import csv
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(10 ** 9)
sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
# 原始标注表目录（默认读取独立的 silver-standard 目录，可用环境变量 PATHOAIDB_SILVER_DIR 覆盖）
RAW_DIR = os.environ.get("PATHOAIDB_SILVER_DIR", "/home/mayue/PathoAIDB_silver-standard_data")
SEED = 42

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


def read(path):
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_items(v):
    if not v:
        return []
    s = str(v).strip()
    parts = re.split(r"\s*\d+\.\s*", s)
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else ([s] if s else [])


def norm(s):
    return (s or "").strip().lower()


def expand(rows):
    out = []
    for r in rows:
        pmid = (r.get("PMID") or "").strip()
        text = (r.get("摘要") or "").strip()
        paths = split_items(r.get("病原") or "")
        dises = split_items(r.get("疾病") or "")
        labels = split_items(r.get("关系") or "")
        levels = split_items(r.get("关系具体等级") or "")
        dirs = split_items(r.get("方向") or "")
        n = max(len(paths), len(dises), len(labels))
        for i in range(n):
            out.append({
                "pmid": pmid,
                "pathogen": paths[i] if i < len(paths) else "",
                "disease": dises[i] if i < len(dises) else "",
                "label": labels[i] if i < len(labels) else "",
                "level": levels[i] if i < len(levels) else "",
                "direction": dirs[i] if i < len(dirs) else "",
                "text": text,
            })
    return out


def clean(rows):
    out = []
    seen = set()
    for r in rows:
        if r["label"] not in LABELS:
            continue
        if not (r["pathogen"] and r["disease"] and r["text"]):
            continue
        k = (r["pmid"], norm(r["pathogen"]), norm(r["disease"]))
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


# 展开 + 清洗
BASE_CSV = os.environ.get("GOLD_BASE_CSV", os.path.join(RAW_DIR, "标注结果_新体系_含原文10000_3.csv"))
SUP2_CSV = os.environ.get("GOLD_SUP2_CSV", os.path.join(DATA, "0916_4000例_去除疾病简称后结果.csv"))
SUP1_CSV = os.environ.get("GOLD_SUP1_CSV", os.path.join(DATA, "02_split_4000.csv"))

if not os.path.isfile(BASE_CSV):
    sys.exit(f"[ERROR] 缺少主标注表: {BASE_CSV}\n"
             f"        请确认 silver-standard 目录（PATHOAIDB_SILVER_DIR）或设置 GOLD_BASE_CSV")

def read_optional(path, name):
    if os.path.isfile(path):
        return clean(expand(read(path)))
    print(f"[WARN] 未找到补充源 {name}: {path}（跳过，仅用现有数据源构建）")
    return []

base = clean(expand(read(BASE_CSV)))
sup2 = read_optional(SUP2_CSV, "0916/去简称批")
sup1 = read_optional(SUP1_CSV, "02_split_4000")
print(f"10000_3 干净: {len(base)}  0916 干净: {len(sup2)}  02 干净: {len(sup1)}")

# 金标准池 = 10000_3 + 0916 (0916 优先覆盖同 key)
gold_map = {}
for r in base:
    gold_map[(r["pmid"], norm(r["pathogen"]), norm(r["disease"]))] = r
for r in sup2:
    gold_map[(r["pmid"], norm(r["pathogen"]), norm(r["disease"]))] = r
gold = list(gold_map.values())
print(f"金标准池(去重后): {len(gold)} 条, 唯一PMID {len({r['pmid'] for r in gold})}")

# 按 PMID 切分 train/dev/test = 70/10/20
pmids = list({r["pmid"] for r in gold})
random.seed(SEED)
random.shuffle(pmids)
n = len(pmids)
n_test = int(n * 0.20)
n_dev = int(n * 0.10)
test_pmids = set(pmids[:n_test])
dev_pmids = set(pmids[n_test:n_test + n_dev])
train_pmids = set(pmids[n_test + n_dev:])
print(f"PMID 切分: train {len(train_pmids)} / dev {len(dev_pmids)} / test {len(test_pmids)}")

def split_rows(rows, pmid_set):
    return [r for r in rows if r["pmid"] in pmid_set]

gold_train = split_rows(gold, train_pmids)
gold_dev = split_rows(gold, dev_pmids)
gold_test = split_rows(gold, test_pmids)
print(f"金标准 train {len(gold_train)} / dev {len(gold_dev)} / test {len(gold_test)}")

# all1 池 = 10000_3 + 02 (02 优先)
all1_map = {}
for r in base:
    all1_map[(r["pmid"], norm(r["pathogen"]), norm(r["disease"]))] = r
for r in sup1:
    all1_map[(r["pmid"], norm(r["pathogen"]), norm(r["disease"]))] = r
all1_pool = list(all1_map.values())
# all1 训练集 = all1 池 - 金标准 dev/test PMID
all1_train = [r for r in all1_pool if r["pmid"] not in (dev_pmids | test_pmids)]
print(f"all1 池 {len(all1_pool)} -> 训练集(剔除dev/test PMID) {len(all1_train)}")


def to_jsonl(rows, path):
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER_TMPL.format(
                        pathogen=r["pathogen"], disease=r["disease"],
                        text=r["text"], labels="、".join(LABELS))},
                    {"role": "assistant", "content": r["label"]},
                ]
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# 输出金标准 test/dev (三个模型共用)
to_jsonl(gold_test, os.path.join(DATA, "gold_test.jsonl"))
to_jsonl(gold_dev, os.path.join(DATA, "gold_dev.jsonl"))
# 输出 all2 训练集 (金标准 train)
to_jsonl(gold_train, os.path.join(DATA, "gold_train_all2.jsonl"))
# 输出 all1 训练集
to_jsonl(all1_train, os.path.join(DATA, "gold_train_all1.jsonl"))

# 统计标签分布
def dist(rows):
    c = Counter(r["label"] for r in rows)
    return {k: c[k] for k in LABELS}

print("\n金标准 test 标签分布:", dist(gold_test))
print("金标准 dev 标签分布 :", dist(gold_dev))
print("all2 训练集标签分布:", dist(gold_train))
print("all1 训练集标签分布:", dist(all1_train))
