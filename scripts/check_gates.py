#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PathoAIDB 门禁检查（CI + 本地数据/模板治理，对应诊断文档 §5.7）。

检查项：
  A. 语法：scripts/*.py 编译通过；*.sh 通过 bash -n
  B. 模板一致性：constants.py ↔ docs/infer_format.md；脚本内不得重复定义 SYSTEM/USER_TMPL/LABELS
  C. 数据门禁（若 data_v2 存在）：
     - 必需文件齐全；manifest md5 一致；split_manifest 计数一致
     - test 锁：test.jsonl / test_meta.jsonl md5 与 split_manifest 一致
     - PMID / 摘要跨 split 零重叠；split 内 (PMID,病原,疾病) 无重复；标签合法
     - messages 与 constants 模板逐字一致（system/user/assistant 与 meta 对齐）
     - 无 [E1]/[E2] 标记残留；test 每类支持度 ≥ 阈值
     - 旧 data/gold_md5.txt 仍通过（legacy 资产未被破坏）

用法：
  python scripts/check_gates.py                     # 全部检查（有 data_v2 时含数据）
  python scripts/check_gates.py --skip-data         # CI 用（仓库无数据）
  python scripts/check_gates.py --data-dir data_v2 --min-test-support 100
"""
import argparse
import glob
import hashlib
import io
import json
import os
import re
import subprocess
import sys

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, SYSTEM, USER_TMPL, LABEL_STR, PLACEHOLDER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f"  -> {detail}" if detail else ""))
    return ok


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------------------------------------------------------------------
# A. 语法
# ---------------------------------------------------------------------------
def check_syntax():
    py_files = sorted(glob.glob(os.path.join(ROOT, "scripts", "*.py")) +
                      glob.glob(os.path.join(ROOT, "env", "*.py")) +
                      glob.glob(os.path.join(ROOT, "env", "patches", "*.py")))
    bad = []
    for f in py_files:
        try:
            compile(open(f, encoding="utf-8").read(), f, "exec")
        except SyntaxError as e:
            bad.append(f"{os.path.relpath(f, ROOT)}: {e}")
    check("Python 语法", not bad, f"{len(py_files)} 个文件通过" if not bad else "; ".join(bad[:3]))
    sh_files = sorted(glob.glob(os.path.join(ROOT, "*.sh")) +
                      glob.glob(os.path.join(ROOT, "train", "*.sh")) +
                      glob.glob(os.path.join(ROOT, "eval", "*.sh")) +
                      glob.glob(os.path.join(ROOT, "infer", "*.sh")) +
                      glob.glob(os.path.join(ROOT, "env", "*.sh")) +
                      glob.glob(os.path.join(ROOT, "scripts", "*.sh")))
    bad = []
    for f in sh_files:
        r = subprocess.run(["bash", "-n", f], capture_output=True)
        if r.returncode != 0:
            bad.append(f"{os.path.relpath(f, ROOT)}: {r.stderr.decode().strip()[:120]}")
    check("Shell 语法 (bash -n)", not bad, f"{len(sh_files)} 个文件通过" if not bad else "; ".join(bad[:3]))


# ---------------------------------------------------------------------------
# B. 模板一致性
# ---------------------------------------------------------------------------
def check_template():
    doc = io.open(os.path.join(ROOT, "docs", "infer_format.md"), encoding="utf-8").read()
    ok = SYSTEM in doc and USER_TMPL in doc and LABEL_STR in doc and PLACEHOLDER in doc
    check("docs/infer_format.md 模板与 constants.py 逐字一致", ok,
          "" if ok else "SYSTEM/USER_TMPL/LABEL_STR/PLACEHOLDER 有缺失或不一致")
    # 脚本中不得重复定义
    dup = []
    for f in glob.glob(os.path.join(ROOT, "scripts", "*.py")):
        if os.path.basename(f) == "constants.py":
            continue
        for ln, line in enumerate(io.open(f, encoding="utf-8"), 1):
            if re.match(r"^(SYSTEM|USER_TMPL|LABELS)\s*=", line):
                dup.append(f"{os.path.basename(f)}:{ln}")
    check("脚本内无重复的 SYSTEM/USER_TMPL/LABELS 定义", not dup, "全部从 constants.py 导入" if not dup else ", ".join(dup[:5]))


# ---------------------------------------------------------------------------
# C. 数据门禁
# ---------------------------------------------------------------------------
def check_data(data_dir, min_test_support):
    print(f"\n--- 数据门禁: {data_dir} ---")
    required = ["train.jsonl", "val.jsonl", "test.jsonl", "train_meta.jsonl", "val_meta.jsonl",
                "test_meta.jsonl", "pool.jsonl", "conflicts.jsonl", "split_manifest.json",
                "manifest.json", "audit_report.md"]
    missing = [f for f in required if not os.path.isfile(os.path.join(data_dir, f))]
    if not check("必需文件齐全", not missing, "缺失: " + ", ".join(missing) if missing else f"{len(required)} 个文件"):
        return
    manifest = json.load(open(os.path.join(data_dir, "manifest.json"), encoding="utf-8"))
    split_manifest = json.load(open(os.path.join(data_dir, "split_manifest.json"), encoding="utf-8"))

    # md5 完整性
    bad_md5 = []
    for fn, meta in manifest.get("outputs", {}).items():
        p = os.path.join(data_dir, fn)
        if not os.path.isfile(p) or md5_file(p) != meta["md5"]:
            bad_md5.append(fn)
    check("manifest md5 与产物一致", not bad_md5, "全部一致" if not bad_md5 else "不一致: " + ", ".join(bad_md5))

    # test 锁
    lock = split_manifest.get("test_lock", {})
    lock_bad = []
    for fn, expect in lock.get("files_md5", {}).items():
        p = os.path.join(data_dir, fn)
        if not os.path.isfile(p) or md5_file(p) != expect:
            lock_bad.append(fn)
    check("test 锁（test jsonl/meta md5 与 split_manifest 一致）", not lock_bad,
          "test 未被修改" if not lock_bad else "被修改: " + ", ".join(lock_bad))

    # 读取各 split
    splits = {}
    meta = {}
    for sp in ("train", "val", "test"):
        splits[sp] = read_jsonl(os.path.join(data_dir, f"{sp}.jsonl"))
        meta[sp] = read_jsonl(os.path.join(data_dir, f"{sp}_meta.jsonl"))
    cnt_ok = all(len(splits[sp]) == len(meta[sp]) == split_manifest["counts"][sp]["pairs"]
                 for sp in ("train", "val", "test"))
    check("split 计数与 split_manifest 一致", cnt_ok,
          ", ".join(f"{sp}={len(splits[sp])}" for sp in ("train", "val", "test")))

    # PMID / 摘要 零重叠
    pm = {sp: {m["pmid"] for m in meta[sp]} for sp in ("train", "val", "test")}
    ab = {sp: set() for sp in ("train", "val", "test")}
    bad_prompt = 0
    bad_label = 0
    tag_left = 0
    dup_keys = 0
    for sp in ("train", "val", "test"):
        seen = set()
        for r, m in zip(splits[sp], meta[sp]):
            msgs = r.get("messages", [])
            if len(msgs) != 3 or msgs[0].get("role") != "system" or msgs[1].get("role") != "user" \
                    or msgs[2].get("role") != "assistant" or msgs[0].get("content") != SYSTEM:
                bad_prompt += 1
                continue
            user = msgs[1]["content"]
            prefix = ("请判断以下文献摘要中，病原体与疾病之间的关系类型。\n\n"
                      f"病原体：{m['pathogen']}\n疾病：{m['disease']}\n文献摘要：")
            suffix = ("\n\n关系类型从以下10类中选择：" + LABEL_STR +
                      "\n\n只输出一个类别名称，不要输出任何其他内容。")
            ok_prompt = (user.startswith(prefix) and user.endswith(suffix)
                         and msgs[2].get("content") == m["label"])
            if ok_prompt:
                text = user[len(prefix):-len(suffix)]
                if not text.strip():
                    ok_prompt = False
            if not ok_prompt:
                bad_prompt += 1
            else:
                ab[sp].add(text)
                if "[E1]" in text or "[E2]" in text or "[/E1]" in text or "[/E2]" in text:
                    tag_left += 1
            if m["label"] not in LABELS:
                bad_label += 1
            k = (m["pmid"], m["pathogen"], m["disease"])
            if k in seen:
                dup_keys += 1
            seen.add(k)
    check("PMID 跨 split 零重叠", not (pm["train"] & pm["val"] or pm["train"] & pm["test"] or pm["val"] & pm["test"]),
          f"train={len(pm['train'])} val={len(pm['val'])} test={len(pm['test'])}")
    check("摘要文本跨 split 零重叠", not (ab["train"] & ab["val"] or ab["train"] & ab["test"] or ab["val"] & ab["test"]),
          f"overlap(t/v/t)={len(ab['train'] & ab['val'])}/{len(ab['train'] & ab['test'])}/{len(ab['val'] & ab['test'])}")
    check("messages 与常量模板/meta 逐字一致", bad_prompt == 0, f"{sum(len(v) for v in splits.values())} 条检查" if bad_prompt == 0 else f"异常 {bad_prompt} 条")
    check("标签全部合法", bad_label == 0, "全部合法" if bad_label == 0 else f"{bad_label} 条非法")
    check("[E1]/[E2] 标记无残留", tag_left == 0, "纯摘要" if tag_left == 0 else f"{tag_left} 条含标记")
    check("split 内 (PMID,病原,疾病) 无重复", dup_keys == 0, "无重复" if dup_keys == 0 else f"{dup_keys} 条重复")

    # 弱类支持度
    from collections import Counter
    c_test = Counter(m["label"] for m in meta["test"])
    low = {lab: c_test.get(lab, 0) for lab in LABELS if c_test.get(lab, 0) < min_test_support}
    check(f"test 每类支持度 ≥ {min_test_support}", not low,
          "min=" + str(min(c_test.get(l, 0) for l in LABELS)) if not low else f"不足: {low}")

    # 旧 legacy gold md5（只核 gold_test / gold_dev；gold_train_all1/2 历史缺失）
    legacy_md5 = os.path.join(ROOT, "data", "gold_md5.txt")
    if os.path.isfile(legacy_md5):
        want = {}
        for line in io.open(legacy_md5, encoding="utf-8"):
            parts = line.split()
            if len(parts) == 2:
                want[parts[1]] = parts[0]
        bad_legacy = []
        for name in ("gold_test.jsonl", "gold_dev.jsonl"):
            p = os.path.join(ROOT, "data", name)
            if not os.path.isfile(p) or md5_file(p) != want.get(name):
                bad_legacy.append(name)
        check("legacy data/gold_test|gold_dev md5 仍通过（未被改动）", not bad_legacy,
              "OK" if not bad_legacy else "异常: " + ", ".join(bad_legacy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data_v2"))
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-syntax", action="store_true")
    ap.add_argument("--min-test-support", type=int, default=100)
    args = ap.parse_args()

    print("=" * 70)
    print("PathoAIDB 门禁检查")
    print("=" * 70)
    if not args.skip_syntax:
        check_syntax()
    check_template()
    if not args.skip_data and os.path.isdir(args.data_dir):
        check_data(args.data_dir, args.min_test_support)
    elif not args.skip_data:
        print(f"[SKIP] 数据门禁: {args.data_dir} 不存在")

    fails = [n for n, ok, _ in RESULTS if not ok]
    print("=" * 70)
    if fails:
        print(f"[FAIL] {len(fails)}/{len(RESULTS)} 项未通过: {fails}")
        sys.exit(1)
    print(f"[PASS] 全部 {len(RESULTS)} 项门禁通过")


if __name__ == "__main__":
    main()
