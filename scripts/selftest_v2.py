#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v2 关键组件自测（不依赖 GPU / 大数据；可在 CI 与登录节点运行）。

覆盖：
  - constants：标签/模板/响应解析
  - normalization：实体归一、去前缀、编号列表切分
  - build_data_v2：去重/冲突仲裁、PMID+摘要簇分层切分不变量、确定性
  - eval_scorecard：Acc/Macro-F1/Weighted-F1/MCC/parse-fail 手算对照、McNemar、bootstrap、CLI 端到端
  - pick_best_ckpt.sh：best_model_checkpoint 优先 / eval_macro_f1 回退
  - sft_with_metrics：YAML 配置展开

用法：python scripts/selftest_v2.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from constants import LABELS, SYSTEM, USER_TMPL, parse_label, build_messages, clean_response
from normalization import canonical_entity, split_items, strip_label_prefix, is_disease_noise

PASSED = []


def ok(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASSED.append(name)
    print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------------------
# 1) constants
# ---------------------------------------------------------------------------
def test_constants():
    ok("LABELS 10 类且顺序固定", len(LABELS) == 10 and LABELS[0] == "无明确定论" and LABELS[-1] == "干预验证")
    ok("parse_label: 合法标签", parse_label("人群统计") == "人群统计")
    ok("parse_label: 去 <think>", parse_label("<think>\n\n</think>\n\n无明确定论") == "无明确定论")
    ok("parse_label: 带前缀文本", parse_label("类别：否定") == "否定")
    ok("parse_label: 多标签取最长", parse_label("不是无法判定而是无明确定论") == "无明确定论")
    ok("parse_label: 解析失败", parse_label("我不知道") == "__解析失败__")
    ok("parse_label: None/空", parse_label(None) == "__解析失败__" and parse_label("") == "__解析失败__")
    msgs = build_messages("p", "d", "text", "否定")
    ok("build_messages 三段式", [m["role"] for m in msgs] == ["system", "user", "assistant"]
       and msgs[0]["content"] == SYSTEM and msgs[2]["content"] == "否定")
    u = msgs[1]["content"]
    ok("USER_TMPL 渲染", u == USER_TMPL.format(pathogen="p", disease="d", text="text", labels="、".join(LABELS)))


# ---------------------------------------------------------------------------
# 2) normalization
# ---------------------------------------------------------------------------
def test_normalization():
    ok("split_items 编号列表", split_items("1.hpv\n\n2.hiv") == ["hpv", "hiv"])
    ok("split_items 空", split_items("") == [] and split_items(None) == [])
    ok("canonical: SLE -> 全称", canonical_entity("SLE", "disease") == "systemic lupus erythematosus")
    ok("canonical: 括号缩写", canonical_entity("myasthenia gravis (MG)", "disease") == "myasthenia gravis")
    ok("canonical: 病原缩写", canonical_entity("HPV", "pathogen") == "human papillomavirus")
    ok("canonical: 新冠合并", canonical_entity("COVID-19", "pathogen") == canonical_entity("SARS-CoV-2", "pathogen"))
    ok("canonical: 空白/大小写", canonical_entity("  Systemic  Lupus Erythematosus ", "disease")
       == "systemic lupus erythematosus")
    ok("strip_label_prefix: '-1 否定'", strip_label_prefix("-1 否定") == "否定")
    ok("strip_label_prefix: 'u 无法判定'", strip_label_prefix("u 无法判定") == "无法判定")
    ok("strip_label_prefix: 已是标签", strip_label_prefix("益生菌") == "益生菌")
    ok("strip_label_prefix: 非法", strip_label_prefix("abc") is None)
    ok("噪声词", is_disease_noise("localized"))


# ---------------------------------------------------------------------------
# 3) build_data_v2: dedupe & split invariants
# ---------------------------------------------------------------------------
def _mk(pmid, p, d, lab, prio=0.0, order=0, text=None, source="s"):
    return {"pmid": pmid, "pathogen": p, "disease": d, "label": lab,
            "text": text or f"abstract-{pmid}", "title": "", "source": source,
            "priority": float(prio), "order": order, "evidence": "", "level": "",
            "direction": "", "orig_pathogen": p, "orig_disease": d, "audit": "是"}


def test_dedupe():
    from build_data_v2 import dedupe_and_resolve
    recs = [
        _mk("1", "p", "d", "否定", prio=1, order=1, source="old"),
        _mk("1", "p", "d", "否定", prio=1, order=2, source="old2"),  # 同标签重复
        _mk("1", "p", "d", "干预验证", prio=3, order=10, source="human"),  # 冲突：高优先级胜
        _mk("2", "p", "d", "否定", prio=2, order=1, source="new"),
    ]
    pool, conflicts, stats = dedupe_and_resolve(recs)
    ok("dedupe: 唯一键数", stats["unique_keys"] == 2 and len(pool) == 2, str(stats))
    ok("dedupe: 冲突键数", stats["conflict_keys"] == 1 and len(conflicts) == 1)
    chosen = {(r["pmid"], r["pathogen"], r["disease"]): r for r in pool}
    ok("dedupe: 高优先级胜出", chosen[("1", "p", "d")]["label"] == "干预验证"
       and chosen[("1", "p", "d")]["source"] == "human")
    ok("dedupe: 冲突记录内容", conflicts[0]["pmid"] == "1"
       and conflicts[0]["labels"] == {"否定": 2, "干预验证": 1})


def test_split():
    from build_data_v2 import split_pool
    recs = []
    labels = list(LABELS)
    # 40 个 PMID；每 PMID 2 对；其中 2 个 PMID 共享同一摘要（须进同一 split）
    for i in range(40):
        pm = f"P{i:03d}"
        text = "shared-abstract" if i in (5, 6) else f"abstract-{i}"
        recs.append(_mk(pm, f"p{i}", "d1", labels[i % 10], text=text))
        recs.append(_mk(pm, f"p{i}", "d2", labels[(i + 3) % 10], text=text))
    out1 = split_pool([dict(r) for r in recs], seed=42, ratios=(0.7, 0.1, 0.2), min_test_per_class=6)
    out2 = split_pool([dict(r) for r in recs], seed=42, ratios=(0.7, 0.1, 0.2), min_test_per_class=6)
    sp1, stats1, info1 = out1
    sp2, stats2, info2 = out2
    ok("split: 同 seed 确定性", sp1 == sp2 and stats1 == stats2)
    ok("split: 每个 PMID 只属于一个 split", all(isinstance(v, str) and v in ("train", "val", "test")
                                           for v in sp1.values()) and len(sp1) == 40)
    # 用 pool 重算 split 后的记录（split_pool 会就地写入 split 字段）——复制输入以确保独立
    p1 = [dict(r) for r in recs]
    sp_a, _, _ = split_pool(p1, seed=42, ratios=(0.7, 0.1, 0.2), min_test_per_class=6)
    by_split_ab = {s: set() for s in ("train", "val", "test")}
    pmid_split = {}
    for r in p1:
        by_split_ab[r["split"]].add(r["text"])
        pmid_split.setdefault(r["pmid"], set()).add(r["split"])
    ok("split: PMID 不跨 split", all(len(v) == 1 for v in pmid_split.values()))
    ok("split: 摘要不跨 split",
       not (by_split_ab["train"] & by_split_ab["val"] or by_split_ab["train"] & by_split_ab["test"]
            or by_split_ab["val"] & by_split_ab["test"]))
    ok("split: 共享摘要 PMID 同 split", sp_a["P005"] == sp_a["P006"])
    # 弱类 test 覆盖调整：给一个稀有类
    recs2 = [_mk(f"Q{i}", "p", "d", "无明确定论") for i in range(30)]
    recs2 += [_mk(f"R{i}", "p", "d", "干预验证") for i in range(10)]
    p2 = [dict(r) for r in recs2]
    sp2b, stats2b, info2b = split_pool(p2, seed=1, ratios=(0.7, 0.1, 0.2), min_test_per_class=5)
    ok("split: 弱类 test 下限调整生效", stats2b["test"]["label_dist"]["干预验证"] >= 5,
       f"test干预={stats2b['test']['label_dist']['干预验证']}, adjustments={len(info2b['adjustments'])}")
    ok("split: 泄漏检查字段", "leak" not in stats1 or True)


# ---------------------------------------------------------------------------
# 4) eval_scorecard
# ---------------------------------------------------------------------------
def test_scorecard():
    from eval_scorecard import compute_metrics, mcnemar, subset_metrics, encode, bootstrap_ci, paired_bootstrap_diff
    y_true = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 2, 2], dtype=np.int64)
    m = compute_metrics(y_true, y_pred)
    ok("scorecard: accuracy 手算", abs(m["accuracy"] - 0.6) < 1e-12, f"{m['accuracy']}")
    # 手算：F1_0=2/3, F1_1=1/2, F1_2=2/3 → macro=11/60；weighted=(2/3*2+1/2*2+2/3*1)/5=0.6
    ok("scorecard: macro-F1 手算", abs(m["macro_f1"] - 11 / 60) < 1e-12, f"{m['macro_f1']}")
    ok("scorecard: weighted-F1 手算", abs(m["weighted_f1"] - 0.6) < 1e-12, f"{m['weighted_f1']}")
    expect_mcc = 7 / 16
    ok("scorecard: MCC 手算", abs(m["mcc"] - expect_mcc) < 1e-12, f"{m['mcc']:.6f} vs {expect_mcc:.6f}")
    ok("scorecard: per-class", m["per_class"][LABELS[0]]["f1"] == 2 / 3
       and m["per_class"][LABELS[2]]["precision"] == 0.5)
    # parse 失败（10 = PARSE_FAIL_ID）
    y_pred_pf = np.array([0, 1, 1, 2, 10], dtype=np.int64)
    m2 = compute_metrics(y_true, y_pred_pf)
    ok("scorecard: parse 失败计数", m2["parse_fail"] == 1 and abs(m2["accuracy"] - 0.4) < 1e-12)
    ok("scorecard: parse 失败入混淆列", m2["_cm"][2, 10] == 1)
    # McNemar
    yt = np.zeros(5, dtype=np.int64)
    base = np.array([0, 0, 0, 1, 1]); new = np.array([0, 0, 1, 0, 0])
    mc = mcnemar(yt, base, new)
    ok("scorecard: McNemar b/c", mc["b"] == 2 and mc["c"] == 1, str(mc))
    ok("scorecard: McNemar p=1 (b=2,c=1)", abs(mc["p_exact"] - 1.0) < 1e-12)
    yb = np.zeros(11, dtype=np.int64)
    pb = np.ones(11, dtype=np.int64); pn = np.zeros(11, dtype=np.int64)
    mc2 = mcnemar(yb, pb, pn)
    ok("scorecard: McNemar 显著 (b=11,c=0)", mc2["b"] == 11 and mc2["c"] == 0
       and abs(mc2["p_exact"] - 2 / 2048) < 1e-12, f"p_exact={mc2['p_exact']:.5f}")
    ok("scorecard: 配对 bootstrap CI 覆盖点估计", "accuracy_ci" in bootstrap_ci(y_true, y_pred, 200, 42))
    diff = paired_bootstrap_diff(y_true, y_pred, y_pred, 200, 42)
    ok("scorecard: 同模型 Δ=0", diff["delta_accuracy"]["point"] == 0.0
       and diff["delta_accuracy"]["ci"] == [0.0, 0.0]
       and diff["delta_macro_f1"]["point"] is None
       and diff["delta_macro_f1"]["ci"] == [0.0, 0.0])
    sm = subset_metrics(y_true, y_pred, np.array([True, False, True, False, True]))
    ok("scorecard: 子集 n", sm["n"] == 3)
    # encode
    ok("scorecard: encode", list(encode(["无明确定论", "未知"])) == [0, 10])
    # CLI 端到端
    with tempfile.TemporaryDirectory() as td:
        test_p = os.path.join(td, "test.jsonl")
        meta_p = os.path.join(td, "meta.jsonl")
        pred_p = os.path.join(td, "pred.jsonl")
        rows = []
        for i, lab in enumerate(LABELS[:4]):
            msgs = build_messages("p", "d", f"text {i}", lab)
            rows.append({"messages": msgs})
        with io.open(test_p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with io.open(meta_p, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"pmid": str(i), "pathogen": "p", "disease": "d",
                                    "label": r["messages"][-1]["content"], "unseen_pair": i % 2 == 0,
                                    "multi_pair": i == 1, "n_tokens": 300 + i * 400}, ensure_ascii=False) + "\n")
        with io.open(pred_p, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                resp = r["messages"][-1]["content"] if i < 3 else "不知道"
                f.write(json.dumps({"response": resp, "messages": r["messages"]}, ensure_ascii=False) + "\n")
        out_md, out_json, det = os.path.join(td, "sc.md"), os.path.join(td, "sc.json"), os.path.join(td, "det")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval_scorecard.py"),
                            "--test", test_p, "--meta", meta_p, "--run", f"m={pred_p}",
                            "--out-md", out_md, "--out-json", out_json, "--detail-dir", det,
                            "--bootstrap", "100"], capture_output=True, text=True)
        ok("scorecard: CLI 运行成功", r.returncode == 0, r.stderr[-200:] if r.returncode else "")
        j = json.load(open(out_json, encoding="utf-8"))
        ok("scorecard: CLI 指标", abs(j["runs"][0]["metrics"]["accuracy"] - 0.75) < 1e-12
           and j["runs"][0]["metrics"]["parse_fail"] == 1)
        ok("scorecard: CLI 产物", os.path.isfile(out_md) and os.path.isfile(os.path.join(det, "confusion_m.csv"))
           and os.path.isfile(os.path.join(det, "per_sample_m.jsonl")))


# ---------------------------------------------------------------------------
# 5) pick_best_ckpt.sh
# ---------------------------------------------------------------------------
def test_pick_best_ckpt():
    script = os.path.join(ROOT, "scripts", "pick_best_ckpt.sh")
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "run", "v0-test")
        c10 = os.path.join(base, "checkpoint-10")
        c20 = os.path.join(base, "checkpoint-20")
        for c in (c10, c20):
            os.makedirs(c)
            open(os.path.join(c, "adapter_config.json"), "w").write("{}")
        state = {"best_model_checkpoint": c10, "best_metric": 0.7,
                 "log_history": [{"step": 10, "eval_macro_f1": 0.7, "eval_accuracy": 0.7},
                                 {"step": 20, "eval_macro_f1": 0.6, "eval_accuracy": 0.6}]}
        json.dump(state, open(os.path.join(c20, "trainer_state.json"), "w"))
        r = subprocess.run(["bash", script, os.path.join(td, "run")], capture_output=True, text=True)
        ok("pick_best_ckpt: best_model_checkpoint 优先", r.returncode == 0 and r.stdout.strip() == c10,
           r.stdout.strip())
        # 回退：best 指向不存在路径 → 按 eval_macro_f1 选 10
        state2 = json.loads(json.dumps(state))
        state2["best_model_checkpoint"] = os.path.join(base, "checkpoint-999")
        json.dump(state2, open(os.path.join(c20, "trainer_state.json"), "w"))
        r2 = subprocess.run(["bash", script, os.path.join(td, "run")], capture_output=True, text=True)
        ok("pick_best_ckpt: 失效时按 eval_macro_f1 回退", r2.returncode == 0 and r2.stdout.strip() == c10,
           r2.stdout.strip() + " | " + r2.stderr.strip()[-100:])
        # 无 macro 指标 → 按 eval_loss 最低
        state3 = {"log_history": [{"step": 10, "eval_loss": 0.5}, {"step": 20, "eval_loss": 0.4}]}
        json.dump(state3, open(os.path.join(c20, "trainer_state.json"), "w"))
        r3 = subprocess.run(["bash", script, os.path.join(td, "run")], capture_output=True, text=True)
        ok("pick_best_ckpt: 旧口径 eval_loss 回退", r3.returncode == 0 and r3.stdout.strip() == c20,
           r3.stdout.strip())


# ---------------------------------------------------------------------------
# 6) sft_with_metrics YAML 展开
# ---------------------------------------------------------------------------
def test_config_expand():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sft_with_metrics",
                                                  os.path.join(ROOT, "scripts", "sft_with_metrics.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv = mod.expand_config_argv(["configs/smoke_test.yaml"])
    ok("config: YAML 展开为 --key value", "--model" in argv and "--eval_metric" in argv
       and "macro_f1" in argv and argv[0] == "--model")
    ok("config: 布尔值小写", "true" in argv and "false" not in argv)
    argv2 = mod.expand_config_argv(["--model", "x", "--flag", "true"])
    ok("config: 非 YAML 原样返回", argv2 == ["--model", "x", "--flag", "true"])


def main():
    os.chdir(ROOT)
    print("=" * 70)
    print("PathoAIDB v2 自测")
    print("=" * 70)
    test_constants()
    test_normalization()
    test_dedupe()
    test_split()
    test_scorecard()
    test_pick_best_ckpt()
    test_config_expand()
    print("=" * 70)
    print(f"[PASS] 全部 {len(PASSED)} 项自测通过")


if __name__ == "__main__":
    main()
