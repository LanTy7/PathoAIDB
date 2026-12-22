#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PathoAIDB v2 评测 Scorecard（替代旧 calc_acc + calc_full_metrics 的升级版）。

功能（对应诊断文档 §5.5 / §5.6）：
  - 主指标：Accuracy、Macro-F1、Weighted-F1、MCC，均带 bootstrap 95% CI（默认 1000 次）
  - 分类别：Support / Precision / Recall / F1；混淆矩阵（CSV 落盘）
  - 分层：unseen_pair / multi_pair / 摘要 token 长度桶 / parse 失败率（需 meta；legacy 测试集可省略）
  - 多模型对比：ΔAcc / ΔMacro-F1 的配对 bootstrap 95% CI；McNemar 精确检验 p 值（vs baseline）
  - 解析失败样例；逐条明细落盘

纯 numpy + 标准库实现（不依赖 sklearn）。

用法（项目根目录）：
  python scripts/eval_scorecard.py --test data_v2/test.jsonl --meta data_v2/test_meta.jsonl \
      --run base=output/eval_base/test_pred.jsonl \
      --run baseline=output/eval_baseline/test_pred.jsonl \
      --baseline baseline --out-md reports/scorecard_xxx.md --out-json reports/scorecard_xxx.json \
      --detail-dir output/scorecard_xxx

  # legacy（旧 gold_test，无 meta）也可用：
  python scripts/eval_scorecard.py --test data/gold_test.jsonl --run old=output/test_pred.jsonl
"""
import argparse
import csv
import io
import json
import math
import os
import sys
from collections import Counter

import numpy as np

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, PARSE_FAIL, parse_label

K = len(LABELS)
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}
PARSE_FAIL_ID = K  # 额外一列：解析失败（计入错误，但不算入任何类别的预测）


def read_jsonl(path):
    out = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def extract_gold(test_items):
    return [d["messages"][-1]["content"].strip() for d in test_items]


def extract_user(test_items):
    return [d["messages"][1]["content"] for d in test_items]


def load_preds(path, test_items):
    """读取预测文件；返回 (labels, raw_responses, align_report)。"""
    items = read_jsonl(path)
    test_users = extract_user(test_items)
    raw = []
    mismatch = 0
    checked = 0
    for i, d in enumerate(items):
        r = None
        for k in ("response", "prediction", "output", "answer"):
            v = d.get(k)
            if isinstance(v, list):
                v = v[0] if v else None
            if v:
                r = v
                break
        raw.append(r if r is not None else "")
        if i < len(test_users) and isinstance(d.get("messages"), list) and len(d["messages"]) > 1:
            checked += 1
            if d["messages"][1].get("content") != test_users[i]:
                mismatch += 1
    n = min(len(items), len(test_items))
    if len(items) != len(test_items):
        print(f"[WARN] {path}: 预测 {len(items)} 条 vs 测试集 {len(test_items)} 条，按前 {n} 条对齐", file=sys.stderr)
    labels = [parse_label(r) for r in raw[:n]]
    align = {"n_pred": len(items), "n_test": len(test_items), "aligned": n,
             "message_checked": checked, "message_mismatch": mismatch}
    return labels, raw[:n], align


def encode(labels):
    return np.array([LABEL_TO_ID.get(l, PARSE_FAIL_ID) for l in labels], dtype=np.int64)


def compute_metrics(y_true, y_pred):
    """单次全量指标（y_pred 中 10 表示解析失败）。"""
    n = len(y_true)
    valid = y_pred < K
    correct = int((y_true == y_pred).sum())
    # 10×11 混淆计数：行=gold, 列=pred（含 parse fail 列）
    cm = np.bincount(y_true * (K + 1) + y_pred, minlength=K * (K + 1)).reshape(K, K + 1)
    tp = np.diag(cm[:, :K]).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm[:, :K].sum(axis=0).astype(np.float64)
    prec = np.divide(tp, pred_cnt, out=np.zeros(K), where=pred_cnt > 0)
    rec = np.divide(tp, support, out=np.zeros(K), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * support).sum() / n) if n else 0.0
    # 多分类 MCC（把 parse fail 视为额外预测类）
    p_counts = np.append(cm[:, :K].sum(axis=0), int((y_pred == PARSE_FAIL_ID).sum())).astype(np.float64)
    t_counts = support.astype(np.float64)
    s = float(n)
    c = float(correct)
    num = c * s - float((p_counts[:K] * t_counts).sum())
    den1 = s * s - float((p_counts ** 2).sum())
    den2 = s * s - float((t_counts ** 2).sum())
    mcc = float(num / math.sqrt(den1 * den2)) if den1 > 0 and den2 > 0 else 0.0
    parse_fail = int((y_pred == PARSE_FAIL_ID).sum())
    return {
        "n": int(n), "correct": correct,
        "accuracy": correct / n if n else 0.0,
        "macro_f1": macro_f1, "weighted_f1": weighted_f1, "mcc": mcc,
        "parse_fail": parse_fail, "parse_fail_rate": parse_fail / n if n else 0.0,
        "per_class": {LABELS[i]: {"support": int(support[i]), "precision": float(prec[i]),
                                  "recall": float(rec[i]), "f1": float(f1[i])} for i in range(K)},
        "_cm": cm,
    }


def subset_metrics(y_true, y_pred, mask):
    """子集指标：macro-F1 只在有 support 的类别上平均；返回 None 表示样本为空。"""
    idx = np.nonzero(mask)[0]
    n = len(idx)
    if n == 0:
        return None
    yt = y_true[idx]
    yp = y_pred[idx]
    cm = np.bincount(yt * (K + 1) + yp, minlength=K * (K + 1)).reshape(K, K + 1)
    tp = np.diag(cm[:, :K]).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm[:, :K].sum(axis=0).astype(np.float64)
    prec = np.divide(tp, pred_cnt, out=np.zeros(K), where=pred_cnt > 0)
    rec = np.divide(tp, support, out=np.zeros(K), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    present = support > 0
    return {
        "n": int(n),
        "accuracy": float((yt == yp).sum() / n),
        "macro_f1_present": float(f1[present].mean()) if present.any() else 0.0,
        "n_classes_present": int(present.sum()),
        "parse_fail": int((yp == PARSE_FAIL_ID).sum()),
    }


def _bootstrap_indices(n, n_boot, rng):
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    """bootstrap 95% CI：accuracy / macro_f1 / weighted_f1。"""
    n = len(y_true)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = _bootstrap_indices(n, n_boot, rng)
    yt = y_true[idx]  # (B, n)
    yp = y_pred[idx]
    B = n_boot
    accs = np.empty(B)
    macro = np.empty(B)
    weighted = np.empty(B)
    for b in range(B):
        cm = np.bincount(yt[b] * (K + 1) + yp[b], minlength=K * (K + 1)).reshape(K, K + 1)
        tp = np.diag(cm[:, :K]).astype(np.float64)
        support = cm.sum(axis=1).astype(np.float64)
        pred_cnt = cm[:, :K].sum(axis=0).astype(np.float64)
        prec = np.divide(tp, pred_cnt, out=np.zeros(K), where=pred_cnt > 0)
        rec = np.divide(tp, support, out=np.zeros(K), where=support > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
        accs[b] = (yt[b] == yp[b]).sum() / n
        macro[b] = f1.mean()
        weighted[b] = (f1 * support).sum() / n
    q = lambda a, p: float(np.percentile(a, p))

    def ci(a):
        return [round(q(a, 2.5), 4), round(q(a, 97.5), 4)]
    return {"accuracy_ci": ci(accs), "macro_f1_ci": ci(macro), "weighted_f1_ci": ci(weighted)}


def mcnemar(y_true, pred_a, pred_b):
    """配对 McNemar 精确检验（two-sided）与卡方近似。a=baseline, b=对比模型。"""
    ca = (y_true == pred_a)
    cb = (y_true == pred_b)
    b = int((~ca & cb).sum())  # baseline 错、新模型对
    c = int((ca & ~cb).sum())  # baseline 对、新模型错
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_exact": 1.0, "p_chi2": 1.0}
    k = min(b, c)
    # 精确二项检验 p = 2 * P(X <= k), X ~ Bin(n, 0.5)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    p_exact = min(1.0, 2.0 * tail)
    chi2 = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    p_chi2 = math.erfc(math.sqrt(chi2 / 2.0))  # 1 dof 卡方尾部
    return {"b": b, "c": c, "p_exact": p_exact, "p_chi2": p_chi2}


def paired_bootstrap_diff(y_true, pred_base, pred_new, n_boot=1000, seed=42):
    """配对 bootstrap：ΔAcc、ΔMacro-F1 的 95% CI。"""
    n = len(y_true)
    rng = np.random.default_rng(seed)
    idx = _bootstrap_indices(n, n_boot, rng)
    d_acc = np.empty(n_boot)
    d_mac = np.empty(n_boot)
    cb = (y_true == pred_base).astype(np.float64)
    cn = (y_true == pred_new).astype(np.float64)
    for b in range(n_boot):
        ii = idx[b]
        d_acc[b] = cn[ii].mean() - cb[ii].mean()
        # macro-F1 差值
        f = []
        for yp in (pred_base, pred_new):
            cm = np.bincount(y_true[ii] * (K + 1) + yp[ii], minlength=K * (K + 1)).reshape(K, K + 1)
            tp = np.diag(cm[:, :K]).astype(np.float64)
            support = cm.sum(axis=1).astype(np.float64)
            pred_cnt = cm[:, :K].sum(axis=0).astype(np.float64)
            prec = np.divide(tp, pred_cnt, out=np.zeros(K), where=pred_cnt > 0)
            rec = np.divide(tp, support, out=np.zeros(K), where=support > 0)
            f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
            f.append(float(f1.mean()))
        d_mac[b] = f[1] - f[0]
    q = lambda a, p: float(np.percentile(a, p))
    return {
        "delta_accuracy": {"point": float(cn.mean() - cb.mean()),
                           "ci": [round(q(d_acc, 2.5), 4), round(q(d_acc, 97.5), 4)]},
        "delta_macro_f1": {"point": None, "ci": [round(q(d_mac, 2.5), 4), round(q(d_mac, 97.5), 4)]},
        "_delta_macro_f1_boot_mean": float(d_mac.mean()),
    }


def fmt_pct(x):
    return f"{x * 100:.2f}%"


def fmt_ci(ci):
    return f"[{ci[0]*100:.2f}, {ci[1]*100:.2f}]"


def write_confusion_csv(path, cm, title=""):
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold\\pred"] + LABELS + [PARSE_FAIL])
        for i, lab in enumerate(LABELS):
            w.writerow([lab] + [int(x) for x in cm[i, :]])
        w.writerow(["TOTAL_PRED"] + [int(x) for x in cm[:, :].sum(axis=0)])


def main():
    ap = argparse.ArgumentParser(description="PathoAIDB v2 scorecard 评测")
    ap.add_argument("--test", default="data_v2/test.jsonl")
    ap.add_argument("--meta", default="data_v2/test_meta.jsonl")
    ap.add_argument("--run", action="append", required=True, metavar="NAME=PRED_JSONL")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out-md", default="output/scorecard.md")
    ap.add_argument("--out-json", default="output/scorecard.json")
    ap.add_argument("--detail-dir", default="")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--title", default="PathoAIDB v2 评测 Scorecard")
    args = ap.parse_args()

    test_items = read_jsonl(args.test)
    golds = extract_gold(test_items)
    y_true = encode(golds)
    meta = None
    if args.meta and os.path.isfile(args.meta):
        meta = read_jsonl(args.meta)
        if len(meta) != len(test_items):
            print(f"[WARN] meta 条数 {len(meta)} != test {len(test_items)}，分层评测跳过", file=sys.stderr)
            meta = None

    runs = []
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"[ERROR] --run 需为 NAME=PATH，收到: {spec}")
        name, path = spec.split("=", 1)
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] 预测文件不存在: {path}")
        labels, raw, align = load_preds(path, test_items)
        if align["aligned"] != len(test_items):
            print(f"[WARN] {name}: 对齐条数 {align['aligned']} != 测试集 {len(test_items)}", file=sys.stderr)
        y_pred = encode(labels)
        runs.append({"name": name, "path": path, "labels": labels, "raw": raw,
                     "align": align, "y_pred": y_pred})
    baseline_name = args.baseline or runs[0]["name"]
    if baseline_name not in [r["name"] for r in runs]:
        raise SystemExit(f"[ERROR] baseline {baseline_name} 不在 --run 中")
    base = next(r for r in runs if r["name"] == baseline_name)

    # ---- 逐模型指标 ----
    results = []
    for r in runs:
        m = compute_metrics(y_true, r["y_pred"])
        m["ci"] = bootstrap_ci(y_true, r["y_pred"], args.bootstrap, args.seed)
        m["align"] = r["align"]
        # 分层
        strat = {}
        if meta is not None:
            n_tok = np.array([int(x.get("n_tokens", 0)) for x in meta])
            masks = {
                "all": np.ones(len(y_true), dtype=bool),
                "unseen_pair": np.array([bool(x.get("unseen_pair", False)) for x in meta]),
                "seen_pair": np.array([not bool(x.get("unseen_pair", False)) for x in meta]),
                "multi_pair": np.array([bool(x.get("multi_pair", False)) for x in meta]),
                "single_pair": np.array([not bool(x.get("multi_pair", False)) for x in meta]),
                "len_lt512": n_tok < 512,
                "len_512_1024": (n_tok >= 512) & (n_tok < 1024),
                "len_ge1024": n_tok >= 1024,
            }
            for k, msk in masks.items():
                sm = subset_metrics(y_true, r["y_pred"], msk)
                if sm is not None:
                    strat[k] = sm
        m["stratified"] = strat
        results.append({"name": r["name"], "path": r["path"], "metrics": m, "y_pred": r["y_pred"]})

    # ---- 对比 ----
    comparisons = []
    for r in runs:
        if r["name"] == baseline_name:
            continue
        pb = paired_bootstrap_diff(y_true, base["y_pred"], r["y_pred"], args.bootstrap, args.seed)
        mc = mcnemar(y_true, base["y_pred"], r["y_pred"])
        m_new = next(x["metrics"] for x in results if x["name"] == r["name"])
        m_base = next(x["metrics"] for x in results if x["name"] == baseline_name)
        pb["delta_macro_f1"]["point"] = m_new["macro_f1"] - m_base["macro_f1"]
        pb["delta_accuracy"]["point"] = m_new["accuracy"] - m_base["accuracy"]
        comparisons.append({"name": r["name"], "vs": baseline_name, "mcnemar": mc,
                            "boot": pb})

    # ---- 落盘：明细 / 混淆矩阵 / 逐条 ----
    if args.detail_dir:
        os.makedirs(args.detail_dir, exist_ok=True)
        for r, res in zip(runs, results):
            write_confusion_csv(os.path.join(args.detail_dir, f"confusion_{r['name']}.csv"),
                                res["metrics"]["_cm"])
            with io.open(os.path.join(args.detail_dir, f"per_sample_{r['name']}.jsonl"),
                         "w", encoding="utf-8", newline="\n") as f:
                for i in range(len(y_true)):
                    rec = {
                        "gold": LABELS[int(y_true[i])] if y_true[i] < K else PARSE_FAIL,
                        "pred": LABELS[int(r["y_pred"][i])] if r["y_pred"][i] < K else PARSE_FAIL,
                        "raw": (r["raw"][i] or "")[:300] if i < len(r["raw"]) else "",
                    }
                    if meta is not None:
                        rec.update({k: meta[i].get(k) for k in
                                    ("pmid", "pathogen", "disease", "source", "unseen_pair",
                                     "multi_pair", "n_tokens", "label")})
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- JSON ----
    json_out = {
        "title": args.title,
        "test": os.path.abspath(args.test),
        "meta": os.path.abspath(args.meta) if meta is not None else None,
        "n_test": len(test_items),
        "labels": LABELS,
        "baseline": baseline_name,
        "runs": [{"name": x["name"], "path": x["path"],
                  "metrics": {k: v for k, v in x["metrics"].items() if k != "_cm"}}
                 for x in results],
        "comparisons": comparisons,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with io.open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=1)

    # ---- Markdown ----
    md = []
    md.append(f"# {args.title}\n")
    md.append(f"- 测试集：`{args.test}`（{len(test_items)} 条）")
    if meta is not None:
        md.append(f"- Meta：`{args.meta}`")
    md.append(f"- Baseline：**{baseline_name}**；bootstrap={args.bootstrap}（seed={args.seed}）")
    md.append(f"- 指标口径：主指标 Macro-F1 + Accuracy；Weighted-F1、MCC 辅助；CI 为 bootstrap 95% 百分位区间\n")

    md.append("## 1. 主表\n")
    md.append("| 模型 | n | Accuracy [95% CI] | Macro-F1 [95% CI] | Weighted-F1 | MCC | parse 失败 |")
    md.append("|---|---:|---|---|---:|---:|---:|")
    for res in results:
        m = res["metrics"]
        ci = m["ci"]
        md.append(f"| {res['name']} | {m['n']} | {fmt_pct(m['accuracy'])} {fmt_ci(ci['accuracy_ci'])} | "
                  f"**{fmt_pct(m['macro_f1'])}** {fmt_ci(ci['macro_f1_ci'])} | "
                  f"{fmt_pct(m['weighted_f1'])} | {m['mcc']:.4f} | "
                  f"{m['parse_fail']} ({m['parse_fail_rate']*100:.2f}%) |")

    if comparisons:
        md.append("\n## 2. 对比（vs baseline: %s）\n" % baseline_name)
        md.append("| 模型 | ΔAccuracy [95% CI] | McNemar p | ΔMacro-F1 [95% CI] | McNemar b/c |")
        md.append("|---|---|---:|---|---|")
        for c in comparisons:
            b = c["boot"]
            da, dm, mc = b["delta_accuracy"], b["delta_macro_f1"], c["mcnemar"]
            md.append(f"| {c['name']} | {da['point']*100:+.2f}pp [{da['ci'][0]*100:+.2f}, {da['ci'][1]*100:+.2f}] | "
                      f"{mc['p_exact']:.4g} | {dm['point']*100:+.2f}pp [{dm['ci'][0]*100:+.2f}, {dm['ci'][1]*100:+.2f}] | "
                      f"{mc['b']}/{mc['c']} |")
        md.append("\n> McNemar 精确检验为 two-sided；b=baseline 错而新模型对、c=baseline 对而新模型错。"
                  "Δ 的 CI 为配对 bootstrap。\n")

    md.append("\n## 3. 分类别指标\n")
    for res in results:
        m = res["metrics"]
        md.append(f"### {res['name']}\n")
        md.append("| 类别 | Support | Precision | Recall | F1 |")
        md.append("|---|---:|---:|---:|---:|")
        for lab in LABELS:
            pc = m["per_class"][lab]
            md.append(f"| {lab} | {pc['support']} | {fmt_pct(pc['precision'])} | {fmt_pct(pc['recall'])} | {fmt_pct(pc['f1'])} |")
        # top confusions
        cm = m["_cm"]
        off = []
        for i in range(K):
            for j in range(K):
                if i != j and cm[i, j] > 0:
                    off.append((int(cm[i, j]), LABELS[i], LABELS[j]))
        off.sort(reverse=True)
        md.append("\n主要混淆（真实 → 预测，Top 8）：")
        md.append("| 数量 | 真实 → 预测 |")
        md.append("|---:|---|")
        for cnt, a, b in off[:8]:
            md.append(f"| {cnt} | {a} → {b} |")
        md.append("")

    if meta is not None:
        md.append("\n## 4. 分层评测\n")
        keys = ["all", "unseen_pair", "seen_pair", "multi_pair", "single_pair",
                "len_lt512", "len_512_1024", "len_ge1024"]
        for res in results:
            md.append(f"### {res['name']}\n")
            md.append("| 子集 | n | Accuracy | Macro-F1 (present) | 类别数 | parse 失败 |")
            md.append("|---|---:|---:|---:|---:|---:|")
            for k in keys:
                sm = res["metrics"]["stratified"].get(k)
                if sm is None:
                    continue
                md.append(f"| {k} | {sm['n']} | {fmt_pct(sm['accuracy'])} | "
                          f"{fmt_pct(sm['macro_f1_present'])} | {sm['n_classes_present']} | {sm['parse_fail']} |")
            md.append("")

    md.append("\n## 5. 对齐与解析检查\n")
    for res in results:
        a = res["metrics"]["align"]
        md.append(f"- {res['name']}: 预测 {a['n_pred']} 条 / 测试 {a['n_test']} 条；"
                  f"messages 校验 {a['message_checked']} 条，mismatch={a['message_mismatch']}")
    fails = []
    for res, r in zip(results, runs):
        for i, lab in enumerate(res["metrics"].get("per_class", {})):
            pass
        for i, yp in enumerate(r["y_pred"]):
            if yp == PARSE_FAIL_ID:
                fails.append((res["name"], i, (r["raw"][i] or "")[:80]))
    if fails:
        md.append(f"\n- 解析失败样例（共 {len(fails)} 条，前 5）：")
        for name, i, raw in fails[:5]:
            md.append(f"  - [{name}] idx={i}: `{raw}`")
    else:
        md.append("\n- 无解析失败样本")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with io.open(args.out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")

    # ---- 控制台摘要 ----
    print(f"\n=== Scorecard ({len(test_items)} test samples, baseline={baseline_name}) ===")
    print(f"{'model':<22}{'Acc':>9}{'MacroF1':>10}{'WeightedF1':>12}{'MCC':>9}{'parsefail':>10}")
    for res in results:
        m = res["metrics"]
        print(f"{res['name']:<22}{m['accuracy']*100:>8.2f}%{m['macro_f1']*100:>9.2f}%"
              f"{m['weighted_f1']*100:>11.2f}%{m['mcc']:>9.4f}{m['parse_fail']:>10d}")
    for c in comparisons:
        b = c["boot"]
        print(f"  vs {baseline_name}: {c['name']} ΔAcc={b['delta_accuracy']['point']*100:+.2f}pp "
              f"(McNemar p={c['mcnemar']['p_exact']:.3g}), "
              f"ΔMacroF1={b['delta_macro_f1']['point']*100:+.2f}pp")
    print(f"[OK] md -> {args.out_md}\n[OK] json -> {args.out_json}")
    if args.detail_dir:
        print(f"[OK] details -> {args.detail_dir}")


if __name__ == "__main__":
    main()
