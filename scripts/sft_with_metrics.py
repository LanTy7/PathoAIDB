#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ms-swift `sft` 启动器：注册 Macro-F1 验证指标 + YAML 配置支持 + 训练元信息记录。

为什么要这个脚本：
  - 旧流程用 eval_loss 选模/无早停；v2 训练改用 **val Macro-F1** 选模与早停。
  - ms-swift 4.5.2 支持 `--eval_metric <name>`（从 `swift.metrics.mapping.eval_metrics_map` 取），
    但默认没有 Macro-F1；本脚本在调用 sft_main 前注册自定义指标 `macro_f1`。
  - 配合参数：`--predict_with_generate true`（生成式评估，gold 为 assistant 内容）、
    `--eval_metric macro_f1 --metric_for_best_model macro_f1 --greater_is_better true`、
    `--load_best_model_at_end true --save_strategy steps --eval_strategy steps --save_steps == --eval_steps`、
    `--early_stop_interval K`（连续 K 次评估无提升则停止）。
  - 首参数为 `.yaml/.yml/.json` 时等价于 `swift sft configs/xxx.yaml`（已展开 YAML，支持 ENV 字段）。
  - 训练前在 output_dir 写 `run_meta.json`（git commit / 配置 / data_v2 版本与 test 锁 / 环境），便于实验追溯。

用法（项目根目录）：
    # 多卡（Slurm 脚本中由 torchrun 启动）
    NPROC_PER_NODE=2 torchrun --nproc_per_node=2 --master_port=29518 \
        scripts/sft_with_metrics.py configs/v2_baseline.yaml
    # 单卡调试
    python scripts/sft_with_metrics.py configs/v2_baseline.yaml
"""
import hashlib
import json
import os
import platform
import socket
import sys
from datetime import datetime

import numpy as np

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, parse_label

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = len(LABELS)
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}


# ---------------------------------------------------------------------------
# 1) 自定义 val 指标：Macro-F1（+ accuracy / weighted-F1 / parse_fail_rate）
# ---------------------------------------------------------------------------
def _decode_serialized(obj):
    """解码 ms-swift predict_with_generate 评估中传入的 Serializer 张量/字符串。"""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", "ignore")
    try:
        from swift.utils import Serializer
        v = Serializer.from_tensor(obj)
        return v if isinstance(v, str) else str(v)
    except Exception:
        try:
            return str(obj)
        except Exception:
            return ""


def _make_metric_class():
    from swift.metrics.base import EvalMetrics

    class MacroF1Metrics(EvalMetrics):
        """val 生成式评估指标：解析 10 类标签后计算 Accuracy / Macro-F1 / Weighted-F1 / parse 失败率。"""

        def compute_metrics(self, eval_prediction):
            preds = eval_prediction.predictions
            labels = eval_prediction.label_ids
            n = len(preds)
            cm = np.zeros((K, K), dtype=np.int64)
            fail_by_gold = np.zeros(K, dtype=np.int64)
            n_eval = 0
            n_gold_fail = 0
            for i in range(n):
                g = parse_label(_decode_serialized(labels[i]))
                p = parse_label(_decode_serialized(preds[i]))
                gi = LABEL_TO_ID.get(g, -1)
                if gi < 0:
                    n_gold_fail += 1
                    continue
                n_eval += 1
                pi = LABEL_TO_ID.get(p, -1)
                if pi < 0:
                    fail_by_gold[gi] += 1
                else:
                    cm[gi, pi] += 1
            if n_eval == 0:
                return {"macro_f1": 0.0, "accuracy": 0.0, "weighted_f1": 0.0, "parse_fail_rate": 1.0}
            tp = np.diag(cm).astype(np.float64)
            support = cm.sum(axis=1).astype(np.float64) + fail_by_gold.astype(np.float64)
            pred_cnt = cm.sum(axis=0).astype(np.float64)
            prec = np.divide(tp, pred_cnt, out=np.zeros(K), where=pred_cnt > 0)
            rec = np.divide(tp, support, out=np.zeros(K), where=support > 0)
            f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
            present = support > 0
            macro_f1 = float(f1[present].mean()) if present.any() else 0.0
            weighted_f1 = float((f1 * support).sum() / n_eval)
            accuracy = float(tp.sum() / n_eval)
            parse_fail_rate = float(fail_by_gold.sum() / n_eval)
            try:
                from swift.utils import get_logger
                logger = get_logger()
                logger.info(
                    f"[val-metrics] n={n_eval} acc={accuracy*100:.2f}% macro_f1={macro_f1*100:.2f}% "
                    f"weighted_f1={weighted_f1*100:.2f}% parse_fail={parse_fail_rate*100:.2f}% "
                    f"gold_unparsed={n_gold_fail}")
            except Exception:
                pass
            return {"macro_f1": macro_f1, "accuracy": accuracy,
                    "weighted_f1": weighted_f1, "parse_fail_rate": parse_fail_rate}

    return MacroF1Metrics


# ---------------------------------------------------------------------------
# 2) YAML 配置展开（与 ms-swift `swift sft xxx.yaml` 等价）
# ---------------------------------------------------------------------------
def _truthy(v):
    return "true" if v else "false"


def expand_config_argv(argv):
    if not argv:
        return argv
    first = argv[0]
    if not first.endswith((".yaml", ".yml", ".json")):
        return argv
    path = os.path.abspath(first)
    if not os.path.isfile(path):
        raise SystemExit(f"[ERROR] 配置文件不存在: {first}")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f) if first.endswith(".json") else __import__("yaml").safe_load(f)
    cfg = dict(cfg)
    os.environ["SWIFT_CONFIG_FILE"] = path
    env = cfg.pop("ENV", None) or {}
    for k, v in env.items():
        os.environ.setdefault(k, str(v))
    out = []
    for k, v in cfg.items():
        out.append(f"--{k}")
        if isinstance(v, (list, tuple)):
            out += [str(x) for x in v]
        elif isinstance(v, dict):
            out.append(json.dumps(v, ensure_ascii=False))
        elif isinstance(v, bool):
            out.append(_truthy(v))
        elif v is None:
            out.pop()  # 跳过 null 值参数
        else:
            out.append(str(v))
    return out + argv[1:]


def _arg_value(argv, name, default=None):
    for i, a in enumerate(argv):
        if a == f"--{name}" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return default


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def write_run_meta(argv, config_path):
    """训练前写 <output_dir>/run_meta.json（仅 rank 0）。"""
    rank = int(os.environ.get("RANK", "0"))
    if rank != 0:
        return
    output_dir = _arg_value(argv, "output_dir", "output/unknown")
    meta = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "nproc_per_node": os.environ.get("NPROC_PER_NODE", "1"),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "argv": argv,
        "config_path": config_path,
        "model": _arg_value(argv, "model"),
        "dataset": _arg_value(argv, "dataset"),
        "val_dataset": _arg_value(argv, "val_dataset"),
        "seed": _arg_value(argv, "seed"),
        "learning_rate": _arg_value(argv, "learning_rate"),
        "num_train_epochs": _arg_value(argv, "num_train_epochs"),
        "max_length": _arg_value(argv, "max_length"),
        "lora_rank": _arg_value(argv, "lora_rank"),
        "eval_metric": _arg_value(argv, "eval_metric"),
        "metric_for_best_model": _arg_value(argv, "metric_for_best_model"),
    }
    if config_path and os.path.isfile(config_path):
        meta["config_md5"] = _md5(config_path)
        try:
            meta["config_text"] = open(config_path, encoding="utf-8").read()
        except Exception:
            pass
    try:
        import subprocess
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        meta["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT).strip())
    except Exception:
        meta["git_commit"] = "unknown"
        meta["git_dirty"] = None
    for name in ("manifest.json", "split_manifest.json"):
        p = os.path.join(ROOT, "data_v2", name)
        if os.path.isfile(p):
            try:
                d = json.load(open(p, encoding="utf-8"))
                if name == "manifest.json":
                    meta["data_v2_manifest_md5"] = _md5(p)
                    meta["data_v2_created_at"] = d.get("created_at")
                    meta["data_v2_pool_pairs"] = d.get("pool", {}).get("pairs")
                    meta["data_v2_test_md5"] = d.get("outputs", {}).get("test.jsonl", {}).get("md5")
                else:
                    meta["split_seed"] = d.get("seed")
                    meta["split_ratios"] = d.get("ratios_actual")
                    meta["test_lock_md5"] = d.get("test_lock", {}).get("files_md5")
            except Exception:
                pass
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "run_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"[sft_with_metrics] run_meta -> {os.path.join(output_dir, 'run_meta.json')}", flush=True)
    except Exception as e:
        print(f"[WARN] 写 run_meta 失败: {e}", flush=True)


def main():
    raw_argv = sys.argv[1:]
    config_path = raw_argv[0] if raw_argv and raw_argv[0].endswith((".yaml", ".yml", ".json")) else None
    argv = expand_config_argv(raw_argv)
    sys.argv = [sys.argv[0]] + argv

    # 训练前写元信息（在 sft_main 解析前，简单解析 output_dir）
    write_run_meta(argv, os.path.abspath(config_path) if config_path else None)

    # 兼容 ms-swift CLI 的单卡/多卡初始化
    try:
        from swift.cli.utils import try_use_single_device_mode
        try_use_single_device_mode()
    except Exception:
        pass
    try:
        from swift.ray_utils import try_init_ray
        try_init_ray()
    except Exception:
        pass

    # 注册自定义指标
    from swift.metrics.mapping import eval_metrics_map
    eval_metrics_map["macro_f1"] = _make_metric_class()
    print(f"[sft_with_metrics] registered eval_metric 'macro_f1' "
          f"(available: {sorted(eval_metrics_map.keys())})", flush=True)

    from swift.pipelines import sft_main
    sft_main()


if __name__ == "__main__":
    main()
