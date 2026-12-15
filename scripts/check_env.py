#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3.8-27B-FP8 微调环境自检脚本。

用法 (任意机器):
    python scripts/check_env.py

检查项: Python 版本 / PyTorch+CUDA / GPU / 核心依赖版本 / 可选依赖 / 模型目录
退出码: 0 = 核心检查全部通过, 1 = 存在失败项
"""
import importlib.util
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version as pkg_version

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    tag = "PASS" if ok else "FAIL"
    line = f"[{tag}] {name}"
    if detail:
        line += f"  -> {detail}"
    print(line)


def ver_tuple(v):
    parts = []
    for part in str(v).split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def check_pkg(dist_name, import_name, min_ver=None, optional=False):
    installed = importlib.util.find_spec(import_name) is not None
    ver = None
    try:
        ver = pkg_version(dist_name)
    except PackageNotFoundError:
        pass
    except Exception:
        pass

    if not installed:
        tag = "WARN" if optional else "FAIL"
        print(f"[{tag}] {dist_name}" + (" (可选)" if optional else "  -> 未安装"))
        if not optional:
            RESULTS.append(False)
        return
    if min_ver is not None and ver is not None:
        ok = ver_tuple(ver) >= ver_tuple(min_ver)
        check(f"{dist_name} >= {min_ver}", ok, f"当前 v{ver}")
    else:
        check(f"{dist_name}", True, f"v{ver}" if ver else "已安装")


print("=" * 62)
print("Qwen3.8-27B-FP8 微调环境自检")
print("=" * 62)

# 1. Python 版本 (flash-linear-attention 硬性要求 3.12)
v = sys.version_info
check("Python 3.12", (v.major, v.minor) == (3, 12), f"当前 {v.major}.{v.minor}.{v.micro}")

# 2. PyTorch / CUDA / GPU
try:
    import torch
    cuda_ok = torch.cuda.is_available()
    check("PyTorch (>=2.6 建议)", ver_tuple(torch.__version__) >= (2, 6, 0),
          f"{torch.__version__}, CUDA 可用: {cuda_ok}")
    if cuda_ok:
        n = torch.cuda.device_count()
        p0 = torch.cuda.get_device_properties(0)
        check("GPU", n > 0, f"{n} 卡, 首卡 {p0.name}, {p0.total_memory / 1024 ** 3:.0f} GB")
        cap = torch.cuda.get_device_capability(0)
        print(f"       首卡计算能力 SM {cap[0]}.{cap[1]} (A100=8.0, H100/H800=9.0)")
    else:
        print("[WARN] CUDA 不可用: 登录节点无卡属正常, 到计算节点再验证")
except Exception as e:
    check("PyTorch", False, f"导入失败: {e}")

# 3. 核心依赖 (训练必需)
check_pkg("transformers", "transformers", min_ver="5.9")
check_pkg("ms-swift", "swift", min_ver="4.3.1")
check_pkg("flash-linear-attention", "fla", min_ver="0.4.2")
check_pkg("qwen-vl-utils", "qwen_vl_utils", min_ver="0.0.14")
check_pkg("compressed-tensors", "compressed_tensors")
check_pkg("deepspeed", "deepspeed", min_ver="0.16")
check_pkg("peft", "peft")
check_pkg("datasets", "datasets")
check_pkg("liger-kernel", "liger_kernel")

# 4. 可选依赖
check_pkg("flash-attn", "flash_attn", optional=True)
print("       (未装则训练用 sdpa 注意力, 功能不受影响)")
check_pkg("causal-conv1d", "causal_conv1d", optional=True)
print("       (未装则卷积层用 PyTorch 原生实现, 稍慢)")

# 5. 模型目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = os.environ.get("MODEL_DIR", os.path.join(ROOT, "Qwen3.8-27B-FP8"))
cfg_path = os.path.join(model_dir, "config.json")
if os.path.isfile(cfg_path):
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        q = cfg.get("quantization_config", {}) or {}
        quant = q.get("quant_method") or q.get("fmt") or "未知(请查看config.json)"
        print(f"[PASS] 模型目录: {os.path.abspath(model_dir)}")
        print(f"       model_type={cfg.get('model_type')}, 量化格式={quant}")
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        single = os.path.join(model_dir, "model.safetensors")
        if os.path.isfile(idx) or os.path.isfile(single):
            print("[PASS] 权重文件已就位")
        else:
            print("[WARN] 未发现 safetensors 权重, 模型可能未下载/上传完整")
    except Exception as e:
        print(f"[WARN] config.json 解析失败: {e}")
elif os.path.isdir(model_dir):
    print(f"[WARN] {model_dir} 存在但缺少 config.json")
else:
    print(f"[WARN] 模型目录不存在: {model_dir}")
    print("       上传模型后可重跑本脚本验证, 或执行 bash env/download_model.sh")

# 汇总
fails = RESULTS.count(False)
print("=" * 62)
if fails:
    print(f"结果: {len(RESULTS) - fails}/{len(RESULTS)} 项核心检查通过, {fails} 项失败")
    sys.exit(1)
print(f"结果: 全部 {len(RESULTS)} 项核心检查通过, 环境就绪!")
