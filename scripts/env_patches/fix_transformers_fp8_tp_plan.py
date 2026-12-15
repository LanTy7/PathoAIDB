#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""transformers 5.16.1 + Qwen3.8-27B-FP8(fine-grained fp8) 兼容补丁（幂等）。

问题: transformers/quantizers/quantizer_finegrained_fp8.py 的 update_tp_plan():
        layer_overrides = FP8Experts._impl_tp_layer_overrides.get(impl)
      当 config._experts_implementation 为 None（非 MoE/未启用 EP）时返回 None，
      随后 `layer_overrides.get(...)` 抛 AttributeError，导致模型加载失败。
修复: 与 transformers 5.17.0 上游修复一致 -> `.get(impl, {})`
影响面: 仅 FP8 量化器的 TP/EP plan 重写逻辑；无 EP 时等价于不覆盖，语义不变。
"""
import os, shutil, sys

SITE = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/mayue/run/qwen_conda/envs/qwen/lib/python3.12/site-packages"
TARGET = os.path.join(SITE, "transformers/quantizers/quantizer_finegrained_fp8.py")
BAK = TARGET + ".bak_fp8tp"

src = open(TARGET, encoding="utf-8").read()
old = "layer_overrides = FP8Experts._impl_tp_layer_overrides.get(impl)"
new = "layer_overrides = FP8Experts._impl_tp_layer_overrides.get(impl, {})"
if new in src and old not in src:
    print("[SKIP] 已打过补丁")
    sys.exit(0)
if old not in src:
    print("[ERROR] 未找到目标代码行，版本可能不同，请人工检查")
    sys.exit(1)
if not os.path.exists(BAK):
    shutil.copy2(TARGET, BAK)
    print("[OK] 已备份 ->", BAK)
open(TARGET, "w", encoding="utf-8").write(src.replace(old, new))
print("[OK] 已应用补丁: _impl_tp_layer_overrides.get(impl) -> .get(impl, {})")
