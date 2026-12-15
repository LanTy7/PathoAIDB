#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""deepspeed 0.19.6 + torch 2.6.0 兼容补丁（幂等）。

问题: deepspeed/compile/custom_ops/tp_collectives.py 用内置泛型 `list[int]` 注解
     torch.library.custom_op 参数；torch 2.6 的 infer_schema 只接受 typing.List[int]
     （映射 SymInt[]），故 `import deepspeed` 抛 ValueError。
修复: `list[int]` -> `typing.List[int]`（语义完全一致），并补 typing.List import。
影响面: 仅 deepcompile/autotp 特性；本项目纯 DDP 训练不经过该路径。
"""
import os
import shutil
import sys

SITE = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/mayue/run/qwen_conda/envs/qwen/lib/python3.12/site-packages"
TARGET = os.path.join(SITE, "deepspeed/compile/custom_ops/tp_collectives.py")
BAK = TARGET + ".bak_torch26compat"

src = open(TARGET, encoding="utf-8").read()
if "partition_sizes: list[int]" not in src:
    print("[SKIP] 不需要打补丁（可能已打过）")
    sys.exit(0)

if not os.path.exists(BAK):
    shutil.copy2(TARGET, BAK)
    print("[OK] 已备份原文件 ->", BAK)

new = src.replace("partition_sizes: list[int]", "partition_sizes: List[int]")
if "from typing import List" not in new:
    new = new.replace("import torch\n", "import torch\nfrom typing import List\n", 1)
open(TARGET, "w", encoding="utf-8").write(new)
print("[OK] 已应用补丁: list[int] -> typing.List[int] (2 处)")
print("[INFO] 备份文件:", BAK)
