# PathoAIDB 新集群环境部署记录（Env Deploy Notes）

> 部署时间：2026-12-14 16:33 – 17:28（Asia/Shanghai）
> 部署位置：`public_cluster_rocky_8` 登录节点 `workstation`（LXC）
> 部署人：接手的 AI Agent（按原版 `docs/DEPLOY_AND_INFER.md` 要求执行）
> 2026-12-15 更新：权重已落位到优化版仓库 `PathoAIDB_Optimized_Version/Qwen3.8-27B-FP8`；两个兼容补丁脚本已收入仓库 `env/patches/`；原版目录已由用户改回 `/home/mayue/PathoAIDB`；目录已整理为 `train/ eval/ infer/ env/`（见 `docs/MIGRATION_FROM_ORIGINAL.md` §6）。
> 本记录与安装日志均位于 `/home/mayue/run/env_setup/`，不污染两个项目目录。

---

## 1. 结果概览

| 项目 | 结果 |
|---|---|
| Miniconda | 24.7.1（Python 3.12.4 base），装在 `/home/mayue/run/qwen_conda` |
| 训练环境 | conda env **`qwen`**，Python **3.12.16**，路径 `/home/mayue/run/qwen_conda/envs/qwen` |
| PyTorch | **2.6.0+cu124**（torchvision 0.21.0+cu124，triton 3.2.0） |
| 训练框架 | **ms-swift 4.5.2** / transformers 5.16.1 / tokenizers 0.23.1 / accelerate 1.14.0 / peft 0.19.1 / trl 0.29.1 / datasets 4.8.4 |
| 关键内核 | flash-linear-attention 0.5.2 / fla-core 0.5.2 / liger-kernel 0.8.2 / deepspeed 0.19.6 / compressed-tensors 0.15.0.1 |
| 依赖完整性 | `pip check` → No broken requirements found |
| 项目自检 | `python scripts/check_env.py` → **11/11 核心项 PASS**（模型目录缺失为预期 WARN） |
| GPU 节点验证 | `srun` 到 gpu6（2×A800 80GB）：cuda_available=True、sm_80、bf16 OK、全部 import OK（FAIL_COUNT 0） |
| **基座权重** | ✅ 已下载 **82 文件 / 28.77 GiB**，CRC32_ALL_OK（74 校验通过 + 3 个上游 CRC 过期文件按脚本放行）；2026-12-15 已落位至 `PathoAIDB_Optimized_Version/Qwen3.8-27B-FP8` |
| **端到端冒烟** | ✅ 1×A800 实际加载 FP8 权重并推理 2 条样本成功，输出为标准 10 类标签（栈：transformers + compressed-tensors FP8） |
| 磁盘占用 | conda 环境 **7.8G**（`~/run/qwen_conda`）；权重 **29G**（优化版仓库内）；pip 缓存 **3.3G**（可 `pip cache purge` 释放） |

**路径兼容性**：环境路径 `$HOME/run/qwen_conda/envs/qwen/bin/python` 与旧集群 Slurm 脚本里硬编码的查找路径完全一致，**19 个脚本的 Python 定位逻辑无需修改**。

---

## 2. 快速使用

```bash
# 方式一：直接执行
/home/mayue/run/qwen_conda/envs/qwen/bin/python -V

# 方式二：激活（推荐）
source /home/mayue/run/qwen_conda/etc/profile.d/conda.sh
conda activate qwen

# 或使用便捷脚本
source /home/mayue/run/env_setup/activate_qwen.sh
```

> 注意：登录节点**无 GPU**，`import fla` / `import deepspeed` 在登录节点会报无驱动错误（属正常现象），到计算节点即正常。

---

## 3. 已执行步骤与验证

| Step | 内容 | 结果 | 日志 |
|---|---|---|---|
| 0 | 前置检查（系统/磁盘/网络/GPU 分区） | ✅ Rocky 8.10、glibc 2.28、/home 可用 736T、a800-2/a800-8 可用、直连 PyPI 正常 | `logs/step0_precheck.log` |
| 1 | 下载并安装 Miniconda（清华镜像，md5 校验 `42b74159…`） | ✅ conda 24.7.1 / Python 3.12.4 | `logs/step1_miniconda.log` |
| 2 | `conda create -n qwen python=3.12` | ✅ Python 3.12.16 | `logs/step2_conda_env.log` |
| 3 | `pip install torch==2.6.0 torchvision==0.21.0`（PyPI 即 cu124 构建） | ✅ 2.6.0+cu124 / 0.21.0+cu124 | `logs/step3_torch.log`, `logs/step3_verify.log` |
| 4 | `pip install -r env/requirements.txt` | ✅ 全部成功（ms-swift/fla/deepspeed 等版本与锁定一致） | `logs/step4_requirements.log` |
| 5 | 冒烟自检（import + pip check + check_env.py） | ✅ 11/11 PASS；登录节点 fla/deepspeed 因无 GPU 报错属正常 | `logs/step5_smoke.log` |
| 6 | 下载基座权重 Qwen3.8-27B-FP8（82 文件）→ 中转目录（后落位到优化版） | ✅ 28.77 GiB，约 17 分钟（平均 29.5 MB/s） | `~/run/env_setup/logs/step6_weights.log` |
| 7 | 权重 CRC32 校验（`verify_model.py`） | ✅ CRC32_ALL_OK（74 通过 + 3 个上游 CRC 过期放行） | `logs/step7_verify.log` |
| 7b | 端到端冒烟：1×A800 加载 FP8 权重 + 2 条推理 | ✅ 成功（首次含 Triton JIT 编译约 67s/2 条，属正常） | `logs/step7b_smoke_infer_after_patch.log` |
| 8 | GPU 节点验证（`srun --partition=a800-2 --gres=gpu:a800:1`） | ✅ gpu6 / A800 80GB / sm_80 / bf16 matmul OK / 全部 import OK | `logs/step8_gpu_verify_after_patch.log` |

---

## 4. 兼容性补丁（重要，重建环境时需重新应用）

**问题**：deepspeed 0.19.6 的 `deepspeed/compile/custom_ops/tp_collectives.py` 使用内置泛型 `list[int]` 注解
`torch.library.custom_op` 的参数；torch 2.6 的 `infer_schema` 只支持 `typing.List[int]`（映射 `SymInt[]`），
导致 `import deepspeed` 抛 `ValueError: Parameter partition_sizes has unsupported type list[int]`。

**修复**：`list[int]` → `typing.List[int]`（语义完全一致），脚本幂等：
```bash
/home/mayue/run/qwen_conda/envs/qwen/bin/python \
  /home/mayue/run/env_setup/patches/fix_deepspeed_torch26_schema.py
```
- 补丁脚本：`/home/mayue/run/env_setup/patches/fix_deepspeed_torch26_schema.py`
- 原文件备份：`.../deepspeed/compile/custom_ops/tp_collectives.py.bak_torch26compat`
- 影响面：仅 deepspeed 的 deepcompile/autotp 特性；**本项目纯 DDP 训练不经过该路径**，风险为零。

**补丁 2：transformers 5.16.1 fine-grained FP8 量化器 TP-plan bug（阻塞权重加载，已修复）**

- 现象：`swift infer` 加载 Qwen3.8-27B-FP8 时报
  `AttributeError: 'NoneType' object has no attribute 'get'`（`quantizer_finegrained_fp8.py update_tp_plan`）。
- 根因：transformers 5.16.1 中 `layer_overrides = FP8Experts._impl_tp_layer_overrides.get(impl)`，
  当 `impl=None`（未启用 expert parallel）时返回 `None`，随后 `.get()` 崩溃；官方已在 **5.17.0 修复**为 `.get(impl, {})`。
- 约束：ms-swift 4.5.2 要求 `transformers<5.17.0`，不能直接升级 → 采用与上游 5.17 完全一致的补丁。
- 应用：`env/patches/fix_transformers_fp8_tp_plan.py`（幂等；`~/run/env_setup/patches/` 为部署时的原副本）
- 备份：`.../transformers/quantizers/quantizer_finegrained_fp8.py.bak_fp8tp`
- 验证：打补丁后 1×A800 成功加载权重并完成 2 条推理（见 Step 7b 日志）。

---

## 5. 已知告警与注意事项（均非阻塞）

1. **`swift --version` 报 KeyError**：ms-swift 4.5.2 CLI 自身 bug（把 `--version` 当子命令查表）；`swift sft --help`、`swift infer --help` 均正常，不影响训练/推理。
2. **Triton 版本告警**：fla/deepspeed 提示 `Triton 3.2.0 is below recommended 3.3.0`；这是项目锁定矩阵（torch 2.6.0 自带 triton 3.2.0）的固有提示，仅警告。
3. **DeepSpeed Triton autotune 缓存位于 NFS**：如后续真的使用 DeepSpeed，建议训练脚本里加
   `export TRITON_CACHE_DIR=/tmp/$USER/triton_cache`，避免退出卡顿。
4. **计算节点无外网**：所有下载/安装必须在登录节点完成；训练作业本身不需要外网。
5. **内存不参与调度**：新集群 `RealMemory=1`，`--mem` 不约束，需自行估算（A800 节点实测空闲内存 ~199GB）。
6. **flash-attn / causal-conv1d 未安装（按用户要求跳过）**：训练脚本默认 `ATTN_IMPL=sdpa`，功能完整、略慢；如后续需要，需 nvcc（`/opt/app/cuda/13.2/bin`）编译，但注意 CUDA 13.2 与 torch cu124 的 ABI 风险。
7. **首次 pip 安装出现过 1 次 PyPI ReadTimeout**，自动重试成功；网络整体可用但偶尔抖动。
8. **`decord` 未安装**（仅视频多模态预处理用，纯文本任务可忽略，`swift` 会打印一条 WARNING）。
9. **首次推理有 Triton JIT 编译开销**：冒烟测试 2 条样本首次耗时 67s（首条样本触发 `fla` 内核编译），批量推理前建议先 warm-up；正式吞吐需用批量数据实测。

---

## 6. 后续待办（按原计划）

1. **权重就位（已完成）**：`Qwen3.8-27B-FP8` 已落位到 `/home/mayue/PathoAIDB_Optimized_Version/Qwen3.8-27B-FP8`（82 文件 / 28.77 GiB，CRC 通过；2026-12-15 在优化版仓库内用相对路径做了 GPU 冒烟推理，通过）。
2. **项目迁移（已完成）**：已精选搬运到 `PathoAIDB_Optimized_Version` 并初始化 Git，详见 `docs/MIGRATION_FROM_ORIGINAL.md`。
3. **脚本新集群适配**：24 个脚本的分区名（`hp_a800` 22 处、`gpu_h200`/`gpu_h100` 各 1 处）→ `a800-2` / `a800-8`；统一输出目录；修 Windows 路径。
4. **基线复现/训练**：待 checkpoint 与权重就绪后，`eval gold_test` 验收 90.76%（基线），再进入 mix3/新数据训练。
