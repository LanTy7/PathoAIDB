# 新集群部署、训练与评估指南（PathoAIDB 优化版）

> 适用项目：病原体—疾病关系十分类（Qwen3.8-27B-FP8 + LoRA，ms-swift）
> 适用集群：`public_cluster_rocky_8`（Rocky Linux 8.10，Slurm 22.05.8）
> 已验证环境：Python 3.12.16 / torch 2.6.0+cu124 / ms-swift 4.5.2 / transformers 5.16.1 / fla 0.5.2 / liger-kernel 0.8.2 / deepspeed 0.19.6
> 环境部署记录与补丁：见 [ENV_DEPLOY_NOTES.md](ENV_DEPLOY_NOTES.md)；原版搬迁记录：见 [MIGRATION_FROM_ORIGINAL.md](MIGRATION_FROM_ORIGINAL.md)

---

## v2 主流程速查（2026-12-22 新增，推荐）

> 背景与决策见 [OPTIMIZATION_CHANGES.md](OPTIMIZATION_CHANGES.md)，实验记录见 [EXPERIMENTS_V2.md](EXPERIMENTS_V2.md)。
> 本文档下文 §2–§8 的部署/环境/推理/人工审核仍适用；**训练与评测的默认入口已切换为 v2**（旧 `train_lora*.sh`/`eval_slurm.sh`/`gold_test` 保留为 legacy 对照）。

| 项目 | v2 主流程 | legacy（仅历史对照） |
|---|---|---|
| 数据集 | `data_v2/`（29,097 对纯摘要；train/val/test = 20,239/2,819/6,039；全局 PMID 重切 70/10/20，test 锁） | `data/`（含标题+`[E1]/[E2]`、gold_test 与 ten_class 重叠） |
| 训练 | `sbatch train/train_v2_slurm.sh`（YAML：`configs/*.yaml`；val Macro-F1 早停/选模；seed=42；left 截断） | `sbatch train/train_lora_slurm.sh`（无早停/无 seed，按 eval_loss 选模） |
| 评测 | `sbatch eval/eval_v2_slurm.sh`（自动选 best ckpt；`BASE_ONLY=1` 基座；Scorecard：Macro-F1/Acc + CI + McNemar + 分层 + 混淆） | `sbatch eval/eval_slurm.sh`（gold_test，仅硬标签） |
| 门禁 | `python scripts/check_gates.py`（16 项） | — |
| 重建数据 | `python scripts/build_data_v2.py`；`python scripts/build_train_variants.py` | `scripts/build_gold_split.py` 等 |

```bash
python scripts/check_gates.py
sbatch train/train_v2_slurm.sh                                    # configs/v2_baseline.yaml（2×A800）
sbatch eval/eval_v2_slurm.sh                                      # output/v2_baseline（v2 test）
BASE_ONLY=1 OUTROOT=output/v2_baseline sbatch eval/eval_v2_slurm.sh   # 基座 zero-shot
```

下文 §3–§5 中与旧数据/旧脚本相关的命令请以本节 v2 入口为准；环境部署（§2）、生产推理（§6）与人工审核（§7）不变。

---

## 0. 集群与目录概览

| 项目 | 值 |
|---|---|
| 登录节点 | `workstation`（无 GPU；**可联网**，所有下载/安装在登录节点完成）|
| 训练分区（2 卡） | **`a800-2`** = gpu6（2×A800 80GB PCIe，64 核）——与旧集群 2×A800 完全等价 |
| 训练分区（8 卡/共享） | **`a800-8`** = gpu1/3/4（每节点 8×A800 80GB，112 核）|
| 评估/推理分区 | `a800-8`（申请 1 卡，可与训练并行）；`a100-8` 为 **A100 40GB**，装不下 27B 训练，不要用于训练 |
| 计算节点网络 | **无外网**（训练/评估不需要外网；依赖必须先装好）|
| 作业时限 | 单作业最长 7 天；QoS `normal`；`gpas` 分区对 mayue 不可用 |
| 内存调度 | `RealMemory=1` → 内存不参与调度，需自行估算避免节点 OOM |
| conda 环境 | `~/run/qwen_conda/envs/qwen`（Python 3.12）；`/opt/app/anaconda3` 只读且为 3.8，不用 |
| 工作目录 | 项目根 `PathoAIDB_Optimized_Version/`；权重 `./Qwen3.8-27B-FP8/`；输出 `./output/`；v2 数据 `./data_v2/`；训练配置 `./configs/` |

> 所有 Slurm 脚本都假设 **在项目根目录执行 `sbatch`**（脚本内部 `cd "$SLURM_SUBMIT_DIR"`，使用 `./data/...`、`./Qwen3.8-27B-FP8` 等相对路径）。

---

## 1. 集群前置检查

```bash
sinfo -o "%P %t %G %D" | grep -E "a800|a100"    # 分区与卡型
srun --partition=a800-8 --gres=gpu:a800:1 --cpus-per-task=4 --time=00:05:00 bash -c 'hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv'
df -h ~                                          # /home 池约 736T 可用
ldd --version | head -1                          # glibc 2.28 >= 2.17
```

---

## 2. 环境部署

### 2.1 一键部署（推荐，登录节点执行）

```bash
cd ~/PathoAIDB_Optimized_Version
bash env/setup.sh
```

`env/setup.sh` 会：装 Miniconda 到 `~/run/qwen_conda` → 建 `qwen` 环境（Python 3.12）→ 装 torch 2.6.0+cu124（PyPI 版即 cu124）→ 装 `env/requirements.txt` → 应用 `env/patches/` 两个兼容补丁 → 运行 `scripts/check_env.py`。

### 2.2 手动步骤（等价）

```bash
# 1) Miniconda（清华镜像，md5 42b741595863f36e0fc215856758d0a6）
curl -fL -o Miniconda3-py312_24.7.1-0-Linux-x86_64.sh \
  https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-py312_24.7.1-0-Linux-x86_64.sh
bash Miniconda3-py312_24.7.1-0-Linux-x86_64.sh -b -p ~/run/qwen_conda
source ~/run/qwen_conda/etc/profile.d/conda.sh && conda create -n qwen python=3.12 -y && conda activate qwen
# 2) PyTorch（不要走 download.pytorch.org：实测 ~1MB/s；PyPI 的 2.6.0 就是 cu124 构建）
pip install torch==2.6.0 torchvision==0.21.0
# 3) 其余依赖
pip install -r env/requirements.txt
# 4) 兼容补丁（幂等）
SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
python env/patches/fix_deepspeed_torch26_schema.py "$SITE"
python env/patches/fix_transformers_fp8_tp_plan.py "$SITE"
# 5) 自检
python scripts/check_env.py
```

### 2.3 两个兼容补丁（缺一不可，重建环境时需重打）

1. **deepspeed 0.19.6 × torch 2.6.0**：`compile/custom_ops/tp_collectives.py` 用 `list[int]` 注解注册 custom op，torch 2.6 只认 `typing.List[int]` → 改为 `List[int]`（语义不变；该模块仅 deepcompile/autotp 用，本项目纯 DDP 不经过）。
2. **transformers 5.16.1 fine-grained FP8 TP-plan bug**：`quantizer_finegrained_fp8.py` 中 `_impl_tp_layer_overrides.get(impl)` 在非 MoE 时返回 None → 与上游 5.17 修复一致改为 `.get(impl, {})`。**不修则权重无法加载**。

> 两个补丁脚本均幂等，重复执行会打印 `[SKIP]`；原文件备份 `.bak_*` 保留在有问题的 site-packages 中。

### 2.4 验证

```bash
python scripts/check_env.py                          # 登录节点：11/11 核心项 PASS（CUDA 不可用属正常）
# 计算节点（必须）：
srun --partition=a800-8 --gres=gpu:a800:1 --cpus-per-task=4 --time=00:15:00 \
  bash -c 'cd '"$PWD"'; export PATH=$HOME/run/qwen_conda/envs/qwen/bin:$PATH
           python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```
预期：`True NVIDIA A800 80GB PCIe`。
> 登录节点上 `import fla` / `import deepspeed` 会因无 GPU 报 `0 active drivers`，属正常；计算节点上全部 import OK。

---

## 3. 基座权重

权重已落位：`./Qwen3.8-27B-FP8/`（82 文件 / 66 safetensors / 28.77 GiB；CRC32 已通过）。校验：

```bash
python scripts/verify_model.py      # 期望 CRC32_ALL_OK
```

若需重新下载（登录节点，建议直连不走代理）：

```bash
env -u http_proxy -u https_proxy -u all_proxy python env/download_model_local.py   # 直连 resolve URL、断点续传；约 17-20 分钟
# 或: env -u http_proxy -u https_proxy -u all_proxy bash env/download_model.sh
```

---

## 4. 目录布局

```
PathoAIDB_Optimized_Version/
├── Agents.md / README.md / .gitignore / .gitattributes
├── env/                          # 环境部署与模型准备
│   ├── setup.sh / requirements.txt / environment.yml
│   ├── download_model.sh / download_model_local.py
│   └── patches/                  # deepspeed / transformers FP8 兼容补丁
├── train/                        # train_lora.sh + 4 个训练 Slurm 脚本
├── eval/                         # eval_slurm.sh + infer_gold_base_slurm.sh + infer_human_eval_slurm.sh
├── infer/                        # infer_0921_slurm.sh + infer_test.sh + merge_lora.sh
├── scripts/                      # 数据处理/指标/解析/校验脚本
├── docs/ reports/                # 文档与历史报告
├── data/                         # 数据 (.gitignore；23 文件约 277MB)
├── Qwen3.8-27B-FP8/              # 基座权重 (.gitignore)
├── output/                       # 训练产物 output/<任务>/v0-<时间戳>/checkpoint-* (.gitignore)
└── logs/                         # Slurm 日志 (.gitignore)
```

---

## 5. 训练方案（从零重训流程）

> ⚠️ 旧集群 checkpoint（`checkpoint-1200` / `checkpoint-737`）**不再使用**，全部重训。
> 旧集群已验证的超参与数据组合保留；下表中「重训起点」均为新流程自动选取。

### 5.1 脚本与顺序

| 步骤 | 脚本 | 数据 | 重训起点 | 输出目录 | 预计（2×A800）|
|---|---|---|---|---|---|
| ① 基线 | `train/train_lora_slurm.sh` | `data/train.jsonl`(20,718)，2 epoch | 基座（无 adapters）| `output/Qwen3.8-27B-lora` | ~6–7h（1,288 步）|
| ② mix | `train/train_lora_mix_slurm.sh` | `data/finetune_mix_train.jsonl`(23,712)，1 epoch | 自动选①最优 ckpt | `output/Qwen3.8-27B-lora-mix` | ~4h（737 步）|
| ③-A mix2 | `train/train_lora_mix2_slurm.sh` | `data/finetune_mix2_train.jsonl`(22,716)，1 epoch | 自动选②最优 ckpt | `output/Qwen3.8-27B-lora-mix2` | ~4h |
| ③-B mix3 | `train/train_lora_mix3_slurm.sh` | `data/finetune_mix3_train.jsonl`(22,516)，1 epoch | 自动选②最优 ckpt | `output/Qwen3.8-27B-lora-mix3` | ~4h |

- 「自动选最优 ckpt」由 `scripts/pick_best_ckpt.sh` 完成（按 `trainer_state.json` 中 `eval_loss` 最低且磁盘存在的 checkpoint）；也可用 `ADAPTERS=...` / `START_ROOT=...` 覆盖。
- mix2 与 mix3 是同一代的两个分支（都从 mix 出发）：mix2 = 1101 数据×6；mix3 = 益生菌×1、其余×6（修复益生菌过拟合）。
- 基线训练入口 `train/train_lora.sh` 默认 `VAL_DATA=./data/dev.jsonl`、`OUTPUT_DIR=./output/Qwen3.8-27B-lora`；所有超参可用环境变量覆盖。

### 5.2 关键超参（沿用已验证配方）

- LoRA：`rank=8`、`alpha=32`、`target_modules=all-linear`；`bf16`、`attn_impl=sdpa`、`gradient_checkpointing=true`、`use_liger_kernel=true`、`add_non_thinking_prefix=true`、`loss_scale=ignore_empty_think`。
- 全局 batch = 2×1×16 = 32；`lr_scheduler_type=cosine`、`warmup_ratio=0.05`。
- 基线：`LR=1e-4`、`epochs=2`；续训：`LR=5e-5`、`epochs=1`；`max_length=1024`（80GB 卡临界，OOM 降 768/512）；`save_steps/eval_steps=400`（基线）/`200`（mix 系列）；`save_total_limit=3`。
- 显存硬约束：FP8 反量化后每卡约 54.8GB 权重；**纯 DDP 即可，不要开 ZeRO-3**（A800+FP8 下 ZeRO-3 不参与分片）；OOM 根因是 `fla` 的 `chunk_gated_delta_rule_bwd`，加卡不解决单卡 OOM。

### 5.3 提交与监控

```bash
sbatch train/train_lora_slurm.sh
squeue -u $USER
tail -f logs/qwen38_sft_*.log               # 关注 eval_loss / best checkpoint
# 断点续训（可选）：在 swift sft 命令后加 --resume_from_checkpoint <ckpt 路径>
```

### 5.4 已踩过的坑（务必遵守）

1. 小数据纯续训会灾难性遗忘（998 条纯续训 → 85.03%）；必须混合全量旧数据。
2. 少数类过采样按类设置倍率（益生菌 ×6 会掉召回）。
3. 不要用简称训练/测试（去简称 +2.97pp）。
4. 提示词/标签表逐字一致。
5. 评估以 `gold_test` 为准；旧 `test.jsonl` 同源偏高。
6. 推理必须用原始 `index` 对齐回写（见 §7）。

---

## 6. 评估方案

```bash
# 默认：gold_test + 自动选 output/Qwen3.8-27B-lora-mix 最优 ckpt
sbatch eval/eval_slurm.sh

# 指定 checkpoint / 测试集 / 输出
ADAPTER_DIR=./output/Qwen3.8-27B-lora-mix/v0-.../checkpoint-XXX \
  TEST_DATA=./data/test.jsonl RESULT=./output/test_pred.jsonl sbatch eval/eval_slurm.sh

# 评估基线（从 output/Qwen3.8-27B-lora 自动选最优 ckpt）
OUTROOT=./output/Qwen3.8-27B-lora sbatch eval/eval_slurm.sh

# 未训练基座（无 adapter）对照
sbatch eval/infer_gold_base_slurm.sh
```

- `eval/eval_slurm.sh` 内部：`swift infer`（temperature 0、max_new_tokens 64、thinking off）→ `scripts/calc_acc.py`（准确率/类召回/混淆/`*_detail.jsonl`）。
- 完整指标：`python scripts/calc_full_metrics.py base:output/..._detail.jsonl mix:output/..._detail.jsonl`。
- 数据集口径：`gold_test.jsonl`（3,680，PMID 70/10/20 切分防泄漏，**主指标**）、`test.jsonl`（2,569，同源偏高）、`test_fixed.jsonl`（460 处人工修正）。
- 旧集群参考基线（重训后须重新建立）：基线 90.76% / mix 91.58%（macro-F1 83.18）在 gold_test 上；基线旧 test 93.11%。
- **重训验收**：① `eval/eval_slurm.sh` 在 gold_test 上给出基线/ mix 的准确率与 macro-F1；② 若迁移环境无误，基线应与 90.76% 同量级（随机波动 ±1pp 内）。

---

## 7. 生产推理与人工审核

```bash
# 1) 05 原始抽取 CSV → 推理 JSONL + pairs 映射（笛卡尔积；支持分片）
python scripts/convert_cartesian_infer.py --csv <05_result.csv> --out data/infer_0921 \
  --shard-id 0 --shard-total 10
# 2) 分片批量分类（单卡；单卡约 2000 token/s、500 token/对；01-05 号文件建议 8-16 片）
FILE_ID=02 SHARD_ID=0 SHARD_TOTAL=10 sbatch infer/infer_0921_slurm.sh
# 3) 结果回写（必须用同源 _pairs.csv 的原始 index 对齐）
python scripts/parse_infer_result.py --pred output/infer_0921_02_shard0of10_pred.jsonl \
  --pairs data/infer_0921_02_shard0of10_pairs.csv --out output/infer_0921_02_shard0of10_result.csv

# 人工审核集（100 条）
sbatch eval/infer_human_eval_slurm.sh        # → output/human_eval_pred.jsonl
python scripts/make_review_csv.py        # → output/人工审核_模型预测_100条.csv
```

> 说明：历史生产批次输入 `data/infer_0921_*.jsonl` 与证据句抽取线（`evidence_06_*.jsonl`、`infer_evidence_*.sh`、`build_evidence_input.py`、`merge_evidence.py`、`integrate_evidence.py`）**未随本仓库提供**（属于独立推理产品线/大文件），需要时从原版 `/home/mayue/PathoAIDB` 复制。
> 吞吐参考：单卡 A800 约 2000 token/s；06 号 44 万对约 25–30h；02 号 169 万对约 95–110h。新集群单作业上限 7 天，超过 72h 的分片任务可放宽时限。

---

## 8. 验收清单

```bash
python scripts/check_env.py                       # 1. 环境自检（11/11 PASS）
python scripts/verify_model.py                    # 2. 权重 CRC32_ALL_OK
# 3. GPU 节点 import + CUDA（见 §2.4）
# 4. 权重推理冒烟（2 条）
srun --partition=a800-8 --gres=gpu:a800:1 --cpus-per-task=4 --time=00:10:00 \
  bash -c 'export PATH=$HOME/run/qwen_conda/envs/qwen/bin:$PATH
           swift infer --model ./Qwen3.8-27B-FP8 --load_data_args false \
             --val_dataset <2条jsonl> --stream false --enable_thinking false \
             --max_new_tokens 64 --temperature 0 --result_path output/smoke_pred.jsonl'
wc -l data/gold_test.jsonl data/test.jsonl        # 5. 数据 3680 / 2569
sbatch train/train_lora_slurm.sh                        # 6. 基线训练
OUTROOT=./output/Qwen3.8-27B-lora sbatch eval/eval_slurm.sh   # 7. 基线评估
```

---

## 9. 常见问题

| 现象 | 处理 |
|---|---|
| 登录节点 `import fla/deepspeed` 报 `0 active drivers` | 正常（无 GPU），到计算节点验证 |
| `import deepspeed` 报 `Parameter partition_sizes has unsupported type list[int]` | 未打 deepspeed 补丁 → 运行 `python env/patches/fix_deepspeed_torch26_schema.py` |
| 加载权重报 `AttributeError: 'NoneType' object has no attribute 'get'` | 未打 transformers 补丁 → 运行 `python env/patches/fix_transformers_fp8_tp_plan.py` |
| 训练 OOM 在 `chunk_gated_delta_rule_bwd` | 降 `MAX_LENGTH`（1024→768→512）；不要加卡 |
| `swift: command not found` | `source ~/run/qwen_conda/etc/profile.d/conda.sh && conda activate qwen` |
| `swift --version` 报 KeyError | ms-swift 4.5.2 CLI 自身 bug；用 `swift sft --help` 验证入口即可 |
| Slurm 找不到分区 | `sinfo` 查实际分区；本项目默认 `a800-2`（2 卡训练）/`a800-8`（单卡评估/推理） |
| 计算节点 pip 装不了包 | 计算节点无外网，所有安装必须在登录节点做 |
| 推理结果乱码/解析失败 | 确认 `--max_new_tokens 64 --temperature 0 --enable_thinking false`；用 `calc_acc.py`/`parse_infer_result.py` 的标准标签表 |
| 首次推理很慢（~1 分钟） | Triton/fla 内核 JIT 编译，正常；批量推理前可先 warm-up |
| Triton 提示版本低于建议 | 版本矩阵锁定 triton 3.2.0，仅告警无害 |
| 需要 flash-attn 加速 | 默认 sdpa 即可；如需安装需 nvcc（`/opt/app/cuda/13.2/bin`），注意与 torch cu124 的 ABI 风险 |
| 需要 DeepSpeed | 本项目纯 DDP，不启用；若强行 zero*_offload 需 nvcc 且未验证 |

---

## 10. 旧集群 → 新集群差异对照

| 旧集群 | 新集群（本仓库已适配） |
|---|---|
| `hp_a800`（2×A800 80GB） | `a800-2`（gpu6，2×A800 80GB）；或用 `a800-8` 申请 2 卡 |
| `gpu_h200`（141GB）/ `gpu_h100`（80GB） | 无 H200/H100；统一 A800 80GB，mix3 用 `max_length=1024`（OOM 则 512）|
| `hp_a800` 单卡评估 | `a800-8` 单卡（可与训练并行） |
| A100 152 卡分区 | 本集群 `a100-8` 为 **A100 40GB**，不能训 27B；仅训练用 A800 |
| 环境 `~/run/qwen_conda/envs/qwen` | 同路径复用（`env/setup.sh` 会装到该位置）|
| 作业时限 72h | 最长 7 天（脚本 time 已按任务设置 2–72h）|
| 旧 checkpoint-1200 / 737 | 不用；从零重训（脚本自动选新最优 ckpt）|
| 旧 Windows 数据路径 `d:/Object/BigModel/data` | 仓库内 `./data`（相对脚本目录），原始 silver 数据在 `/home/mayue/PathoAIDB_silver-standard_data` |
| 旧 `eval_1008_slurm.sh` | 改名 `eval/eval_slurm.sh`（默认 gold_test + 自动选 ckpt）|

---

## 11. 一句话流程

`bash env/setup.sh`（环境 + 补丁）→ `python scripts/verify_model.py`（权重）→ `sbatch train/train_lora_slurm.sh`（基线）→ `sbatch train/train_lora_mix_slurm.sh`（mix）→ `sbatch eval/eval_slurm.sh`（gold_test 评估）→ 视效果决定 mix2/mix3 或新数据实验。
