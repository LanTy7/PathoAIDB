# 新集群部署与推理方案

> 适用项目：病原体-疾病关系十分类（Qwen3.8-27B-FP8 + LoRA）
> 已验证环境：Python 3.12 / torch 2.6.0 / ms-swift 4.5.2 / transformers 5.16.1
> 锁定依赖见 `requirements.txt`，离线依赖见 `offline_pack/requirements_offline.txt`

---

## 0. 分发清单（百度网盘放什么）

| 包 | 内容 | 体积 | 是否必须上传 |
|---|---|---|---|
| `BigModel_src_<日期>.tar.gz` | 代码、Slurm 脚本、脚本工具、测试/训练数据、文档、PPT | 约 60–80 MB | 必须 |
| `offline_pack/` | 166 个 wheel + Miniconda 安装器 + 离线安装脚本 | 3.8 GB | 集群无外网时必须 |
| `Qwen3.8-27B-FP8/` | 基座权重 82 个文件 | 28.8 GB | 建议集群侧下载（见 §3） |
| `output/` 训练产物 | checkpoint、预测结果 | 视情况 | 不需要 |

上传后在集群执行：

```bash
mkdir -p ~/run/BigModel && tar -xzf BigModel_src_<日期>.tar.gz -C ~/run/BigModel
cd ~/run/BigModel && ls          # 应看到 train_lora*.sh / scripts/ / data/ / requirements.txt
```

---

## 1. 集群前置检查

```bash
sinfo -o "%P %n %t %G %m" | head -30          # 确认分区名、卡型、显存
nvidia-smi                                     # 确认驱动版本 ≥ 550（满足 CUDA 12.4 运行时）
ldd --version | head -1                        # glibc ≥ 2.17
which nvcc; nvcc -V                            # 可选，编译 flash-attn / deepspeed 内核需要
df -h ~                                        # 预留 ≥ 80 GB（权重 29 GB + 输出 + 缓存）
```

分区名必须与脚本 `#SBATCH --partition=` 一致。本方案默认：

| 要求 | 分区 | 用途 |
|---|---|---|
| A800 80GB（原集群） | `hp_a800` | 评估、推理 |
| H200 141GB | `gpu_h200` | 27B 训练首选 |
| H100 80GB | `gpu_h100` | 训练备选（需降 `MAX_LENGTH`） |

---

## 2. 环境部署（三选一）

### A. 集群有外网（推荐）

```bash
cd ~/run/BigModel
bash setup.sh                       # 创建 qwen 环境 + 装 torch 2.6.0/cu124 + 依赖
conda activate qwen
python scripts/check_env.py         # 四项自检：Python / GPU / 依赖 / 模型
```

自定义：`CONDA_ENV_NAME`、`TORCH_INDEX`（驱动新可用 cu126）、`USE_MIRROR=1`、`SKIP_FLASH_ATTN=1`。

### B. 集群无外网（离线包）

```bash
cd ~/run/BigModel/offline_pack
bash install_offline.sh             # 自带 Miniconda + Python 3.12 + 166 wheels
```

### C. 复用集群已有环境

```bash
conda create -n qwen python=3.12 -y && conda activate qwen
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation    # 可选
python scripts/check_env.py
```

> 硬性要求：Python 3.12（`flash-linear-attention` 不支持其他版本）、torch 2.6.0。
> `flash-attn` / `causal-conv1d` 不装也能训练与推理，脚本默认 `ATTN_IMPL=sdpa`。

---

## 3. 基座权重

已下载好的 `Qwen3.8-27B-FP8/`（82 个文件，28.8 GB）可直接上传网盘分发；也可在集群侧拉取：

```bash
# 有外网
bash download_model.sh                     # modelscope 下载
# 或手动
modelscope download --model Qwen/Qwen3.8-27B-FP8 --local_dir ./Qwen3.8-27B-FP8

# 校验（文件数 82，safetensors 完整可加载）
python scripts/verify_model.py --model ./Qwen3.8-27B-FP8
```

权重目录必须与文档同级，脚本默认 `MODEL_DIR=./Qwen3.8-27B-FP8`。

---

## 4. 目录布局

```
BigModel/
├── Qwen3.8-27B-FP8/                 # 基座权重（29 GB）
├── data/
│   ├── train.jsonl                  # 原始训练集
│   ├── finetune_mix3_train.jsonl    # 当前最优训练集（22516 条）
│   ├── dev.jsonl                    # 验证集
│   ├── test.jsonl / gold_test.jsonl # 普通测试集 / 金标准测试集
│   └── infer_0921_*.jsonl           # 生产推理输入（大文件单独传）
├── output/                          # 训练产物 output/<name>/v*/checkpoint-*
├── scripts/                         # 数据处理、解析、指标工具
├── logs/                            # Slurm 日志（脚本自动创建）
└── train_lora*_slurm.sh / infer_*_slurm.sh / eval_1008_slurm.sh
```

---

## 5. 训练方案

### 5.1 脚本选择

| 场景 | 脚本 | 关键差异 |
|---|---|---|
| H200（141 GB） | `train_lora_mix3_slurm.sh` | `--max_length 1024`，2 卡 |
| H100 / A800（80 GB） | `train_lora_mix3_h100_slurm.sh` | `--max_length 512`，2 卡 |
| 从零重训基线 | `train_lora_slurm.sh` | 读 `train.jsonl`，zero3 |

当前最优基线（务必保留，作为继续训练的起点）：

```
output/Qwen3.8-27B-lora-mix/v0-20261012-143722/checkpoint-737
金标准 91.58% / macro-F1 83.18% / 普通测试集 91.7%
```

### 5.2 提交

```bash
sbatch train_lora_mix3_slurm.sh           # H200
sbatch train_lora_mix3_h100_slurm.sh      # H100（两个都排，哪个先 R 就 scancel 另一个）
squeue -u $USER
grep -E "eval_loss|best_model_checkpoint" logs/mix3_*.log | tail
```

### 5.3 训练要点（踩过的坑）

1. **必须混合训练**：只喂新增 998 条 → 金标准从 90.76% 掉到 85.03%（无明确定论类 0 样本导致灾难性遗忘）。正确做法是「原训练集全量 + 新数据过采样」，即 `finetune_mix3_train.jsonl`。
2. **过采样要按类分别设倍率**：益生菌全部 ×6 会让该类 recall 从 83.78% 掉到 79.73%。mix3 的策略是益生菌 ×1、其余新数据 ×6。
3. **OOM 根因在线性注意力反向内核**：报错 `chunk_gated_delta_rule_bwd_kernel` 来自 `fla` 库（Qwen3.8 GatedDeltaNet），不是 liger。显存随序列长度近线性增长，80 GB 卡上 `max_length=1024` 临界。
4. **加卡不解决 80 GB 单卡 OOM**：纯 DDP 每卡仍持完整 54.8 GB 权重；FP8 反量化路径在 A800/H100 上不参与 ZeRO-3 分片。要么换 141 GB 卡，要么降 `max_length`。
5. 调参顺序：`max_length 1024 → 768 → 512` → `per_device_train_batch_size` 保持 1 → `gradient_accumulation_steps` 补回全局 batch。

### 5.4 常用环境变量

```bash
ADAPTERS=./output/.../checkpoint-737   # 继续训练起点
TRAIN_DATA=./data/finetune_mix3_train.jsonl
LR=5e-5  EPOCHS=1  GRAD_ACC=16  MAX_LENGTH=1024
```

---

## 6. 推理方案

### 6.1 测试集评估（验证效果用）

```bash
# 金标准测试集（3680 条，PMID 切分无泄漏，真实泛化指标）
ADAPTER_DIR=./output/.../checkpoint-XXX \
TEST_DATA=./data/gold_test.jsonl \
RESULT=./output/gold_pred_mix3.jsonl \
sbatch eval_1008_slurm.sh

# 普通测试集（2569 条，与训练同源，偏高约 2 pp）
TEST_DATA=./data/test.jsonl sbatch eval_1008_slurm.sh
```

指标：`calc_acc.py` 打印准确率、各类召回、混淆矩阵；`calc_full_metrics.py` 反算 P/R/F1 与 macro/weighted 汇总：

```bash
python scripts/calc_full_metrics.py mix:output/gold_pred_mix3_detail.jsonl
```

验收基线（金标准 3680 条）：

| 版本 | 准确率 | macro-F1 | weighted-F1 |
|---|---|---|---|
| 基座 checkpoint-1200 | 90.76% | 82.45% | 90.72% |
| mix（当前最优） | **91.58%** | **83.18%** | **91.65%** |

### 6.2 生产批量推理（百万级 pair）

```bash
# 单文件（06 号 44 万对，单卡 A800 约 25–30 h）
FILE_ID=06 sbatch infer_0921_slurm.sh

# 大文件必须分片，否则超出 72 h 上限
for i in $(seq 0 9); do FILE_ID=02 SHARD_ID=$i SHARD_TOTAL=10 sbatch infer_0921_slurm.sh; done
```

吞吐参考：约 500 token/pair，单卡 A800 约 2000 token/s。01–05 号单卡需 65–110 h，建议 8–16 片。

### 6.3 证据句抽取（用基座，不加载 LoRA）

```bash
# 注意：脚本内不传 --adapters，max_new_tokens 256
sbatch infer_evidence_4labels_slurm.sh
sbatch infer_evidence_2labels_slurm.sh
```

### 6.4 结果解析链路

```bash
python scripts/split_infer_jsonl.py ...                       # 大输入切分
python scripts/parse_infer_result.py --pred <pred.jsonl> \
       --pairs <pairs.csv> --out <result.csv>                 # 预测回写 PMID/病原体/疾病
python scripts/merge_evidence.py ...                          # 证据句合并
python scripts/integrate_evidence.py ...                      # 整合为 xlsx（带 PMID 校验）
```

`--pairs` 必须与输入 JSONL 同源生成；`index` 字段的错位会导致 PMID 与摘要不匹配（本项目踩过，务必用原始 index 而非重新编号）。

### 6.5 提速选项：合并 LoRA + vLLM

```bash
bash merge_lora.sh                    # 输出 BF16 全量模型（约 55 GB）
WITH_VLLM=1 bash setup.sh             # 安装 vllm（可选）
```

合并后可用 vLLM 做高吞吐批量推理，千万级 pair 场景吞吐可提升 5–10 倍。单次评估不必合并。

---

## 7. 验收清单

```bash
python scripts/check_env.py                        # 1. 环境
python -c "import fla, liger_kernel, deepspeed; print('ok')"   # 2. 关键内核
ls Qwen3.8-27B-FP8/*.safetensors | wc -l           # 3. 权重 82
wc -l data/gold_test.jsonl data/test.jsonl         # 4. 数据 3680 / 2569
sbatch eval_1008_slurm.sh                          # 5. 复现 90.76% 基线
```

第 5 步能复现 `90.76%` 即说明新集群环境完全等价，可以开始训练新版本。

---

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `fla` 导入报 Python 版本错 | 必须 Python 3.12 |
| 训练 OOM 在 `chunk_gated_delta_rule_bwd` | 降 `max_length` 或换 141 GB 卡，勿加卡 |
| `flash-attn` 编译失败 | `SKIP_FLASH_ATTN=1`，用 `sdpa` |
| `swift: command not found` | `conda activate qwen`；Slurm 脚本会自动定位环境 python |
| 推理输出乱码/类别解析失败 | 确认 `--max_new_tokens 64`、`temperature 0`，用 `parse_infer_result.py` 的标准标签表 |
| Slurm 找不到分区 | `sinfo` 查真实分区名，改 `#SBATCH --partition` |
| 多卡 NCCL 卡死 | 按集群文档设 `NCCL_IB_HCA` / `NCCL_SOCKET_IFNAME` |

---

## 9. 一句话流程

解压源码 → `bash setup.sh`（或离线安装）→ 放权重 → `check_env.py` → `sbatch eval_1008_slurm.sh` 复现 90.76% → `sbatch train_lora_mix3_*.sh` → 用新 checkpoint 跑 `gold_test` → `calc_full_metrics.py` 对比 91.58%。
