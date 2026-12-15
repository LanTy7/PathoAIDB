# PathoAIDB — 病原体—疾病关系十分类（Qwen3.8-27B-FP8 + LoRA）

基于 **Qwen3.8-27B-FP8**（多模态大模型，FP8 量化）+ **ms-swift LoRA 微调**的文献关系抽取项目：
输入「病原体 + 疾病 + 英文文献摘要」，输出 10 类关系标签之一。

本仓库为 **新集群重训版（Optimized Version）**：从原版（`/home/mayue/PathoAIDB`）精选训练/评估/微调所需的数据、脚本与文档，完成新 Slurm 集群适配；**不再使用旧集群 checkpoint，从零重训**。

> 项目理解与历史实验结论见 [Agents.md](Agents.md) 与 [reports/](reports/)；搬迁记录见 [docs/MIGRATION_FROM_ORIGINAL.md](docs/MIGRATION_FROM_ORIGINAL.md)。
> **GitHub 仓库**：https://github.com/LanTy7/PathoAIDB

---

## 当前状态（2026-12-15）

| 项目 | 状态 |
|---|---|
| 运行环境 | ✅ 已部署 `~/run/qwen_conda/envs/qwen`（Python 3.12.16 / torch 2.6.0+cu124 / ms-swift 4.5.2 / fla 0.5.2 / liger 0.8.2 / deepspeed 0.19.6）|
| 环境补丁 | ✅ `env/patches/` 两个兼容补丁已应用（deepspeed、transformers FP8 TP-plan），详见 [docs/ENV_DEPLOY_NOTES.md](docs/ENV_DEPLOY_NOTES.md) |
| 基座权重 | ✅ `./Qwen3.8-27B-FP8/`（82 文件 / 28.77 GiB，CRC32 通过，1×A800 冒烟推理通过）|
| 数据 | ✅ `./data/`（23 个文件，约 277MB；不进 Git）|
| 训练起点 | ⏳ 无旧 checkpoint，按「基线 → mix → mix2/mix3」从零重训（见下文）|
| Git | ✅ `main` 分支已推送至 GitHub（`origin`）；提交作者 `LanTy7` |

---

## 目录结构

```
PathoAIDB_Optimized_Version/
├── Agents.md                     # 项目理解报告 / 交接文档
├── README.md                     # 本文件
├── .gitignore / .gitattributes
├── env/                          # ① 环境部署与模型准备
│   ├── setup.sh                  #   一键部署（Miniconda + 环境 + 依赖 + 补丁 + 自检）
│   ├── requirements.txt          #   锁定依赖（Python 3.12 / torch 2.6.0）
│   ├── environment.yml           #   conda 环境定义（备用）
│   ├── download_model.sh         #   ModelScope CLI 下载权重
│   ├── download_model_local.py   #   直连 resolve URL 下载（断点续传，推荐）
│   └── patches/                  #   2 个兼容补丁脚本（deepspeed / transformers FP8）
├── train/                        # ② 训练
│   ├── train_lora.sh             #   训练真正入口（swift sft，环境变量覆盖超参）
│   ├── train_lora_slurm.sh       #   基线训练（2×A800，a800-2）
│   ├── train_lora_mix_slurm.sh   #   mix 续训（基线 → +998×3）
│   ├── train_lora_mix2_slurm.sh  #   分支 A：+1101×6
│   └── train_lora_mix3_slurm.sh  #   分支 B：+1101（益生菌×1、其余×6）
├── eval/                         # ③ 评估
│   ├── eval_slurm.sh             #   LoRA 评估（默认 gold_test + 自动选最优 ckpt）
│   ├── infer_gold_base_slurm.sh  #   未训练基座在 gold_test 上的对照评估
│   └── infer_human_eval_slurm.sh #   100 条人工审核集推理
├── infer/                        # ④ 推理 / 导出
│   ├── infer_0921_slurm.sh       #   生产批量推理（01–06 号文件，支持分片）
│   ├── infer_test.sh             #   交互式快速推理测试（基座/LoRA）
│   └── merge_lora.sh             #   LoRA 合并为完整 BF16 模型（约 55GB）
├── scripts/                      # 数据构建 / 格式转换 / 指标 / 解析 / 校验
├── docs/                         # 部署/推理格式/环境记录/搬迁记录
├── reports/                      # 历史实验报告（只读参考）
├── data/                         # 数据（.gitignore 忽略；见下）
├── Qwen3.8-27B-FP8/              # 基座权重（.gitignore 忽略）
├── output/                       # 训练输出/预测（.gitignore 忽略）
└── logs/                         # Slurm 日志（.gitignore 忽略）
```

**数据文件（`data/`，不进 Git）**：`train.jsonl`(20718)、`dev.jsonl`(2595)、`test.jsonl`(2569)、`gold_test.jsonl`(3680)、`gold_dev.jsonl`(2009)、`test_fixed.jsonl`、`finetune_{1008,1101,mix,mix2,mix3}_train.jsonl`、三批人工标注 xlsx、`human_eval_*`、上游 `ten_class_*.csv`。

> **路径约定**：Slurm 脚本支持在项目根目录或子目录执行 `sbatch`（会自动定位项目根目录）；直接运行的脚本（`train/train_lora.sh`、`env/setup.sh`、`infer/infer_test.sh`、`infer/merge_lora.sh`、`env/download_model.sh`）也按脚本位置自动定位根目录；`scripts/*.py` 同样以脚本位置定位仓库根目录。下文命令默认在**项目根目录**执行。

---

## 快速开始

### 1. 环境

```bash
source ~/run/qwen_conda/etc/profile.d/conda.sh && conda activate qwen
# 或重新部署（幂等）: bash env/setup.sh
```

### 2. GPU 节点自检（登录节点无 GPU，必须去计算节点验证）

```bash
srun --partition=a800-8 --gres=gpu:a800:1 --cpus-per-task=4 --time=00:10:00 \
  bash -c 'export PATH=~/run/qwen_conda/envs/qwen/bin:$PATH; python -c "import torch,fla,deepspeed,swift; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```

### 3. 训练（在项目根目录提交）

```bash
sbatch train/train_lora_slurm.sh          # ① 基线：读 data/train.jsonl → output/Qwen3.8-27B-lora
# 等基线完成后（自动选取 output/Qwen3.8-27B-lora 中最优 ckpt）：
sbatch train/train_lora_mix_slurm.sh      # ② mix：读 finetune_mix_train.jsonl → output/Qwen3.8-27B-lora-mix
sbatch train/train_lora_mix2_slurm.sh     # ③ 分支 A（可选，与 mix3 二选一或都跑）
sbatch train/train_lora_mix3_slurm.sh     # ③ 分支 B（推荐：益生菌×1、其余×6）
sbatch eval/eval_slurm.sh                 # 评估（默认 gold_test，自动选 mix 最优 ckpt）
```

- 训练分区：`a800-2`（gpu6，2×A800 80GB，与旧集群同款）；排队久可换 `sbatch -p a800-8 --gres=gpu:a800:2 train/train_lora_slurm.sh`。
- 评估/推理分区：`a800-8`（单卡，可与训练并行）；任意脚本都可用 `sbatch -p ...` 覆盖分区。
- 单独评估某个 checkpoint：`ADAPTER_DIR=./output/.../checkpoint-XXX sbatch eval/eval_slurm.sh`
- 未训练基座对照：`sbatch eval/infer_gold_base_slurm.sh`
- 查看日志：`logs/qwen38_sft_*.log`、`logs/mix_*.log` 等；训练监控见 tensorboard（`--report_to tensorboard`）。

### 4. 关键训练约束（务必遵守）

1. **纯 DDP、单卡必须 80GB**：FP8 权重训练时反量化为 BF16，每卡驻留约 54.8GB 权重；A800+FP8 下 ZeRO-3 不参与分片。A100 40GB 不可用于 27B 训练。
2. **max_length 1024 是 80GB 卡临界值**；OOM 时降到 768/512（`MAX_LENGTH`），报错内核通常是 `fla` 的 `chunk_gated_delta_rule_bwd`，加卡不解决单卡 OOM。
3. **必须混合训练**：只用小数据续训会灾难性遗忘（998 条纯续训：90.76% → 85.03%）；过采样按类分别设倍率（益生菌×6 会掉召回）。
4. **评估以 `data/gold_test.jsonl` 为准**（PMID 切分防泄漏）；`test.jsonl` 同源偏高约 2pp。
5. **提示词模板逐字一致**（system/user 见 `scripts/csv2jsonl.py`、`docs/infer_format.md`）。
6. 推理 `--max_new_tokens 64 --temperature 0 --enable_thinking false`；解析失败计入错误；`index` 对齐必须用原始映射表。

---

## 数据说明

- 进 Git 的只有 `data/train_example.jsonl`、`data/gold_md5.txt`、`data/test_fixed_changes.csv` 三个小文件；其余由 `.gitignore` 忽略（见 `.gitignore`）。
- **原始 silver-standard 标注表**位于 `/home/mayue/PathoAIDB_silver-standard_data/`（`10000_3`、`5000_1`、`5000_2`、`4000条_1` 及 zip，约 600MB，未复制进仓库）。
- 重建金标准/数据可用 `scripts/build_gold_split.py`（读取 silver 目录）、`scripts/build_mix*_train.py`、`scripts/clean_1101.py`、`scripts/csv2jsonl.py` 等；各脚本已改为仓库相对路径（详见 `docs/MIGRATION_FROM_ORIGINAL.md`）。

---

## 生产推理与人工审核

```bash
# 1) 05 原始 CSV → 推理 JSONL + pairs 映射表（支持分片）
python scripts/convert_cartesian_infer.py --csv <05原始.csv> --out data/infer_0921 --shard-id K --shard-total N
# 2) 分片批量分类（单卡；01-05 号文件建议 8-16 片）
FILE_ID=06 SHARD_ID=0 SHARD_TOTAL=10 sbatch infer/infer_0921_slurm.sh
# 3) 结果回写 PMID/病原/疾病（必须用同源 _pairs.csv 的原始 index）
python scripts/parse_infer_result.py --pred <pred.jsonl> --pairs <pairs.csv> --out <result.csv>
# 4) 人工审核集
sbatch eval/infer_human_eval_slurm.sh && python scripts/make_review_csv.py
# 5) （可选）合并 LoRA 为完整模型（约 55GB）
ADAPTER_DIR=./output/.../checkpoint-XXX bash infer/merge_lora.sh
```

> 来源历史批次数据（`data/infer_0921_*.jsonl`、证据句抽取线 `evidence_*`）未随本仓库提供，需要时从原版 `/home/mayue/PathoAIDB` 复制；详见 `docs/DEPLOY_AND_INFER.md`。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/DEPLOY_AND_INFER.md](docs/DEPLOY_AND_INFER.md) | 新集群部署、训练、评估、推理、验收全流程（**主文档**） |
| [docs/ENV_DEPLOY_NOTES.md](docs/ENV_DEPLOY_NOTES.md) | 环境部署记录、版本矩阵、两个兼容补丁、已知告警 |
| [docs/MIGRATION_FROM_ORIGINAL.md](docs/MIGRATION_FROM_ORIGINAL.md) | 从原版搬运了什么 / 没搬什么 / 适配改动 / 目录整理 |
| [docs/infer_format.md](docs/infer_format.md) | 推理输入 JSONL 格式与提示词硬约束 |
| [Agents.md](Agents.md) | 项目理解报告（任务、数据、历史实验结论、风险） |
| [reports/](reports/) | 历史实验报告（三模型对比、归因分析、1008 续训报告等） |
