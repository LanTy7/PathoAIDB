# PathoAIDB — 病原体—疾病关系十分类（Qwen3.8-27B-FP8 + LoRA）

基于 **Qwen3.8-27B-FP8**（多模态大模型，FP8 量化）+ **ms-swift LoRA 微调**的文献关系抽取项目：
输入「病原体 + 疾病 + 英文文献摘要」，输出 10 类关系标签之一。

本仓库为 **新集群重训版（Optimized Version）**：从原版（`/home/mayue/PathoAIDB`）精选训练/评估/微调所需的数据、脚本与文档，完成新 Slurm 集群适配；**不再使用旧集群 checkpoint，从零重训**。

> **2026-12-22 v2 升级**：针对《旧流程问题诊断与优化方案》落地方案 A —— 统一数据池 `data_v2/`（纯摘要 + 全局 PMID 重切 70/10/20 + test 锁）、Scorecard 评测（CI/McNemar/分层/分类别/混淆矩阵）、val **Macro-F1** 选模/早停、YAML 配置与实验元数据、门禁与 CI。
> 详见 [docs/OPTIMIZATION_CHANGES.md](docs/OPTIMIZATION_CHANGES.md)；实验结果见 [docs/EXPERIMENTS_V2.md](docs/EXPERIMENTS_V2.md)。
> 旧流程（`data/`、`gold_test`、`train_lora*.sh`、`eval_slurm.sh`）保留作 **legacy 对照**，不再作为主流程。

> 项目理解与历史实验结论见 [Agents.md](Agents.md) 与 [reports/](reports/)；搬迁记录见 [docs/MIGRATION_FROM_ORIGINAL.md](docs/MIGRATION_FROM_ORIGINAL.md)。
> **GitHub 仓库**：https://github.com/LanTy7/PathoAIDB

---

## 当前状态（2026-12-22）

| 项目 | 状态 |
|---|---|
| 运行环境 | ✅ `~/run/qwen_conda/envs/qwen`（Python 3.12.16 / torch 2.6.0+cu124 / ms-swift 4.5.2 / fla 0.5.2 / liger 0.8.2 / deepspeed 0.19.6）|
| 环境补丁 | ✅ `env/patches/` 两个兼容补丁已应用（deepspeed、transformers FP8 TP-plan），详见 [docs/ENV_DEPLOY_NOTES.md](docs/ENV_DEPLOY_NOTES.md) |
| 基座权重 | ✅ `./Qwen3.8-27B-FP8/`（82 文件 / 28.77 GiB，CRC32 通过，1×A800 冒烟推理通过）|
| **v2 数据** | ✅ `./data_v2/`：**29,097 对 / 13,201 PMID**（纯摘要）；train/val/test = **20,239 / 2,819 / 6,039**；泄漏检查全 0；test 锁入 `split_manifest.json`（不进 Git 的大文件由脚本重建）|
| **v2 评测/训练/门禁** | ✅ `eval_scorecard.py`、`sft_with_metrics.py`、`check_gates.py`（16 项全过）、YAML 配置、`train_v2_slurm.sh`、`eval_v2_slurm.sh`；小规模 GPU 冒烟通过（宏 F1 指标/早停/best ckpt/交叉核对一致）|
| **v2 训练实验** | ✅ E0 基座 zero-shot 完成（Acc 38.57% / Macro-F1 30.91%）；⏸ E1/E4a/E4b/E7a 队列已按用户要求取消（暂缓提交），配置与数据已就绪；记录见 [docs/EXPERIMENTS_V2.md](docs/EXPERIMENTS_V2.md) |
| 旧数据/旧流程 | ✅ 保留只读（`data/` 约 277MB；`gold_test` md5 通过）；仅作历史对照 |
| Git | ✅ `main` 分支已推送至 GitHub（`origin`）；提交作者 `LanTy7` |

---

## 目录结构

```
PathoAIDB_Optimized_Version/
├── Agents.md                     # 项目理解报告 / 交接文档
├── README.md                     # 本文件
├── .gitignore / .gitattributes
├── .github/workflows/ci.yml      # CI：语法 + 模板一致性门禁
├── configs/                      # ⓪ 训练配置（YAML 驱动；v2 主流程）
│   ├── v2_baseline.yaml          #   E1 基线（2 卡）
│   ├── v2_baseline_1gpu.yaml     #   E1 基线（1 卡，grad_accum 32 保持全局 batch 32）
│   ├── v2_bal_floor{900,1200,2000}.yaml  # E4 类别平衡变体（含 _1gpu 版）
│   └── smoke_test.yaml           #   链路冒烟（小样本）
├── env/                          # ① 环境部署与模型准备
│   ├── setup.sh / requirements.txt / environment.yml
│   ├── download_model.sh / download_model_local.py
│   └── patches/                  #   2 个兼容补丁脚本（deepspeed / transformers FP8）
├── train/                        # ② 训练
│   ├── train_v2_slurm.sh         #   ★ v2 训练入口（YAML 配置；val Macro-F1 早停/选模）
│   ├── train_lora.sh             #   legacy：旧版 swift sft 入口
│   ├── train_lora_slurm.sh       #   legacy 基线
│   └── train_lora_mix{,2,3}_slurm.sh  # legacy 续训/过采样分支
├── eval/                         # ③ 评估
│   ├── eval_v2_slurm.sh          #   ★ v2 评测（test 锁 + 自动选 best ckpt + Scorecard；BASE_ONLY=1 基座）
│   ├── eval_slurm.sh             #   legacy：旧 gold_test 评估
│   ├── infer_gold_base_slurm.sh  #   legacy：基座 gold_test 对照
│   └── infer_human_eval_slurm.sh #   100 条人工审核集推理
├── infer/                        # ④ 推理 / 导出
│   ├── infer_0921_slurm.sh       #   生产批量推理（01–06 号文件，支持分片）
│   ├── infer_test.sh / merge_lora.sh
├── scripts/                      # 数据构建 / 格式转换 / 指标 / 解析 / 校验
│   ├── constants.py              #   ★ 10 类标签 + prompt 模板（单一事实来源）
│   ├── normalization.py          #   ★ 实体归一映射 / 噪声词 / 标签前缀清洗
│   ├── build_data_v2.py          #   ★ 构建 data_v2（清洗/去重/冲突仲裁/分层切分/审计）
│   ├── build_train_variants.py   #   ★ E4 类别平衡训练变体
│   ├── eval_scorecard.py         #   ★ v2 评测指标（CI/McNemar/分层/分类别/混淆矩阵）
│   ├── sft_with_metrics.py       #   ★ 训练启动器（macro_f1 指标 + YAML + run_meta）
│   ├── check_gates.py            #   ★ 门禁（语法/模板/数据/泄漏/test 锁/legacy md5）
│   ├── pick_best_ckpt.sh         #   ★ 按 best_model_checkpoint / eval_macro_f1 选模
│   └── …（csv2jsonl、clean_1101、build_gold_split、parse_infer_result、calc_acc 等 legacy 脚本保留）
├── docs/                         # 部署/格式/环境/方案/实验记录
├── reports/                      # 历史实验报告（只读参考）
├── data/                         # legacy 数据（.gitignore 忽略）
├── data_v2/                     # v2 数据（大文件不进 Git；manifest/audit/split_manifest/conflicts 入库）
├── Qwen3.8-27B-FP8/              # 基座权重（.gitignore 忽略）
├── output/                       # 训练输出/预测（.gitignore 忽略）
└── logs/                         # Slurm 日志（.gitignore 忽略）
```

> **路径约定**：Slurm 脚本支持在项目根目录或子目录执行 `sbatch`（自动定位项目根）；直接运行的脚本按脚本位置定位根；`scripts/*.py` 同样以脚本位置定位仓库根。下文命令默认在**项目根目录**执行。

---

## v2 主流程（推荐）

```bash
cd /home/mayue/PathoAIDB_Optimized_Version
source ~/run/qwen_conda/etc/profile.d/conda.sh && conda activate qwen

# 0) 门禁自检（语法/模板/数据/泄漏/test 锁/legacy md5）
python scripts/check_gates.py

# 1) 重建 v2 数据（当前产物已生成；约 40s）
python scripts/build_data_v2.py            # -> data_v2/{train,val,test}.jsonl + meta + manifest/audit
python scripts/build_train_variants.py     # -> data_v2/train_bal_floor{900,1200,2000}.jsonl（E4 用）

# 2) 训练（默认 a800-2 ×2 卡；也可单卡提交）
sbatch train/train_v2_slurm.sh              # configs/v2_baseline.yaml（2 卡，grad_accum 16）
CONFIG=configs/v2_baseline_1gpu.yaml NPROC_PER_NODE=1 \
  sbatch -p a800-8 --gres=gpu:a800:1 -c 16 --time=24:00:00 train/train_v2_slurm.sh
CONFIG=configs/v2_bal_floor1200.yaml sbatch train/train_v2_slurm.sh       # E4 变体

# 3) 评测（test 锁死只读；自动选 best ckpt；输出 scorecard.md/json + 逐条明细）
sbatch eval/eval_v2_slurm.sh                               # output/v2_baseline
OUTROOT=output/v2_bal_floor1200 sbatch eval/eval_v2_slurm.sh
BASE_ONLY=1 OUTROOT=output/v2_baseline sbatch eval/eval_v2_slurm.sh        # 基座 zero-shot
# 同表对比（baseline vs 候选）：
OUTROOT=output/v2_bal_floor1200 EXTRA_RUNS="v2_baseline=output/eval_v2_baseline/test_pred.jsonl" \
  BASELINE=v2_baseline sbatch eval/eval_v2_slurm.sh

# 4) 手工再评分（已有预测文件时）
python scripts/eval_scorecard.py --test data_v2/test.jsonl --meta data_v2/test_meta.jsonl \
  --run v2_baseline=output/eval_v2_baseline/test_pred.jsonl \
  --run v2_bal_floor1200=output/eval_v2_bal_floor1200/test_pred.jsonl \
  --baseline v2_baseline --out-md reports/v2/scorecard_xxx.md --out-json reports/v2/scorecard_xxx.json
```

**v2 关键约束**

1. **评测口径**：主指标 **Macro-F1 + Accuracy**（Weighted-F1、MCC 辅助；bootstrap 95% CI；McNemar 对比）；测试集固定为 `data_v2/test.jsonl`（6,039 对 / 2,641 PMIDs，锁死只读）。**旧 `gold_test` 数字不可与 v2 直接比较**（3,680 对中 2,351 对已落入 v2 train）。
2. **数据格式**：输入统一为**纯摘要**（无标题、无 `[E1]/[E2]` 标记）；prompt 由 `scripts/constants.py` 单一来源生成，门禁校验逐字一致。
3. **选模/早停**：训练期每 200 step 在 val 上做生成式评估（`predict_with_generate` + 自定义 `macro_f1`），按 val Macro-F1 保存/加载 best ckpt，`early_stop_interval=2`；`eval_steps` 与 `save_steps` 必须一致。
4. **截断**：`max_length=1024`、`truncation_strategy=left`（保答案端，不静默丢样；纯摘要 >1024 token 仅 0.81%）。
5. **seed**：`seed=42`、`data_seed=42`；多 seed 实验复制配置改 seed 与 `output_dir`。
6. **全局 batch 固定 32**：2 卡用 `grad_accum=16`；1 卡用 `grad_accum=32`（`*_1gpu.yaml`）。单卡必须 80GB（FP8→BF16 每卡约 54.8GB 权重）；A100 40GB 不可训练。
7. **配置与追溯**：训练配置在 `configs/*.yaml`；`output/<run>/run_meta.json` 记录 git commit、配置、data_v2 manifest/test 锁、seed 等；`pick_best_ckpt.sh` 优先读 `trainer_state.best_model_checkpoint`。
8. **旧流程**：`train_lora*.sh`、`eval_slurm.sh`、`data/`、`gold_*` 仅作 legacy 对照，不再作为主流程。

---

## 旧流程（legacy，仅历史对照）

```bash
sbatch train/train_lora_slurm.sh          # 旧基线：data/train.jsonl → output/Qwen3.8-27B-lora
sbatch train/train_lora_mix_slurm.sh      # 旧 mix 续训
sbatch eval/eval_slurm.sh                 # 旧 gold_test 评估（按 eval_loss 选 ckpt）
sbatch eval/infer_gold_base_slurm.sh      # 旧基座对照
```

历史结论（旧 gold_test 口径，**受污染，仅背景参考**）：基线 90.76%、mix 91.58%（+0.82pp < ±0.9pp，不显著）；998 条纯续训掉到 85.03%；整批 ×6 过采样导致弱类召回下滑。详见 [reports/](reports/) 与 [Agents.md](Agents.md)。

> 旧流程历史约束备忘：纯 DDP、单卡 80GB；max_length 1024 为 80GB 临界；A100 40GB 不可训练；推理 `--max_new_tokens 64 --temperature 0 --enable_thinking false`。

---

## 数据说明

- **v2 数据（`data_v2/`，主流程）**：由 `scripts/build_data_v2.py` 从银标 4 表（`/home/mayue/PathoAIDB_silver-standard_data/`，仅审核通过=是）+ `data/ten_class_*.csv` + 人工批次 `manual_1008.xlsx` / `1028_integrated.xlsx` / `1101_labeled.xlsx` 重建；纯摘要、实体归一、冲突仲裁、全局 PMID 重切。审计见 `data_v2/audit_report.md`，版本与 test 锁见 `data_v2/manifest.json` / `split_manifest.json`，冲突见 `data_v2/conflicts.jsonl`；大 jsonl 被 `.gitignore` 忽略，可按脚本+manifest 重建。
- **legacy 数据（`data/`）**：`train.jsonl`(20718)、`dev.jsonl`(2595)、`test.jsonl`(2569)、`gold_test.jsonl`(3680)、`gold_dev.jsonl`(2009)、`test_fixed.jsonl`、`finetune_{1008,1101,mix,mix2,mix3}_train.jsonl`、三批人工标注 xlsx、`human_eval_*`、上游 `ten_class_*.csv`。仅 `train_example.jsonl`、`gold_md5.txt`、`test_fixed_changes.csv` 入 Git。
- 原始银标 4 表位于 `/home/mayue/PathoAIDB_silver-standard_data/`（约 600MB，未复制进仓库）；0916 批不在其中。
- 门禁：`python scripts/check_gates.py`（语法/模板/数据完整性/泄漏/test 锁/legacy md5）；CI 见 `.github/workflows/ci.yml`。

---

## 生产推理与人工审核

> prompt 模板与训练完全一致（见 `scripts/constants.py` / `docs/infer_format.md`）；训练数据已统一纯摘要，生产推理输入也应为纯摘要（`convert_cartesian_infer.py` 现有格式符合）。
> 推荐使用 v2 训练得到的最优 adapter（如 `output/v2_baseline/v0-*/checkpoint-*` 或 `output/v2_bal_floor1200/...`，由 `scripts/pick_best_ckpt.sh` 选出）。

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
ADAPTER_DIR=./output/v2_baseline/v0-xxx/checkpoint-xxx bash infer/merge_lora.sh
```

> 生产推理脚本默认 adapter 路径可能仍指向旧 mix 输出；使用 v2 模型时请显式传 `OUTROOT=<v2 run 输出目录>` 或 `ADAPTER_DIR=...`（脚本支持自动选 best ckpt）。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/OPTIMIZATION_CHANGES.md](docs/OPTIMIZATION_CHANGES.md) | **v2 优化落地说明**：决策记录、问题→修复对照、验收、已知限制 |
| [docs/EXPERIMENTS_V2.md](docs/EXPERIMENTS_V2.md) | **v2 实验记录**：配置、val/test 指标、对比与结论 |
| [docs/DEPLOY_AND_INFER.md](docs/DEPLOY_AND_INFER.md) | 新集群部署、训练、评估、推理、验收全流程（含 v2 速查与 legacy 说明） |
| [docs/ENV_DEPLOY_NOTES.md](docs/ENV_DEPLOY_NOTES.md) | 环境部署记录、版本矩阵、两个兼容补丁、已知告警 |
| [docs/MIGRATION_FROM_ORIGINAL.md](docs/MIGRATION_FROM_ORIGINAL.md) | 从原版搬运了什么 / 没搬什么 / 适配改动 / 目录整理 |
| [docs/infer_format.md](docs/infer_format.md) | 推理输入 JSONL 格式与提示词硬约束 |
| [Agents.md](Agents.md) | 项目理解报告（任务、数据、历史实验结论、风险） |
| [reports/](reports/) | 历史实验报告（只读参考）；`reports/v2/` 放 v2 Scorecard |
