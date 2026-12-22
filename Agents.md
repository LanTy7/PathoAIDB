# PathoAIDB 项目理解报告（Agents.md）

> **文档用途**：供项目接手人 / 后续 AI Agent 快速建立 PathoAIDB 项目全貌，覆盖任务定义、数据资产、训练/评估/推理流水线、历史实验结论、新集群适配缺口与下一步路线。
>
> **生成信息**
> - 生成时间：2026-12-14（Asia/Shanghai）
> - 生成背景：项目由上一任负责人（其集群平台）移交给当前负责人，并迁移到新的 Linux 集群（Slurm）平台。
> - 调研方式：**只读检查**（全部 `docs/`、`reports/`、`data/` 样本，`scripts/` 71 个文件，根目录 29 个 shell 脚本）+ 新集群 2 个 <3 分钟的 GPU 探针作业；**未修改任何文件**。
> **⚠️ 2026-12-15 状态更新（后续接手以优化版为准）**
> - 原版目录：`/home/mayue/PathoAIDB`（用户已把 12-14 的 `PathoAIDB_Original_Version` 改回此名，内容未变）
> - **优化版仓库（当前工作目录）**：`/home/mayue/PathoAIDB_Optimized_Version`（已初始化 Git；权重已落位；脚本已适配新集群）
> - 环境就绪：`~/run/qwen_conda/envs/qwen`（Python 3.12.16 + torch 2.6.0+cu124 + ms-swift 4.5.2；含 2 个兼容补丁）
> - 权重：`PathoAIDB_Optimized_Version/Qwen3.8-27B-FP8`（82 文件 / 28.77 GiB，CRC 通过）
> - 训练计划：不再使用旧 checkpoint-1200/737，**从零重训**（基线 → mix → mix2/mix3）
> - 原始 silver-standard 标注表：`/home/mayue/PathoAIDB_silver-standard_data/`
> - 最新部署/训练/评估说明：`PathoAIDB_Optimized_Version/README.md` 与 `docs/DEPLOY_AND_INFER.md`；本文档下方内容为 12-14 的调研报告（历史分析，集群/路径以新文档为准）。
> - 目录整理：根目录脚本已按用途归入 `env/`、`train/`、`eval/`、`infer/`（`scripts/` 仍为数据/工具脚本），文档命令路径已同步更新；详见 `docs/MIGRATION_FROM_ORIGINAL.md` §6。
> - 新集群信息出处：`/home/mayue/cluster_info/cluster_linux_platform_info.md` + 本报告第 6 节的实测补充。

---

## 0. 一句话结论

PathoAIDB 是一个**病原体—疾病关系十分类**的文献信息抽取项目：以 **Qwen3.8-27B-FP8**（27B 多模态大模型、FP8 量化）为基座，用 **ms-swift 做 LoRA 微调**，输入「病原体 + 疾病 + 英文文献摘要」，输出 10 类关系标签之一；在分类之上还有一条生产流水线：对数百万级「摘要 × 实体对」批量推理 → 回写 PMID → 抽取证据句 → 整合为人工审核表。

**当前最优模型**：`mix` 版 LoRA `checkpoint-737`，金标准测试集 **91.58%**（macro-F1 83.18）；基线 `checkpoint-1200` 金标准 **90.76%**、旧测试集 93.11%（2392/2569）。

**接手状态（重要）**：代码、数据、报告齐全，但**环境、基座权重、LoRA 训练产物（checkpoint）三者均不在本目录**，因此当前状态下无法直接训练或复现评估，详见第 7 节。

---

## 1. 项目是什么

### 1.1 任务定义

- 输入：`病原体`（pathogen，多为微生物/病毒名）+ `疾病`（disease）+ 生物医学文献摘要（部分批次文本带 `[E1]/[E2]` 实体标记或标题）。
- 输出：10 类关系标签之一（单标签分类）。
- 训练方式：LoRA 指令微调（ms-swift 的 `swift sft`），基座冻结，仅训练低秩矩阵。
- 评估以**独立金标准测试集**（`gold_test.jsonl`，PMID 切分、无泄漏）为准；旧 `test.jsonl` 与训练集同源，指标偏高约 2pp。

### 1.2 两条产品线

1. **关系分类（主线）**：对 01–06 号文献库中「摘要 × 提取微生物 × 匹配疾病」的笛卡尔积（每文件数十万至一百多万对）批量推理，输出每个实体对的关系类别。
2. **证据句抽取（辅助线）**：用**基座模型（不加载 LoRA）**从摘要中抽取能证明「病原体—疾病关系」的原句（`--max_new_tokens 256`），与分类结果合并，生成带证据句的人工审核表（xlsx）。

### 1.3 提示词模板（必须与训练逐字一致）

`SYSTEM`（一字不差）：

```
你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。
```

`USER_TMPL`（`{...}` 为变量；标签顺序固定）：

```
请判断以下文献摘要中，病原体与疾病之间的关系类型。

病原体：{pathogen}
疾病：{disease}
文献摘要：{text}

关系类型从以下10类中选择：{labels}

只输出一个类别名称，不要输出任何其他内容。
```

其中 `{labels}` 用中文顿号连接：

```
无明确定论、转述结论、共存案例、人群统计、提示性关联、机制研究、否定、益生菌、无法判定、干预验证
```

> ⚠️ 硬约束：`SYSTEM`、`USER_TMPL`、标签列表在训练脚本（`scripts/csv2jsonl.py`）、推理生成脚本（`scripts/convert_cartesian_infer.py`）、推理格式文档（`docs/infer_format.md`）中必须**逐字一致**，否则训练/推理分布偏移，精度会掉（项目已在此踩过坑）。

证据句抽取另有独立模板，见 `scripts/build_evidence_input.py`：

```
你是一个医学文献证据句抽取助手，从文献摘要中找出能证明指定病原体与指定疾病之间关系的关键句子。
```

### 1.4 标签体系（10 类，顺序固定）

| # | 标签 | 说明（据报告归纳） |
|---|---|---|
| 1 | 无明确定论 | 摘要未给出明确结论；训练集中占比最大（约 62%），是主导类 |
| 2 | 转述结论 | 引用/转述他人已有结论 |
| 3 | 共存案例 | 病例报告等中病原体与疾病共同出现 |
| 4 | 人群统计 | 流行病学/队列统计关联 |
| 5 | 提示性关联 | 提示可能有关，但证据弱/不确定 |
| 6 | 机制研究 | 涉及致病机制研究 |
| 7 | 否定 | 明确否定该关联 |
| 8 | 益生菌 | 涉及益生菌的干预/保护性关系（边界争议最多的一类） |
| 9 | 无法判定 | 信息不足/摘要无法判断 |
| 10 | 干预验证 | 通过干预实验/试验验证关系 |

---

## 2. 目录与资产盘点

项目总大小约 **502MB**（`data/` 485MB、`reports/` 1.9MB、`scripts/` 844KB、`docs/` 24KB，另有 15MB 的异常空格目录）。

### 2.1 顶层结构

| 位置 | 内容 | 状态 |
|---|---|---|
| `scripts/` | 71 个文件：数据构建、格式转换、推理结果解析、指标计算、模型校验、字符级工具 | 齐全；部分含 Windows 硬编码路径 |
| 根目录 `*.sh` | 29 个 shell：**23 个 Slurm 作业脚本** + 训练/合并/推理/部署入口（`train_lora.sh`、`merge_lora.sh`、`infer_test.sh`、`setup.sh`、`download_model.sh`、`hpc_check.sh`） | 齐全；**分区名与 Python 路径全部基于旧集群** |
| `data/` | 训练/验证/测试/金标准/证据句数据、三批人工标注 xlsx、益生菌审计 csv | 核心 jsonl 齐全；上游原始表部分缺失 |
| `docs/` | `DEPLOY_AND_INFER.md`（2026-11-15，最权威的交接受部署文档）、`infer_format.md`（推理输入格式） | 齐全，但分区表仍是旧集群 |
| `reports/` | 4 份 docx + 2 份 HTML + 3 份分析日志 + 图表 + 生成脚本（`model-comparison-report/gen_*.js`） | 记录了 2026-09 ~ 2026-10 的完整实验史 |
| `README.md` | 内容为通用「Qwen3.8-27B-FP8 超算离线微调部署包」文档 | **不是项目文档**，参考价值有限；以 `docs/DEPLOY_AND_INFER.md` 为准 |
| 名字为「空格」的目录（`" "`） | deepspeed-0.19.6 源码树，约 15MB | 疑似解包残留，确认后可删（本次未动） |

### 2.2 缺失资产（不在本目录，决定能否直接跑）

| 缺失项 | 说明 | 影响 |
|---|---|---|
| `Qwen3.8-27B-FP8/` | 基座权重，**82 个文件 / 30.89GB**（含 `crc32.txt`） | 无权重无法训练/推理；**ModelScope 可下载**（`Qwen/Qwen3.8-27B-FP8`，已确认公开可下） |
| `output/` | 全部训练产物：`checkpoint-1200`（基线，8 个脚本引用）、`checkpoint-737`（当前最优，mix2/mix3 起点）等 | 无法复现 90.76%/91.58%，无法"继续训练" |
| `offline_pack/` | 离线环境包（166 wheels + Miniconda） | 新集群登录节点可联网，可不补；离线时必需 |
| `data/infer_0921_*.jsonl` / `_pairs.csv` | 01–06 号生产推理输入（单文件 44 万 ~ 169 万对） | 生产批量推理暂不可跑；需上游 05 原始 CSV 重新生成 |
| `data/data_all_{1,2}_*.jsonl`、`gold_train_all1/2.jsonl` | 9 月消融实验数据 | 主流程用不到；注意 `data/gold_md5.txt` 里仍列有后两者（接手时即缺失） |
| 上游原始表 | `标注结果_新体系_含原文10000_3.csv`、`02_split_4000.csv`、`0916_4000例...csv`、`1008整理结果.xlsx` 等 | 数据构建脚本无法全链路重跑；但成品 jsonl 齐全，**训练/评估不受影响** |

### 2.3 异常与风险

1. **无 git 版本管理**（`.gitignore` 存在但无 `.git` 目录）。
2. **Windows 硬编码路径**：`scripts/` 下 33 个 py 含 `d:/Object/BigModel/...`（约 67 行）；`scripts/integrate_evidence.py` 还含 `c:\Users\...\attachments` 绝对路径 → 数据构建/整合脚本不可直接在新机器跑。
3. **README 与真实项目不符**（通用部署包文档），易误导。
4. **mix3 的 H200 版与 H100 版脚本共用同一 `OUTPUT_DIR=./output/Qwen3.8-27B-lora-mix3`** → 只能跑一个，否则输出覆盖。
5. **报告口径存在矛盾**：9/18 报告把精度下降归因"40% 实体对冲突"，9/20 归因报告已推翻（同 PMID 同实体对一致率 92.5%），但旧结论未回改。
6. **评估口径不统一**：`test.jsonl`（旧测试集）、`test_fixed.jsonl`（460 处改标）、`gold_test.jsonl`（金标准）三套并存，历史报告混用。
7. **`human_eval_100` 无人工真值**：只有模型预测（`human_eval_pred.jsonl`），审核表"人工判断"列未回填，无法计算人工评估准确率。
8. 三批人工标注表的版本关系需注意：`manual_1008.xlsx`（998 条）→ `1028_integrated.xlsx`（612 行）→ `1101_labeled.xlsx`（469 行，清洗后 333 条入训练）。

---

## 3. 数据体系

### 3.1 数据清单

| 文件 | 条数 | 用途/说明 |
|---|---|---|
| `data/ten_class_train.csv` / `ten_class_dev.csv` / `ten_class_test.csv` | 20,718 / 2,595 / 2,569 | **唯一完整上游**（5,000 条人工审核 + AI 扩充），`scripts/csv2jsonl.py` 由此生成 jsonl |
| `data/train.jsonl` / `dev.jsonl` / `test.jsonl` | 20,718 / 2,595 / 2,569 | 训练/验证/测试（提示词固定） |
| `data/gold_dev.jsonl` / `gold_test.jsonl` | 2,009 / 3,680 | **PMID 70/10/20 切分、防泄漏的金标准**，真实泛化指标；md5 已校验通过 |
| `data/gold_md5.txt` | — | gold 数据 md5 清单（`gold_train_all1/2` 已缺文件） |
| `data/finetune_1008_train.jsonl` | 998 | 1008 人工标注；⚠️ **无明确定论 0 条**（曾导致灾难性遗忘） |
| `data/finetune_1101_train.jsonl` | 333 | 1101 批清洗后新数据（源表 469 行） |
| `data/finetune_mix_train.jsonl` | 23,712 | 20,718 + 998×3 → 产出**当前最优 mix（91.58%）** |
| `data/finetune_mix2_train.jsonl` | 22,716 | 第二版混合：20,718 + 1101×6（无结果归档） |
| `data/finetune_mix3_train.jsonl` | 22,516 | 第三版混合：20,718 + 1101 中益生菌×1、其余×6（无结果归档） |
| `data/evidence_06_first40k.jsonl` / `_2labels` / `_4labels` | 40,000 / 26,778 / 22,889 | 证据句抽取输入（基座模型） |
| `data/evidence_2labels.xlsx` / `evidence_4labels.xlsx` | 26,778 / 22,889 | 证据句抽取成品（PMID/病原体/疾病/预测类别/证据句/摘要） |
| `data/test_fixed.jsonl`（+ `test_fixed_changes.csv`） | 2,569（460 处改动） | 对 `test.jsonl` 的人工改标版 |
| `data/human_eval_100.jsonl` / `human_eval_pred.jsonl` | 100 / 100 | 人工评估输入 / 模型输出（**无人工真值**） |
| `data/manual_1008.xlsx` / `1028_integrated.xlsx` / `1101_labeled.xlsx` | 998 / 612 / 469 行 | 三批人工标注原始表（含证据句） |
| `data/probiotic_audit/` | 3 个 csv | 益生菌脏数据 / 冲突 / 近重复审计 |
| `data/随机抽样_未入数据集_100条.json` | 100 | human_eval 的源抽样 |
| `data/Model_Training_src.pptx` | 1 页 | 论文 Fig.2（分类工作流示意，非本项目训练记录） |

### 3.2 数据版本演进（时间线）

- **2026-09-08 ~ 09-14**：`ten_class`（5,000 人工审核 + AI 扩充）转换为 train/dev/test jsonl；基线训练（2×A800，2 epoch）→ `checkpoint-1200`。
- **2026-09-18 ~ 09-20**：用新到的人工标注批次构建 `data_all_1`（+02 批，含疾病简称）、`data_all_2`（+0916 批，去简称），做三模型对比；同时用 `10000_3 + 0916` 构建 **3,680 条金标准**（PMID 切分）。
- **2026-10-10 ~ 10-12**：1008 批 998 条人工标注 → 纯续训失败（85.03%）→ **混合训练 23,712 条成功（91.58%，`checkpoint-737`）**。
- **2026-10-29 ~ 11-06**：1028 批（612 行）、1101 批（清洗 333 条）→ `mix2`（22,716）、`mix3`（22,516）；训练脚本已提交旧集群 H200/H100，但 `reports/` **无结果归档**。
- **2026-10-15 起**：证据句抽取产品化（2labels 26,778 条 / 4labels 22,889 条）。

### 3.3 数据口径注意点

1. **无明确定论主导**：训练集占 62.1%，金标准测试集占 62.0%；任何小数据续训若缺少该类，会灾难性遗忘。
2. **简称 / 全称**：`02` 批大量使用疾病简称（uc/ms/ra/sle 等），`0916` 批改为全称；测试集全用全称 → **简称是精度下降主因**（去简称可 +2.97pp）。
3. **实体对覆盖**：基线训练集覆盖金标准测试实体对 82.2%，all2 只有 53.6%，9 个类别差 30–67pp。
4. **标注口径一致性 > 数据量 > 人工程度**：全人工审核的 all1（83.80%）反而低于 AI 扩充基线（90.76%）。
5. **益生菌悖论**：训练中该类从 320 → 1,002 条后召回反降（84.5% → 76.4%）；过采样倍率必须按类分别设置。
6. **同一实体对跨文献标签摆动**属常态（约 41.7–44.2%），不能简单当噪声处理。
7. 结论以 `gold_test.jsonl`（3,680 条）为准；旧 `test.jsonl` 与训练同源，偏高约 2pp。

---

## 4. 训练 / 评估 / 推理流水线

### 4.1 环境依赖（版本锁定，勿随意改动）

| 组件 | 版本/要求 |
|---|---|
| Python | **3.12**（`flash-linear-attention` 硬性要求） |
| torch / triton | 2.6.0 + triton 3.2.0（自带 CUDA 12.4 运行时） |
| ms-swift | 4.5.2 |
| transformers | 5.16.1（Qwen3.8 需 ≥ 5.8/5.9） |
| peft / trl / datasets / accelerate | 0.19.1 / 0.29.1 / 4.8.4 / 1.14.0 |
| flash-linear-attention / fla-core | 0.5.2（Qwen3.8 GatedDeltaNet 线性注意力，必装） |
| liger-kernel / deepspeed | 0.8.2 / 0.19.6 |
| compressed-tensors | 0.15.0.1（FP8 权重加载） |
| flash-attn / causal-conv1d | 可选（默认 `ATTN_IMPL=sdpa` 不依赖，省编译） |

清单文件：`requirements.txt`（pip）、`environment.yml`（conda）；一键部署脚本 `setup.sh`（在线）/ `offline_pack/install_offline.sh`（离线，包缺失）。

### 4.2 训练

- 入口：根目录 `train_lora.sh`（真正执行 `swift sft`，所有参数可用环境变量覆盖）；Slurm 包装：`train_lora_slurm.sh`、`train_lora_mix_slurm.sh`、`train_lora_mix2/mix3(_h100)_slurm.sh` 等。
- 关键超参（历史最优路径）：
  - LoRA `rank=8`、`alpha=32`、`target_modules=all-linear`；
  - `torch_dtype=bfloat16`、`attn_impl=sdpa`、`gradient_checkpointing=true`、`use_liger_kernel=true`、`add_non_thinking_prefix=true`、`loss_scale=ignore_empty_think`；
  - 全局 batch = `NPROC_PER_NODE × per_device_bs × grad_accum`（2×1×16 = 32）；
  - **max_length 1024 是 80GB 卡的临界值**（H100 版脚本保守降到 512）；
  - 基线：LR 1e-4、2 epoch（1,288 步，2×A800 约 6.4h）；mix：LR 5e-5、1 epoch（737 步，约 3h51m）。
- **显存硬约束**：FP8 权重在训练时反量化为 BF16，**每卡驻留约 54.8GB 权重**；ZeRO-3 在 A800+FP8 反量化路径下不参与分片（实测），因此**单卡必须 80GB**（A100 40GB 不可用于 27B 训练）；OOM 根因是 `fla` 的 `chunk_gated_delta_rule_bwd` 内核，**加卡不解决**，只能降 max_length。
- 训练产物目录结构：`output/<任务名>/v0-YYYYMMDD-HHMMSS/checkpoint-*/`（`scripts/pick_best_ckpt.sh` 按 eval_loss 选最优点）。

### 4.3 评估

```bash
# 1) 批量推理（加载 LoRA）
swift infer --model ./Qwen3.8-27B-FP8 --adapters <ckpt> \
  --val_dataset ./data/gold_test.jsonl --load_data_args false \
  --stream false --enable_thinking false --max_new_tokens 64 --temperature 0 \
  --result_path ./output/test_pred.jsonl
# 2) 统计准确率/类召回/混淆 + 输出 *_detail.jsonl
python scripts/calc_acc.py ./data/gold_test.jsonl ./output/test_pred.jsonl
# 3) P/R/F1、macro/weighted 汇总对比
python scripts/calc_full_metrics.py base:output/xxx_detail.jsonl mix:output/yyy_detail.jsonl
```

Slurm 包装：`eval_1008_slurm.sh`（单卡，默认 test.jsonl）、`infer_eval_gold_slurm.sh`（金标准三模型对比）、`infer_eval_slurm.sh`、`infer_eval_fixed_slurm.sh` 等。

### 4.4 生产推理与证据句

```bash
# 1) 05 原始 CSV → 推理 JSONL + pairs 映射表（支持分片）
python scripts/convert_cartesian_infer.py --csv data/infer_input.csv --out data/infer_0921 --shard-id K --shard-total N
# 2) Slurm 分片批量推理（单卡；06 号 44 万对约 25–30h，02 号 169 万对约 95–110h → 必须分片）
FILE_ID=06 SHARD_ID=0 SHARD_TOTAL=10 sbatch infer_0921_slurm.sh
# 3) 结果回写 PMID/病原/疾病（必须用原始 index 对齐）
python scripts/parse_infer_result.py --pred <pred.jsonl> --pairs <pairs.csv> --out <result.csv>
# 4) 证据句：build_evidence_input.py → 基座模型 swift infer（--max_new_tokens 256，不加 adapters）
#    → merge_evidence.py → integrate_evidence.py（xlsx）
```

吞吐参考：约 500 token/对，单卡 A800 约 2,000 token/s；集群单作业最长 7 天（旧集群 72h，分片脚本即为此设计）。

### 4.5 已踩过的坑（务必遵守）

1. **必须混合训练**：只喂新增小数据会灾难性遗忘（998 条纯续训：90.76% → 85.03%）。
2. **少数类过采样按类分别设倍率**：益生菌一刀切 ×6 会让该召回下降，mix3 改为「益生菌 ×1、其余 ×6」。
3. **不要靠加卡解决 80GB 单卡 OOM**：纯 DDP 每卡仍持完整权重，要么 80GB 卡、要么降 max_length。
4. **提示词/标签列表逐字一致**，否则训练-推理分布偏移。
5. **推理 `--max_new_tokens 64`、`temperature 0`、`enable_thinking false`**；解析失败计入错误。
6. **index 对齐**：推理结果必须用原始 `index` + 同源 `_pairs.csv` 回写，重新编号会导致 PMID 与摘要错位（项目踩过）。
7. **评估以 gold_test 为准**，不要拿同源旧 test 当泛化指标。

---

## 5. 实验结论

### 5.1 结果总表

| 版本 | 训练数据 | 起点 | 金标准 3,680 准确率 | macro-F1 | 旧 test 2,569 |
|---|---|---|---|---|---|
| 基线 `checkpoint-1200` | `train.jsonl` 20,718（2 epoch，LR1e-4） | 基座 | **90.76%** | 82.45% | **93.11%**（2392/2569） |
| all1（二代，全人工） | 金标准 train 20,960 | 基座 | 83.80% | 71.2% | 88.4%* |
| all2（二代，去简称） | 15,884 | 基座 | 86.77% | 73.2% | 87.9%* |
| 纯 998 续训 | 998（无明确定论 0 条） | ckpt-1200 | 85.03% | — | 83.57% |
| **mix（当前最优）** | 23,712（20,718 + 998×3） | ckpt-1200 | **91.58%** | **83.18%** | 88.05% |
| mix2 | 22,716（+1101×6） | ckpt-737 | 未归档 | — | — |
| mix3 | 22,516（益生菌×1、其余×6） | ckpt-737 | 未归档 | — | — |

\* 为 9/18 一代 all1/all2 的旧 test 数字；9/20 二代重训只用金标准评估。

### 5.2 归因结论

1. **all1 低于 all2**：疾病简称污染（02 批独有 3,656 行、227 个疾病名与测试 0 共享）→ 去简称后 +2.97pp。
2. **all2 低于基线**：实体对覆盖不足（基线 82.2% vs all2 53.6%）+ 训练量少 37%。
3. **标注口径一致性 > 数据量 > 人工审核比例**：全人工不必然更好，多批人工拼接若口径不一致反而互相抵消。
4. **益生菌悖论**：补充数据中 35% 用简称、经典乳酸菌占 70%（测试集 56%），增加样本≠提升召回。
5. 同 PMID 同实体对标注一致率 92.5%，推翻"40% 实体对冲突"的早期归因。

### 5.3 弱类与遗留问题（mix 在金标准上的各类召回）

| 类别 | 召回 |
|---|---|
| 干预验证 | 96.15% |
| 无明确定论 | 94.61% |
| 机制研究 | 92.94% |
| 人群统计 | 92.31% |
| 转述结论 | 90.68% |
| 共存案例 | 86.03% |
| **否定** | **83.95%** |
| **益生菌** | **83.78%** |
| **提示性关联** | **77.39%** |
| **无法判定** | **58.18%** |

**未解/未完成**：
- 弱类（无法判定 / 提示性关联 / 否定 / 益生菌）无系统性优化；幽门螺杆菌在益生菌类未定向补样本。
- 合训（ten_class + 10000_3/0916 合并）是报告推荐但**未做**的下一步。
- 按新口径重标测试集、1024 截断率统计未做。
- mix2/mix3 训练结果未归档（只有脚本，`reports/` 无对应报告）。
- 0918/0920 两份报告结论矛盾且未回改。
- 人工评估（human_eval_100）无真值，无法算分。

---

## 6. 新集群适配评估（实测）

### 6.1 新集群资源与实测结果

| 项目 | 实测/文档结果 |
|---|---|
| 集群 | `public_cluster_rocky_8`，Slurm 22.05.8；53 节点 / 3,504 CPU 核 / 34 GPU；单作业最长 **7 天**；Fairshare 调度、QoS 仅 `normal` |
| 分区 | `cpu`（20×48 核）、`tai`（20×64 核）、`gpas`（8×96 核，**仅限 8 个指定账户，mayue 不可用**）、`a800-8`（gpu1/3/4，各 8×A800 80GB，112 核）、`a800-2`（gpu6，2×A800 80GB，64 核）、`a100-8`（gpu2，8×A100 **40GB**，96 核） |
| 训练可用卡 | **a800-2 的 gpu6 = 2×A800 80GB PCIe（与旧集群 2×A800 完全等价）**；a800-8 可扩到 8×A800/节点（实测 2 节点在忙、gpu4 空闲）；**A100 40GB 装不下 27B 训练权重，不可用于训练** |
| GPU 驱动 | 595.84（兼容 torch 2.6.0+cu124）；`nvcc` 在 `/opt/app/cuda/13.2/bin`（不在默认 PATH；sdpa 方案不需要编译） |
| 登录节点 | `workstation`（LXC 容器），24 核 cgroup 配额 / 300GiB 内存 / **无 GPU**；Rocky 8.10 |
| 网络 | **登录节点可联网**（直连 ModelScope 实测约 27MB/s；走 DSH 代理仅约 6.9MB/s，下载时建议清代理变量）；**计算节点无外网** |
| Python / conda | 系统 Python 3.6.8；`/opt/app/anaconda3`（conda 4.12.0 / Python 3.8.8）**只读不可写** → 需在 `~/run/qwen_conda` 自建环境 |
| 其他软件 | Singularity-CE 4.3.5；无 docker/podman；module 系统基本只有 gcc；CUDA 11.2 / 13.2 |
| 存储 | `/home` NFS 可用约 736T；`/tmp` 为 187G tmpfs（重启丢失）；另有 `/public`、`/sa_data`、`/groups` |
| 内存调度 | 所有节点 `RealMemory=1`、`DefMemPerNode=UNLIMITED` → **内存维度不参与调度约束**，需自行估算避免节点 OOM |
| 实测动作 | `sbatch`/`srun` 正常（已跑 2 个 <3 分钟探针作业）；`sbatch`/`sinfo`/`squeue` 可用 |

### 6.2 旧集群 → 新集群映射

| 旧集群 | 新集群对应 |
|---|---|
| `hp_a800`（2×A800 80GB，训练/评估主力） | `a800-2`（gpu6，2×A800 80GB，最等价）或 `a800-8`（gpu1/3/4） |
| `gpu_h200`（141GB，mix3 首选） | **无**；用 A800 80GB，max_length 保持 1024 需实测，保守用 512 |
| `gpu_h100`（80GB，mix3 备选） | `a800-8`/`a800-2`（同为 80GB，max_length 512 方案可直接复用） |
| 旧环境 `~/run/qwen_conda/envs/qwen` | 可**原样复用路径**：在新集群把 Miniconda 装到 `~/run/qwen_conda` 并建 `qwen` 环境 → 19 个脚本的 Python 定位逻辑无需修改 |
| 旧集群 72h 作业时限 | 新集群 7 天，长任务可放宽；分片策略仍建议保留 |

### 6.3 迁移改造点

1. **分区名**：24 个脚本的分区名需替换（`hp_a800` 出现在 22 个脚本中，`gpu_h200` 与 `gpu_h100` 各 1 个脚本）→ `a800-2`/`a800-8`。
2. **Python 定位**：19 个脚本硬编码 `$HOME/run/qwen_conda/envs/qwen/bin/python`（另有 `/data/home/$USER`、`/data/run01/$USER` 回退）→ 若按 6.2 安装则无需改；否则需改公共片段。
3. **`setup.sh` 的 conda 搜索路径**不含 `/opt/app/anaconda3`（且该目录只读）→ 需补路径或直接用自建 Miniconda。
4. **`train_lora_mix3_slurm.sh` 与 `_h100` 版共用同一 `OUTPUT_DIR`** → 只跑一个。
5. **Windows 路径**：`scripts/integrate_evidence.py` 等多处 `d:/` / `c:\Users` 需改为相对路径（仅数据构建/整合环节受影响）。
6. **文档**：`docs/DEPLOY_AND_INFER.md` 的分区表、模型/数据路径需更新为新集群。
7. **NCCL**：单节点训练无需 IB 配置；`srun` 不依赖 MPI（集群 MPI 默认 none 不影响 ms-swift/torchrun）。
8. **存储配额**：新集群 `/home` 池剩余 736T，但个人配额不明；权重 30.89GB + 环境（约 8–10GB）+ checkpoint/输出需预留约 50GB+；合并 BF16 全模型（约 55GB）需谨慎。

---

## 7. 当前阻塞项（按优先级）

| # | 阻塞项 | 说明 | 解除方式 |
|---|---|---|---|
| 1 | **LoRA checkpoint 缺失（最关键）** | `checkpoint-1200`（基线，8 个脚本引用）、`checkpoint-737`（当前最优）均不在目录；无法复现 90.76%/91.58%，也无法"继续训练" | ① 从旧集群备份上传 `output/`；② 若无备份，从基座重训基线（2×A800 约 6–7h）再续训 |
| 2 | **基座权重缺失** | `Qwen3.8-27B-FP8/` 82 文件 / 30.89GB | ModelScope 下载（已确认可用，含 crc32 校验脚本） |
| 3 | **Python 3.12 环境缺失** | 新集群无现成环境；`/opt/app/anaconda3` 只读 | 在 `~/run/qwen_conda` 自建（约 0.5–1h） |
| 4 | **生产推理输入缺失** | `data/infer_0921_*.jsonl` 与上游 05 CSV 均无 | 需上游提供 05 原始 CSV 后重新生成 |
| 5 | 上游原始标注表部分缺失 | `10000_3`/`02`/`0916` CSV 等 | 不影响训练评估；如需重跑数据构建需补 |

---

## 8. 建议路线图

| 阶段 | 内容 | 预计 |
|---|---|---|
| **P0** 环境 | `~/run/qwen_conda` 装 Miniconda + Python3.12 + torch2.6.0-cu124 + `requirements.txt`（sdpa，不编译 flash-attn）；`python scripts/check_env.py` 自检 | 0.5–1h |
| **P1** 权重 | ModelScope 下载 82 文件 / 30.89GB → `scripts/verify_model.py` crc32 校验 | 0.5h（直连约 27MB/s） |
| **P2** 基线复现 | 有 ckpt-1200 → `gold_test` 评估应复现 **90.76%**（验收标准）；无 → 2×A800 重训基线（约 6–7h）+ 评估 | 0.5h / 7h |
| **P3** 续训 | mix3 或新数据（约 700 步，2×A800 约 4h）+ gold 评估，与 91.58% 对比 | 4–5h |
| **P4** 生产推理/证据句 | 需先补 `infer_0921` 输入（上游 05 CSV） | 视数据 |
| 并行 | 脚本迁移改造（分区/Python 路径/输出目录）、统一评估口径（test / test_fixed / gold）、初始化 git | 半天 |

**新集群验收标准**：`eval gold_test` 能复现基线 90.76% ⇒ 说明新集群环境与旧集群等价，可开始训练新版本。

---

## 9. 项目当前状态与目录约定（2026-12-14）

- 原目录 `/home/mayue/PathoAIDB` 已**原地重命名**为 `/home/mayue/PathoAIDB_Original_Version`（1783 个条目、502MB、哨兵文件 inode 均未变，gold md5 复核通过）。
- 已新建 `/home/mayue/PathoAIDB_Optimized_version`（**当前为空**；后续训练/测试/微调时，只把原版中需要的代码、数据、脚本等搬入，保持整洁与一致性）。
- **暂不搬运任何文件**；原版目录保持原样作为参考。
- 新集群上：尚未安装 Python 环境、未下载模型权重、未提交任何训练/评估作业（仅做过 2 个只读探针作业，已结束）。
- 搬运约定：保持原版相对目录结构（`data/`、`scripts/`、`output/`、权重目录与训练脚本同级），这样脚本内的 `./data/...`、`./Qwen3.8-27B-FP8` 等相对路径可直接复用。
- 本文件 `Agents.md` 位于原版根目录，作为项目交接与后续 Agent 上下文文档。

---

## 10. 待确认事项

1. 旧集群训练产物（`output/` 下 `checkpoint-1200`、`checkpoint-737` 等）**是否有备份可上传**？这决定先复现还是先重训。
2. 基座权重（30.89GB）是由负责人上传，还是在新集群从 ModelScope 下载？
3. 下一阶段优先级：环境+权重+基线复现 / 直接续训 mix3 / 生产推理 / 数据与脚本整治。

---

## 附录 A：关键文件索引

| 文件 | 作用 |
|---|---|
| `scripts/csv2jsonl.py` | `ten_class_*.csv` → `train/dev/test.jsonl`（提示词模板源头） |
| `scripts/build_gold_split.py` | 从人工标注池按 PMID 70/10/20 切金标准（含防泄漏训练集构建；含 Windows 路径） |
| `scripts/build_data_all.py` | 9 月 all1/all2 消融数据构建（+`[E1]/[E2]` 实体标记） |
| `scripts/build_mix_train.py` / `build_mix2_train.py` / `build_mix3_train.py` | 三版混合训练数据构建（过采样倍率不同） |
| `scripts/convert_cartesian_infer.py` | 05 原始 CSV → 推理 JSONL + `_pairs.csv`（支持分片；`index` 溯源） |
| `scripts/parse_infer_result.py` | 推理结果 `response` → 预测类别，按 `index` 回写 PMID/病原/疾病 |
| `scripts/split_infer_jsonl.py` | 大推理输入按行切分（保留 index） |
| `scripts/merge_evidence.py` / `integrate_evidence.py` | 证据句合并 / 整合为 xlsx（后者含 Windows 路径，需改） |
| `scripts/calc_acc.py` | 准确率 + 类召回 + 混淆 + `_detail.jsonl` |
| `scripts/calc_full_metrics.py` | P/R/F1、macro/weighted 多版本对比 |
| `scripts/verify_model.py` | 按 `Qwen3.8-27B-FP8/crc32.txt` 校验 82 个权重文件 |
| `scripts/pick_best_ckpt.sh` | 按 `eval_loss` 从输出目录选最佳 checkpoint |
| `scripts/check_env.py` | 环境四项自检（Python/GPU/依赖/模型） |
| `scripts/download_model_local.py` | ModelScope 直连下载器（断点续传；原用于本地下载） |
| `train_lora.sh` | 训练真正入口（环境变量覆盖全部超参） |
| `train_lora_slurm.sh` | 基线训练 Slurm（读 `data/train.jsonl`，2×A800） |
| `train_lora_mix_slurm.sh` | mix 训练（ckpt-1200 起点 → 91.58% 最优） |
| `train_lora_mix2_slurm.sh` / `train_lora_mix3_slurm.sh` / `train_lora_mix3_h100_slurm.sh` | 后续混合训练（ckpt-737 起点） |
| `eval_1008_slurm.sh` | 评估入口（swift infer + calc_acc） |
| `infer_eval_gold_slurm.sh` | 金标准三模型对比评估 |
| `infer_0921_slurm.sh` / `infer_0921_rest_slurm.sh` | 生产批量推理（FILE_ID / SHARD 分片） |
| `infer_evidence_2labels_slurm.sh` / `infer_evidence_4labels_slurm.sh` | 基座证据句抽取 |
| `merge_lora.sh` | LoRA 合并为 BF16 全量模型（约 55GB） |
| `setup.sh` / `hpc_check.sh` | 在线环境部署 / 旧 Windows 上传完整性检查（后者迁移后基本弃用） |
| `docs/DEPLOY_AND_INFER.md` | **最权威的交接部署文档**（数据/训练/推理/验收清单） |
| `docs/infer_format.md` | 推理输入 JSONL 格式与提示词硬约束 |
| `reports/1008数据继续训练报告_20261012.md` | 当前最优 mix 的完整实验报告 |
| `reports/`（其余 docx/html/日志） | 三模型对比、精度下降归因、数据增强、训练偏差分析、human eval 分析 |

## 附录 B：常用命令速查（迁移到新集群后）

```bash
# 环境
source ~/run/qwen_conda/etc/profile.d/conda.sh && conda activate qwen
python scripts/check_env.py

# 下载权重（登录节点；建议绕过代理直连）
env -u http_proxy -u https_proxy -u all_proxy python scripts/download_model_local.py
python scripts/verify_model.py

# 训练（分区按新集群修改后）
sbatch --partition=a800-2 --gres=gpu:2 train_lora_mix3_slurm.sh

# 评估（gold_test 验证集）
ADAPTER_DIR=./output/.../checkpoint-XXX TEST_DATA=./data/gold_test.jsonl \
  RESULT=./output/gold_pred.jsonl sbatch eval_1008_slurm.sh

# 指标汇总
python scripts/calc_full_metrics.py base:output/base_detail.jsonl mix:output/mix_detail.jsonl

# 作业监控
squeue -u $USER ; sacct -S today ; seff <jobid>
```

> 注：以上为新集群迁移后的目标命令；当前脚本内的分区名、Python 路径需按第 6.3 节先改造。

---

## 8. v2 流程（2026-12-22 起，主流程）

> 背景与决策：[docs/OPTIMIZATION_CHANGES.md](docs/OPTIMIZATION_CHANGES.md)；实验记录：[docs/EXPERIMENTS_V2.md](docs/EXPERIMENTS_V2.md)。

- **数据**：`data_v2/`（29,097 对 / 13,201 PMID，纯摘要；train/val/test = 20,239/2,819/6,039，全局 PMID+摘要簇分层 70/10/20，test 锁）。由 `scripts/build_data_v2.py` 从银标 4 表（审核通过=是）+ `data/ten_class_*.csv` + 人工批次 1008/1028/1101 重建；同 seed 重建产物字节一致（已校验）。
- **评测**：`scripts/eval_scorecard.py`（Acc/Macro-F1/Weighted-F1/MCC + bootstrap 95% CI + McNemar + 分类别/混淆/分层/parse 失败）；`reports/v2/` 归档；E0 基座 zero-shot：Acc 38.57% / Macro-F1 30.91% / MCC 0.2880。
- **训练**：`configs/*.yaml` + `scripts/sft_with_metrics.py`（注册 `macro_f1` 生成式验证指标）+ `train/train_v2_slurm.sh`；val Macro-F1 早停/选模（`early_stop_interval=2`，`load_best_model_at_end=true`）；seed=42；`truncation_strategy=left`、`max_length=1024`；`run_meta.json` 记录 git/配置/数据锁。
- **评估**：`eval/eval_v2_slurm.sh`（单 run）、`eval/eval_v2_batch_slurm.sh`（多 run 顺序推理 + 统一对比 Scorecard + 基座）；`BASE_ONLY=1` 基座 zero-shot。
- **门禁与自测**：`python scripts/check_gates.py`（16 项：语法/模板/数据/泄漏/test 锁/legacy md5）；`python scripts/selftest_v2.py`（55 项：解析/归一/切分不变量/Scorecard 手算/McNemar/CLI/pick_best_ckpt/YAML 展开）；CI 跑门禁+自测。
- **旧流程**：`data/`、`gold_*`、`train_lora*.sh`、`eval_slurm.sh` 保留为 legacy 对照；旧 gold_test 有 2,351/3,680 对已落入 v2 train，旧指标不可与 v2 直接比较。
