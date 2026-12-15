# 优化版目录搭建说明（从原版搬运记录）

> 日期：2026-12-15
> 原版目录：`/home/mayue/PathoAIDB`（保持原样，未修改；用户已于 12-15 将其从 `PathoAIDB_Original_Version` 改回此名）
> 优化版目录：`/home/mayue/PathoAIDB_Optimized_Version`（本文档所在仓库）
> 原则：只搬运重新训练 / 测试 / 微调所需的代码、数据、文档；一次性分析脚本、旧集群实验脚本、无关文件不入库。

---

## 1. 已搬运内容

### 1.1 模型权重（移动，非复制）

| 来源 | 去向 | 说明 |
|---|---|---|
| `/home/mayue/run/models/Qwen3.8-27B-FP8` | `./Qwen3.8-27B-FP8/` | 82 文件 / 66 safetensors / 约 29G；CRC32 已校验通过（原中转目录已清空） |

### 1.2 数据（`data/`，23 个文件，约 277MB，md5 已与原版逐一核对）

| 类别 | 文件 |
|---|---|
| 基础训练/验证/测试 | `train.jsonl`(20718)、`dev.jsonl`(2595)、`test.jsonl`(2569) 及上游 `ten_class_{train,dev,test}.csv` |
| 金标准测试集 | `gold_dev.jsonl`(2009)、`gold_test.jsonl`(3680)、`gold_md5.txt` |
| 修正测试集 | `test_fixed.jsonl`、`test_fixed_changes.csv` |
| 续训数据 | `finetune_1008_train.jsonl`(998)、`finetune_1101_train.jsonl`(333)、`finetune_mix_train.jsonl`(23712)、`finetune_mix2_train.jsonl`(22716)、`finetune_mix3_train.jsonl`(22516) |
| 人工标注原始表 | `manual_1008.xlsx`(998)、`1028_integrated.xlsx`(612)、`1101_labeled.xlsx`(469) |
| 人工审核 | `human_eval_100.jsonl`、`human_eval_pred.jsonl`、`随机抽样_未入数据集_100条.json` |
| 示例/说明 | `train_example.jsonl` |

### 1.3 代码

**根目录入口/配置**：`train_lora.sh`、`train_lora_slurm.sh`、`train_lora_mix_slurm.sh`、`train_lora_mix2_slurm.sh`、`train_lora_mix3_slurm.sh`、**`eval_slurm.sh`（由旧 `eval_1008_slurm.sh` 改名）**、`infer_gold_base_slurm.sh`、`infer_human_eval_slurm.sh`、`infer_0921_slurm.sh`、`merge_lora.sh`、`infer_test.sh`、`setup.sh`、`download_model.sh`、`requirements.txt`、`environment.yml`、`.gitignore`（重写）、`.gitattributes`（新增）

**`scripts/`（21 个）**：
`csv2jsonl.py`、`build_gold_split.py`、`build_mix_train.py`、`build_mix2_train.py`、`build_mix3_train.py`、`finetune_1008_to_jsonl.py`、`clean_1101.py`（原 `_clean_1101.py`，去掉下划线前缀）、`build_test_fixed.py`、`convert_cartesian_infer.py`、`split_infer_jsonl.py`、`parse_infer_result.py`、`calc_acc.py`、`calc_full_metrics.py`、`pick_best_ckpt.sh`、`check_env.py`、`verify_model.py`、`download_model_local.py`、`gen_md5_manifest.py`、`token_stats.py`、`human_eval_to_jsonl.py`、`make_review_csv.py`

**`scripts/env_patches/`（2 个，新集群部署兼容补丁；现已移至 `env/patches/`）**：
`fix_deepspeed_torch26_schema.py`、`fix_transformers_fp8_tp_plan.py`（详见 `docs/ENV_DEPLOY_NOTES.md`）

### 1.4 文档

- `Agents.md`（项目理解/交接报告）
- `docs/ENV_DEPLOY_NOTES.md`（新集群环境部署记录）
- `docs/DEPLOY_AND_INFER.md`、`docs/infer_format.md`
- `reports/`（历史实验报告，约 1.9MB）

---

## 2. 未搬运内容及原因

| 类别 | 具体文件 | 原因 |
|---|---|---|
| 一次性分析/诊断脚本（约 40 个） | `scripts/_*.py`（除 `_clean_1101.py`）、`gold_attribution*.py`、`analyze_data_shift.py`、`analyze_probiotic_dirty.py`、`export_40k_excel.py`、`win_ocr.ps1`、`_idx_map.json`、`__pycache__/` | 上一位负责人的探索/排查/出图脚本，非训练/测试主流程所需，且含旧 Windows 路径 |
| 旧实验专用 Slurm 脚本 | `train_lora_1008_slurm.sh`、`train_lora_all1(_gold)_slurm.sh`、`train_lora_all2(_gold)_slurm.sh`、`train_lora_mix3_h100_slurm.sh`、`infer_test_slurm.sh`、`infer_test_baseline_slurm.sh`、`infer_eval_slurm.sh`、`infer_eval_fixed_slurm.sh`、`infer_eval_gold_slurm.sh`、`infer_0921_rest_slurm.sh`、`hpc_check.sh`、`scripts/convert_bf16_slurm.sh` | 旧集群消融实验/一次性任务/旧上传校验；新集群重训不需要（功能已被保留脚本覆盖） |
| 证据句抽取产品线 | `data/evidence_06_*.jsonl`（3 个，约 207MB）、`data/evidence_2labels.xlsx`、`data/evidence_4labels.xlsx`、`scripts/build_evidence_input.py`、`scripts/merge_evidence.py`、`scripts/integrate_evidence.py`、`infer_evidence_*.sh` | 属于独立的推理产品线，数据体积大且与本次分类模型重训无关；需要时从原版一次性拷贝 |
| 消融实验数据构建脚本 | `scripts/build_data_all.py`、`scripts/build_data_all_v2.py` | 构建 all1/all2 消融数据集，不在当前重训主线；且其上游 `02_split_4000.csv`/`0916_...csv` 不在本目录 |
| 无关/杂项文件 | 原版中名为「空格」的目录（deepspeed-0.19.6 源码，15MB）、`data/img_v3_*.jpg`、`data/Model_Training_src.pptx`、`data/probiotic_audit/`、`package.json`、`package-lock.json`、旧 `README.md`、旧 `.gitignore` | 与训练/测试无关、历史残留或将被重写 |
| 转发模型相关工具 | `scripts/fp8_to_bf16.py`、`scripts/convert_bf16_slurm.sh` | 当前训练路线为纯 DDP 直接用 FP8 权重，不做 BF16 转换；需要 ZeRO-3 时再从原版取 |

> 如需补回上述任意内容，可从 `/home/mayue/PathoAIDB` 直接 `cp`。

---

## 3. 原始 silver-standard 数据（未复制）

`/home/mayue/PathoAIDB_silver-standard_data/` 下现有：
`标注结果_新体系_含原文10000_3.csv`、`标注结果_新体系_含原文5000_1.csv`、`标注结果_新体系_含原文5000_2.csv`、`标注结果_4000条_1.csv`、`csv_files.zip`（约 600MB）。

- 该目录**未复制**进本仓库（体积大，且已在独立目录）；
- 后续若需用其重建训练/金标准数据，建议数据构建脚本通过参数/路径读取该目录（在脚本适配阶段处理），不入 Git。

---

## 4. 校验结果（复制时）

- `data/` 已复制 23 个文件 md5 与原版全部一致（23/23 OK）；
- `scripts/` 已复制 21 个文件 md5 与原版全部一致（21/21 OK）；
- 权重 82 文件 / 66 safetensors / 29G，CRC32 已通过（见 `docs/ENV_DEPLOY_NOTES.md`）。

---

## 5. 新集群适配改动摘要（2026-12-15）

| 类别 | 改动 |
|---|---|
| 分区/卡型 | 训练脚本：`hp_a800`/`gpu_h200` → **`a800-2`** + `--gres=gpu:a800:2`（2×A800 80GB）；评估/推理脚本：→ **`a800-8`** + `--gres=gpu:a800:1` |
| 环境定位 | 所有 Slurm 脚本的 python 查找改为 `$HOME/run/qwen_conda/envs/qwen/bin/python`（首选）＋ `~/miniconda3` 等本地回退；`train_lora_slurm.sh` 的 conda 查找同步 |
| 起点 checkpoint | 不再写死旧 `v0-*/checkpoint-1200/737`；`train_lora_mix*` / `eval_slurm.sh` / `infer_*` 改为用 `scripts/pick_best_ckpt.sh` 自动选输出目录中 `eval_loss` 最低的 checkpoint（可 `ADAPTERS=`/`ADAPTER_DIR=`/`OUTROOT=`/`START_ROOT=` 覆盖）|
| 脚本改名 | `eval_1008_slurm.sh` → `eval_slurm.sh`（默认评估 `gold_test.jsonl`，旧测试集用 `TEST_DATA=./data/test.jsonl`）|
| GPU 可见性 | 训练脚本 `CUDA_VISIBLE_DEVICES` 改为 `${CUDA_VISIBLE_DEVICES:-0,1}`（保留 Slurm 分配，避免覆盖多作业节点上的分配）|
| 作业时限 | 按任务设置：基线 24h、mix 12h、评估 4h、人工审核 2h、生产推理 72h（新集群上限 7 天）|
| Windows 路径 | `build_mix_train.py`、`build_mix2_train.py`、`build_mix3_train.py`、`build_test_fixed.py`、`build_gold_split.py`、`clean_1101.py`、`gen_md5_manifest.py` 全部改为仓库相对路径 `data/`；`build_gold_split.py` 默认读取 `/home/mayue/PathoAIDB_silver-standard_data`，补充源缺失时跳过并告警；`build_test_fixed.py` 缺修正源时明确报错；`gen_md5_manifest.py` 改为生成核心数据清单 `data/data_md5.txt` |
| 环境补丁 | 新增 `env/patches/`（deepspeed、transformers FP8 两个补丁脚本，自动定位 site-packages）；`env/setup.sh` 重写为新集群一键部署（Miniconda→环境→torch→依赖→补丁→自检）|
| 文档 | 新写 `README.md`；`docs/DEPLOY_AND_INFER.md` 重写为新集群版；`docs/ENV_DEPLOY_NOTES.md` 更新权重落位信息 |
| 行尾符 | `.gitattributes` 统一 LF；`data/test_fixed_changes.csv` 与 reports 下 3 个日志由 CRLF 规范为 LF（内容一致）；其余 data 文件保持原版字节，`gold_md5.txt` 仍校验通过 |
| 其他 | `Agents.md` 保留为历史项目理解报告并在文首补充 2026-12-15 状态更新 |

---

## 6. 目录结构整理（2026-12-15 第二次整理）

为保持根目录整洁，把散落在根目录的脚本按用途归入 `env/`、`train/`、`eval/`、`infer/` 四个文件夹（`git mv` 保留历史），根目录只保留 `Agents.md`、`README.md`、`.gitignore`、`.gitattributes` 以及资产/运行目录（`data/`、`Qwen3.8-27B-FP8/`、`output/`、`logs/`、`docs/`、`reports/`、`scripts/`）。

| 新路径 | 内容 | 来源（原根目录/路径） |
|---|---|---|
| `env/setup.sh` | 环境一键部署 | `setup.sh` |
| `env/requirements.txt` | 锁定依赖 | `requirements.txt` |
| `env/environment.yml` | conda 定义 | `environment.yml` |
| `env/download_model.sh` | ModelScope 下载 | `download_model.sh` |
| `env/download_model_local.py` | 直连下载 | `scripts/download_model_local.py` |
| `env/patches/` | 2 个兼容补丁 | `scripts/env_patches/` |
| `train/train_lora.sh` | 训练入口 | `train_lora.sh` |
| `train/train_lora_slurm.sh` | 基线训练 | `train_lora_slurm.sh` |
| `train/train_lora_mix_slurm.sh` | mix 续训 | `train_lora_mix_slurm.sh` |
| `train/train_lora_mix2_slurm.sh` | mix2 分支 | `train_lora_mix2_slurm.sh` |
| `train/train_lora_mix3_slurm.sh` | mix3 分支 | `train_lora_mix3_slurm.sh` |
| `eval/eval_slurm.sh` | LoRA 评估 | `eval_slurm.sh` |
| `eval/infer_gold_base_slurm.sh` | 基座对照评估 | `infer_gold_base_slurm.sh` |
| `eval/infer_human_eval_slurm.sh` | 人工审核集推理 | `infer_human_eval_slurm.sh` |
| `infer/infer_0921_slurm.sh` | 生产批量推理 | `infer_0921_slurm.sh` |
| `infer/infer_test.sh` | 交互推理测试 | `infer_test.sh` |
| `infer/merge_lora.sh` | LoRA 合并 | `merge_lora.sh` |

**路径适配**：
- 8 个 Slurm 脚本新增「项目根目录定位」逻辑：自动识别 `SLURM_SUBMIT_DIR` 为项目根或其子目录，`cd "$ROOT"` 后使用 `./data`、`./Qwen3.8-27B-FP8`、`./scripts`、`./output`、`./logs` 等相对路径 → 在根目录或子目录 `sbatch` 均可；
- `train/train_lora.sh`、`infer/infer_test.sh`、`infer/merge_lora.sh`、`env/download_model.sh`、`env/setup.sh` 改为按 `BASH_SOURCE` 定位项目根目录（任意 cwd 可运行）；
- `scripts/check_env.py` 的模型目录默认值改为按脚本位置解析（`<repo>/Qwen3.8-27B-FP8`）；
- `env/download_model_local.py` 的 `DEST` 仍解析为项目根目录下的 `Qwen3.8-27B-FP8/`（脚本位于 `env/`，父目录即根）；
- 文档（`README.md`、`docs/DEPLOY_AND_INFER.md`、`docs/ENV_DEPLOY_NOTES.md`）中的命令与目录树同步更新。
