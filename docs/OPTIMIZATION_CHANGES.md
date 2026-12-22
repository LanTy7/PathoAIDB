# PathoAIDB 旧流程问题诊断 → v2 优化落地说明

> 对应诊断文档：`/home/mayue/dsh_test/PathoAIDB_Optimization_docs/PathoAIDB_旧流程问题诊断与优化方案.md`（v1.0，2026-12-22）。
> 本文记录**已落地**的方案 A（统一数据池 + 全局 PMID 重切 + 评测/训练/工程升级）的决策、产物、验证结果与遗留项；
> 实验过程与指标见 [EXPERIMENTS_V2.md](EXPERIMENTS_V2.md)。

---

## 0. 一句话结论

旧流程是能跑通的研究原型，但存在 **评测不独立 / 输入格式与真实分布不一致 / 选模与早停粗放 / 工程不可复现** 四类根因。
v2 用「**纯摘要统一数据池 + 全局 PMID 冻结切分 + Macro-F1 选模/早停 + 带 CI 的 Scorecard + 门禁/配置/实验元数据**」整体替换旧流程；
从零重训后，v2 test（6,039 对、2,641 PMIDs，锁死只读）上的结果与旧 gold_test 数字**不可直接比较**（旧 gold 有 2,351/3,680 对已落入 v2 训练集）。
旧 gold 保留作历史对照。

---

## 1. 关键决策记录（对应诊断文档 §5.2–§5.7 / §6.3）

| # | 决策 | 取值 / 做法 | 依据与影响 |
|---|---|---|---|
| D1 | 数据池构成 | 银标 4 表（**仅实体审核通过=是** 且证据句校验通过）+ ten_class 20,718 行 + 人工批次 1008/1028/**1101** | 按 §5.2 清洗口径；1028 首次纳入；重复键折叠 20,852 对、冲突 261 键仲裁 |
| D2 | 审核过滤口径 | 默认 `clean`（审核通过=是）；保留 `--audit-policy all` 做 E3 对照 | 实测算上审核过滤后池为 **29,097 对 / 13,201 PMID**（文档 4–5 万估算未扣审核/去重，实际银标审核通过仅占 53% 对、跨源重复更多）；如需更大池可跑 all 对照 |
| D3 | ten_class 文本 | 统一替换为银标同 PMID 的 `摘要`（100% 可匹配） | 彻底去掉标题与 `[E1]/[E2]` 标记，与银标/人工/生产输入一致（纯摘要） |
| D4 | 实体归一 | 小写 + 去括号缩写 + 同义词表（`scripts/normalization.py`，含 clean_1101 映射 + 高频无歧义缩写 GBS/MG/AIHA/TINU/HPV/HEV 等）+ 噪声词过滤 | 跨批次/跨体系合并去重；未覆盖的少量碎片化实体保留原样（人工批次 production-like 噪声） |
| D5 | 去重与冲突仲裁 | key=`(PMID, pathogen, disease)`；优先级 **人工批次(1101>1028>1008) > 新体系银标(10000_3,4000条_1) > 旧体系银标(5000_1,5000_2) > ten_class**；冲突全部记录 | `data_v2/conflicts.jsonl`（261 条）；同标签重复 15,679 键直接折叠 |
| D6 | 切分协议 | 全局 PMID 分组 + **同摘要 PMID 合并为簇** + 按"簇内最稀有标签"分层 + seed=42 + **70/10/20**；test 每类 ≥100 对（不足从 train 调簇，本次 0 次调整） | train/val/test = **20,239 / 2,819 / 6,039** 对；PMID 与摘要零重叠；test 弱类最小为干预验证 101 对、无法判定 119、机制研究 153；test 锁写入 `split_manifest.json`（md5 + PMID 清单） |
| D7 | 旧 gold 处理 | 降级为历史对照；不用于训练、不用于 v2 主指标 | 审计：旧 gold_test 3,680 对中 3,290 在 v2 pool（**2,351 在 v2 train**、328 val、611 test）→ 旧指标被训练污染，不可再作独立测试；如需外部对照，后续可留出旧 PMID 子集（代价是训练数据更少） |
| D8 | 主指标 | **Macro-F1 + Accuracy**；Weighted-F1、MCC 辅助；bootstrap 95% CI（1000 次）；McNemar 配对精确检验；分类别 P/R/F1；10×10 混淆矩阵；分层 unseen_pair / multi_pair / token 长度桶 / parse 失败率 | `scripts/eval_scorecard.py`；v2 test 中 unseen_pair 占 27.5%、multi_pair 占 78.2%（贴近生产多对摘要分布） |
| D9 | 训练选模 | `predict_with_generate` 生成式验证 → 自定义 `macro_f1` 指标（同时输出 accuracy/weighted_f1/parse_fail_rate）→ `metric_for_best_model=macro_f1`、`load_best_model_at_end=true`、`early_stop_interval=2` | 替代旧 `eval_loss` 选模；配置见 `configs/*.yaml`；实现见 `scripts/sft_with_metrics.py` |
| D10 | 截断策略 | `truncation_strategy=left`、`max_length=1024` | 纯摘要 p95=727、>1024 仅 0.81%；left 截断保留答案端、不静默丢样；旧默认 `delete` 会静默丢 41.5% 的历史训练样本 |
| D11 | 可复现 | YAML 配置集中；固定 `seed=42`（`data_seed=42`）；训练前写 `run_meta.json`（git commit / 配置 / data_v2 manifest & test 锁 / 环境）；`pick_best_ckpt.sh` 按 `best_model_checkpoint`/eval_macro_f1 选模 | 旧流程无 seed/无配置/无数据版本/无 run 记录 |
| D12 | 类别平衡（E4） | 先做**数据层过采样变体**：`bal_floor900`（24,404 对）、`bal_floor1200`（24,375 对）、`bal_floor2000`（30,162 对）；不采用旧流程"整批 ×3/×6" | 旧 mix3 整批 ×6 导致益生菌召回掉；数据层按类补到下限、不丢大类；类加权 loss 作为 P2 备选（ms-swift 无内置 class_weight，需自定义 loss 插件） |
| D13 | 人工批次偏科 | 仅作为池的一部分（保留后占 5.0%：1008 681、1028 439、1101 333），不做整批重复；缺"无明确定论"由银标/ten_class 补齐 | 避免人工批次的类分布偏科被放大；1028/1101 的弱类样本通过分层切分进入 train/val/test |
| D14 | 人工评测闭环 / 证据句 / 概率化 / 两阶段 | **延后（P2）**：本版先完成 P0/P1（数据、评测、训练选模/早停、seed、平衡对照、base 对照）；概率化（AUROC/AUPRC/ECE）、证据句辅助线、两阶段、人工盲评 κ 在 v2 基线与平衡实验稳定后按需接入 | 与诊断文档路线图一致；接口预留（meta 含 evidence/level/direction，scorecard 可直接扩展概率列） |
| D15 | 旧 `data/` 与旧脚本 | 保留只读作 legacy 对照；`csv2jsonl.py`/`clean_1101.py` 重构后已回归验证输出一致（train/dev/test 字节一致、1101 333 条） | 不破坏旧流程可复现性；新流程全部走 `data_v2/` 与 `configs/*.yaml` |

---

## 2. 问题 → 改动对照表（对应诊断文档 §3 的 7 类问题）

| 诊断问题 | v2 修复 | 产物 / 证据 |
|---|---|---|
| ① 标注噪声 / 口径冲突（审核未通过行仍有 pair、1008/1028 缺无明确定论、批次偏科） | 审核过滤 + 标签合法性 + 证据句校验；冲突仲裁与留档；人工批次并入统一池而非整批复制 | `data_v2/audit_report.md` §1–§4；`conflicts.jsonl`（261 条）；池标签分布：无明确 59.5%、转述 10.2%、共存 8.9%、人群 5.2%、提示性 3.5%、益生菌 3.6%、否定 2.8%、机制 2.5%、无法判定 2.1%、干预 1.8% |
| ② 数据隔离失效（gold_test 与 ten_class 重叠、跨池 PMID 重复、银标与 gold 同源） | 全局 PMID 重切 + 摘要簇合并 + 固定 seed；旧 gold 降级历史对照；test 锁（md5+PMID 清单）与门禁 | 泄漏检查 6 项全 0（`audit_report.md` §5）；旧 gold 审计 §7；`check_gates.py` 12 项数据门禁全过 |
| ③ 输入格式不一致（训练 99.8% 带标题+`[E1]/[E2]`，gold/生产 0%） | 统一纯摘要：银标用 `摘要`；ten_class 用同 PMID 银标摘要；人工批次本就纯摘要；门禁检查 `[E1]/[E2]` 零残留 | `audit_report.md` §2/§8；`check_gates.py`「messages 与常量模板/meta 逐字一致」29,097 条通过 |
| ④ 分布与结构偏移（益生菌 1.5%→4.0%、多标签 16.3% vs 0.2%、unseen pair 17.8%） | 统一池 + 全对保留（同 PMID 多对不拆散）；分层切分；新增 multi_pair/unseen_pair 分层评测 | v2 train 弱类占比接近旧 gold（益生菌 3.6%、无法判定 2.1%、干预 1.8%）；test multi_pair 78.2%、unseen_pair 27.5%；scorecard 分层表 |
| ⑤ 训练策略粗放（无早停/无 seed、eval_loss 选模、整批过采样、1028 闲置、mix2/3 无归档） | val Macro-F1 早停+选模；seed 固定；left 截断；1028 纳入；平衡变体替代整批复制；配置与 run 元数据集中 | `configs/v2_baseline.yaml`、`configs/v2_bal_floor*.yaml`；`sft_with_metrics.py`；`run_meta.json`；`scripts/build_train_variants.py` |
| ⑥ 评测协议不严谨（gold_test 被反复使用、仅硬标签、无 CI/分层/概率） | 新冻结 test；Scorecard（Acc/Macro-F1/Weighted-F1/MCC + bootstrap 95% CI + 分类别 + 混淆矩阵 + 分层 + McNemar + parse 失败率）；旧 gold 对照脚本保留但标明历史 | `scripts/eval_scorecard.py`；`eval/eval_v2_slurm.sh`；`reports/v2/` |
| ⑦ 工程与可复现（配置散落、无数据版本/实验追踪/CI、旧报告归因矛盾） | `configs/*.yaml` YAML 驱动训练；`data_v2` manifest/split_manifest/audit；`run_meta.json`；`scripts/check_gates.py` + `.github/workflows/ci.yml`；统一 `scripts/constants.py`（prompt 单一事实来源）；实验记录 `docs/EXPERIMENTS_V2.md` | 本文档 + `docs/EXPERIMENTS_V2.md`；16 项门禁通过；CI 跑语法+模板一致性 |

---

## 3. 新增 / 修改文件

**新增**

| 文件 | 作用 |
|---|---|
| `scripts/constants.py` | 10 类标签、SYSTEM/USER_TMPL、占位符、`build_messages`、响应清洗与标签解析（单一事实来源） |
| `scripts/normalization.py` | 疾病/病原体同义词表、噪声词、`canonical_entity`、`split_items`、`strip_label_prefix` |
| `scripts/build_data_v2.py` | 构建 `data_v2`：清洗→去重/冲突仲裁→PMID+摘要簇分层切分→token 统计→manifest/audit |
| `scripts/build_train_variants.py` | 构建 E4 类别平衡训练变体（`train_bal_floor{900,1200,2000}.jsonl`） |
| `scripts/eval_scorecard.py` | v2 Scorecard 评测（CI/McNemar/分类别/混淆/分层/对比） |
| `scripts/sft_with_metrics.py` | ms-swift sft 启动器：注册 `macro_f1` 指标 + YAML 展开 + `run_meta.json` |
| `scripts/check_gates.py` | 门禁：语法、模板一致性、数据/泄漏/test 锁/legacy md5 |
| `configs/v2_baseline.yaml`、`configs/v2_bal_floor{900,1200,2000}.yaml`、`configs/smoke_test.yaml` | 训练配置（YAML 驱动） |
| `train/train_v2_slurm.sh` | v2 训练 Slurm 脚本（torchrun 启动，`CONFIG=`/`NPROC_PER_NODE=` 可覆盖） |
| `eval/eval_v2_slurm.sh` | v2 评测 Slurm 脚本（最优 ckpt 或 `BASE_ONLY=1` 基座；scorecard 输出） |
| `eval/eval_v2_batch_slurm.sh` | 多 run 顺序推理 + 统一对比 Scorecard（含基座 zero-shot；`SKIP_EXISTING=1` 复用预测） |
| `scripts/selftest_v2.py` | 55 项组件自测（CI 运行） |
| `scripts/summarize_runs.py` | 汇总 val 曲线（trainer_state）与 test Scorecard |
| `scripts/build_train_audit_all.py` | E3：训练集加入审核未通过对（val/test 不变） |
| `.github/workflows/ci.yml` | CI：语法 + 模板一致性门禁（不含数据） |
| `data_v2/{audit_report.md,manifest.json,split_manifest.json,conflicts.jsonl}` | 数据版本/审计/冲突记录（入 Git；大 jsonl 不入 Git） |
| `docs/EXPERIMENTS_V2.md` | v2 实验记录（配置 → val/test 指标 → 结论） |

**修改**

| 文件 | 改动 |
|---|---|
| `scripts/{csv2jsonl,build_gold_split,build_test_fixed,convert_cartesian_infer,human_eval_to_jsonl,finetune_1008_to_jsonl,calc_acc,calc_full_metrics,parse_infer_result,make_review_csv}.py` | 改为从 `scripts/constants.py` 导入 LABELS/SYSTEM/USER_TMPL/解析函数；清除 11 处重复定义（行为回归验证：`csv2jsonl` 输出与旧 train/dev/test.jsonl 字节一致） |
| `scripts/clean_1101.py` | 复用 `scripts/normalization.py` 映射与清洗函数（输出 333 条不变） |
| `scripts/pick_best_ckpt.sh` | v2：优先 `best_model_checkpoint`，其次 `eval_macro_f1` 最高，再 `eval_loss`；兼容旧按 loss 选模 |
| `.gitignore` | 增加 `data_v2/*` 规则（仅 manifest/audit/split_manifest/conflicts 入 Git） |
| `README.md` / `docs/DEPLOY_AND_INFER.md` | 更新 v2 主流程命令与目录说明，旧流程标注 legacy |

---

## 4. v2 使用流程（命令）

```bash
cd /home/mayue/PathoAIDB_Optimized_Version
source ~/run/qwen_conda/etc/profile.d/conda.sh && conda activate qwen

# 0) 门禁自检（语法/模板/数据/泄漏/test 锁）
python scripts/check_gates.py

# 1) 重建 v2 数据（如需；当前产物已生成，约 40s）
python scripts/build_data_v2.py                       # -> data_v2/
python scripts/build_train_variants.py                # -> data_v2/train_bal_floor*.jsonl（E4 用）

# 2) 训练（YAML 配置驱动；默认 a800-2 ×2 卡；可覆盖分区/卡数）
sbatch train/train_v2_slurm.sh                                          # configs/v2_baseline.yaml
CONFIG=configs/v2_bal_floor900.yaml sbatch train/train_v2_slurm.sh      # E4 变体
NPROC_PER_NODE=8 sbatch -p a800-8 --gres=gpu:a800:8 train/train_v2_slurm.sh   # 整机加速
# 日志: logs/train_v2_<jobid>.log；输出: output/<run>/v0-*/checkpoint-*；run_meta.json 在 output/<run>/

# 3) 评测（test 锁死只读；自动选 best ckpt；输出 scorecard.md/json + 混淆矩阵/逐条明细）
sbatch eval/eval_v2_slurm.sh                                            # output/v2_baseline
OUTROOT=output/v2_bal_floor900 sbatch eval/eval_v2_slurm.sh
BASE_ONLY=1 OUTROOT=output/v2_baseline sbatch eval/eval_v2_slurm.sh     # 基座 zero-shot
# 同表对比（baseline vs 候选）：
OUTROOT=output/v2_bal_floor900 EXTRA_RUNS="v2_baseline=output/eval_v2_baseline/test_pred.jsonl" \
  BASELINE=v2_baseline sbatch eval/eval_v2_slurm.sh

# 4) 手工再评分（已有预测文件时）
python scripts/eval_scorecard.py --test data_v2/test.jsonl --meta data_v2/test_meta.jsonl \
  --run v2_baseline=output/eval_v2_baseline/test_pred.jsonl \
  --run v2_bal_floor900=output/eval_v2_bal_floor900/test_pred.jsonl \
  --baseline v2_baseline --out-md reports/v2/scorecard_xxx.md --out-json reports/v2/scorecard_xxx.json

# 旧流程（legacy，仅历史对照）
sbatch train/train_lora_slurm.sh   # 旧 data/train.jsonl；已不作为主流程
```

> 训练脚本约定：`CONFIG` 指向 `configs/*.yaml`；`NPROC_PER_NODE` 需与 `--gres` 一致（2 卡=2，8 卡=8）；
> `train_v2_slurm.sh` 默认 `--gres=gpu:a800:2`，提交时用 `-p/-gres/-c/--time/--output` 覆盖即可。
> 评估脚本默认在 `a800-8` 单卡；`BATCH_SIZE` 默认 8（OOM 可改 1~4）。

---

## 5. 验收对照（诊断文档 §6.2）

| 验收项 | 状态 | 证据 |
|---|---|---|
| v2 test 与 train/val 的 PMID 交集 = ∅、摘要交集 = ∅ | ✅ | `audit_report.md` §5；`check_gates.py` |
| test 有 per-class 支持度（弱类 ≥100–150） | ✅ | 干预 101、无法判定 119、机制 153、否定 188、益生菌 215、提示性 229、人群 328、共存 512、转述 586、无明确 3,608 |
| test 冻结：有 md5/manifest、改动会被门禁发现 | ✅ | `split_manifest.json.test_lock`；`manifest.json`；`check_gates.py` |
| 评测输出：Acc/Macro-F1/Weighted-F1/MCC + 95% CI + per-class + 混淆矩阵 + 分层 + McNemar | ✅ | `scripts/eval_scorecard.py`（合成测试已验证：perfect/degraded/noisy 三组指标、CI、McNemar、分层、明细） |
| 训练有 val Macro-F1 早停/选模、seed、显式截断、run 元数据 | ✅ | `sft_with_metrics.py`、`configs/v2_baseline.yaml`、`run_meta.json`（待 PoC 与正式 run 实测确认） |
| 模板一致性/无泄漏/数据完整性门禁 + CI | ✅ | `check_gates.py` 16 项通过；`.github/workflows/ci.yml` |
| 旧 legacy 数据/脚本未被破坏 | ✅ | `gold_test/gold_dev` md5 校验通过；`csv2jsonl`/`clean_1101` 回归一致 |
| 数据构建可复现 | ✅ | 同 seed 重建到临时目录，train/val/test/meta/pool/conflicts 及 split_manifest 关键字段**字节一致** |
| 组件自测（不依赖 GPU） | ✅ | `python scripts/selftest_v2.py`：**55 项全过**（解析/归一/去重仲裁/切分不变量/Scorecard 手算/McNemar/CLI/pick_best_ckpt/YAML 展开） |
| 生成式指标与保存的预测一致 | ✅ | 冒烟 `predict.jsonl` 复算 acc=0.6438、macro-F1=0.6422，与训练日志 `eval_accuracy/eval_macro_f1` 完全一致 |
| 基线/平衡/seed 等实验与最终 test 报告 | 🔄 | E0 基座 zero-shot 已出（Acc 38.57% / Macro-F1 30.91%）；E1/E4a 训练已提交；见 `docs/EXPERIMENTS_V2.md` |

---

## 6. 已知限制与后续（P2）

1. **数据池规模**：审核过滤后 29,097 对（并非 4–5 万）；若后续 E3 证明"审核=否"样本有价值，可用 `--audit-policy all` 构建更大池并重切（需重跑基线与对照）。
2. **实体归一覆盖**：人工批次中仍有碎片化实体（如 `myelitis`、`biliary`），未强行映射；后续可做一轮人工别名表。
3. **概率化指标**：AUROC/AUPRC/Top-k/ECE 需 10 标签 likelihood scoring，尚未接入（Scorecard 已预留扩展点）。
4. **类加权 loss**：ms-swift 无内置 class_weight；本版用数据层过采样；如需可在 `sft_with_metrics.py` 注册自定义 loss 插件（`loss_map`）。
5. **人工评测闭环 / 证据句辅助线 / 两阶段**：未在本版 P0/P1 范围；meta 已保留 `evidence/level/direction` 字段便于后续接入。
6. **旧 gold 外部对照**：本版未留出旧 PMID；旧 gold_test 与 v2 train 有 2,351 对重叠，只能作历史参考。
7. **v2 结果与旧数字不可直接比较**：旧 91.58%/90.76% 是在被污染的 gold_test 上；v2 主指标以 `data_v2/test.jsonl` + Scorecard 为准。
