# PathoAIDB v2 实验记录（2026-12-22 起）

> 数据：`data_v2/`（29,097 对 / 13,201 PMID；train/val/test = 20,239 / 2,819 / 6,039；test 锁死只读）。
> 评测：`scripts/eval_scorecard.py` —— **Macro-F1 + Accuracy** 为主指标，附 Weighted-F1、MCC、bootstrap 95% CI（1000 次）、
> 分类别 P/R/F1、10×10 混淆矩阵、分层（unseen_pair / multi_pair / token 长度桶）、McNemar 精确检验。
> 选模/早停：训练期每 200 step 在 **val** 上生成式评估（`predict_with_generate` + 自定义 `macro_f1`），按 val Macro-F1 保存/加载 best ckpt，`early_stop_interval=2`。
> **纪律：test 仅用于最终报告，不参与调参；所有变体在同一冻结 test 上评测并做配对比较。**

配置统一在 `configs/`；每次运行在 `output/<run>/run_meta.json` 记录 git commit、配置、data_v2 manifest/test 锁、seed、环境。
所有正式 run 均保持 **全局 batch=32**（1×A800 用 `grad_accum=32`；2×A800 用 `grad_accum=16`）；1 卡与 2 卡仅数据并行度不同。
（实验原因：2026-12-22 集群 A800 分区满载，仅能申请到 1 卡空闲槽；见 `squeue` 记录。）

---

## 1. 实验矩阵

| 编号 | 目的 | 配置 | 数据 | 关键变量 | 状态 |
|---|---|---|---|---|---|
| **E0** | 基座 zero-shot 参考线 | `BASE_ONLY=1`（无 adapter） | `data_v2/test.jsonl` | — | ✅ 完成（job 1500320） |
| **E1** | v2 纯摘要基线（核心对照） | `configs/v2_baseline_1gpu.yaml`（= `v2_baseline.yaml`，仅 grad_accum 16→32） | `data_v2/train.jsonl` | seed 42；LR 1e-4；rank 8；2 epoch；early stop | 🔄 排队/运行中（job 1500343） |
| **E4a** | 类别平衡：弱类过采样到 ≥1200 | `configs/v2_bal_floor1200_1gpu.yaml` | `data_v2/train_bal_floor1200.jsonl`（24,375 对） | E1 + 平衡数据 | 🔄 排队/运行中（job 1500344） |
| **E4b** | 类别平衡：轻度过采样 ≥900 / 强平衡 ≥2000 | `configs/v2_bal_floor{900,2000}_1gpu.yaml` | `train_bal_floor{900,2000}.jsonl`（22,404 / 30,162 对） | 过采样强度 | 🔄 已提交（job 1500376 / 1500377，排队） |
| **E5** | 选模/早停验证 | 复用 E1/E4 的 val 曲线（`logging.jsonl`） | — | eval_loss vs val Macro-F1 | 🔄 随 E1/E4 自动产出 |
| **E7a** | 随机性稳定性 | `configs/v2_baseline_seed43_1gpu.yaml` | `data_v2/train.jsonl` | seed 43 | 🔄 已提交（job 1500378，排队） |
| **E7b** | 学习率 | `configs/v2_lr5e-5.yaml` | `data_v2/train.jsonl` | LR 5e-5 | ⏳ 待运行 |
| **E7c** | LoRA rank | `configs/v2_rank16.yaml` | `data_v2/train.jsonl` | rank 16（alpha 32） | ⏳ 待运行 |
| **E3** | 审核过滤口径对照（train-only 增广） | `configs/v2_audit_all*.yaml` | `data_v2/train_audit_all.jsonl`（22,974 对 = clean train 20,239 + 审核未通过对 2,735；val/test 不变） | 更多数据 vs 噪声 | ⏳ 待定（低优先） |

> 训练/评测命令与配置说明见 `README.md`、`docs/OPTIMIZATION_CHANGES.md`。
> 冒烟验证（非正式实验）：`configs/smoke_test.yaml`，400 train / 160 val，1×A800，100 step，11.5 min；
> 验证了 macro_f1 指标、生成式验证、best ckpt（`checkpoint-75`，val macro-F1 0.6422）、`pick_best_ckpt.sh`、
> 与 `predict.jsonl` 交叉核对一致（acc 0.6438 / macro 0.6422）、`eval_v2_slurm.sh` 端到端（60 条子集）通过。

---

## 2. 结果（v2 test，6,039 对 / 2,641 PMIDs）

> 待训练/评测完成后填写。所有数字来自 `reports/v2/scorecard_*.md`（由 `eval_scorecard.py` 生成）。
> 基线对比：McNemar 精确检验 + 配对 bootstrap 95% CI；Base zero-shot 作上限参考。

### 2.1 主表

| 模型 | Acc [95% CI] | Macro-F1 [95% CI] | Weighted-F1 | MCC | parse 失败 | 备注 |
|---|---|---|---|---|---|---|
| Base zero-shot (E0) | 38.57% [37.36, 39.81] | 30.91% [29.53, 32.41] | 44.35% | 0.2880 | 0 (0.00%) | 无 adapter；见 `reports/v2/scorecard_E0_base_zero_shot.md` |
| v2 baseline seed42 (E1) | 待填 | 待填 | 待填 | 待填 | 待填 | |
| v2 bal_floor1200 (E4a) | 待填 | 待填 | 待填 | 待填 | 待填 | |
| … | | | | | | |

**E0 Base zero-shot 观察（v2 test，6,039 对）**：
- 主指标：Acc 38.57%、Macro-F1 30.91%、Weighted-F1 44.35%、MCC 0.2880、parse 失败 0。
- 分类别：`无明确定论` P 91.76% / R 38.58% / F1 54.32%；`提示性关联` P 7.71% / R 64.63% / F1 13.78%（被过度预测）；`机制研究` P 20.36% / R 89.54%；`无法判定` 召回 0.00%；`干预验证` F1 23.30%；`转述结论` R 15.70%。
- 主要混淆：无明确定论→提示性关联 922、→人群统计 332、→共存案例 315、→机制研究 285；转述结论→提示性关联 265；共存案例→提示性关联 245。
- 分层：unseen_pair Acc 38.64% / Macro-F1 29.40%（n=1,659）；seen_pair 38.54% / 31.47%；multi_pair 38.72% / 30.32%；single_pair 38.02% / 31.60%；len<512 36.92%、512–1024 41.69%、≥1024 62.50%（n=24）。
- 结论：基座 zero-shot 严重偏向少数学科类，弱类几乎不可用 → LoRA 训练（尤其弱类与类别平衡）有充分提升空间。

### 2.2 训练期 val 曲线（待填）

| step | E1 eval_loss | E1 val Acc | E1 val Macro-F1 | E4a val Acc | E4a val Macro-F1 |
|---|---:|---:|---:|---:|---:|
| 200 | | | | | |
| … | | | | | |

### 2.3 分类别 / 分层 / 混淆（待填）

- 分类别 P/R/F1 与混淆矩阵见 `reports/v2/scorecard_*.md` 与 `output/eval_*/details/confusion_*.csv`。
- 分层：unseen_pair（test 27.5%）、multi_pair（78.2%）、token 长度桶（<512 / 512–1024 / ≥1024）。

---

## 3. 结论与决策（待填）

- [ ] E1 相对 Base zero-shot 的提升幅度与显著性（CI / McNemar）。
- [ ] E4 平衡数据是否提升 Macro-F1（弱类召回代价/收益）；选择最佳过采样强度。
- [ ] 早停/选模：val Macro-F1 最优 step 与最终 test 指标是否一致；与 eval_loss 最低 step 对比。
- [ ] seed / LR / rank 的敏感性。
- [ ] 是否值得尝试 E3（放宽审核过滤）或 P2 项（概率化、类加权 loss、证据句）。
- [ ] 最终推荐模型与 adapter 路径（供生产推理使用）。

---

## 4. 附：运行记录

| run | job id | 配置 | GPU | 起止 | 最优 ckpt | val Macro-F1 | test scorecard |
|---|---|---|---|---|---|---|---|
| smoke | 1500316/1500341 | `configs/smoke_test.yaml` | 1×A800 | 12-22 14:56–15:14 | checkpoint-75 | 0.6422 | 60 条子集 0.7916（仅链路验证） |
| base_eval (E0) | 1500320 | `BASE_ONLY=1` | 1×A800 | 12-22 14:58–15:25 | — | — | `reports/v2/scorecard_E0_base_zero_shot.md` |
| E1 | 1500343 | `configs/v2_baseline_1gpu.yaml` | 1×A800 | 12-22 15:1x– | — | — | `output/eval_v2_baseline/` |
| E4a | 1500344 | `configs/v2_bal_floor1200_1gpu.yaml` | 1×A800 | 12-22 15:13 提交（排队） | — | — | `output/eval_v2_bal_floor1200/` |
| E4b-900 | 1500376 | `configs/v2_bal_floor900_1gpu.yaml` | 1×A800 | 12-22 15:33 提交（排队） | — | — | `output/eval_v2_bal_floor900/` |
| E4b-2000 | 1500377 | `configs/v2_bal_floor2000_1gpu.yaml` | 1×A800 | 12-22 15:33 提交（排队） | — | — | `output/eval_v2_bal_floor2000/` |
| E7a | 1500378 | `configs/v2_baseline_seed43_1gpu.yaml` | 1×A800 | 12-22 15:33 提交（排队） | — | — | `output/eval_v2_baseline_seed43/` |

---

## 5. 集群调度备忘（2026-12-22 15:30）

- A800 分区全部满载（gpu1/gpu3/gpu4 各 8/8、gpu6 2/2 被占）；当前排队 5 个 1 卡作业（E1/E4a/E4b×2/E7a）。
- 预计 E1/E4a 于 12-23 03:14/03:24 前后（leexyue 12h 作业结束）开跑，各约 12.5–14h；E4b/E7a 可能在 12-23 09:22（T4mid 结束）或 10:21（qwen 结束）开跑。
- 单卡训练时长估计：E1 ~12.4h 训练 + ~1.1h 验证（6×200 step，每次 2,819 条生成式评估约 10.5min）+ 加载/保存 ≈ 14h。
- 后续计划：E1/E4a 完成后先跑 test 评测（各 ~26min/卡），据 val 曲线决定是否补充 E7b(LR 5e-5)/E7c(rank16)/E3(审核增广) 等实验；最终对最佳模型出统一 Scorecard 并归档 `reports/v2/`。
