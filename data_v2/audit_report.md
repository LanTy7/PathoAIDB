# PathoAIDB v2 数据构建审计报告

- 生成时间：2026-12-22 14:50:05
- 脚本：`scripts/build_data_v2.py`（git 24f5576b2a31b50c618b24919cfa68813ba8116d dirty）
- silver 目录：`/home/mayue/PathoAIDB_silver-standard_data`；audit_policy=**clean**；seed=**42**；目标比例 [0.7, 0.1, 0.2]
- 输出目录：`/home/mayue/PathoAIDB_Optimized_Version/data_v2`

## 1. 数据来源与过滤

## 1) 银标 4 表
  - silver_10000_3: {'rows': 10000, 'pairs_kept': 8418, 'drop_entity_audit': 5860, 'drop_zero_pairs': 79, 'drop_evid_not_ok': 26}
  - silver_4000_1: {'rows': 2661, 'drop_entity_audit': 1395, 'pairs_kept': 5475, 'drop_evid_not_ok': 32, 'drop_zero_pairs': 12}
  - silver_5000_1: {'rows': 5000, 'pairs_kept': 3954, 'drop_entity_audit': 3025, 'drop_zero_pairs': 39, 'drop_evid_not_ok': 13}
  - silver_5000_2: {'rows': 5000, 'drop_entity_audit': 2906, 'pairs_kept': 4181, 'drop_zero_pairs': 39, 'drop_evid_not_ok': 45}
  - ten_class_train: rows=20718, pairs_kept=20718, text_from_silver=20718, text_fallback=0
  - ten_class_dev: rows=2595, pairs_kept=2595, text_from_silver=2595, text_fallback=0
  - ten_class_test: rows=2569, pairs_kept=2569, text_from_silver=2569, text_fallback=0

## 2) ten_class
  - ten_class_train: {'rows': 20718, 'text_from_silver': 20718, 'pairs_kept': 20718}
  - ten_class_dev: {'rows': 2595, 'text_from_silver': 2595, 'pairs_kept': 2595}
  - ten_class_test: {'rows': 2569, 'text_from_silver': 2569, 'pairs_kept': 2569}

## 3) 人工批次
  - human_1008: rows=998, pairs_kept=976, drop_noise_disease=22, drop_bad_label=0
  - human_1028: rows=612, pairs_kept=598, drop_noise_disease=14, drop_bad_label=0
  - human_1101: rows=469, pairs_kept=465, drop_noise_disease=4, drop_bad_label=0
  - human_1008: {'rows': 998, 'pairs_kept': 976, 'drop_noise_disease': 22}
  - human_1028: {'rows': 612, 'pairs_kept': 598, 'drop_noise_disease': 14}
  - human_1101: {'rows': 469, 'pairs_kept': 465, 'drop_noise_disease': 4}

## 4) 去重与冲突仲裁
  - 输入对总数: 49949
  - 唯一 (PMID,病原,疾病) 键: 29097
  - 折叠重复键: 20852 (同标签重复 15679, 标签冲突 261)
  - 优先级: 人工批次(1101>1028>1008) > 新体系银标(10000_3,4000条_1) > 旧体系银标(5000_1,5000_2) > ten_class

## 2. 数据池标签分布（去重后）

| 标签 | 对数 | 占比 |
|---|---:|---:|
| 无明确定论 | 17319 | 59.52% |
| 转述结论 | 2972 | 10.21% |
| 共存案例 | 2582 | 8.87% |
| 人群统计 | 1507 | 5.18% |
| 提示性关联 | 1003 | 3.45% |
| 机制研究 | 720 | 2.47% |
| 否定 | 812 | 2.79% |
| 益生菌 | 1050 | 3.61% |
| 无法判定 | 609 | 2.09% |
| 干预验证 | 523 | 1.80% |
| **合计** | **29097** | 100% |

## 3. 来源贡献（去重后保留的样本）

| 来源 | 对数 |
|---|---:|
| ten_class_train | 8567 |
| silver_10000_3 | 7445 |
| silver_4000_1 | 3277 |
| silver_5000_1 | 3130 |
| silver_5000_2 | 3060 |
| ten_class_dev | 1113 |
| ten_class_test | 1052 |
| human_1008 | 681 |
| human_1028 | 439 |
| human_1101 | 333 |

## 4. 冲突与去重

- 输入对总数：49949
- 唯一键：29097；折叠重复 20852（同标签 15679，标签冲突 261）
- 冲突明细：`conflicts.jsonl`（261 条，按优先级仲裁：人工 > 新体系 > 旧体系 > ten_class）

冲突示例（前 5）：
- PMID 10323464 | salmonella typhi | systemic lupus erythematosus → {'无法判定': 1, '无明确定论': 2}；保留 `无法判定`（silver_10000_3）
- PMID 10493672 | clostridium perfringens | systemic lupus erythematosus → {'机制研究': 2, '无明确定论': 1}；保留 `机制研究`（silver_5000_1）
- PMID 10493672 | klebsiella pneumoniae | systemic lupus erythematosus → {'机制研究': 2, '无明确定论': 1}；保留 `机制研究`（silver_5000_1）
- PMID 10493672 | micrococcus lysodeikticus | systemic lupus erythematosus → {'机制研究': 2, '无明确定论': 1}；保留 `机制研究`（silver_5000_1）
- PMID 10493672 | staphylococcus epidermidis | systemic lupus erythematosus → {'机制研究': 2, '无明确定论': 1}；保留 `机制研究`（silver_5000_1）

## 5. 切分结果

| split | pairs | PMIDs | abstracts | 无明确定论 | 转述结论 | 共存案例 | 人群统计 | 提示性关联 | 机制研究 | 否定 | 益生菌 | 无法判定 | 干预验证 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 20239 | 9240 | 9238 | 12069 | 2093 | 1813 | 1029 | 678 | 497 | 543 | 734 | 411 | 372 |
| val | 2819 | 1320 | 1320 | 1642 | 293 | 257 | 150 | 96 | 70 | 81 | 101 | 79 | 50 |
| test | 6039 | 2641 | 2641 | 3608 | 586 | 512 | 328 | 229 | 153 | 188 | 215 | 119 | 101 |

- 实际比例：train=0.6956，val=0.0969，test=0.2075
- 抽象簇数：13199；分层簇数：{'人群统计': 678, '共存案例': 1748, '否定': 438, '干预验证': 405, '提示性关联': 604, '无明确定论': 6391, '无法判定': 307, '机制研究': 516, '益生菌': 548, '转述结论': 1564}
- test 弱类补足调整次数：0

### 泄漏检查（必须全部为 0）

- pmid_train_val_overlap: **0**
- pmid_train_test_overlap: **0**
- pmid_val_test_overlap: **0**
- abstract_train_test_overlap: **0**
- abstract_train_val_overlap: **0**
- abstract_val_test_overlap: **0**

### 分层标记统计

| split | multi_pair | unseen_pair | unseen_pmid |
|---|---:|---:|---:|
| train | 15452 | 0 | 0 |
| val | 2117 | 730 | 2819 |
| test | 4724 | 1659 | 6039 |

## 6. Token 长度（system+user+assistant 拼接编码，保守口径）

- n=29097, min=133, p50=455, p90=643, p95=727, p99=957, max=9495, mean=476.3
- >512: 9265 (31.84%)；>1024: 237 (0.81%)；>1280: 117；>1536: 68

## 7. 旧 gold 对照（历史对照用，非 v2 主指标）

- gold_test.jsonl: 3680 对；匹配 PMID 3681；在 v2 pool 中 3290 对（train 2351 / val 328 / test 611）
- gold_dev.jsonl: 2009 对；匹配 PMID 2010；在 v2 pool 中 1826 对（train 1245 / val 150 / test 431）

> 说明：旧 gold_test/gold_dev 的 PMID 与 ten_class 有 74.6% 重叠、且来源于银标 4 表；
> 本方案将其降级为历史对照（v2 评测以 `data_v2/test.jsonl` 为准）。

## 8. 口径与已知事项

- 银标清洗：仅保留 `实体审核通过=是` 且 `证据句通过校验=是`、标签合法、实体非空非噪声的行/对；审核未通过行中可能含有效对，本版按方案 A 从严过滤（如需更多数据可用 `--audit-policy all` 做对照）。
- ten_class 文本：统一替换为银标同 PMID 的 `摘要`（100% 可匹配），彻底去除标题与 `[E1]/[E2]` 标记。
- 实体归一：小写 + `scripts/normalization.py` 映射表 + 去括号缩写；仍未覆盖的少量简称保持原样。
- 人工批次（1008/1028/1101）经去前缀/映射/噪声词过滤后并入；缺大类（无明确定论）的偏科由整体数据池与分层切分缓解。
- 原始银标 0916 批（旧 gold 来源之一）不在 `silver-standard_data` 中；v2 池由现有 4 表 + ten_class + 人工批次重建。
- token 统计未含聊天模板额外 token；实际训练序列约多 20~50 token。
- 旧 `data/` 文件保留作 legacy 对照，不参与 v2 训练。
