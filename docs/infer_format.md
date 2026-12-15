# 病原体—疾病关系分类 · 推理输入格式说明

> 适用：Qwen3.8-27B LoRA 模型批量推理（swift infer）
> 转换脚本：`scripts/convert_cartesian_infer.py`
> 本文给出推理输入 JSONL 的**标准模板**与**字段说明**，以及超算上如何消费。

---

## 一、一句话说明

推理输入是 **JSONL 文件**，每行一个 JSON 对象，代表**一条待分类的「病原体—疾病」样本**。
每个对象用 `messages` 三段式（system / user / assistant）组织提示词，提示词与训练数据**完全一致**。

---

## 二、标准模板（一条完整样例）

下面是一条真实样本（PMID=37798650，病原 `novel coronavirus`，疾病 `Post-COVID-19 Syndrome`）。
为便于阅读已换行缩进；**实际写入文件时必须压缩成一行**（JSONL 一行一条）。

```json
{
  "index": 0,
  "messages": [
    {
      "role": "system",
      "content": "你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。"
    },
    {
      "role": "user",
      "content": "请判断以下文献摘要中，病原体与疾病之间的关系类型。\n\n病原体：novel coronavirus\n疾病：Post-COVID-19 Syndrome\n文献摘要：Evolving mutations of the novel coronavirus continue to fuel up the pandemic. This study ...\n\n关系类型从以下10类中选择：无明确定论、转述结论、共存案例、人群统计、提示性关联、机制研究、否定、益生菌、无法判定、干预验证\n\n只输出一个类别名称，不要输出任何其他内容。"
    },
    {
      "role": "assistant",
      "content": "待人工判断"
    }
  ]
}
```

**文件中的真实形态**（一行一条，UTF-8 无 BOM）：

```
{"index": 0, "messages": [{"role": "system", "content": "你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。"}, {"role": "user", "content": "请判断以下文献摘要中，病原体与疾病之间的关系类型。\n\n病原体：novel coronavirus\n疾病：Post-COVID-19 Syndrome\n文献摘要：Evolving mutations ...\n\n关系类型从以下10类中选择：无明确定论、转述结论、共存案例、人群统计、提示性关联、机制研究、否定、益生菌、无法判定、干预验证\n\n只输出一个类别名称，不要输出任何其他内容。"}, {"role": "assistant", "content": "待人工判断"}]}
```

---

## 三、字段说明

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `index` | 整数 | 推荐 | 全局唯一序号，用于把推理结果映射回 (PMID, 病原, 疾病)。`convert_cartesian_infer.py` 会同时生成 `_pairs.csv` 映射表，靠此字段对齐 |
| `messages` | 数组 | 是 | 三段式对话，顺序固定为 system → user → assistant |
| `messages[0].role` | 字符串 | 是 | 固定 `"system"` |
| `messages[0].content` | 字符串 | 是 | 系统提示词，**固定不变**（见第四节） |
| `messages[1].role` | 字符串 | 是 | 固定 `"user"` |
| `messages[1].content` | 字符串 | 是 | 用户指令，含病原体、疾病、摘要、10 类标签，**模板固定**（见第四节） |
| `messages[2].role` | 字符串 | 是 | 固定 `"assistant"` |
| `messages[2].content` | 字符串 | 是 | 无标签时填占位符 `"待人工判断"`，仅用于让 swift 走批量推理路径 |

---

## 四、提示词模板（必须与训练一致）

**系统提示词 `SYSTEM`（一字不差）：**

```
你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。
```

**用户指令模板 `USER_TMPL`（`{...}` 为变量占位）：**

```
请判断以下文献摘要中，病原体与疾病之间的关系类型。

病原体：{pathogen}
疾病：{disease}
文献摘要：{text}

关系类型从以下10类中选择：{labels}

只输出一个类别名称，不要输出任何其他内容。
```

**10 类标签（顺序固定，用中文顿号「、」连接）：**

```
无明确定论、转述结论、共存案例、人群统计、提示性关联、机制研究、否定、益生菌、无法判定、干预验证
```

> ⚠️ 硬约束：`SYSTEM`、`USER_TMPL`、标签列表与 `scripts/csv2jsonl.py`（训练数据转换脚本）**必须逐字一致**，否则训练/推理分布偏移，精度会掉。

---

## 五、超算上如何消费（swift infer）

推理输入文件（如 `data/infer_0921_shard0of10.jsonl`）直接作为 `--val_dataset` 传入：

```bash
swift infer \
  --model ./Qwen3.8-27B-FP8 \
  --adapters ./output/Qwen3.8-27B-lora/v0-20260913-222846/checkpoint-1200 \
  --load_data_args false \
  --val_dataset ./data/infer_0921_shard0of10.jsonl \
  --stream false \
  --enable_thinking false \
  --max_new_tokens 64 \
  --temperature 0 \
  --result_path ./output/infer_0921_shard0of10_pred.jsonl
```

swift 会**保留输入的 `messages` 与 `index`**，并追加 `response`（模型预测的类别）等字段。输出示例：

```json
{"response": "无明确定论", "labels": "待人工判断", "logprobs": null, "messages": [...], "dataset": "./data/infer_0921_shard0of10.jsonl", "index": 0}
```

随后用 `scripts/parse_infer_result.py` 把 `response` 解析成类别，并与 `_pairs.csv` 按 `index` 对齐，回写出最终结果表（PMID、病原、疾病、预测类别、摘要）。

---

## 六、配套文件一览

| 文件 | 作用 |
|------|------|
| `scripts/convert_cartesian_infer.py` | 本地：05 原始 CSV → 推理 JSONL + `_pairs.csv` 映射表（支持分片） |
| `scripts/infer_0921_slurm.sh` | 超算：swift infer 批量推理（Slurm 作业，支持分片并行） |
| `scripts/parse_infer_result.py` | 超算：解析 `response` → 回写 PMID/病原/疾病 + 预测类别 |
