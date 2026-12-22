# -*- coding: utf-8 -*-
"""项目统一常量：10 类关系标签与 prompt 模板（单一事实来源）。

训练数据构建（scripts/build_data_v2.py、csv2jsonl.py 等）、评测推理（eval_v2_slurm.sh）、
生产推理（convert_cartesian_infer.py）必须**逐字**使用本文件中的 SYSTEM / USER_TMPL / LABELS。

修改本文件 = 变更 prompt 协议：必须同步 `docs/infer_format.md` 并重建数据；
`scripts/check_gates.py` 会校验脚本、文档与数据的一致性。
"""
import re

LABELS = ["无明确定论", "转述结论", "共存案例", "人群统计", "提示性关联",
          "机制研究", "否定", "益生菌", "无法判定", "干预验证"]
LABEL_STR = "、".join(LABELS)

SYSTEM = "你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。"

USER_TMPL = (
    "请判断以下文献摘要中，病原体与疾病之间的关系类型。\n\n"
    "病原体：{pathogen}\n"
    "疾病：{disease}\n"
    "文献摘要：{text}\n\n"
    "关系类型从以下10类中选择：{labels}\n\n"
    "只输出一个类别名称，不要输出任何其他内容。"
)

# 推理输入占位符（无真值标签时填充 assistant，仅用于让 swift 走批量推理路径）
PLACEHOLDER = "待人工判断"

PARSE_FAIL = "__解析失败__"


def build_messages(pathogen, disease, text, label=None):
    """构造 ms-swift messages 三段式；label=None 时 assistant 使用占位符。"""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TMPL.format(
            pathogen=pathogen, disease=disease, text=text, labels=LABEL_STR)},
        {"role": "assistant", "content": PLACEHOLDER if label is None else label},
    ]


def clean_response(resp):
    """清洗模型输出：去 <think> 块、特殊 token、首尾引号/空白。"""
    if resp is None:
        return ""
    if isinstance(resp, (list, tuple)):
        resp = resp[0] if resp else ""
    s = str(resp)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    if "</think>" in s:  # 容错：只有闭合标签 / 未闭合 think 前缀
        s = s.split("</think>", 1)[1]
    s = re.sub(r"<\|.*?\|>", "", s)
    return s.strip().strip("\"'「」『』` ").strip()


def parse_label(resp):
    """把模型输出解析为 10 类之一；无法解析返回 PARSE_FAIL。"""
    s = clean_response(resp)
    if s in LABELS:
        return s
    hits = [lab for lab in LABELS if lab in s]
    if hits:
        return max(hits, key=len)
    return PARSE_FAIL
