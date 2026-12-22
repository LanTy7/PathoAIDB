# -*- coding: utf-8 -*-
"""清洗 1101 标注结果（旧流程手工数据）：实体同义归一 + 噪声词删除 + 去重 + 去标签前缀。

注：本脚本产出旧版 `data/finetune_1101_train.jsonl`（legacy 产物）；
v2 数据构建（`scripts/build_data_v2.py`）使用同一套归一规则（`scripts/normalization.py`），
但会统一纯摘要/全局切分，不再单独依赖本脚本输出。
"""
import os

import pandas as pd

import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from constants import LABELS, SYSTEM, USER_TMPL
from normalization import DISEASE_MAP, DISEASE_NOISE, PATHOGEN_MAP, strip_label_prefix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUTPUT = os.path.join(ROOT, "output")


def main():
    df = pd.read_excel(os.path.join(DATA, "1101_labeled.xlsx"))

    # 1) strip 空格
    df["病原体"] = df["病原体"].astype(str).str.strip()
    df["疾病"] = df["疾病"].astype(str).str.strip()

    # 2) 归一映射
    df["疾病"] = df["疾病"].apply(lambda x: DISEASE_MAP.get(x, x))
    df["病原体"] = df["病原体"].apply(lambda x: PATHOGEN_MAP.get(x, x))

    # 3) 删除噪声行
    before = len(df)
    df = df[~df["疾病"].isin(DISEASE_NOISE)]
    removed = before - len(df)

    # 4) 去标签前缀
    df["clean_label"] = df["预测类别"].apply(strip_label_prefix)

    # 5) 去重 (同 PMID+病原体+疾病+标签)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["PMID", "病原体", "疾病", "clean_label"])
    deduped = before_dedup - len(df)

    print(f"原始: {before} 条")
    print(f"删除噪声词行: {removed} 条")
    print(f"去重: {deduped} 条")
    print(f"清洗后: {len(df)} 条")

    print("\n清洗后标签分布:")
    for k, v in df["clean_label"].value_counts().items():
        print(f"  {k}: {v}")

    print(f"\n清洗后唯一疾病数: {df['疾病'].nunique()}")
    print(f"清洗后唯一病原体数: {df['病原体'].nunique()}")

    # 6) 输出清洗结果 (供检查)
    os.makedirs(OUTPUT, exist_ok=True)
    out_xlsx = os.path.join(OUTPUT, "1101标注结果_清洗.xlsx")
    df_out = df[["PMID", "病原体", "疾病", "clean_label", "证据句", "摘要"]].rename(
        columns={"clean_label": "预测类别"})
    df_out.to_excel(out_xlsx, index=False)
    print(f"\n清洗结果 -> {out_xlsx}")

    # 7) 转 ms-swift 训练格式
    import json
    out_jsonl = os.path.join(DATA, "finetune_1101_train.jsonl")
    n = 0
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER_TMPL.format(
                        pathogen=row["病原体"], disease=row["疾病"],
                        text=row["摘要"], labels="、".join(LABELS))},
                    {"role": "assistant", "content": row["clean_label"]},
                ]
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"训练 JSONL -> {out_jsonl} ({n} 条)")


if __name__ == "__main__":
    main()
