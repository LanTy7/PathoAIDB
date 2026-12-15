# -*- coding: utf-8 -*-
"""清洗 1101标注结果: 疾病/病原体同义归一 + 噪声词删除 + 去重 + 去标签前缀。"""
import os

import pandas as pd
import json
from collections import Counter

LABELS = ["无明确定论","转述结论","共存案例","人群统计","提示性关联",
          "机制研究","否定","益生菌","无法判定","干预验证"]

# ---- 疾病归一映射 (原始值 -> 标准名) ----
DISEASE_MAP = {
    # SLE
    "SLE": "systemic lupus erythematosus",
    "systemic lupus erythematosus (SLE)": "systemic lupus erythematosus",
    "Systemic lupus erythematosus": "systemic lupus erythematosus",
    "lupus erythematosus": "systemic lupus erythematosus",
    "Systemic lupus erythematosus (SLE)": "systemic lupus erythematosus",
    "Systemic Lupus Erythematosus": "systemic lupus erythematosus",
    "Lupus Erythematosus": "systemic lupus erythematosus",
    "Systemic Lupus Erythematosus (SLE)": "systemic lupus erythematosus",
    # 1型糖尿病
    "Type 1 Diabetes": "type 1 diabetes",
    "Type 1 diabetes": "type 1 diabetes",
    "Type I diabetes": "type 1 diabetes",
    "T1D": "type 1 diabetes",
    "IDDM": "type 1 diabetes",
    "insulin-dependent diabetes mellitus": "type 1 diabetes",
    "type 1 diabetes mellitus": "type 1 diabetes",
    "insulin dependent": "type 1 diabetes",
    "insulin dependent diabetes": "type 1 diabetes",
    "insulin dependent diabetes mellitus": "type 1 diabetes",
    "Insulin-dependent": "type 1 diabetes",
    "Insulin-dependent diabetes": "type 1 diabetes",
    "insulin-dependent": "type 1 diabetes",
    "insulin-dependent diabetes": "type 1 diabetes",
    "juvenile onset diabetes": "type 1 diabetes",
    "insulin-dependent diabetes (type 1) mellitus (IDDM)": "type 1 diabetes",
    # MS
    "MS": "multiple sclerosis",
    "multiple sclerosis (MS)": "multiple sclerosis",
    "Multiple sclerosis": "multiple sclerosis",
    "Multiple sclerosis (MS)": "multiple sclerosis",
    # RA
    "RA": "rheumatoid arthritis",
    "Rheumatoid arthritis": "rheumatoid arthritis",
    # 克罗恩/UC/IBD
    "Crohn's": "Crohn's disease",
    "UC": "ulcerative colitis",
    "Ulcerative colitis": "ulcerative colitis",
    "Inflammatory bowel disease": "inflammatory bowel disease",
    "Inflammatory bowel diseases": "inflammatory bowel disease",
    "inflammatory bowel diseases": "inflammatory bowel disease",
    # 干燥综合征
    "Sjögren": "Sjögren's syndrome",
    "Sjogren's syndrome": "Sjögren's syndrome",
    "Sjögren syndrome": "Sjögren's syndrome",
    "pSS": "Sjögren's syndrome",
    "sicca syndrome": "Sjögren's syndrome",
    # 白塞病
    "Behçet": "Behçet's disease",
    "Behçet disease": "Behçet's disease",
    "BD": "Behçet's disease",
    # 视神经脊髓炎
    "neuromyelitis": "neuromyelitis optica",
    "neuromyelitis optica spectrum disorder": "neuromyelitis optica",
    "neuromyelitis optica spectrum disorders": "neuromyelitis optica",
    "NMOSD": "neuromyelitis optica",
    "Devic's syndrome": "neuromyelitis optica",
    # 横贯性脊髓炎
    "acute transverse myelitis": "transverse myelitis",
    "Transverse myelitis": "transverse myelitis",
    "transverse": "transverse myelitis",
    # 银屑病
    "Psoriasis": "psoriasis",
    "psoriasis guttata": "psoriasis",
    # 吉兰巴雷
    "Guillain-Barré": "Guillain-Barré syndrome",
    "Guillain-Barré Syndrome": "Guillain-Barré syndrome",
    "Guillain-Barrè syndrome": "Guillain-Barré syndrome",
    # ITP
    "ITP": "idiopathic thrombocytopenic purpura",
    "Immune thrombocytopenic purpura": "idiopathic thrombocytopenic purpura",
    "idiopathic thrombocytopenic purpura (ITP)": "idiopathic thrombocytopenic purpura",
    # 血管炎
    "Leukocytoclastic vasculitis": "leukocytoclastic vasculitis",
    # 妊娠糖尿病
    "GDM": "gestational diabetes mellitus",
    # IgA肾病
    "IgAN": "IgA nephropathy",
    # 冷球蛋白血症
    "Mixed cryoglobulinemia": "mixed cryoglobulinemia",
    "mixed cryoglobulinemia (MC)": "mixed cryoglobulinemia",
    "cryoglobulinemic": "mixed cryoglobulinemia",
    "cryoglobulinemia": "mixed cryoglobulinemia",
    # 肌无力/天疱疮 修饰词
    "gravis": "myasthenia gravis",
    # 川崎
    "Kawasaki": "Kawasaki disease",
}

# ---- 病原体归一映射 ----
PATHOGEN_MAP = {
    # 新冠
    "COVID-19": "SARS-CoV-2",
    "severe acute respiratory syndrome coronavirus 2": "SARS-CoV-2",
    "Severe acute respiratory syndrome coronavirus 2": "SARS-CoV-2",
    "SARS-CoV2": "SARS-CoV-2",
    "2019 novel coronavirus": "SARS-CoV-2",
    # CMV
    "cytomegalovirus (CMV)": "cytomegalovirus",
    # EBV
    "Epstein-Barr ": "Epstein-Barr virus",
    "EBV": "Epstein-Barr virus",
    # 幽门螺杆菌
    "H. pylori": "Helicobacter pylori",
    # 丙肝
    "hepatitis C virus (HCV)": "hepatitis C virus",
    "hepatitis C": "hepatitis C virus",
    "Hepatitis C": "hepatitis C virus",
    # 乙肝
    "hepatitis B virus (HBV)": "hepatitis B virus",
    "Hepatitis B virus": "hepatitis B virus",
    # HIV
    "human immunodeficiency virus (HIV)": "human immunodeficiency virus",
    "Human immunodeficiency virus (HIV)": "human immunodeficiency virus",
    # 水痘带状疱疹
    "varicella zoster virus": "varicella-zoster virus",
    "varicella zoster virus (VZV)": "varicella-zoster virus",
    "Varicella-zoster virus": "varicella-zoster virus",
    # 呼吸道合胞病毒
    "virus, respiratory syncytial": "respiratory syncytial virus",
    # 麻疹
    "Measles virus": "measles virus",
    "measles": "measles virus",
    # 柯萨奇
    "Coxsackievirus": "coxsackievirus",
    "Coxsackie B virus": "coxsackievirus",
    "Coxsackie virus B4": "coxsackievirus",
    "Coxsackie viruses": "coxsackievirus",
    "Coxsackie-B (CB)": "coxsackievirus",
    "Coxsackie-B4": "coxsackievirus",
    # 金葡
    "S. aureus": "Staphylococcus aureus",
    # 单纯疱疹
    "herpes simplex virus 1": "herpes simplex virus",
    "HSV-1": "herpes simplex virus",
    "type I herpes simplex virus": "herpes simplex virus",
    # 弓形虫
    "T. gondii": "Toxoplasma gondii",
    # HTLV
    "HTLV-I": "HTLV-1",
    "human T-cell leukemia virus type 1": "HTLV-1",
    # 人类疱疹6
    "human herpesvirus 6": "HHV-6",
    # HPV
    " HPV-18": "HPV-18",
    # 乳酸菌属级统一
    "genus Lactobacillus": "Lactobacillus",
    "Lactobacillus spp": "Lactobacillus",
    "lactobacilli": "Lactobacillus",
    # 双歧杆菌属级
    "genus Bifidobacterium": "Bifidobacterium",
    "bifidobacteria": "Bifidobacterium",
}

# ---- 噪声词 (疾病列纯修饰词, 删除该行) ----
DISEASE_NOISE = {"localized", "regional", "vulgaris", "nontropical", "congenital"}


def strip_prefix(s):
    s = str(s).strip()
    if s in LABELS:
        return s
    for lab in LABELS:
        if s.endswith(lab):
            return lab
    return s


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUTPUT = os.path.join(ROOT, "output")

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
df["clean_label"] = df["预测类别"].apply(strip_prefix)

# 5) 去重 (同 PMID+病原体+疾病+标签)
before_dedup = len(df)
df = df.drop_duplicates(subset=["PMID", "病原体", "疾病", "clean_label"])
deduped = before_dedup - len(df)

print(f"原始: 469 条")
print(f"删除噪声词行: {removed} 条")
print(f"去重: {deduped} 条")
print(f"清洗后: {len(df)} 条")

print(f"\n清洗后标签分布:")
for k, v in df["clean_label"].value_counts().items():
    print(f"  {k}: {v}")

print(f"\n清洗后唯一疾病数: {df['疾病'].nunique()}")
print(f"清洗后唯一病原体数: {df['病原体'].nunique()}")

# 6) 输出清洗结果 (供检查) + 转训练 JSONL
os.makedirs(OUTPUT, exist_ok=True)
out_xlsx = os.path.join(OUTPUT, "1101标注结果_清洗.xlsx")
df_out = df[["PMID", "病原体", "疾病", "clean_label", "证据句", "摘要"]].rename(
    columns={"clean_label": "预测类别"})
df_out.to_excel(out_xlsx, index=False)
print(f"\n清洗结果 -> {out_xlsx}")

# 7) 转 ms-swift 训练格式
SYSTEM = "你是一个病原体与疾病关系分类助手，根据文献摘要判断指定病原体与指定疾病之间的关系类型。"
USER_TMPL = ("请判断以下文献摘要中，病原体与疾病之间的关系类型。\n\n"
             "病原体：{pathogen}\n疾病：{disease}\n文献摘要：{text}\n\n"
             "关系类型从以下10类中选择：{labels}\n\n"
             "只输出一个类别名称，不要输出任何其他内容。")
LABELS_STR = "、".join(LABELS)

out_jsonl = os.path.join(DATA, "finetune_1101_train.jsonl")
n = 0
with open(out_jsonl, "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        rec = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER_TMPL.format(
                    pathogen=row["病原体"], disease=row["疾病"],
                    text=row["摘要"], labels=LABELS_STR)},
                {"role": "assistant", "content": row["clean_label"]},
            ]
        }
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n += 1
print(f"训练 JSONL -> {out_jsonl} ({n} 条)")
