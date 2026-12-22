# -*- coding: utf-8 -*-
"""实体/标签/文本归一工具（v2 数据构建与清洗共用）。

来源：
- 疾病/病原体同义词表、噪声词表来自原 `scripts/clean_1101.py`（针对生产人工批次整理）；
- 追加了一批高频、无歧义的缩写映射（GBS/MG/AIHA/TINU/HPV/HEV 等），用于跨批次与跨体系合并去重；
- `canonical_entity` 统一输出小写规范名：先查映射表（含去括号缩写再查），否则去括号取主名后小写。
"""
import re

# ---- 疾病归一映射 (原始值 -> 标准名；查找时统一 lower) ----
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
    "PSC": "primary sclerosing cholangitis",
    "primary sclerosing cholangitis": "primary sclerosing cholangitis",
    "PBC": "primary biliary cholangitis",
    "primary biliary cholangitis": "primary biliary cholangitis",
    # 吉兰巴雷及相关
    "Guillain-Barré": "Guillain-Barré syndrome",
    "Guillain-Barré Syndrome": "Guillain-Barré syndrome",
    "Guillain-Barrè syndrome": "Guillain-Barré syndrome",
    "Guillain-Barre syndrome": "Guillain-Barré syndrome",
    "Guillain-Barre": "Guillain-Barré syndrome",
    "GBS": "Guillain-Barré syndrome",
    "AMAN": "acute motor axonal neuropathy",
    "AMSAN": "acute motor sensory axonal neuropathy",
    "ADEM": "acute disseminated encephalomyelitis",
    "MOGAD": "MOG antibody-associated disease",
    # ITP / AIHA
    "ITP": "idiopathic thrombocytopenic purpura",
    "Immune thrombocytopenic purpura": "idiopathic thrombocytopenic purpura",
    "idiopathic thrombocytopenic purpura (ITP)": "idiopathic thrombocytopenic purpura",
    "AIHA": "autoimmune hemolytic anemia",
    # 血管炎
    "Leukocytoclastic vasculitis": "leukocytoclastic vasculitis",
    "PAN": "polyarteritis nodosa",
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
    "MG": "myasthenia gravis",
    # 川崎
    "Kawasaki": "Kawasaki disease",
    # 其他免疫病
    "AIH": "autoimmune hepatitis",
    "JIA": "juvenile idiopathic arthritis",
    "TINU": "tubulointerstitial nephritis and uveitis",
    "TINU syndrome": "tubulointerstitial nephritis and uveitis",
    "IC/BPS": "interstitial cystitis/bladder pain syndrome",
    "IC": "interstitial cystitis/bladder pain syndrome",
}

# ---- 病原体归一映射 ----
PATHOGEN_MAP = {
    # 新冠
    "COVID-19": "SARS-CoV-2",
    "severe acute respiratory syndrome coronavirus 2": "SARS-CoV-2",
    "Severe acute respiratory syndrome coronavirus 2": "SARS-CoV-2",
    "SARS-CoV2": "SARS-CoV-2",
    "2019 novel coronavirus": "SARS-CoV-2",
    "novel coronavirus": "SARS-CoV-2",
    # CMV
    "cytomegalovirus (CMV)": "cytomegalovirus",
    "CMV": "cytomegalovirus",
    # EBV
    "Epstein-Barr ": "Epstein-Barr virus",
    "EBV": "Epstein-Barr virus",
    # 幽门螺杆菌
    "H. pylori": "Helicobacter pylori",
    # 丙肝
    "hepatitis C virus (HCV)": "hepatitis C virus",
    "hepatitis C": "hepatitis C virus",
    "Hepatitis C": "hepatitis C virus",
    "HCV": "hepatitis C virus",
    # 乙肝
    "hepatitis B virus (HBV)": "hepatitis B virus",
    "Hepatitis B virus": "hepatitis B virus",
    "HBV": "hepatitis B virus",
    # HIV
    "human immunodeficiency virus (HIV)": "human immunodeficiency virus",
    "Human immunodeficiency virus (HIV)": "human immunodeficiency virus",
    "HIV": "human immunodeficiency virus",
    # 水痘带状疱疹
    "varicella zoster virus": "varicella-zoster virus",
    "varicella zoster virus (VZV)": "varicella-zoster virus",
    "Varicella-zoster virus": "varicella-zoster virus",
    "VZV": "varicella-zoster virus",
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
    "HSV": "herpes simplex virus",
    "herpes simplex virus type 2 (HSV-2)": "herpes simplex virus",
    # 弓形虫
    "T. gondii": "Toxoplasma gondii",
    # HTLV
    "HTLV-I": "HTLV-1",
    "human T-cell leukemia virus type 1": "HTLV-1",
    "HTLV-II": "HTLV-2",
    # 人类疱疹6
    "human herpesvirus 6": "HHV-6",
    # HPV
    " HPV-18": "HPV-18",
    "HPV": "human papillomavirus",
    "human papilloma virus": "human papillomavirus",
    # 戊肝
    "HEV": "hepatitis E virus",
    "Hepatitis E virus": "hepatitis E virus",
    # 肠道病毒
    "EV-D68": "enterovirus D68",
    "EV-A71": "enterovirus A71",
    # 其他
    "JCV": "JC virus",
    "P acnes": "Cutibacterium acnes",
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

_D_MAP_LOWER = {k.strip().lower(): v.strip().lower() for k, v in DISEASE_MAP.items()}
_P_MAP_LOWER = {k.strip().lower(): v.strip().lower() for k, v in PATHOGEN_MAP.items()}
_D_NOISE_LOWER = {x.strip().lower() for x in DISEASE_NOISE}

_PAREN_RE = re.compile(r"^(.*?)\s*\(([^()]{1,30})\)\s*$")


def split_items(v):
    """切分标注表中的编号列表，如 '1.xxx\\n\\n2.yyy' -> ['xxx','yyy']（保留旧构建脚本口径）。"""
    s = str(v or "").strip()
    if not s:
        return []
    parts = re.split(r"\s*\d+\.\s*", s)
    parts = [p.strip() for p in parts if p.strip()]
    return parts if parts else ([s] if s else [])


def norm_text(s):
    """文本规范化：去首尾空白、压缩连续空白为单空格、统一换行。"""
    s = str(s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def canonical_entity(name, kind):
    """实体归一为小写规范名。

    kind: 'disease' 或 'pathogen'
    规则：
      1) 空白归一 + lower 后查映射表；
      2) 形如 'full name (ABBR)' 时，依次用 ABBR、full name 查表；仍未命中则取 full name；
      3) 其余返回 lower 文本。
    """
    s = norm_text(name)
    if not s:
        return ""
    mp = _D_MAP_LOWER if kind == "disease" else _P_MAP_LOWER
    low = s.lower()
    if low in mp:
        return mp[low]
    m = _PAREN_RE.match(s)
    if m:
        base = m.group(1).strip().lower()
        abbr = m.group(2).strip().lower()
        for cand in (abbr, base):
            if cand in mp:
                return mp[cand]
        return base
    return low


def is_disease_noise(disease):
    return norm_text(disease).lower() in _D_NOISE_LOWER


def strip_label_prefix(s):
    """去掉人工标注表标签前缀，如 '2 转述结论' / '-1 否定' / 'u 无法判定' -> 标准标签。"""
    from constants import LABELS
    s = str(s).strip()
    if s in LABELS:
        return s
    for lab in LABELS:
        if s.endswith(lab):
            prefix = s[: len(s) - len(lab)].strip()
            if prefix and len(prefix) <= 3 and all(c.isalnum() or c == "-" for c in prefix):
                return lab
    return None
