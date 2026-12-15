const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, HeadingLevel, BorderStyle,
  WidthType, ShadingType, VerticalAlign, PageNumber, PageBreak,
} = require("docx");

const OUT = "d:\\Object\\BigModel\\reports\\\u4e09\u6a21\u578b\u5bf9\u6bd4\u5b9e\u9a8c\u62a5\u544a_20260918.docx";

// ---------- 基础常量 ----------
const F = { ascii: "Arial", hAnsi: "Arial", eastAsia: "Microsoft YaHei" };
const CW = 9026; // A4 内容宽度 (11906 - 2*1440)
const RED = "C00000";
const GREEN = "1E7B34";
const GRAY = "64748B";
const DARK = "1B2430";
const HDR_FILL = "D9E7F5";
const ZEBRA = "F3F7FB";

// ---------- run / paragraph 辅助 ----------
function t(s, o = {}) {
  return new TextRun({
    text: s, font: F,
    size: o.size || 21,
    bold: o.bold || false,
    color: o.color,
    italics: o.italics || false,
  });
}

function para(children, o = {}) {
  const kids = typeof children === "string" ? [t(children, o.run || {})] : children;
  return new Paragraph({
    children: kids,
    alignment: o.align,
    spacing: {
      after: o.after != null ? o.after : 140,
      before: o.before || 0,
      line: o.line || 312,
    },
    numbering: o.numbering,
    indent: o.indent,
  });
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [t(text, { size: 30, bold: true, color: DARK })],
    spacing: { before: 340, after: 160 },
  });
}
function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    children: [t(text, { size: 25, bold: true, color: "2B3A55" })],
    spacing: { before: 240, after: 120 },
  });
}

function caption(text) {
  return new Paragraph({
    children: [t(text, { size: 19, bold: true, color: "3D4A5C" })],
    spacing: { before: 220, after: 80 },
  });
}
function note(text) {
  return new Paragraph({
    children: [t(text, { size: 17, color: GRAY })],
    spacing: { after: 180, line: 264 },
  });
}

// ---------- 表格辅助 ----------
const B = { style: BorderStyle.SINGLE, size: 2, color: "C9D6E4" };
const BORDERS = { top: B, bottom: B, left: B, right: B };

function tcell(val, w, o = {}) {
  const isObj = val !== null && typeof val === "object" && !Array.isArray(val);
  const text = isObj ? val.v : val;
  const color = (isObj && val.color) || o.color;
  const bold = (isObj && val.bold) || o.bold;
  const align = (isObj && val.align) || o.align || AlignmentType.LEFT;
  const runs = Array.isArray(text)
    ? text
    : [t(String(text), { size: o.size || 19, bold, color })];
  return new TableCell({
    borders: BORDERS,
    width: { size: w, type: WidthType.DXA },
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR } : undefined,
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({
      alignment: align,
      spacing: { after: 0, line: 260 },
      children: runs,
    })],
  });
}

function tbl(headers, rows, widths, o = {}) {
  const aligns = o.aligns || headers.map((_, i) => (i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER));
  const headerRow = new TableRow({
    cantSplit: true,
    tableHeader: true,
    children: headers.map((h, i) =>
      tcell(h, widths[i], { fill: HDR_FILL, bold: true, align: AlignmentType.CENTER, size: o.size || 19 })),
  });
  const bodyRows = rows.map((r, ri) => new TableRow({
    cantSplit: true,
    children: r.map((c, i) => tcell(c, widths[i], {
      align: aligns[i],
      fill: o.zebra && ri % 2 === 1 ? ZEBRA : undefined,
      size: o.size || 19,
      bold: o.boldRows && o.boldRows.includes(ri),
    })),
  }));
  return new Table({
    width: { size: CW, type: WidthType.DXA },
    columnWidths: widths,
    rows: [headerRow, ...bodyRows],
  });
}

function bullets(items, ref) {
  return items.map((s) =>
    para(typeof s === "string" ? [t(s)] : s, {
      numbering: { reference: ref, level: 0 },
      after: 90,
    }));
}
function numlist(items, ref) {
  return items.map((s) =>
    para(typeof s === "string" ? [t(s)] : s, {
      numbering: { reference: ref, level: 0 },
      after: 90,
    }));
}

// ---------- 封面 ----------
function cover() {
  const blank = (n) => new Paragraph({ children: [t("", { size: 21 })], spacing: { after: n } });
  return [
    blank(2400),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [t("病原体—疾病关系十分类 · LoRA 微调系列实验", { size: 21, color: GRAY })],
      spacing: { after: 300 },
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [t("Qwen3.8-27B 三模型对比实验报告", { size: 52, bold: true, color: DARK })],
      spacing: { after: 200 },
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [t("数据增强（data_all_1 / data_all_2）效果评估与精度下降归因分析", { size: 26, color: "3D4A5C" })],
      spacing: { after: 200 },
    }),
    // 分隔线
    new Paragraph({
      children: [t("", { size: 2 })],
      spacing: { after: 1600 },
      border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "9DB8D6", space: 1 } },
    }),
    blank(1400),
    ...[
      "报告日期：2026 年 9 月 18 日",
      "基座模型：Qwen3.8-27B-FP8（三个 LoRA 均独立训练自该原始基座）",
      "训练环境：超算 hp_a800 分区 · 2 × A800 80GB · ms-swift",
      "评估基准：ten_class 测试集 2,569 条（三模型完全一致）",
    ].map((s) => new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [t(s, { size: 20, color: "3D4A5C" })],
      spacing: { after: 120 },
    })),
    new Paragraph({ children: [new PageBreak()] }),
  ];
}

// ---------- 正文 ----------
const content = [];

// ===== 摘要 =====
content.push(h1("摘  要"));
content.push(para([
  t("本报告对比三个从同一原始基座（Qwen3.8-27B-FP8，未在本任务上微调过）独立训练的 LoRA 模型在病原体—疾病关系十分类任务上的表现："),
  t("基线模型", { bold: true }),
  t("（ten_class 数据集，20,718 条）测试准确率 "),
  t("93.1%", { bold: true }),
  t("、宏平均召回 86.4%；"),
  t("data_all_1", { bold: true }),
  t("（追加 9,125 条标注）88.4%、76.7%；"),
  t("data_all_2", { bold: true }),
  t("（追加其子集 4,049 条）87.9%、76.5%。两版增强分别使准确率下降 4.7 与 5.2 个百分点，错误数增加 68% 与 76%。"),
]));
content.push(para([
  t("数据侧归因分析显示，下降主因并非数据量或训练配置，而是"),
  t("新增标注与原 ten_class 标注体系的系统性口径冲突", { bold: true }),
  t("：新增数据与基座训练集重叠的 1,064 个实体对中 40% 多数标签不一致，直接波及 17.0% 的测试样本（其实体对在新增训练数据中被标为不同标签）；四个类别的标注等级子码分布整体漂移，进一步佐证两批标注出自不同口径。次要因素包括类别份额稀释、[E1]/[E2] 实体标记造成的训练—测试格式失配等。"),
]));
content.push(para([
  t("唯一一致改善的类别是「否定」（召回 +6.9 / +10.4 个百分点）：其新增样本标注口径与基座高度一致且数量接近翻倍，验证了「口径一致 + 定向增量」这一增强路径的有效性。据此，"),
  t("生产模型建议维持基线版本", { bold: true }),
  t("，新增数据经标注校准后再行合入。"),
]));

// ===== 1 实验背景 =====
content.push(h1("1  实验背景与目的"));
content.push(para([
  t("任务为根据文献摘要判断指定病原体与指定疾病之间的关系类型，共 10 个类别（无明确定论、转述结论、共存案例、人群统计、提示性关联、机制研究、否定、益生菌、无法判定、干预验证）。"),
  t("基线模型", { bold: true }),
  t("已于 2026-09-14 完成 LoRA 微调（超算作业 161271），在 2,569 条测试集上取得 93.1% 准确率、86.4% 宏平均召回。"),
]));
content.push(para([
  t("本轮实验目的：评估两批新增标注数据能否进一步提升效果——"),
  t("data_all_1", { bold: true }),
  t(" 在基座训练集上补充 02_split_4000.csv 的 9,125 条（经去重与防泄漏过滤）；"),
  t("data_all_2", { bold: true }),
  t(" 补充 0916_4000例_去除疾病简称后结果.csv 的 4,049 条（为前者新增部分的严格子集，全部使用标准疾病名）。"),
]));
content.push(para([
  t("实验设计：三个模型除训练数据外完全同构——同一基座、同一超参数、同一硬件（2 × A800）、同一评估流程，构成"),
  t("单变量对照实验", { bold: true }),
  t("；两个增强版本的 dev / test 集与基线逐字节一致（MD5 校验通过），保证评估结果完全可比。"),
]));

// ===== 2 独立训练确认 =====
content.push(h1("2  三个模型均为独立训练的 LoRA（确认）"));
content.push(para([
  t("明确结论：", { bold: true }),
  t("是。三个模型均从同一个未在本任务上微调过的原始基座 Qwen3.8-27B-FP8 独立初始化 LoRA 权重训练，彼此之间不存在任何继承、续训或 checkpoint 加载关系。证据有三："),
]));
content.push(...numlist([
  [t("训练命令一致指向基座目录。", { bold: true }), t(" 三份训练脚本中 swift sft 的 --model 参数均为 ./Qwen3.8-27B-FP8，且不含 --resume_from_checkpoint、--adapters 等任何续训参数，LoRA 适配器每次从零初始化。")],
  [t("训练步数与数据量严格成正比。", { bold: true }), t(" 基线 1,288 步（20,718 条）、all1 1,840 步（29,843 条）、all2 1,532 步（24,767 条），步数 / 样本比均为 0.062（= 2 epochs ÷ 32 全局 batch）；若从已有模型续训，步数将从上一模型的终点继续累计，而非按数据量重新计算。")],
  [t("单步耗时完全一致。", { bold: true }), t(" 三个作业分别为 17.9 / 17.9 / 17.8 秒 / 步（总时长 ÷ 总步数），计算负载同构；各 run 的 checkpoint 编号（如 1200 / 1600 / 1840）也从低位重新计数，与全新训练一致。")],
], "n-confirm"));

content.push(caption("表 1 · 三次训练的执行记录"));
content.push(tbl(
  ["模型", "训练数据构成", "样本数", "总步数", "训练时长", "作业号"],
  [
    ["基线", "ten_class（原始标注体系）", "20,718", "1,288", "6.4 h", "161271"],
    ["data_all_1", "ten_class + 02_split_4000 补充 9,125 条", "29,843", "1,840", "9:09:03", "164137"],
    ["data_all_2", "ten_class + 0916 去除疾病简称批 4,049 条", "24,767", "1,532", "7:33:07", "164158"],
  ],
  [1250, 3200, 950, 950, 1150, 1526],
  { zebra: true }
));
content.push(note("注：三个训练作业（sacct 状态均为 COMPLETED）保留的 checkpoint 分别为 800/1200/1288（最优 1200）、1200/1600/1840、800/1200/1532；评估时自动选取各 run 中 eval_loss 最低者。"));

content.push(caption("表 2 · 三模型统一的训练与评估配置"));
content.push(tbl(
  ["项目", "配置（三个模型完全一致）"],
  [
    ["微调方式", "LoRA：rank 8 / alpha 32 / target all-linear（可训练参数约 0.21%）"],
    ["优化", "学习率 1e-4，cosine 衰减，warmup 5%，2 epochs"],
    ["批次", "全局 batch 32 = 2 GPU × per-device 1 × 梯度累积 16"],
    ["精度与效率", "bf16 + SDPA 注意力 + liger kernel + 梯度检查点"],
    ["序列长度", "MAX_LENGTH 1024"],
    ["检查点", "每 400 步保存并评估（save_total_limit 3），最终取 eval_loss 最低者"],
    ["评估方式", "LoRA adapter 挂载推理（不合并）、贪心解码，calc_acc.py 统计总体 / 分类别指标"],
    ["测试集", "data/test.jsonl 共 2,569 条，三个模型完全相同"],
  ],
  [1900, 7126],
  { aligns: [AlignmentType.LEFT, AlignmentType.LEFT], zebra: true }
));
content.push(para([
  t("关于有效样本数：按总步数折算的每 epoch 有效样本为 20,608 / 29,440 / 24,512 条，略少于文件行数（-0.5% / -1.4% / -1.0%），为超长样本在 MAX_LENGTH=1024 下被截断 / 过滤所致；三个模型处理方式一致，不影响对照有效性。"),
]));

// ===== 3 总体结果 =====
content.push(h1("3  测试集总体结果对比"));
content.push(caption("表 3 · 总体指标对比（测试集 2,569 条）"));
content.push(tbl(
  ["模型", "正确 / 总数", "准确率", "宏平均召回", "错误数", "相对基线"],
  [
    ["基线（ten_class）", "2,392 / 2,569", { v: "93.1%", bold: true }, "86.4%", "177", "—"],
    ["data_all_1（+9,125）", "2,272 / 2,569", "88.4%", "76.7%", "297", { v: "-4.7 pp（错误 +120）", color: RED }],
    ["data_all_2（+4,049）", "2,257 / 2,569", "87.9%", "76.5%", "312", { v: "-5.2 pp（错误 +135）", color: RED }],
  ],
  [1900, 1500, 1150, 1400, 950, 2126],
  { zebra: true }
));
content.push(para([
  t("两版数据增强均导致显著退化：准确率 -4.7 / -5.2 个百分点，宏平均召回 -9.7 / -9.9 个百分点，错误数从 177 条增至 297 / 312 条（+68% / +76%）。"),
]));
content.push(para([
  t("all1 略优于 all2（+0.6 个百分点），但两者差异远小于其与基线的差距。由于 all2 的新增数据是 all1 的严格子集（共享 4,049 条且标签 100% 一致），这一微小差异只反映 all1 多出的 5,076 条样本的净效应（详见 6.6 节）。"),
]));

// ===== 4 各类别召回 =====
content.push(h1("4  各类别召回率对比"));
content.push(caption("表 4 · 各类别召回率对比（按 all1 召回变化幅度排序）"));
content.push(tbl(
  ["类别", "测试支持", "基线", "data_all_1", "data_all_2", "Δ all1", "Δ all2"],
  [
    ["提示性关联", "65", "96.9%", "56.9%", "66.2%", { v: "-40.0", color: RED }, { v: "-30.7", color: RED }],
    ["无法判定", "40", "67.5%", "47.5%", "52.5%", { v: "-20.0", color: RED }, { v: "-15.0", color: RED }],
    ["益生菌", "38", "97.4%", "84.2%", "81.6%", { v: "-13.2", color: RED }, { v: "-15.8", color: RED }],
    ["人群统计", "134", "94.0%", "82.8%", "81.3%", { v: "-11.2", color: RED }, { v: "-12.7", color: RED }],
    ["机制研究", "64", "93.8%", "87.5%", "81.3%", { v: "-6.3", color: RED }, { v: "-12.5", color: RED }],
    ["共存案例", "274", "81.8%", "78.1%", "75.9%", { v: "-3.7", color: RED }, { v: "-5.9", color: RED }],
    ["干预验证", "27", "92.6%", "88.9%", "85.2%", { v: "-3.7", color: RED }, { v: "-7.4", color: RED }],
    ["无明确定论", "1,627", "97.3%", "94.3%", "94.1%", { v: "-3.0", color: RED }, { v: "-3.2", color: RED }],
    ["转述结论", "242", "89.3%", "86.8%", "83.5%", { v: "-2.5", color: RED }, { v: "-5.8", color: RED }],
    ["否定", "58", "53.4%", "60.3%", "63.8%", { v: "+6.9", color: GREEN }, { v: "+10.4", color: GREEN }],
    ["宏平均", "—", "86.4%", "76.7%", "76.5%", { v: "-9.7", color: RED, bold: true }, { v: "-9.9", color: RED, bold: true }],
  ],
  [1650, 950, 1150, 1250, 1250, 1388, 1388],
  { zebra: true, boldRows: [10] }
));
content.push(note("Δ 为召回率变化（百分点，pp），按显示值之差计算；绿色为唯一上升类别。"));
content.push(para([
  t("10 类中 9 类召回下降，唯一上升的是「否定」（+6.9 / +10.4 pp）。退化最严重的是「提示性关联」：基线 96.9%（65 条仅 2 错）降至 all1 的 56.9%（28 错）、all2 的 66.2%（22 错）；其训练份额几乎未变（2.8% → 2.9%），无法用分布偏移解释。"),
]));
content.push(para([
  t("「无法判定」本已是基线短板（67.5%），进一步增强后降至 47.5% / 52.5%；「益生菌」训练份额上升 2~3 倍，召回反而下降 13.2 / 15.8 个百分点——若标签干净，份额上升应带来召回提升，这一反向变化是"),
  t("标签噪声的典型特征", { bold: true }),
  t("（见 6.4 节）。宏平均召回的降幅（-9.7 / -9.9 pp）深于总体准确率（-4.7 / -5.2 pp），说明伤害集中于低频类——正是与新增数据口径冲突最集中的区域。"),
]));

// ===== 5 混淆模式 =====
content.push(h1("5  混淆模式对比"));
content.push(caption("表 5 · 关键混淆方向对比（真实 → 预测，条数）"));
content.push(tbl(
  ["混淆方向", "基线", "data_all_1", "data_all_2", "说明"],
  [
    ["误判为「无明确定论」合计", "79", "101", "122", "新增错误主要汇入多数类"],
    ["「无明确定论 ↔ 共存案例」双向", "75", "72", "80", "头号混淆对未解决"],
    ["「否定 → 无明确定论」", "24", "20", "17", "唯一改善的混淆方向"],
    ["「提示性关联 → 共存案例」", "≤2", "13", "10", "基线该类总共仅 2 错，近乎全新"],
    ["「转述结论 → 无明确定论」", "—", "17", "22", "新增错误方向"],
    ["「人群统计 → 无明确定论」", "—", "7", "12", "新增错误方向"],
    ["「无明确定论 → 无法判定」", "—", "10", "14", "新增错误方向"],
  ],
  [3100, 900, 1100, 1100, 2826],
  { zebra: true }
));
content.push(note("「—」表示基线明细未单列该方向（基线相应错误极少）；「≤2」指该方向错误不超过基线「提示性关联」的总错误数 2 条。"));
content.push(para([
  t("三个观察：其一，头号混淆对「无明确定论 ↔ 共存案例」在增强后并未解决（75 → 72 / 80 条，all2 略有恶化）；其二，新增错误高度集中地汇入多数类「无明确定论」（79 → 101 / 122 条），这与新增数据对测试样本的改标方向高度一致（见 6.2 节表 9）；其三，基线近乎完美的「提示性关联」出现全新错误方向（→ 共存案例 13 / 10 条），与该类召回崩塌直接对应。"),
]));

// ===== 6 归因分析 =====
content.push(h1("6  精度下降的数据侧归因分析"));
content.push(para([
  t("训练配置已被单变量对照排除（第 2 节），精度下降的原因必然在数据本身。以下从四个层面归因：6.1 标注口径冲突（"),
  t("主因", { bold: true }),
  t("）、6.2 测试集直接暴露（传导路径）、6.3 等级子码漂移（口径冲突的独立佐证）、6.4–6.5 份额稀释与格式失配（次要放大因素）、6.6 两版本几乎无差异的原因。全部统计由 scripts/analyze_data_shift.py 对融合明细（data_all_1_all.csv / data_all_2_all.csv，含来源标记）计算得出。"),
]));

content.push(h2("6.1  主因：新增标注与基座标注的口径冲突"));
content.push(para([
  t("新增 9,125 条与基座训练集共享 "),
  t("1,064 个实体对", { bold: true }),
  t("（同一「病原—疾病」组合），其中 "),
  t("427 对（40%）多数标签不一致", { bold: true, color: RED }),
  t("；落在这些冲突对上的新增样本达 896 条，占全部新增的 9.8%。"),
]));
content.push(para([
  t("需要澄清一个容易误读的数字：同一实体对在不同摘要语境下本就可以拥有不同标签（语境依赖是本任务的常态）——基座自身同对多标率 20.7%（7,829 对中 1,623 对），新增批次内部为 16.3%，反而更低。问题不在「批内多标」，而在"),
  t("两套标注对重叠实体对给出了系统性不同的多数标签", { bold: true }),
  t("：40% 的冲突率远超语境差异所能解释的范围。"),
]));
content.push(caption("表 6 · 实体对标签冲突方向 Top 10（基座多数标签 → 新增多数标签）"));
content.push(tbl(
  ["冲突方向（基座 → 新增）", "冲突对数"],
  [
    ["无明确定论 → 人群统计", "46"],
    ["转述结论 → 无明确定论", "32"],
    ["共存案例 → 无明确定论", "32"],
    ["无明确定论 → 否定", "32"],
    ["无明确定论 → 提示性关联", "30"],
    ["无明确定论 → 转述结论", "23"],
    ["无明确定论 → 益生菌", "21"],
    ["人群统计 → 无明确定论", "18"],
    ["益生菌 → 无明确定论", "17"],
    ["无明确定论 → 无法判定", "15"],
  ],
  [6500, 2526],
  { zebra: true }
));
content.push(caption("表 7 · 样本量最大的冲突簇"));
content.push(tbl(
  ["实体对（病原 | 疾病）", "基座标签", "新增标签", "新增样本数"],
  [
    ["EB 病毒 | 多发性硬化", "转述结论", "人群统计", "52"],
    ["双歧杆菌 | 溃疡性结肠炎", "无明确定论", "益生菌", "44"],
    ["嗜酸乳杆菌 | 溃疡性结肠炎", "无明确定论", "益生菌", "25"],
    ["酪酸梭菌 | 溃疡性结肠炎", "益生菌", "无明确定论", "14"],
    ["鼠李糖乳杆菌 | 溃疡性结肠炎", "无明确定论", "益生菌", "13"],
    ["沙眼衣原体 | 反应性关节炎", "转述结论", "干预验证", "12"],
  ],
  [3700, 1600, 1600, 2126],
  { zebra: true }
));
content.push(para([
  t("冲突不是随机噪声，而是成簇、成方向的：最大簇集中在溃疡性结肠炎（UC）—益生菌边界且双向改写（82 条把「无明确定论」改标为「益生菌」，另有 17 对反向，如酪酸梭菌|UC 的 14 条）；EB 病毒—多发性硬化一簇 52 条把「转述结论」改标为「人群统计」。这些冲突直接改写了模型对相关实体对的决策边界，是各类召回普遍下降的第一原因。"),
]));

content.push(h2("6.2  传导路径：17% 测试样本被新增数据「改标」"));
content.push(para([
  t("436 / 2,569 条测试样本（"),
  t("17.0%", { bold: true, color: RED }),
  t("）的实体对出现在新增训练数据中、且多数标签与测试真值不同。对这些样本，模型在训练中收到了与测试答案方向相反的监督信号。表 8 将各类别的暴露率与召回变化并列："),
]));
content.push(caption("表 8 · 测试集暴露率与召回变化对照（按暴露率降序）"));
content.push(tbl(
  ["类别", "暴露 / 支持", "暴露率", "Δ all1", "Δ all2", "基座训练份额"],
  [
    ["无法判定", "20 / 40", "50%", { v: "-20.0", color: RED }, { v: "-15.0", color: RED }, "1.4%"],
    ["人群统计", "54 / 134", "40%", { v: "-11.2", color: RED }, { v: "-12.7", color: RED }, "5.3%"],
    ["提示性关联", "25 / 65", "38%", { v: "-40.0", color: RED }, { v: "-30.7", color: RED }, "2.8%"],
    ["益生菌", "14 / 38", "37%", { v: "-13.2", color: RED }, { v: "-15.8", color: RED }, "1.5%"],
    ["转述结论", "79 / 242", "33%", { v: "-2.5", color: RED }, { v: "-5.8", color: RED }, "10.4%"],
    ["否定", "17 / 58", "29%", { v: "+6.9", color: GREEN }, { v: "+10.4", color: GREEN }, "2.4%"],
    ["共存案例", "78 / 274", "28%", { v: "-3.7", color: RED }, { v: "-5.9", color: RED }, "10.3%"],
    ["机制研究", "16 / 64", "25%", { v: "-6.3", color: RED }, { v: "-12.5", color: RED }, "2.6%"],
    ["干预验证", "5 / 27", "19%", { v: "-3.7", color: RED }, { v: "-7.4", color: RED }, "1.1%"],
    ["无明确定论", "128 / 1,627", "8%", { v: "-3.0", color: RED }, { v: "-3.2", color: RED }, "62.1%"],
  ],
  [1600, 1500, 1150, 1350, 1350, 2076],
  { zebra: true }
));
content.push(note("「暴露」指测试样本的实体对在新增训练数据中出现且多数标签 ≠ 测试真值；all1 与 all2 的暴露完全相同（436 条），因其全部来自两版共享的新增样本。"));
content.push(para([
  t("暴露率与召回降幅高度相关：暴露率最高的四类——无法判定（50%）、人群统计（40%）、提示性关联（38%）、益生菌（37%）——全部出现两位数召回下滑；「无明确定论」仅 8% 暴露、且拥有 62.1% 训练份额的锚定效应，只下降 3.0 / 3.2 个百分点。"),
]));
content.push(para([
  t("例外恰恰验证了机制——「否定」暴露率 29% 却逆势上升", { bold: true }),
  t("，原因有三：其一，新增 445 条否定样本的标注口径与基座一致（等级子码 -1.1 占比 95% → 99%，见表 10 对照行）；其二，该类样本量从 506 条增至 951 条，接近翻倍；其三，冲突方向恰好是「基座无明确定论 → 新增否定」（32 对），等于把决策边界定向推向否定。口径一致 + 定向增量，构成一次「意外的有效增强」。"),
]));
content.push(caption("表 9 · 暴露测试样本的改标方向 Top 6（测试真值 → 新增多数标签）"));
content.push(tbl(
  ["改标方向", "样本数"],
  [
    ["共存案例 → 无明确定论", "43"],
    ["转述结论 → 无明确定论", "39"],
    ["人群统计 → 无明确定论", "38"],
    ["无明确定论 → 人群统计", "33"],
    ["无明确定论 → 转述结论", "30"],
    ["无明确定论 → 提示性关联", "24"],
  ],
  [6500, 2526],
  { zebra: true }
));
content.push(para([
  t("改标方向与模型实际错误方向吻合：新增数据把暴露样本大量改标向「无明确定论」（共存案例 43 条、转述结论 39 条、人群统计 38 条）；模型的新增错误同样集中于此（误判为「无明确定论」的错误 79 → 101 / 122 条，见第 5 节）。"),
  t("监督信号的方向与错误的方向一致，因果链闭合。", { bold: true }),
]));

content.push(h2("6.3  独立佐证：标注等级子码漂移"));
content.push(para([
  t("每条标注除 10 类主标签外还携带「关系具体等级」子码（如共存案例 3.1~3.4、提示性关联 1.1~1.3）。子码是标注细则理解的直接痕迹，对比两批数据的子码分布："),
]));
content.push(caption("表 10 · 标注等级子码分布漂移（基座 → 新增批，占该类比例）"));
content.push(tbl(
  ["类别 · 子码", "基座占比", "新增批占比", "解读"],
  [
    ["共存案例 · 3.3", "27%", "56%", "子码重心整体移位"],
    ["提示性关联 · 1.3", "9%", "22%", "子码重心整体移位"],
    ["干预验证 · 6.3", "5%", "22%", "子码重心整体移位"],
    ["无明确定论 · 0.5", "7%", "21%", "子码重心整体移位"],
    ["否定 · -1.1（对照）", "95%", "99%", "高度一致 → 唯一改善类"],
  ],
  [2600, 1700, 1800, 2926],
  { zebra: true }
));
content.push(para([
  t("四个类别出现子码分布的整体移位，意味着两批标注对细粒度判定细则的理解存在系统性差异——很可能出自不同批次、不同标注人员或不同版本的标注指南。对照组再次指向同一结论：「否定」的子码分布高度一致，它正是唯一召回上升的类别。"),
]));

content.push(h2("6.4  次要因素一：类别份额稀释与噪声放大"));
content.push(caption("表 11 · 关键类别训练份额变化"));
content.push(tbl(
  ["类别", "基座份额", "新增批中占比", "all1 混合份额", "all2 混合份额"],
  [
    ["益生菌", "1.5%", "13.5%", "5.2%", "3.5%"],
    ["否定", "2.4%", "4.9%", "3.2%", "2.8%"],
    ["无法判定", "1.4%", "2.8%", "1.8%", "1.6%"],
    ["共存案例", "10.3%", "1.5%", "7.7%", "8.9%"],
    ["无明确定论", "62.1%", "58.1%", "60.9%", "61.5%"],
  ],
  [1900, 1600, 1900, 1800, 1826],
  { zebra: true }
));
content.push(para([
  t("「益生菌」在新增批中占 13.5%（基座仅 1.5%），混合后训练份额升至 2~3 倍——若标签干净，份额上升应提升召回；实际召回反降 13.2 / 15.8 个百分点，且主要错误来自 UC—益生菌冲突簇（表 7）对边界的双向搅乱，是"),
  t("标签噪声被份额放大", { bold: true }),
  t("的典型特征。「共存案例」份额从 10.3% 被稀释至 7.7%（all1），叠加 32 对「共存 → 无」方向冲突，召回下降 3.7 / 5.9 个百分点。「无法判定」份额微升（1.4% → 1.8%）但暴露率高达 50%，冲突的影响远大于份额的增益。"),
]));

content.push(h2("6.5  次要因素二：[E1]/[E2] 实体标记格式失配与文本更长"));
content.push(...bullets([
  [t("格式失配：", { bold: true }), t(" 新增样本文本中的病原 / 疾病以 [E1]/[E2] 标记包裹（标记率 100%），而基座训练集与测试集均不带标记。all1 训练集 30.6% 的样本带标记、all2 为 16.3%，测试集为 0%——形成训练—测试格式偏移，模型需要自行学会「忽略」这些标记。")],
  [t("文本更长：", { bold: true }), t(" 按总步数折算，实际入训样本比文件行数少 0.5%（基线）/ 1.4%（all1）/ 1.0%（all2），旁证新增样本更长、更易在 MAX_LENGTH=1024 下被截断或过滤，损失部分上下文信息。")],
  [t("量级判断：", { bold: true }), t(" 这两个因素可以解释 all1 相对 all2 的部分额外损耗（all1 带标记样本占比约为 all2 的两倍），但不足以解释 -4.7 个百分点的主体降幅——主因仍是 6.1–6.2 的标签冲突。")],
], "b-fmt"));

content.push(h2("6.6  all1 与 all2 为何几乎无差别"));
content.push(para([
  t("all2 的新增数据（0916 批，4,049 条）是 all1（02 批，9,125 条）的严格子集：共享样本标签 100% 一致；被 0916「去除疾病简称」过滤掉的 5,076 条即为 all1 独有部分。"),
]));
content.push(caption("表 12 · all1 独有样本与两版共享样本对比"));
content.push(tbl(
  ["维度", "all1 独有（5,076 条）", "两版共享（4,049 条）"],
  [
    ["与基座重叠实体对 / 冲突对", "0 对 / 0 对", "1,064 对 / 427 对（冲突全部来源于此）"],
    ["疾病名使用简称形式占比", "54%", "5%"],
    ["疾病实体在基座中未见（所属批次整体）", "56%（02 批）", "0%"],
    ["对测试集的改标暴露", "无新增（两版暴露均为 436 条）", "436 条测试样本被改标"],
  ],
  [2900, 2900, 3226],
  { aligns: [AlignmentType.LEFT, AlignmentType.LEFT, AlignmentType.LEFT], zebra: true }
));
content.push(para([
  t("全部 427 个冲突实体对都来自两版共享的 4,049 条——两个版本「"),
  t("共享同一份冲突源", { bold: true }),
  t("」，测试集暴露（436 条）也完全相同，因此效果自然接近（88.4% vs 87.9%）。all1 独有的 5,076 条与基座实体对零重叠、零冲突，54% 使用基座从未见过的疾病简称（如 IBS、COPD）；它们不引入新的标签冲突，只带来份额稀释、格式失配与未见实体的词表噪声，净效应为 +0.6 个百分点（all1 略高于 all2）——这批无冲突数据的正向信息量略大于其噪声代价，但量级远小于标签冲突造成的伤害。"),
]));
content.push(para([
  t("0916 批全部使用标准疾病名（疾病实体在基座中的未见率为 0%，而 02 批整体为 56%），实体层确实更干净——但清洗只作用于实体层，"),
  t("标签层的口径冲突原样保留", { bold: true }),
  t("。这是「实体清洗无法修复标签冲突」的直接证据，也解释了为什么两个版本的表现几乎相同。"),
]));

// ===== 7 结论与建议 =====
content.push(h1("7  结论与建议"));
content.push(h2("7.1  结论"));
content.push(...numlist([
  [t("对照有效：", { bold: true }), t(" 三个模型为同基座、同超参、同评估流程的单变量对照（第 2 节已确认均从原始 Qwen3.8-27B-FP8 独立训练），结论可信——data_all_1 / data_all_2 两版数据增强分别使测试准确率下降 4.7 / 5.2 个百分点。")],
  [t("下降主因是标注口径冲突", { bold: true }), t("，而非数据量或训练配置：40% 的重叠实体对标签不一致、17.0% 的测试样本被改标、四个类别等级子码漂移，三者相互印证（第 6 节）。")],
  [t("唯一有效的增强是「否定」类", { bold: true }), t("：口径一致 + 数量近翻倍，召回 +6.9 / +10.4 个百分点——证明正确的增强路径存在且已得到验证。")],
  [t("「去除疾病简称」的实体清洗（0916 批）改善了实体层质量，但未触及标签层冲突，因此未能挽回精度。")],
], "n-concl"));
content.push(h2("7.2  建议"));
content.push(...numlist([
  [t("生产模型维持基线版本", { bold: true }), t("（ten_class 训练，准确率 93.1%），不建议部署任一增强版本。")],
  [t("新增数据在完成标注校准前不再混入训练。", { bold: true }), t(" 校准优先级：① 427 个冲突实体对（首推 UC—益生菌簇、EB 病毒—多发性硬化簇）；② 子码漂移的四类（共存案例、提示性关联、干预验证、无明确定论）的标注细则对齐。")],
  [t("「否定」类新增样本（445 条）口径已验证一致，可单独用于定向增强实验", { bold: true }), t("，有望在基线最弱类（53.4%）上进一步突破。")],
  [t("后续增强统一去掉 [E1]/[E2] 实体标记，与基座及测试格式对齐，消除格式变量。")],
  [t("若需公平评价新标注体系本身的价值，应按新口径重新标注一份测试集，而非沿用原口径测试集。")],
], "n-rec"));

// ===== 附录 =====
content.push(h1("附录  数据与工具索引"));
content.push(h2("A. 数据构成与过滤记录"));
content.push(...bullets([
  "data_all_1：train 29,843 / dev 2,595 / test 2,569（train = 基座 20,718 + 02_split_4000.csv 新增 9,125）",
  "data_all_2：train 24,767 / dev 2,595 / test 2,569（train = 基座 20,718 + 0916_4000例_去除疾病简称后结果.csv 新增 4,049）",
  "新增数据过滤：与原数据集重复 686 条；关系为空或非法 464 条（仅 02 批）；PMID 属于原 dev / test（防泄漏）220 / 17 条",
  "dev / test 与基线版本逐字节一致（MD5 校验通过），三模型评估完全可比",
], "b-appa"));
content.push(h2("B. 评估与归因工具"));
content.push(...bullets([
  "评估：LoRA adapter 挂载推理（贪心解码）→ calc_acc.py 输出总体 / 分类别召回与混淆；逐条明细存于超算 output/test_pred_all1_detail.jsonl、output/test_pred_all2_detail.jsonl",
  "归因分析：scripts/analyze_data_shift.py（标签分布、实体对冲突、测试暴露、实体偏移、子码漂移、批内多标等维度）",
  "逐条明细可支持进一步的样本级翻转分析（如提取「基线判对、增强版判错」的样本清单，精确定位标注分歧模式）",
], "b-appb"));

// ---------- 组装文档 ----------
const doc = new Document({
  creator: "TRAE",
  title: "Qwen3.8-27B 三模型对比实验报告",
  styles: {
    default: {
      document: {
        run: { font: F, size: 21, color: DARK },
      },
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: F, color: DARK },
        paragraph: { spacing: { before: 340, after: 160 }, outlineLevel: 0, keepNext: false, keepLines: false },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, font: F, color: "2B3A55" },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1, keepNext: false, keepLines: false },
      },
    ],
  },
  numbering: {
    config: [
      { reference: "b-fmt", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "b-appa", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "b-appb", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "n-confirm", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "n-concl", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "n-rec", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
    ],
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 },
          margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 },
        },
      },
      footers: {
        default: new Footer({
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [
              new TextRun({ text: "第 ", font: F, size: 16, color: GRAY }),
              new TextRun({ children: [PageNumber.CURRENT], font: F, size: 16, color: GRAY }),
              new TextRun({ text: " 页 / 共 ", font: F, size: 16, color: GRAY }),
              new TextRun({ children: [PageNumber.TOTAL_PAGES], font: F, size: 16, color: GRAY }),
              new TextRun({ text: " 页", font: F, size: 16, color: GRAY }),
            ],
            spacing: { after: 0 },
          })],
        }),
      },
      children: [...cover(), ...content],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(OUT, buffer);
  console.log("OK ->", OUT, `(${(buffer.length / 1024).toFixed(1)} KB)`);
});
