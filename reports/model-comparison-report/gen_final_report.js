const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, LevelFormat, HeadingLevel, BorderStyle,
  WidthType, ShadingType, VerticalAlign, PageNumber, PageBreak,
} = require("docx");

const OUT = "d:\\Object\\BigModel\\reports\\\u75c5\u539f\u4f53\u75be\u75c5\u5173\u7cfb\u5206\u7c7b_\u6570\u636e\u589e\u5f3a\u5b9e\u9a8c\u603b\u7ed3\u62a5\u544a.docx";

const F = { ascii: "Arial", hAnsi: "Arial", eastAsia: "Microsoft YaHei" };
const CW = 9026;
const RED = "C00000";
const GREEN = "1E7B34";
const GRAY = "64748B";
const DARK = "1B2430";
const HDR_FILL = "D9E7F5";
const ZEBRA = "F3F7FB";

function t(s, o = {}) {
  return new TextRun({
    text: s, font: F, size: o.size || 21,
    bold: o.bold || false, color: o.color, italics: o.italics || false,
  });
}
function para(children, o = {}) {
  const kids = typeof children === "string" ? [t(children, o.run || {})] : children;
  return new Paragraph({
    children: kids, alignment: o.align,
    spacing: { after: o.after != null ? o.after : 140, before: o.before || 0, line: o.line || 312 },
    numbering: o.numbering, indent: o.indent,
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

const B = { style: BorderStyle.SINGLE, size: 2, color: "C9D6E4" };
const BORDERS = { top: B, bottom: B, left: B, right: B };

function tcell(val, w, o = {}) {
  const isObj = val !== null && typeof val === "object" && !Array.isArray(val);
  const text = isObj ? val.v : val;
  const color = (isObj && val.color) || o.color;
  const bold = (isObj && val.bold) || o.bold;
  const align = (isObj && val.align) || o.align || AlignmentType.LEFT;
  const runs = Array.isArray(text) ? text : [t(String(text), { size: o.size || 19, bold, color })];
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR } : undefined,
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({ alignment: align, spacing: { after: 0, line: 260 }, children: runs })],
  });
}
function tbl(headers, rows, widths, o = {}) {
  const aligns = o.aligns || headers.map((_, i) => (i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER));
  const headerRow = new TableRow({
    cantSplit: true, tableHeader: true,
    children: headers.map((h, i) => tcell(h, widths[i], { fill: HDR_FILL, bold: true, align: AlignmentType.CENTER, size: o.size || 19 })),
  });
  const bodyRows = rows.map((r, ri) => new TableRow({
    cantSplit: true,
    children: r.map((c, i) => tcell(c, widths[i], {
      align: aligns[i], fill: o.zebra && ri % 2 === 1 ? ZEBRA : undefined,
      size: o.size || 19, bold: o.boldRows && o.boldRows.includes(ri),
    })),
  }));
  return new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths, rows: [headerRow, ...bodyRows] });
}
function bullets(items, ref) {
  return items.map((s) => para(typeof s === "string" ? [t(s)] : s, { numbering: { reference: ref, level: 0 }, after: 90 }));
}
function numlist(items, ref) {
  return items.map((s) => para(typeof s === "string" ? [t(s)] : s, { numbering: { reference: ref, level: 0 }, after: 90 }));
}

// ---------- 封面 ----------
function cover() {
  const blank = (n) => new Paragraph({ children: [t("", { size: 21 })], spacing: { after: n } });
  return [
    blank(2400),
    new Paragraph({ alignment: AlignmentType.CENTER, children: [t("病原体—疾病关系十分类 · LoRA 微调系列实验", { size: 21, color: GRAY })], spacing: { after: 300 } }),
    new Paragraph({ alignment: AlignmentType.CENTER, children: [t("数据增强实验总结报告", { size: 52, bold: true, color: DARK })], spacing: { after: 200 } }),
    new Paragraph({ alignment: AlignmentType.CENTER, children: [t("基线（AI 扩充）与全人工审核数据集的对比分析", { size: 26, color: "3D4A5C" })], spacing: { after: 200 } }),
    new Paragraph({ children: [t("", { size: 2 })], spacing: { after: 1600 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "9DB8D6", space: 1 } } }),
    blank(1400),
    ...[
      "报告日期：2026 年 9 月 20 日",
      "基座模型：Qwen3.8-27B-FP8（三个 LoRA 均独立训练自该原始基座）",
      "训练环境：超算 hp_a800 分区 · 2 × A800 80GB · ms-swift",
      "最终评估：金标准测试集 3,680 条（人工检查）",
    ].map((s) => new Paragraph({ alignment: AlignmentType.CENTER, children: [t(s, { size: 20, color: "3D4A5C" })], spacing: { after: 120 } })),
    new Paragraph({ children: [new PageBreak()] }),
  ];
}

const content = [];

// ===== 摘要 =====
content.push(h1("摘  要"));
content.push(para([
  t("本报告对比三个从同一原始基座（Qwen3.8-27B-FP8，未在本任务上微调）独立训练的 LoRA 模型，在病原体—疾病关系十分类任务上的效果。三个模型的训练数据血缘不同："),
  t("基线", { bold: true }),
  t("由 5,000 条人工审核数据经 AI 扩充得到（20,718 条）；"),
  t("all1", { bold: true }),
  t("由 16,000 条 + 4,000 条全人工审核数据构成；"),
  t("all2", { bold: true }),
  t("在 all1 基础上减少了疾病/病原体简称的条目。"),
]));
content.push(para([
  t("在 3,680 条人工检查的金标准测试集上，三模型准确率为：基线 "),
  t("90.76%", { bold: true }),
  t("、all2 86.77%、all1 83.80%。核心结论是："),
  t("「5000 审核 + AI 扩充」的基线反而显著优于「全人工审核」的 all1/all2", { bold: true }),
  t("。"),
]));
content.push(para([
  t("归因分析表明，决定效果的关键不是数据的人工程度或总量，而是"),
  t("标注口径的一致性", { bold: true }),
  t("：基线由 AI 按统一标准扩充，口径高度一致；all1/all2 的两批人工审核（16,000 与 4,000 条）之间存在系统性标注分歧（益生菌占比 1.5% 对 12.7%、重叠实体对冲突率 40%），口径不一致导致模型学习目标互相矛盾，反而损害了性能。"),
]));
content.push(para([
  t("唯一被验证有正面价值的做法是 all2 的「去除疾病/病原体简称」：它使实体更规范，all2（86.77%）稳定优于 all1（83.80%）。综合结论：生产维持基线模型，增强数据需先统一标注口径再合入。"),
]));

// ===== 1 数据血缘 =====
content.push(h1("1  数据血缘与实验设计"));
content.push(caption("表 1 · 三模型训练数据血缘"));
content.push(tbl(
  ["模型", "数据来源", "标注方式", "训练条数"],
  [
    ["基线", "ten_class 数据集", "5,000 条人工审核 + AI 扩充", "20,718"],
    ["all1", "10000_3 + 02_split_4000", "16,000 + 4,000 条全人工审核", "20,960"],
    ["all2", "10000_3 + 0916（去简称）", "16,000 + 4,000 条全人工审核，去除简称", "15,884"],
  ],
  [1200, 3200, 3100, 1526],
  { zebra: true }
));
content.push(note("注：all2 是 all1 的「去除疾病/病原体简称」版本；0916 批为 02 批去除简称后的子集，二者人工审核口径相同。"));
content.push(para([
  t("实验设计：三个模型除训练数据外完全同构——同一基座、同一超参数、同一硬件（2 × A800），构成单变量对照实验。三个模型均从原始 Qwen3.8-27B-FP8 独立初始化 LoRA（无续训、无 checkpoint 继承），步数与数据量严格成正比（基线 1,288 步 / all1 1,310 步 / all2 993 步）。"),
]));

// ===== 2 测试集 =====
content.push(h1("2  评估方法与测试集"));
content.push(para([
  t("为公平对比，本实验使用了三个测试集，其中以「金标准测试集」为准："),
]));
content.push(...numlist([
  [t("金标准测试集（最终依据）：", { bold: true }), t("从 10000_3 + 0916（均为人工检查过的数据）按 PMID 切出 3,680 条，三个模型共用同一份，且训练集已按 PMID 剔除测试集样本，杜绝泄漏。")],
  [t("旧测试集（ten_class_test）：", { bold: true }), t("2,569 条，与基线同源，用于参考性对比（对 all1/all2 存在标注口径偏差）。")],
  [t("实体对修正测试集：", { bold: true }), t("以实体对口径用 02 覆盖旧测试集，因病原-疾病关系本质是语境依赖的，该口径有误，仅作过程记录，不纳入结论。")],
], "n-method"));

// ===== 3 总体结果 =====
content.push(h1("3  总体结果"));
content.push(caption("表 2 · 金标准测试集总体指标（3,680 条，最终依据）"));
content.push(tbl(
  ["模型", "正确 / 总数", "准确率", "宏平均召回", "相对基线"],
  [
    ["基线（AI 扩充）", "3,340 / 3,680", { v: "90.76%", bold: true }, "83.0%", "—"],
    ["all2（去简称）", "3,193 / 3,680", "86.77%", "73.2%", { v: "-3.99 pp", color: RED }],
    ["all1（全人工审核）", "3,084 / 3,680", "83.80%", "71.2%", { v: "-6.96 pp", color: RED }],
  ],
  [1900, 1600, 1300, 1500, 2726],
  { zebra: true }
));
content.push(caption("表 3 · 旧测试集总体指标（2,569 条，参考）"));
content.push(tbl(
  ["模型", "正确 / 总数", "准确率", "宏平均召回"],
  [
    ["基线（AI 扩充）", "2,392 / 2,569", { v: "93.1%", bold: true }, "86.4%"],
    ["all1（全人工审核）", "2,225 / 2,569", "86.6%", "76.7%"],
    ["all2（去简称）", "2,210 / 2,569", "86.0%", "76.5%"],
  ],
  [2200, 1900, 1600, 3326],
  { zebra: true }
));
content.push(para([
  t("无论用哪个测试集，排序一致："),
  t("基线 > all2 > all1", { bold: true }),
  t("。金标准测试集上基线领先 all1 近 7 个百分点、领先 all2 近 4 个百分点。"),
]));

// ===== 4 各类别召回 =====
content.push(h1("4  各类别召回率对比（金标准测试集）"));
content.push(caption("表 4 · 各类别召回率（按基线降序）"));
content.push(tbl(
  ["类别", "测试支持", "基线", "all1", "all2", "Δall1", "Δall2"],
  [
    ["干预验证", "26", "96.2%", "92.3%", "80.8%", { v: "-3.9", color: RED }, { v: "-15.5", color: RED }],
    ["无明确定论", "2,280", "94.7%", "90.8%", "94.1%", { v: "-3.9", color: RED }, "-0.6"],
    ["人群统计", "221", "91.0%", "86.0%", "83.7%", { v: "-5.0", color: RED }, { v: "-7.3", color: RED }],
    ["机制研究", "85", "89.4%", "58.8%", "70.6%", { v: "-30.6", color: RED }, { v: "-18.8", color: RED }],
    ["转述结论", "354", "89.3%", "69.8%", "82.2%", { v: "-19.5", color: RED }, { v: "-7.1", color: RED }],
    ["益生菌", "148", "84.5%", "76.4%", "83.1%", { v: "-8.1", color: RED }, "-1.4"],
    ["共存案例", "315", "81.9%", "81.3%", "73.0%", "-0.6", { v: "-8.9", color: RED }],
    ["提示性关联", "115", "80.9%", "51.3%", "45.2%", { v: "-29.6", color: RED }, { v: "-35.7", color: RED }],
    ["否定", "81", "75.3%", "65.4%", "74.1%", { v: "-9.9", color: RED }, "-1.2"],
    ["无法判定", "55", "47.3%", "40.0%", "45.5%", { v: "-7.3", color: RED }, "-1.8"],
    ["宏平均", "—", "83.0%", "71.2%", "73.2%", { v: "-11.8", color: RED, bold: true }, { v: "-9.8", color: RED, bold: true }],
  ],
  [1700, 950, 1050, 1050, 1050, 1288, 1288],
  { zebra: true, boldRows: [10] }
));
content.push(note("Δ 为召回率变化（百分点，pp）。基线在 10 类中 9 类最优。"));
content.push(para([
  t("两个显著差异点："),
  t("其一，提示性关联", { bold: true }),
  t("，基线 80.9% 而 all1/all2 仅 51.3% / 45.2%，近乎腰斩；"),
  t("其二，机制研究", { bold: true }),
  t("，基线 89.4% 而 all1 仅 58.8%（-30.6 pp）。这两个边界类的崩塌，是 all1/all2 整体落后的主因。"),
]));

// ===== 5 归因分析 =====
content.push(h1("5  归因分析：为何「AI 扩充」优于「全人工审核」"));
content.push(h2("5.1  核心矛盾：两批人工审核口径不一致"));
content.push(para([
  t("all1/all2 的「16,000 + 4,000」两条人工审核，其实是两套标注口径。数据证据如下："),
]));
content.push(caption("表 5 · 两批标注的关键类别占比差异"));
content.push(tbl(
  ["类别", "16,000 批（10000_3）", "4,000 批（02）", "差异"],
  [
    ["益生菌", "1.4%", "12.7%", { v: "约 9 倍", color: RED, bold: true }],
    ["共存案例", "9.5%", "1.6%", { v: "约 1/6", color: RED, bold: true }],
    ["无明确定论", "64.6%", "58.5%", "偏 6 个百分点"],
    ["转述结论", "10.0%", "5.4%", "约 1/2"],
  ],
  [2200, 2500, 2000, 2326],
  { zebra: true }
));
content.push(para([
  t("两个批次在重叠的 1,064 个「病原-疾病」实体对中，"),
  t("40% 多数标签不一致", { bold: true, color: RED }),
  t("（427 对）。这种口径冲突在训练时表现为：同一类样本被两个批次标注成不同的类别，模型收到的监督信号自相矛盾，导致边界类（提示性关联、机制研究、益生菌）决策边界被搅乱。"),
]));
content.push(para([
  t("反观基线：5,000 条人工审核作为「种子」，由 AI 按"),
  t("统一标准", { bold: true }),
  t("扩充到 20,718 条，整个训练集口径一致，模型学习目标清晰，因此虽然「人工程度」低，效果反而更好。"),
]));

content.push(h2("5.2  数据量与口径一致性的权衡"));
content.push(para([
  t("本实验揭示了一个反直觉但重要的规律："),
  t("在这个任务上，标注口径的一致性比数据量、比标注的人工程度都更关键", { bold: true }),
  t("。基线的 20,718 条（口径统一）全面优于 all1 的 20,960 条（口径分裂），也优于 all2 的 15,884 条。"),
]));

content.push(h2("5.3  去疾病/病原体简称：唯一被验证有效的方向"));
content.push(caption("表 6 · all2（去简称）相对 all1 的收益"));
content.push(tbl(
  ["指标", "all1", "all2（去简称）", "差异"],
  [
    ["准确率", "83.80%", "86.77%", { v: "+2.97 pp", color: GREEN }],
    ["宏平均召回", "71.2%", "73.2%", { v: "+2.0 pp", color: GREEN }],
    ["机制研究召回", "58.8%", "70.6%", { v: "+11.8 pp", color: GREEN }],
    ["转述结论召回", "69.8%", "82.2%", { v: "+12.4 pp", color: GREEN }],
    ["益生菌召回", "76.4%", "83.1%", { v: "+6.7 pp", color: GREEN }],
  ],
  [2400, 2200, 2200, 2226],
  { zebra: true }
));
content.push(para([
  t("在同样的全人工审核基础上，"),
  t("「去除疾病/病原体简称」带来了稳定且可观的提升", { bold: true }),
  t("（准确率 +3.0 pp，机制研究、转述结论召回各 +12 pp 左右）。原因是简称实体（如 IBS、COPD）在训练与测试中的写法不一致会造成实体匹配噪声，去除简称后实体更规范，模型学习更稳定。这是本次实验中唯一值得保留并推广的做法。"),
]));

// ===== 6 结论 =====
content.push(h1("6  结论与建议"));
content.push(h2("6.1  结论"));
content.push(...numlist([
  [t("基线最优：", { bold: true }), t("「5,000 审核 + AI 扩充」的基线在金标准测试集（90.76%）、旧测试集（93.1%）上均最优，是当前最可靠的模型。")],
  [t("全人工审核不必然更好：", { bold: true }), t("all1/all2 的「16,000 + 4,000 全人工审核」因两批标注口径不一致（40% 冲突），效果反而不如 AI 扩充的基线。")],
  [t("去简称有效：", { bold: true }), t("all2 相对 all1 稳定提升约 3 pp，是唯一被验证有效的增强手段。")],
  [t("关键规律：", { bold: true }), t("标注口径一致性 > 数据量 > 标注人工程度。")],
], "n-concl"));
content.push(h2("6.2  建议"));
content.push(...numlist([
  [t("生产维持基线模型", { bold: true }), t("（93.1%），不建议部署 all1/all2。")],
  [t("若要用 4,000 条人工审核数据（02 批）增强，必须先与 16,000 批做标注口径对齐", { bold: true }), t("，重点复核提示性关联、机制研究、益生菌、共存案例这几类的边界判据。")],
  [t("保留「去除疾病/病原体简称」的数据清洗步骤", { bold: true }), t("，它已被验证稳定有效。")],
  [t("后续扩充数据优先走「统一标准 + AI 扩充」的路线", { bold: true }), t("，而非多批次人工审核拼接。")],
], "n-rec"));

// ===== 附录 =====
content.push(h1("附录  实验记录与数据构成"));
content.push(caption("表 7 · 三次训练执行记录"));
content.push(tbl(
  ["模型", "训练条数", "总步数", "训练时长", "作业号"],
  [
    ["基线", "20,718", "1,288", "6.4 h", "161271"],
    ["all1", "20,960", "1,310", "6.5 h", "166237"],
    ["all2", "15,884", "993", "4.1 h", "166236"],
  ],
  [1400, 1500, 1300, 1300, 3526],
  { zebra: true }
));
content.push(...bullets([
  "三个模型均从原始 Qwen3.8-27B-FP8 独立训练 LoRA，无续训；dev/test 与基线对齐，评估用同一份金标准测试集。",
  "金标准测试集：从 10000_3 + 0916 按 PMID 切分（70/10/20），测试集 3,680 条；训练集已剔除测试集 PMID 防泄漏。",
  "all1 训练集剔除了金标准 dev/test 的 PMID，all2 训练集只用金标准 train，均无泄漏。",
  "归因分析工具：scripts/analyze_data_shift.py、scripts/build_gold_split.py。",
], "b-app"));

// ---------- 组装文档 ----------
const doc = new Document({
  creator: "TRAE",
  title: "病原体-疾病关系分类 数据增强实验总结报告",
  styles: {
    default: { document: { run: { font: F, size: 21, color: DARK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: F, color: DARK },
        paragraph: { spacing: { before: 340, after: 160 }, outlineLevel: 0, keepNext: false, keepLines: false } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, font: F, color: "2B3A55" },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1, keepNext: false, keepLines: false } },
    ],
  },
  numbering: {
    config: [
      { reference: "n-method", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "n-concl", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "n-rec", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
      { reference: "b-app", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 480, hanging: 240 } } } }] },
    ],
  },
  sections: [
    {
      properties: {
        page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } },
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
