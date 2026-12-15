const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Footer, AlignmentType, HeadingLevel, BorderStyle, WidthType,
  ShadingType, VerticalAlign, PageNumber, PageBreak,
} = require("docx");

const OUT = "d:\\Object\\BigModel\\reports\\\u75c5\u539f\u4f53\u75be\u75c5\u5173\u7cfb\u5206\u7c7b_\u5b9e\u9a8c\u6574\u4f53\u8bf4\u660e.docx";

const F = { ascii: "Arial", hAnsi: "Arial", eastAsia: "Microsoft YaHei" };
const CW = 9026;
const RED = "C00000";
const GRAY = "64748B";
const DARK = "1B2430";
const HDR_FILL = "D9E7F5";
const ZEBRA = "F3F7FB";

function t(s, o = {}) {
  return new TextRun({ text: s, font: F, size: o.size || 21, bold: o.bold || false, color: o.color });
}
function para(children, o = {}) {
  const kids = typeof children === "string" ? [t(children, o.run || {})] : children;
  return new Paragraph({ children: kids, alignment: o.align, spacing: { after: o.after != null ? o.after : 140, before: o.before || 0, line: o.line || 312 } });
}
function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(text, { size: 30, bold: true, color: DARK })], spacing: { before: 300, after: 140 } });
}
function caption(text) {
  return new Paragraph({ children: [t(text, { size: 19, bold: true, color: "3D4A5C" })], spacing: { before: 200, after: 70 } });
}

const B = { style: BorderStyle.SINGLE, size: 2, color: "C9D6E4" };
const BORDERS = { top: B, bottom: B, left: B, right: B };
function tcell(val, w, o = {}) {
  const isObj = val !== null && typeof val === "object" && !Array.isArray(val);
  const text = isObj ? val.v : val;
  const color = (isObj && val.color) || o.color;
  const bold = (isObj && val.bold) || o.bold;
  const align = (isObj && val.align) || o.align || AlignmentType.LEFT;
  return new TableCell({
    borders: BORDERS, width: { size: w, type: WidthType.DXA },
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR } : undefined,
    margins: { top: 70, bottom: 70, left: 110, right: 110 },
    verticalAlign: VerticalAlign.CENTER,
    children: [new Paragraph({ alignment: align, spacing: { after: 0, line: 260 }, children: [t(String(text), { size: o.size || 19, bold, color })] })],
  });
}
function tbl(headers, rows, widths, o = {}) {
  const headerRow = new TableRow({ cantSplit: true, tableHeader: true, children: headers.map((h, i) => tcell(h, widths[i], { fill: HDR_FILL, bold: true, align: AlignmentType.CENTER, size: o.size || 19 })) });
  const bodyRows = rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => tcell(c, widths[i], { fill: o.zebra && ri % 2 === 1 ? ZEBRA : undefined, size: o.size || 19 })) }));
  return new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths, rows: [headerRow, ...bodyRows] });
}

// 封面
const cover = [
  new Paragraph({ children: [t("", { size: 21 })], spacing: { after: 2000 } }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [t("病原体—疾病关系分类 实验整体说明", { size: 46, bold: true, color: DARK })], spacing: { after: 220 } }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [t("Qwen3.8-27B LoRA 微调 · 三组数据对比", { size: 24, color: "3D4A5C" })], spacing: { after: 200 } }),
  new Paragraph({ children: [t("", { size: 2 })], spacing: { after: 1400 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "9DB8D6", space: 1 } } }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [t("2026 年 9 月", { size: 20, color: GRAY })], spacing: { after: 120 } }),
  new Paragraph({ children: [new PageBreak()] }),
];

const content = [];

// 一句话结论
content.push(h1("一句话结论"));
content.push(para([
  t("三组数据独立训练出的模型中，"),
  t("「5000 条人工审核 + AI 扩充」的基线模型效果最好", { bold: true }),
  t("（金标准测试集准确率 90.76%），反超「全人工审核」的 all1（83.80%）和 all2（86.77%）。核心原因："),
  t("标注口径的一致性，比数据量、比人工审核的比例都更重要。", { bold: true }),
]));

// 数据构成
content.push(h1("三组数据是什么"));
content.push(caption("表 1 · 数据构成"));
content.push(tbl(
  ["模型", "数据来源", "标注方式", "训练量"],
  [
    ["基线", "ten_class", "5,000 条人工审核 + AI 扩充", "20,718 条"],
    ["all1", "16000 批 + 4000 批", "16,000 + 4,000 条全人工审核", "20,960 条"],
    ["all2", "all1 去除简称", "同 all1，去掉疾病/病原体简称", "15,884 条"],
  ],
  [1300, 2400, 3400, 1926],
  { zebra: true }
));
content.push(para([
  t("三个模型都从同一个未训练过的 Qwen3.8-27B-FP8 基座，用完全相同的参数独立训练，唯一差别是训练数据。"),
]));

// 结果
content.push(h1("实验结果"));
content.push(caption("表 2 · 金标准测试集（3,680 条人工检查）对比"));
content.push(tbl(
  ["模型", "准确率", "相对基线"],
  [
    ["基线（AI 扩充）", { v: "90.76%", bold: true }, "—"],
    ["all2（去简称）", "86.77%", { v: "-3.99 个百分点", color: RED }],
    ["all1（全人工审核）", "83.80%", { v: "-6.96 个百分点", color: RED }],
  ],
  [4000, 2500, 2526],
  { zebra: true }
));

// 结论
content.push(h1("结论与建议"));
content.push(para([t("1. ", { bold: true }), t("基线模型最优，生产继续使用基线（旧测试集 93.1%）。")]));
content.push(para([t("2. ", { bold: true }), t("全人工审核不必然更好：all1/all2 的两批人工数据口径不一致（如益生菌占比 1.4% 对 12.7%），互相矛盾反而拉低效果。")]));
content.push(para([t("3. ", { bold: true }), t("去简称是唯一有效改进：all2 比 all1 稳定高约 3 个百分点，说明规范实体名称有价值。")]));
content.push(para([t("4. ", { bold: true }), t("后续扩充数据，优先走「统一标准 + AI 扩充」，而不是多批人工审核拼接；若要用人工作标注，需先统一标注口径。")]));

// 组装
const doc = new Document({
  creator: "TRAE",
  title: "病原体-疾病关系分类 实验整体说明",
  styles: {
    default: { document: { run: { font: F, size: 21, color: DARK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: F, color: DARK },
        paragraph: { spacing: { before: 300, after: 140 }, outlineLevel: 0, keepNext: false, keepLines: false } },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
      new TextRun({ text: "第 ", font: F, size: 16, color: GRAY }),
      new TextRun({ children: [PageNumber.CURRENT], font: F, size: 16, color: GRAY }),
      new TextRun({ text: " 页 / 共 ", font: F, size: 16, color: GRAY }),
      new TextRun({ children: [PageNumber.TOTAL_PAGES], font: F, size: 16, color: GRAY }),
      new TextRun({ text: " 页", font: F, size: 16, color: GRAY }),
    ], spacing: { after: 0 } })], }) },
    children: [...cover, ...content],
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(OUT, buffer);
  console.log("OK ->", OUT, `(${(buffer.length / 1024).toFixed(1)} KB)`);
});
