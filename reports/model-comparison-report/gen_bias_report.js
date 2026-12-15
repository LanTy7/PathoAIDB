const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Footer, AlignmentType, HeadingLevel, BorderStyle, WidthType,
  ShadingType, VerticalAlign, PageNumber, PageBreak,
} = require("docx");

const OUT = "d:\\Object\\BigModel\\reports\\\u8bad\u7ec3\u504f\u5dee\u5206\u6790\u62a5\u544a.docx";

const F = { ascii: "Arial", hAnsi: "Arial", eastAsia: "Microsoft YaHei" };
const CW = 9026;
const RED = "C00000";
const GREEN = "1E7B34";
const GRAY = "64748B";
const DARK = "1B2430";
const HDR_FILL = "D9E7F5";
const ZEBRA = "F3F7FB";
const BOX_FILL = "FFF6E5";

function t(s, o = {}) {
  return new TextRun({ text: s, font: F, size: o.size || 21, bold: o.bold || false, color: o.color });
}
function para(children, o = {}) {
  const kids = typeof children === "string" ? [t(children, o.run || {})] : children;
  return new Paragraph({ children: kids, alignment: o.align, spacing: { after: o.after != null ? o.after : 140, before: o.before || 0, line: o.line || 312 }, numbering: o.numbering });
}
function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(text, { size: 30, bold: true, color: DARK })], spacing: { before: 300, after: 140 } });
}
function h2(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [t(text, { size: 25, bold: true, color: "2B3A55" })], spacing: { before: 220, after: 100 } });
}
function caption(text) {
  return new Paragraph({ children: [t(text, { size: 19, bold: true, color: "3D4A5C" })], spacing: { before: 200, after: 70 } });
}
function box(children) {
  return new Paragraph({
    children, alignment: AlignmentType.LEFT,
    shading: { fill: BOX_FILL, type: ShadingType.CLEAR },
    spacing: { before: 100, after: 140, line: 312 },
    border: { left: { style: BorderStyle.SINGLE, size: 18, color: "E8A33D", space: 8 } },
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
  new Paragraph({ alignment: AlignmentType.CENTER, children: [t("训练偏差分析报告", { size: 46, bold: true, color: DARK })], spacing: { after: 220 } }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [t("为什么全人工审核的数据，反而不如 AI 扩充", { size: 24, color: "3D4A5C" })], spacing: { after: 200 } }),
  new Paragraph({ children: [t("", { size: 2 })], spacing: { after: 1400 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "9DB8D6", space: 1 } } }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [t("2026 年 9 月", { size: 20, color: GRAY })], spacing: { after: 120 } }),
  new Paragraph({ children: [new PageBreak()] }),
];

const content = [];

// 一句话结论
content.push(h1("一句话结论"));
content.push(box([
  t("三组数据训练出的模型中，", {}),
  t("「5000 条人工审核 + AI 扩充」的基线模型最好（90.76%）", { bold: true }),
  t("，反而超过了「全人工审核」的 all1（83.80%）和 all2（86.77%）。"),
]));
content.push(box([
  t("根本原因：", { bold: true }),
  t("all1/all2 里的补充数据（02 批），类别构成和样本风格与测试集不匹配，也就是「数据偏移」——不是标注错了，而是数据本身长歪了。", {}),
]));

// 现状
content.push(h1("一、现状：三个模型的效果"));
content.push(caption("表 1 · 在金标准测试集（3,680 条人工检查）上的准确率"));
content.push(tbl(
  ["模型", "数据来源", "准确率"],
  [
    ["基线", "5000 审核 + AI 扩充", { v: "90.76%", bold: true }],
    ["all2", "16000+4000 全人工，去简称", "86.77%"],
    ["all1", "16000+4000 全人工", "83.80%"],
  ],
  [2000, 4700, 2326],
  { zebra: true }
));
content.push(para([
  t("三个模型都用完全相同的参数、从同一个未训练的基座独立训练，唯一差别就是训练数据。所以效果差异，一定来自数据本身。"),
]));

// 偏差在哪
content.push(h1("二、偏差在哪：数据的类别构成"));
content.push(caption("表 2 · 关键类别的占比（与测试集对比）"));
content.push(tbl(
  ["类别", "基线训练", "all1 训练", "测试集", "问题"],
  [
    ["益生菌", "1.5%", { v: "6.0%", color: RED }, "4.0%", "all1 塞了太多益生菌样本"],
    ["共存案例", "10.3%", { v: "6.5%", color: RED }, "8.6%", "all1 的共存案例又太少"],
    ["无明确定论", "62.1%", "61.9%", "62.0%", "三者接近，正常"],
    ["其他 7 类", "≈", "≈", "≈", "差异不大"],
  ],
  [1800, 1700, 1700, 1500, 3326],
  { zebra: true }
));
content.push(para([
  t("一眼能看出问题最大的地方是 "),
  t("益生菌", { bold: true, color: RED }),
  t("：测试集里益生菌占 4.0%，基线训练集只有 1.5%，而 all1 却堆到了 6.0%——是测试集的 1.5 倍。"),
]));

// 排除错误解释
content.push(h1("三、我们排除了哪些错误解释"));
content.push(caption("表 3 · 三个可能的解释，逐条验证"));
content.push(tbl(
  ["猜想", "验证结果", "结论"],
  [
    ["标注错了（标签噪声）", "同文献同实体对，02 与主流 90.5% 标签一致", "排除"],
    ["两批标注口径冲突", "标签本来就按原文语境标，同一实体对不同文献本就该不同关系", "排除"],
    ["数据类别/特征偏移", "益生菌占比 8.5 倍差异，且样本风格不同", { v: "成立", bold: true, color: GREEN }],
  ],
  [2600, 4200, 2226],
  { zebra: true }
));
content.push(para([
  t("前两个猜想都不成立，关键证据有两条："),
]));
content.push(para([t("① 标注口径其实是一致的。", { bold: true }), t("按「同一篇文献的同一实体对」来比，02 与主流标注的标签一致率高达 90.5%，并不是之前误算的「40% 冲突」。")]));
content.push(para([t("② 标签本来就该按原文语境标。", { bold: true }), t("全量 5.6 万条数据里，21.5% 的「病原-疾病」实体对在不同文献里被标成了不同关系（比如「链球菌—风湿热」在 375 篇文献里出现了 9 种关系）。所以同一个实体对标签不同是正常的，不是错误。")]));

// 真正原因
content.push(h1("四、真正的原因：数据偏移"));
content.push(h2("4.1  两类偏移"));
content.push(para([t("1. 类别占比偏移（看得见）", { bold: true }), t("：02 批「类别均衡补充」时，为了补少数类，大量抽取了益生菌样本，导致益生菌占比从正常的 1.5% 飙到 12.7%。混入训练后，模型过度偏向益生菌、忽视共存案例。")]));
content.push(para([t("2. 样本特征偏移（更隐蔽）", { bold: true }), t("：02 批补充来的少数类样本，摘要的写法、证据的明显程度，和测试集里的同类样本「不是一个风格」。模型学的是这批样本，考试却考的是另一批，自然考不好。")]));
content.push(h2("4.2  最有力的证据：益生菌的反例"));
content.push(caption("表 4 · 益生菌类：样本越多反而越差"));
content.push(tbl(
  ["模型", "训练集益生菌样本", "益生菌召回率"],
  [
    ["基线", "320 条（1.5%）", { v: "84.5%（最高）", bold: true, color: GREEN }],
    ["all1", "1002 条（6.0%）", "76.4%"],
  ],
  [2000, 3300, 3726],
  { zebra: true }
));
content.push(para([
  t("这个对照很说明问题：基线的益生菌样本只有 320 条，召回率却最高；all1 的益生菌样本有 1002 条（是基线的 3 倍多），召回率反而更低。"),
  t("说明益生菌不是「越多越好」，而是「样本要对味」——02 批补充的益生菌样本和测试集里的益生菌样本不是一回事。", { bold: true }),
]));

// 结论与建议
content.push(h1("五、结论与建议"));
content.push(para([t("结论：", { bold: true }), t("all1/all2 变差的根本原因是「数据偏移」——02 批补充数据的类别占比和样本特征都与测试集不匹配，而不是标注错误或口径冲突。基线靠 AI 按统一标准扩充，数据「对味」，所以效果最好。")]));
content.push(para([t("建议：", { bold: true })]));
content.push(para([t("1. ", { bold: true }), t("生产继续用基线模型（93.1%）。")]));
content.push(para([t("2. ", { bold: true }), t("后续补充数据，要控制少数类的补充比例，避免像 02 批那样把益生菌补到 12.7% 的失衡状态。")]));
content.push(para([t("3. ", { bold: true }), t("补充样本时，让样本的摘要风格与现有训练集保持一致（比如同样用 AI 按统一模板扩充），而不是直接拼接不同来源的人工审核数据。")]));

// 组装
const doc = new Document({
  creator: "TRAE",
  title: "训练偏差分析报告",
  styles: {
    default: { document: { run: { font: F, size: 21, color: DARK } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 30, bold: true, font: F, color: DARK },
        paragraph: { spacing: { before: 300, after: 140 }, outlineLevel: 0, keepNext: false, keepLines: false } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 25, bold: true, font: F, color: "2B3A55" },
        paragraph: { spacing: { before: 220, after: 100 }, outlineLevel: 1, keepNext: false, keepLines: false } },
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
