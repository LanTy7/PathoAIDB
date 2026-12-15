/* 图表初始化 — 全部读取 :root 中的同一套 chart token，ECharts SVG 渲染、关闭动画 */
(function () {
  'use strict';

  var css = getComputedStyle(document.documentElement);
  function tok(name, fallback) {
    var v = css.getPropertyValue(name).trim();
    return v || fallback;
  }

  var series1 = tok('--chart-series-1', '#0969DA');
  var series2 = tok('--chart-series-2', '#8250DF');
  var gridColor = tok('--chart-grid', 'rgba(27,36,48,0.12)');
  var axisColor = tok('--chart-axis', '#64748B');
  var labelColor = tok('--chart-label', '#64748B');
  var tooltipBg = tok('--chart-tooltip-bg', '#FFFFFF');
  var inkColor = tok('--ink', '#1B2430');

  var FONT = "'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Segoe UI', sans-serif";

  var baseText = { color: labelColor, fontSize: 11.5, fontFamily: FONT };
  var axisCommon = {
    axisLine: { lineStyle: { color: axisColor, width: 1 } },
    axisTick: { show: false },
    axisLabel: { color: labelColor, fontSize: 11.5, fontFamily: FONT },
    splitLine: { lineStyle: { color: gridColor, width: 1 } }
  };

  function make(elId, option) {
    var el = document.getElementById(elId);
    if (!el || typeof echarts === 'undefined') return null;
    var chart = echarts.init(el, null, { renderer: 'svg' });
    chart.setOption(option);
    window.addEventListener('resize', function () { chart.resize(); });
    return chart;
  }

  function tooltip(extra) {
    return Object.assign({
      trigger: 'item',
      appendToBody: true,
      backgroundColor: tooltipBg,
      borderColor: gridColor,
      textStyle: { color: inkColor, fontSize: 12, fontFamily: FONT },
      extraCssText: 'box-shadow: 0 2px 8px rgba(27,36,48,0.15); border-radius: 8px;'
    }, extra || {});
  }

  /* ---------- 图 1 · 训练集类别分布 ---------- */
  var distData = [
    ['无明确定论', 12875], ['转述结论', 2158], ['共存案例', 2142],
    ['人群统计', 1094], ['提示性关联', 581], ['机制研究', 540],
    ['否定', 506], ['益生菌', 320], ['无法判定', 284], ['干预验证', 218]
  ];
  var distTotal = distData.reduce(function (s, d) { return s + d[1]; }, 0);

  make('chart-dist', {
    animation: false,
    grid: { left: 8, right: 72, top: 8, bottom: 8, containLabel: true },
    tooltip: tooltip({
      formatter: function (p) {
        var pct = (p.value / distTotal * 100).toFixed(1);
        return p.name + '：' + p.value.toLocaleString() + ' 条（' + pct + '%）';
      }
    }),
    xAxis: Object.assign({}, axisCommon, { type: 'value', splitLine: { show: true, lineStyle: { color: gridColor, width: 1 } } }),
    yAxis: Object.assign({}, axisCommon, {
      type: 'category', inverse: true,
      data: distData.map(function (d) { return d[0]; }),
      splitLine: { show: false }
    }),
    series: [{
      type: 'bar',
      data: distData.map(function (d) { return d[1]; }),
      itemStyle: { color: series1, borderRadius: [0, 4, 4, 0] },
      barWidth: '62%',
      label: {
        show: true, position: 'right', color: labelColor, fontSize: 11.5, fontFamily: FONT,
        formatter: function (p) {
          return p.value.toLocaleString() + ' (' + (p.value / distTotal * 100).toFixed(1) + '%)';
        }
      }
    }]
  });

  /* ---------- 图 2 · 训练损失曲线 ---------- */
  var lossSteps = [1, 135, 260, 395, 530, 655, 800, 955, 1120, 1245];
  var lossValues = [0.4144, 0.09564, 0.08799, 0.05265, 0.04351, 0.03902, 0.03218, 0.02911, 0.02862, 0.01849];

  make('chart-loss', {
    animation: false,
    grid: { left: 8, right: 24, top: 24, bottom: 8, containLabel: true },
    tooltip: tooltip({
      trigger: 'axis',
      axisPointer: { type: 'line', lineStyle: { color: gridColor } },
      formatter: function (ps) {
        var p = ps[0];
        return 'step ' + p.value[0] + '：loss = ' + p.value[1].toFixed(4);
      }
    }),
    xAxis: Object.assign({}, axisCommon, {
      type: 'value', min: 0, max: 1300,
      name: 'step', nameTextStyle: { color: labelColor, fontSize: 11, fontFamily: FONT },
      splitLine: { show: false }
    }),
    yAxis: Object.assign({}, axisCommon, {
      type: 'value', name: 'loss', min: 0, max: 0.45,
      nameTextStyle: { color: labelColor, fontSize: 11, fontFamily: FONT }
    }),
    series: [{
      type: 'line',
      data: lossSteps.map(function (s, i) { return [s, lossValues[i]]; }),
      lineStyle: { color: series1, width: 2 },
      itemStyle: { color: series1 },
      symbol: 'circle',
      symbolSize: 5,
      markLine: {
        silent: true, animation: false, symbol: 'none',
        lineStyle: { color: series2, type: 'dashed', width: 1.5 },
        label: {
          formatter: 'epoch 1 结束 (step 644)', color: series2, fontSize: 11, fontFamily: FONT,
          position: 'insideEndTop'
        },
        data: [{ xAxis: 644 }]
      }
    }]
  });

  /* ---------- 图 3 · 各类别召回率 ---------- */
  var recallData = [
    ['益生菌', 97.4, 38], ['无明确定论', 97.3, 1627], ['提示性关联', 96.9, 65],
    ['人群统计', 94.0, 134], ['机制研究', 93.8, 64], ['干预验证', 92.6, 27],
    ['转述结论', 89.3, 242], ['共存案例', 81.8, 274], ['无法判定', 67.5, 40], ['否定', 53.4, 58]
  ];

  make('chart-recall', {
    animation: false,
    grid: { left: 8, right: 64, top: 8, bottom: 8, containLabel: true },
    tooltip: tooltip({
      formatter: function (p) {
        var d = recallData[p.dataIndex];
        return d[0] + '：召回 ' + d[1].toFixed(1) + '%（' + d[2] + ' 条支持）';
      }
    }),
    xAxis: Object.assign({}, axisCommon, { type: 'value', min: 0, max: 100, axisLabel: { color: labelColor, fontSize: 11.5, fontFamily: FONT, formatter: '{value}%' } }),
    yAxis: Object.assign({}, axisCommon, {
      type: 'category', inverse: true,
      data: recallData.map(function (d) { return d[0]; }),
      splitLine: { show: false }
    }),
    series: [{
      type: 'bar',
      data: recallData.map(function (d) { return d[1]; }),
      itemStyle: { color: series1, borderRadius: [0, 4, 4, 0] },
      barWidth: '62%',
      label: {
        show: true, position: 'right', color: labelColor, fontSize: 11.5, fontFamily: FONT,
        formatter: '{c}%'
      },
      markLine: {
        silent: true, animation: false, symbol: 'none',
        lineStyle: { color: series2, type: 'dashed', width: 1.5 },
        label: {
          formatter: '宏平均 86.4%', color: series2, fontSize: 11, fontFamily: FONT,
          position: 'insideEndTop'
        },
        data: [{ xAxis: 86.4 }]
      }
    }]
  });

  /* ---------- 图 4 · 主要错误流向 ----------
     使用 series-2 紫色：错误流数据与前三图的性能数据含义不同，予以区分（非语义色）。 */
  var confData = [
    ['无明确定论 → 共存案例', 40], ['共存案例 → 无明确定论', 35],
    ['否定 → 无明确定论', 24], ['转述结论 → 无明确定论', 20],
    ['共存案例 → 转述结论', 13], ['无法判定 → 人群统计', 4],
    ['转述结论 → 提示性关联', 4], ['否定 → 转述结论', 3]
  ];
  var confTotal = 177;

  make('chart-confusion', {
    animation: false,
    grid: { left: 8, right: 56, top: 8, bottom: 8, containLabel: true },
    tooltip: tooltip({
      formatter: function (p) {
        var pct = (p.value / confTotal * 100).toFixed(1);
        return p.name + '：' + p.value + ' 条（占全部错误 ' + pct + '%）';
      }
    }),
    xAxis: Object.assign({}, axisCommon, { type: 'value', splitLine: { show: true, lineStyle: { color: gridColor, width: 1 } } }),
    yAxis: Object.assign({}, axisCommon, {
      type: 'category', inverse: true,
      data: confData.map(function (d) { return d[0]; }),
      splitLine: { show: false }
    }),
    series: [{
      type: 'bar',
      data: confData.map(function (d) { return d[1]; }),
      itemStyle: { color: series2, borderRadius: [0, 4, 4, 0] },
      barWidth: '62%',
      label: {
        show: true, position: 'right', color: labelColor, fontSize: 11.5, fontFamily: FONT,
        formatter: '{c}'
      }
    }]
  });
})();
