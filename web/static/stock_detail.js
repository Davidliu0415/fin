const stockRoot = document.getElementById("stockApp");
const stockCode = stockRoot.dataset.tsCode;
const recommendationDate = stockRoot.dataset.tradeDate;
const initialPageError = stockRoot.dataset.pageError;
const stockState = { chart: null, data: null, prediction: null, fusion: null };

const byId = (id) => document.getElementById(id);

document.addEventListener("DOMContentLoaded", () => {
  byId("refreshChartBtn").addEventListener("click", () => loadStockDetail(true));
  byId("aiDetailBtn").addEventListener("click", runFusionAnalysis);
  window.addEventListener("resize", () => stockState.chart?.resize());
  if (initialPageError) {
    showError(initialPageError);
    return;
  }
  loadStockDetail(false);
});

async function loadStockDetail(forceRefresh) {
  setButtonBusy("refreshChartBtn", true, "加载中");
  hideError();
  byId("chartStatus").textContent = "加载行情";
  try {
    const suffix = new URLSearchParams({ trade_date: recommendationDate });
    if (forceRefresh) suffix.set("refresh", "1");
    const chart = await fetchJson(`/api/stocks/${encodeURIComponent(stockCode)}/chart?${suffix}`);
    const prediction = await fetchJson(
      `/api/stocks/${encodeURIComponent(stockCode)}/prediction?trade_date=${encodeURIComponent(recommendationDate)}`,
    );
    stockState.data = chart;
    stockState.prediction = prediction.prediction;
    stockState.fusion = null;
    renderStockHeader(chart, prediction.prediction);
    renderChart(chart.bars || [], prediction.prediction);
    renderTradePlan(prediction.prediction);
    renderSignals(prediction.prediction);
    renderCoverage(prediction.enrichment || chart);
    renderQuantitativeSummary(prediction.prediction);
    byId("aiPlanOutput").textContent = "点击“生成融合建议”后调用 DeepSeek。";
    byId("fusionPlanOutput").textContent = "融合结果会叠加到 K 线图。";
    byId("detailAiModel").textContent = "手动调用";
    byId("chartStatus").textContent = `${(chart.bars || []).length} 个交易日`;
  } catch (error) {
    byId("chartStatus").textContent = "加载失败";
    showError(error.message);
    renderUnavailable();
  } finally {
    setButtonBusy("refreshChartBtn", false);
  }
}

function renderStockHeader(data, prediction) {
  const bars = data.bars || [];
  const last = bars[bars.length - 1] || {};
  const recommendation = data.recommendation || {};
  byId("stockTitle").textContent = data.stock_name || stockCode;
  byId("stockMeta").textContent = `${data.ts_code || stockCode} / 推荐交易日 ${formatDate(data.trade_date)}`;
  byId("lastClose").textContent = money(last.close);
  byId("closeDate").textContent = last.date ? `K线截止 ${last.date}` : "-";
  byId("quantScore").textContent = number(recommendation.score, 4);
  byId("rankMeta").textContent = `推荐排名 ${recommendation.rank_no ?? "-"}`;
  byId("predictionConfidence").textContent = hasPlan(prediction) ? `${number(prediction.confidence, 1)}%` : "无法计算";
  byId("rewardRisk").textContent = hasPlan(prediction) ? `1 : ${number(prediction.reward_risk, 2)}` : "-";
  byId("predictionStatus").textContent = statusLabel(prediction.status);
}

function renderChart(bars, prediction, fusion = null) {
  const chartElement = byId("stockChart");
  if (!window.echarts) {
    throw new Error("本地图表组件未加载，请检查 web/static/vendor/echarts.min.js。");
  }
  stockState.chart?.dispose();
  stockState.chart = echarts.init(chartElement, null, { renderer: "canvas" });

  const categories = bars.map((bar) => bar.date);
  const candleData = bars.map((bar) => [bar.open, bar.close, bar.low, bar.high]);
  const changeColors = bars.map((bar) => (Number(bar.close) >= Number(bar.open) ? "#c0392b" : "#16845b"));
  const quantEnabled = hasPlan(prediction);
  const fusionEnabled = hasPlan(fusion);
  const quantBuyArea = quantEnabled ? [[{ name: "量化买入", yAxis: prediction.buy_low }, { yAxis: prediction.buy_high }]] : [];
  const quantSellArea = quantEnabled ? [[{ name: "量化卖出", yAxis: prediction.sell_low }, { yAxis: prediction.sell_high }]] : [];
  const quantStops = quantEnabled
    ? [{ name: "量化止损", yAxis: prediction.stop_loss, lineStyle: { color: "#c0362c", type: "dashed", width: 1.4 } }]
    : [];
  const fusionBuyArea = fusionEnabled ? [[{ name: "融合买入", yAxis: fusion.buy_low }, { yAxis: fusion.buy_high }]] : [];
  const fusionSellArea = fusionEnabled ? [[{ name: "融合卖出", yAxis: fusion.sell_low }, { yAxis: fusion.sell_high }]] : [];
  const fusionStops = fusionEnabled
    ? [{ name: "融合止损", yAxis: fusion.stop_loss, lineStyle: { color: "#087b86", type: "dashed", width: 2 } }]
    : [];

  stockState.chart.setOption({
    animation: false,
    color: ["#1f6feb", "#8b5cf6", "#087b86", "#c0392b"],
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "cross" },
      backgroundColor: "rgba(23, 32, 42, 0.94)",
      textStyle: { color: "#fff" },
    },
    axisPointer: { link: [{ xAxisIndex: "all" }] },
    dataZoom: [
      { type: "inside", xAxisIndex: [0, 1, 2], start: 0, end: 100 },
      { type: "slider", xAxisIndex: [0, 1, 2], height: 18, bottom: 4, start: 0, end: 100 },
    ],
    grid: [
      { left: 62, right: 24, top: 28, height: "46%" },
      { left: 62, right: 24, top: "60%", height: "13%" },
      { left: 62, right: 24, top: "79%", height: "13%" },
    ],
    xAxis: [0, 1, 2].map((index) => ({
      type: "category",
      data: categories,
      gridIndex: index,
      boundaryGap: true,
      axisLine: { lineStyle: { color: "#aeb9c5" } },
      axisLabel: { show: index === 2, color: "#637083", fontSize: 11 },
      axisTick: { show: false },
    })),
    yAxis: [
      { scale: true, gridIndex: 0, splitLine: { lineStyle: { color: "#e8edf2" } }, axisLabel: { color: "#637083" } },
      { scale: true, gridIndex: 1, splitLine: { show: false }, axisLabel: { color: "#637083", formatter: compactVolume } },
      { scale: true, gridIndex: 2, splitLine: { lineStyle: { color: "#eef2f6" } }, axisLabel: { color: "#637083" } },
    ],
    series: [
      {
        name: "K线",
        type: "candlestick",
        data: candleData,
        itemStyle: { color: "#c0392b", color0: "#16845b", borderColor: "#c0392b", borderColor0: "#16845b" },
        markArea: {
          silent: true,
          itemStyle: { color: "rgba(22, 132, 91, 0.15)" },
          label: { color: "#16845b", fontSize: 11 },
          data: quantBuyArea,
        },
        markLine: { silent: true, symbol: "none", label: { formatter: "{b}", color: "#c0362c" }, data: quantStops },
      },
      hiddenRangeSeries("量化卖出", bars, quantSellArea, "rgba(192, 54, 44, 0.14)", "#c0362c"),
      hiddenRangeSeries("融合买入", bars, fusionBuyArea, "rgba(8, 123, 134, 0.24)", "#087b86", fusionStops),
      hiddenRangeSeries("融合卖出", bars, fusionSellArea, "rgba(183, 121, 31, 0.20)", "#a66710"),
      ...["ma5", "ma10", "ma20"].map((key) => ({
        name: key.toUpperCase(),
        type: "line",
        data: bars.map((bar) => bar[key]),
        showSymbol: false,
        lineStyle: { width: 1.3 },
      })),
      {
        name: "成交量",
        type: "bar",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: bars.map((bar, index) => ({ value: bar.volume, itemStyle: { color: changeColors[index] } })),
      },
      {
        name: "MACD",
        type: "bar",
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: bars.map((bar) => ({
          value: bar.macd_hist,
          itemStyle: { color: Number(bar.macd_hist) >= 0 ? "#c0392b" : "#16845b" },
        })),
      },
      {
        name: "DIFF",
        type: "line",
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: bars.map((bar) => bar.macd),
        showSymbol: false,
        lineStyle: { width: 1.1, color: "#1f6feb" },
      },
      {
        name: "DEA",
        type: "line",
        xAxisIndex: 2,
        yAxisIndex: 2,
        data: bars.map((bar) => bar.macd_signal),
        showSymbol: false,
        lineStyle: { width: 1.1, color: "#8b5cf6" },
      },
    ],
  });
}

function hiddenRangeSeries(name, bars, data, color, labelColor, markLines = []) {
  return {
    name,
    type: "line",
    data: bars.map((bar) => bar.close),
    lineStyle: { opacity: 0 },
    symbol: "none",
    markArea: {
      silent: true,
      itemStyle: { color },
      label: { color: labelColor, fontSize: 11 },
      data,
    },
    markLine: markLines.length
      ? { silent: true, symbol: "none", label: { formatter: "{b}", color: labelColor }, data: markLines }
      : undefined,
  };
}

function renderTradePlan(prediction) {
  byId("tradePlan").innerHTML = planMarkup(prediction, { compact: false });
}

function renderQuantitativeSummary(prediction) {
  byId("quantitativeSummary").innerHTML = planMarkup(prediction, { compact: true });
}

function planMarkup(plan, { compact }) {
  if (!hasPlan(plan)) {
    return `<div class="no-trade-state"><strong>无法计算交易区间</strong><p>${escapeHtml(plan?.message || "有效 K 线或价格数据不足")}</p><small>${escapeHtml(plan?.risk_tip || "请检查行情数据后刷新。")}</small></div>`;
  }
  const nonEntry = plan.status !== "entry"
    ? `<div class="watch-state"><strong>${escapeHtml(statusLabel(plan.status))}</strong><p>${escapeHtml(plan.message || "仅作为观察区间，不宜追涨或扩大仓位。")}</p></div>`
    : "";
  const detailStats = compact ? "" : `
    <dl class="plan-stats">
      <dt>参考入场</dt><dd>${money(plan.entry_reference)}</dd>
      <dt>持有周期</dt><dd>${plan.expected_horizon_days || 5} 个交易日</dd>
      <dt>预估支撑</dt><dd>${money(plan.support)}</dd>
      <dt>预估阻力</dt><dd>${money(plan.resistance)}</dd>
      <dt>风险收益比</dt><dd>1 : ${number(plan.reward_risk, 2)}</dd>
    </dl>`;
  const guardrail = plan.guardrails ? `<p class="guardrail-copy">${escapeHtml(plan.guardrails)}</p>` : "";
  return `${nonEntry}
    <div class="price-range buy-range"><span>买入观察区间</span><strong>${priceRange(plan.buy_low, plan.buy_high)}</strong></div>
    <div class="price-range sell-range"><span>卖出目标区间</span><strong>${priceRange(plan.sell_low, plan.sell_high)}</strong></div>
    <div class="price-range stop-range"><span>止损失效位</span><strong>${money(plan.stop_loss)}</strong></div>
    ${detailStats}
    <p class="risk-copy">${escapeHtml(plan.risk_tip || "1-5 个交易日参考，不构成自动下单指令。")}</p>
    ${guardrail}`;
}

function renderSignals(prediction) {
  const indicators = prediction.indicators || {};
  byId("indicatorSummary").textContent = indicators.rsi14 == null
    ? "数据不足"
    : `RSI ${number(indicators.rsi14, 1)} / ATR ${money(indicators.atr14)}`;
  const signals = prediction.signals || [];
  const factors = prediction.factor_breakdown || [];
  const factorHtml = factors.length
    ? factors.map((factor) => `<p class="factor-item">${escapeHtml(factor.label)}: ${escapeHtml(String(factor.value))}</p>`).join("")
    : "";
  byId("signalList").innerHTML = signals.length
    ? signals.map((signal) => `<p class="signal-item">${escapeHtml(signal)}</p>`).join("") + factorHtml
    : `<p class="empty">暂无明确量化信号</p>${factorHtml}`;
}

function renderCoverage(enrichment) {
  const coverage = enrichment.data_coverage || {};
  const statuses = enrichment.source_status || [];
  byId("sourceCoverage").textContent = `${coverage.available ?? 0}/${coverage.total ?? 0} 可用`;
  byId("sourceStatusList").innerHTML = statuses.length
    ? statuses.map((item) => `
      <div class="source-status source-${escapeHtml(item.state || "error")}">
        <span>${escapeHtml(item.label || item.source || "Tushare")}</span>
        <strong>${escapeHtml(sourceStateLabel(item.state))}</strong>
        <small>${escapeHtml(item.message || "")}</small>
      </div>`).join("")
    : `<p class="empty">暂无增强数据状态</p>`;
}

async function runFusionAnalysis() {
  setButtonBusy("aiDetailBtn", true, "融合分析中");
  byId("aiPlanOutput").textContent = "正在请求 DeepSeek 独立分析量化快照...";
  byId("fusionPlanOutput").textContent = "独立分析完成后将进行第二次融合与价格边界校验...";
  hideError();
  try {
    const result = await fetchJson(
      `/api/stocks/${encodeURIComponent(stockCode)}/fusion-analysis?trade_date=${encodeURIComponent(recommendationDate)}`,
      { method: "POST" },
    );
    if (result.skipped) {
      byId("aiPlanOutput").textContent = result.error || "当前数据无法计算价格区间，未调用模型。";
      byId("fusionPlanOutput").textContent = "请刷新行情后重试。";
      return;
    }
    stockState.prediction = result.quantitative || stockState.prediction;
    stockState.fusion = result.fusion || null;
    byId("detailAiModel").textContent = result.model || "DeepSeek";
    renderAiPlan(result.ai_analysis || {}, result.ai_plan || {});
    renderFusionPlan(result.fusion_analysis || {}, result.fusion || {});
    renderChart(stockState.data?.bars || [], stockState.prediction, stockState.fusion);
  } catch (error) {
    const message = `融合分析失败：${error.message}`;
    byId("aiPlanOutput").textContent = message;
    byId("fusionPlanOutput").textContent = "已保留纯量化区间，未覆盖图表。";
    showError(message);
  } finally {
    setButtonBusy("aiDetailBtn", false);
  }
}

function renderAiPlan(analysis, plan) {
  const sourceNotice = plan.fallback ? "模型价格未通过边界校验，价格已回退到纯量化区间。" : "模型价格已通过后端边界校验。";
  byId("aiPlanOutput").innerHTML = `${planMarkup(plan, { compact: true })}
    ${analysisSections(analysis)}
    <p class="guardrail-copy">${escapeHtml(sourceNotice)}</p>`;
}

function renderFusionPlan(analysis, plan) {
  const sourceNotice = plan.fallback ? "融合结果未通过校验，K线继续显示纯量化区间。" : "融合区间已叠加到 K 线图中。";
  byId("fusionPlanOutput").innerHTML = `${planMarkup(plan, { compact: true })}
    ${analysisSections(analysis, true)}
    <p class="guardrail-copy">${escapeHtml(sourceNotice)}</p>`;
}

function analysisSections(analysis, includeAgreement = false) {
  const section = (title, values) => values?.length
    ? `<section><h3>${title}</h3><ul>${values.map((value) => `<li>${escapeHtml(value)}</li>`).join("")}</ul></section>`
    : "";
  const agreement = includeAgreement && analysis.agreement
    ? `<section><h3>分歧说明</h3><p>${escapeHtml(analysis.agreement)}</p></section>`
    : "";
  return `<section><h3>观点</h3><p>${escapeHtml(analysis.view || "未返回结构化观点")}</p></section>
    ${agreement}
    ${section("积极因素", analysis.positive_factors)}
    ${section("风险因素", analysis.risk_factors)}
    ${section("执行注意事项", analysis.execution_notes)}`;
}

function renderUnavailable() {
  byId("lastClose").textContent = "-";
  byId("quantScore").textContent = "-";
  byId("predictionConfidence").textContent = "-";
  byId("rewardRisk").textContent = "-";
  byId("tradePlan").innerHTML = `<p class="empty">暂无可展示的交易区间</p>`;
  byId("quantitativeSummary").textContent = "暂无量化结果";
  byId("sourceCoverage").textContent = "-";
  byId("sourceStatusList").innerHTML = `<p class="empty">数据源状态不可用</p>`;
}

function hasPlan(plan) {
  return Boolean(plan?.has_price_plan)
    && [plan.buy_low, plan.buy_high, plan.sell_low, plan.sell_high, plan.stop_loss].every((value) => Number.isFinite(Number(value)));
}

function statusLabel(status) {
  return {
    entry: "等待触及买入区间",
    pullback_watch: "等待回踩观察",
    risk_warning: "风险收益观察",
    no_trade: "无法计算区间",
  }[status] || "量化观察";
}

function sourceStateLabel(state) {
  return {
    available: "可用",
    no_data: "无数据",
    no_permission: "无权限",
    network_error: "网络失败",
    error: "调用失败",
  }[state] || "未知";
}

function showError(message) {
  const error = byId("detailError");
  error.textContent = message;
  error.classList.remove("hidden");
}

function hideError() {
  byId("detailError").classList.add("hidden");
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok || !data.ok) {
    throw new Error(data.error || `${response.status} ${response.statusText}`);
  }
  return data;
}

function setButtonBusy(id, busy, text) {
  const button = byId(id);
  if (!button) return;
  if (!button.dataset.label) button.dataset.label = button.textContent;
  button.disabled = busy;
  button.textContent = busy ? text : button.dataset.label;
}

function priceRange(low, high) {
  return `${money(low)} - ${money(high)}`;
}

function money(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(2) : "-";
}

function number(value, digits = 2) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed.toFixed(digits) : "-";
}

function compactVolume(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "-";
  if (Math.abs(parsed) >= 100000000) return `${(parsed / 100000000).toFixed(1)}亿`;
  if (Math.abs(parsed) >= 10000) return `${(parsed / 10000).toFixed(1)}万`;
  return parsed.toFixed(0);
}

function formatDate(value) {
  const raw = String(value || "");
  return raw.length === 8 ? `${raw.slice(0, 4)}-${raw.slice(4, 6)}-${raw.slice(6)}` : raw;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
