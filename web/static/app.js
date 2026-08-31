const state = {
  latest: null,
};

const $ = (id) => document.getElementById(id);
const numFmt = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 2 });

document.addEventListener("DOMContentLoaded", () => {
  $("refreshBtn").addEventListener("click", loadDashboard);
  $("runBtn").addEventListener("click", () => {
    window.location.href = "/run-quant";
  });
  $("aiBtn").addEventListener("click", runDeepSeek);
  loadDashboard();
});

async function loadDashboard() {
  setBusy("refreshBtn", true);
  try {
    const [health, latest, reviews, news] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/recommendations/latest"),
      fetchJson("/api/reviews/stats"),
      fetchJson("/api/news/sentiment"),
    ]);
    state.latest = latest;
    renderHealth(health);
    renderLatest(latest);
    renderReviews(reviews);
    renderNews(news);
  } catch (error) {
    $("stockRows").innerHTML = `<tr><td colspan="10" class="empty">${escapeHtml(error.message)}</td></tr>`;
  } finally {
    setBusy("refreshBtn", false);
  }
}

async function runStrategy() {
  setBusy("runBtn", true, "运行中");
  try {
    const result = await fetchJson("/api/run-strategy", { method: "POST" });
    if (!result.ok) throw new Error(result.error || "量化任务失败");
    await loadDashboard();
  } catch (error) {
    alert(error.message);
  } finally {
    setBusy("runBtn", false);
  }
}

async function runDeepSeek() {
  setBusy("aiBtn", true, "分析中");
  $("aiOutput").textContent = "DeepSeek 正在分析最新组合...";
  try {
    const payload = state.latest?.items ? { items: state.latest.items } : {};
    const result = await fetchJson("/api/deepseek/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!result.ok) throw new Error(result.error || "DeepSeek 分析失败");
    $("aiModel").textContent = result.model || "DeepSeek";
    $("aiOutput").textContent = result.analysis || "无返回内容";
  } catch (error) {
    $("aiOutput").textContent = error.message;
  } finally {
    setBusy("aiBtn", false);
  }
}

function renderHealth(data) {
  const db = data.db || {};
  $("dbStatus").textContent = db.ok ? "正常" : "异常";
  $("dbMeta").textContent = db.ok
    ? `记录 ${db.total || 0}，未复盘 ${db.unreviewed || 0}`
    : (db.error || "-");

  const deepseek = data.llm?.deepseek || {};
  $("llmStatus").textContent = deepseek.configured
    ? `${data.llm.provider} / ${deepseek.model}`
    : "DeepSeek未配置";
  $("aiModel").textContent = deepseek.model || "-";
}

function renderLatest(data) {
  $("tradeDate").textContent = formatDate(data.trade_date);
  $("recommendCount").textContent = `${data.count || 0} 只候选`;
  const rows = data.items || [];
  if (!rows.length) {
    $("stockRows").innerHTML = `<tr><td colspan="10" class="empty">暂无推荐记录</td></tr>`;
  } else {
    $("stockRows").innerHTML = rows.map(renderStockRow).join("");
  }
  renderQuantTop3(data.quant_top3 || { items: [] });
}

function renderStockRow(row) {
  const pnl = row.pnl_pct;
  const review = pnl === null || pnl === undefined
    ? "待复盘"
    : `${signed(pnl)}%`;
  return `
    <tr>
      <td>${row.rank_no ?? ""}</td>
      <td>${escapeHtml(row.ts_code || "")}</td>
      <td><a class="stock-link" href="/stocks/${encodeURIComponent(row.ts_code || "")}?trade_date=${encodeURIComponent(row.trade_date || "")}">${escapeHtml(row.stock_name || row.ts_code || "")}</a></td>
      <td class="num">${money(row.buy_price)}</td>
      <td class="num positive">${signed(row.pct_chg)}%</td>
      <td class="num">${fmt(row.rsi_14, 1)}</td>
      <td class="${sentClass(row.news_sentiment)}">${fmt(row.news_sentiment, 2)}</td>
      <td class="num ${Number(row.net_mf_today) >= 0 ? "positive" : "negative"}">${fmt(row.net_mf_today, 0)}</td>
      <td class="num">${fmt(row.score, 4)}</td>
      <td class="${Number(pnl) > 0 ? "positive" : Number(pnl) < 0 ? "negative" : "neutral"}">${review}</td>
    </tr>
  `;
}

function renderQuantTop3(plan) {
  const items = plan.items || [];
  if (!items.length) {
    $("quantTop3").innerHTML = `<div class="empty">${escapeHtml(plan.summary || "暂无量化优选")}</div>`;
    return;
  }
  $("quantTop3").innerHTML = items.map((item) => `
    <article class="pick">
      <h3>${item.rank}. ${escapeHtml(item.ts_code || "")}</h3>
      <dl>
        <dt>优选分</dt><dd>${fmt(item["量化优选分"], 4)}</dd>
        <dt>买入价</dt><dd>${escapeHtml(item["建议买入价"] || "-")}</dd>
        <dt>止损位</dt><dd>${escapeHtml(item["止损位"] || "-")}</dd>
        <dt>目标位</dt><dd>${escapeHtml(item["目标位"] || "-")}</dd>
        <dt>仓位</dt><dd>${fmt(item["建议仓位"], 1)}%</dd>
        <dt>金额</dt><dd>${numFmt.format(item["建议金额"] || 0)} 元</dd>
      </dl>
    </article>
  `).join("");
}

function renderReviews(data) {
  const stats = data.stats || {};
  const total = Number(stats.total || 0);
  const wins = Number(stats.win_count || 0);
  const winRate = total > 0 ? `${fmt((wins / total) * 100, 1)}%` : "-";
  $("winRate").textContent = winRate;
  $("reviewMeta").textContent = total > 0
    ? `样本 ${total}，均值 ${signed(stats.avg_pnl_pct)}%`
    : "暂无复盘样本";
}

function renderNews(data) {
  const market = data.market || {};
  $("marketSentiment").textContent = `${market.label || "中性"} ${fmt(market.score, 2)}`;
  $("newsSource").textContent = market.source || "-";
  $("newsScore").textContent = fmt(market.score, 2);
  const items = market.items || [];
  $("newsList").innerHTML = items.length
    ? items.slice(0, 8).map((item) => `
      <article class="news-item">
        <h3>${escapeHtml(item.title || "")}</h3>
        <p>${escapeHtml(item.source || "")}${item.time ? " · " + escapeHtml(String(item.time)) : ""}</p>
      </article>
    `).join("")
    : `<div class="empty">暂无新闻</div>`;
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `${response.status} ${response.statusText}`);
  }
  return data;
}

function setBusy(id, busy, text) {
  const el = $(id);
  if (!el) return;
  if (!el.dataset.label) el.dataset.label = el.textContent;
  el.disabled = busy;
  el.textContent = busy ? (text || "处理中") : el.dataset.label;
}

function fmt(value, digits = 2) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "-";
  return n.toFixed(digits);
}

function money(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "-";
  return n.toFixed(2);
}

function signed(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "-";
  return `${n >= 0 ? "+" : ""}${n.toFixed(2)}`;
}

function sentClass(value) {
  const n = Number(value);
  if (n >= 0.65) return "positive";
  if (n <= 0.35) return "negative";
  return "neutral";
}

function formatDate(value) {
  if (!value) return "-";
  const s = String(value);
  return s.length === 8 ? `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6)}` : s;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}
