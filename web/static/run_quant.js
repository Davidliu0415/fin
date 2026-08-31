const steps = [
  ["db_ml", "初始化数据库 / 复盘 / ML训练"],
  ["quote", "拉取当日行情与60个交易日历史数据"],
  ["moneyflow", "计算资金流向、龙虎榜和技术指标"],
  ["news", "抓取新闻并计算情绪分"],
  ["score", "综合评分与ML修正"],
  ["save", "保存推荐记录到数据库"],
  ["top3", "生成纯量化三强和建议买入价"],
];

let source = null;
let startedAt = null;

const byId = (id) => document.getElementById(id);

document.addEventListener("DOMContentLoaded", () => {
  renderSteps();
  byId("restartRunBtn").addEventListener("click", startRun);
  byId("clearLogBtn").addEventListener("click", () => {
    byId("logBox").textContent = "";
  });
  startRun();
});

function startRun() {
  if (source) {
    source.close();
    source = null;
  }
  startedAt = Date.now();
  byId("runStatus").textContent = "运行中";
  byId("runElapsed").textContent = "0.0 秒";
  byId("currentStep").textContent = "建立实时连接";
  byId("stepTime").textContent = "-";
  byId("runCount").textContent = "-";
  byId("runTradeDate").textContent = "-";
  byId("errorState").textContent = "无";
  byId("errorHint").textContent = "-";
  byId("streamState").textContent = "连接中";
  byId("resultState").textContent = "等待";
  byId("resultBox").className = "result-box empty";
  byId("resultBox").textContent = "等待量化结果";
  byId("errorPanel").classList.add("hidden");
  byId("errorBox").textContent = "";
  byId("logBox").textContent = "";
  renderSteps();
  appendLog("正在启动量化任务...");

  source = new EventSource(`/api/run-strategy/stream?ts=${Date.now()}`);
  source.addEventListener("open", () => {
    byId("streamState").textContent = "已连接";
  });
  source.addEventListener("step", (event) => {
    const data = parseEvent(event);
    updateStep(data);
  });
  source.addEventListener("log", (event) => {
    const data = parseEvent(event);
    appendLog(data.message || "");
  });
  source.addEventListener("success", (event) => {
    const data = parseEvent(event);
    renderSuccess(data);
  });
  source.addEventListener("error", (event) => {
    if (!event.data) {
      byId("streamState").textContent = "连接异常";
      return;
    }
    const data = parseEvent(event);
    renderError(data);
  });
  source.addEventListener("done", (event) => {
    const data = parseEvent(event);
    byId("streamState").textContent = "已结束";
    if (data.elapsed !== undefined) {
      byId("runElapsed").textContent = `${Number(data.elapsed).toFixed(1)} 秒`;
    }
    if (source) {
      source.close();
      source = null;
    }
  });

  window.clearInterval(window.runTimer);
  window.runTimer = window.setInterval(updateElapsed, 500);
}

function renderSteps() {
  byId("stepList").innerHTML = steps.map(([key, title]) => `
    <article class="step-item pending" data-step="${key}">
      <span class="step-dot"></span>
      <div>
        <strong>${escapeHtml(title)}</strong>
        <small>等待执行</small>
      </div>
    </article>
  `).join("");
}

function updateStep(data) {
  const el = document.querySelector(`[data-step="${data.key}"]`);
  if (!el) return;
  el.className = `step-item ${data.status || "pending"}`;
  const small = el.querySelector("small");
  small.textContent = statusText(data.status, data.time);
  if (data.status === "running") {
    byId("currentStep").textContent = data.title || "-";
    byId("stepTime").textContent = data.time || "-";
  }
}

function renderSuccess(data) {
  byId("runStatus").textContent = "完成";
  byId("runCount").textContent = `${data.count || 0} 只`;
  byId("runTradeDate").textContent = data.trade_date ? formatDate(data.trade_date) : "-";
  byId("resultState").textContent = "成功";
  byId("resultBox").className = "result-box";

  const picks = data.quant_top3?.items || [];
  if (!picks.length) {
    byId("resultBox").innerHTML = `<p>${escapeHtml(data.message || "量化完成，暂无候选。")}</p>`;
  } else {
    byId("resultBox").innerHTML = `
      <p>${escapeHtml(data.message || "量化运行完成。")}</p>
      <div class="mini-picks">
        ${picks.map((item) => `
          <article>
            <strong>${item.rank}. ${escapeHtml(item.ts_code || "")}</strong>
            <span>买入价 ${escapeHtml(item["建议买入价"] || "-")}</span>
            <span>止损 ${escapeHtml(item["止损位"] || "-")} / 目标 ${escapeHtml(item["目标位"] || "-")}</span>
          </article>
        `).join("")}
      </div>
    `;
  }
  appendLog(`量化完成，用时 ${Number(data.elapsed || 0).toFixed(1)} 秒。`);
}

function renderError(data) {
  byId("runStatus").textContent = "失败";
  byId("errorState").textContent = "有错误";
  byId("errorHint").textContent = "请查看下方报错原因";
  byId("resultState").textContent = "失败";
  byId("errorPanel").classList.remove("hidden");
  const message = data.message || "未知错误";
  const detail = data.traceback ? `\n\n${data.traceback}` : "";
  byId("errorBox").textContent = `${message}${detail}`;
  appendLog(`错误：${message}`);
}

function appendLog(message) {
  if (!message) return;
  const box = byId("logBox");
  box.textContent += `[${new Date().toLocaleTimeString()}] ${message}\n`;
  box.scrollTop = box.scrollHeight;
}

function updateElapsed() {
  if (!startedAt || byId("runStatus").textContent !== "运行中") return;
  byId("runElapsed").textContent = `${((Date.now() - startedAt) / 1000).toFixed(1)} 秒`;
}

function parseEvent(event) {
  try {
    return JSON.parse(event.data || "{}");
  } catch {
    return {};
  }
}

function statusText(status, time) {
  const suffix = time ? ` · ${time}` : "";
  if (status === "running") return `执行中${suffix}`;
  if (status === "done") return `已完成${suffix}`;
  if (status === "failed") return `失败${suffix}`;
  return "等待执行";
}

function formatDate(value) {
  const s = String(value || "");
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
