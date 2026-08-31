# llm/llm_analyzer.py — 大模型智能分析（增强版）
# 支持 Ollama 本地 / OpenAI 兼容接口，发送丰富量化指标

from __future__ import annotations

import requests
import json
import re
from config import (
    LLM_PROVIDER, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
    LLM_API_MODE, LLM_REASONING_EFFORT, LLM_TIMEOUT,
)


# ============================================================
# 对外接口
# ============================================================

def get_advice(stock, debug: bool = False) -> dict:
    """
    对单只股票进行大模型分析，返回结构化建议。

    参数 stock 需含字段:
        基础: ts_code, pct_chg, turnover_rate, volume_ratio, circ_mv, pe/pe_ttm, score, rank
        技术: rsi_14, macd_hist, macd_expanding, ma_bullish, consecutive_up, pct_5d, vol_trend
        资金: net_mf_today, big_net_mf_pct, net_mf_5d, consecutive_inflow
        可选: on_top_list
    """
    prompt = _build_prompt(stock)

    if debug:
        print("\n[LLM Prompt]\n" + prompt)

    try:
        if LLM_PROVIDER == "ollama":
            raw = _call_ollama(prompt, debug)
        elif LLM_PROVIDER == "openai":
            raw = _call_openai(prompt, debug)
        elif LLM_PROVIDER == "deepseek":
            from llm.deepseek_langchain_analyzer import get_deepseek_advice
            return get_deepseek_advice(stock, debug)
        else:
            return _error_result(f"不支持的 LLM_PROVIDER: {LLM_PROVIDER}")
    except Exception as e:
        return _error_result(f"LLM 调用异常: {e}")

    if debug:
        print(f"\n[LLM Raw]\n{raw}")

    parsed = _parse_response(raw)
    parsed["raw"] = raw
    return parsed


# ============================================================
# Prompt 构建（增强版：包含技术指标 + 资金流向）
# ============================================================

def _build_prompt(stock) -> str:
    def _f(val, fmt=".2f", suffix="", na="N/A"):
        try:
            return f"{float(val):{fmt}}{suffix}" if val is not None else na
        except (TypeError, ValueError):
            return na

    ts_code = stock.get('ts_code', '未知')
    rank = stock.get('rank', '-')

    # ── 基础行情 ──
    pct_chg = _f(stock.get('pct_chg'), ".2f", "%")
    turnover = _f(stock.get('turnover_rate'), ".2f", "%")
    vol_ratio = _f(stock.get('volume_ratio'), ".2f")

    circ_raw = stock.get('circ_mv')
    try:
        circ_str = f"{float(circ_raw) / 10000:.1f} 亿"
    except (TypeError, ValueError):
        circ_str = "N/A"

    pe_val = stock.get('pe_ttm') or stock.get('pe')
    try:
        pe_str = "亏损" if pe_val is not None and float(pe_val) <= 0 else _f(pe_val, ".1f")
    except (TypeError, ValueError):
        pe_str = "N/A"

    # ── 技术指标 ──
    rsi = _f(stock.get('rsi_14'), ".1f")
    macd_h = _f(stock.get('macd_hist'), "+.3f")
    macd_exp = "放大" if stock.get('macd_expanding') else "缩小"
    ma_bull = "是" if stock.get('ma_bullish') else "否"
    consec = stock.get('consecutive_up', 0)
    pct_5d = _f(stock.get('pct_5d'), ".2f", "%")
    vol_trend = _f(stock.get('vol_trend'), ".2f", "x")

    # ── 资金流向 ──
    mf_today = stock.get('net_mf_today', 0)
    try:
        mf_today_str = f"{float(mf_today):+.0f} 万"
    except (TypeError, ValueError):
        mf_today_str = "N/A"

    mf_pct = _f(stock.get('big_net_mf_pct'), "+.1f", "%")
    mf_5d = stock.get('net_mf_5d', 0)
    try:
        mf_5d_str = f"{float(mf_5d):+.0f} 万"
    except (TypeError, ValueError):
        mf_5d_str = "N/A"

    mf_consec = stock.get('consecutive_inflow', 0)
    on_top = "是" if stock.get('on_top_list') else "否"

    # ── 新闻情感（新增）──
    news_sent_raw = stock.get('news_sentiment', 0.5)
    try:
        news_sent_val = float(news_sent_raw)
    except (TypeError, ValueError):
        news_sent_val = 0.5
    if news_sent_val >= 0.65:
        news_sent_str = "正面"
    elif news_sent_val <= 0.35:
        news_sent_str = "负面"
    else:
        news_sent_str = "中性"

    news_summary = stock.get('news_summary', '暂无')
    # news_summary 可能是多条标题用 " | " 分隔
    if news_summary and news_summary != '暂无':
        news_block = "\n".join(
            f"  • {t.strip()}" for t in news_summary.split(" | ") if t.strip()
        )
    else:
        news_block = "  暂无相关新闻"

    score = _f(stock.get('score'), ".4f")

    prompt = f"""你是一位专注于 A 股的短线量化策略分析师。
以下是今日量化系统筛选出的候选股票完整数据，请结合所有指标给出结构化分析。

【基础行情】
  代码: {ts_code}（排名 #{rank}）
  今日涨幅: {pct_chg}  |  换手率: {turnover}  |  量比: {vol_ratio}
  流通市值: {circ_str}  |  PE(TTM): {pe_str}

【技术指标（基于近 60 个交易日）】
  RSI(14): {rsi}
  MACD柱: {macd_h}（{macd_exp}中）
  均线多头排列(MA5>MA10>MA20): {ma_bull}
  连涨天数: {consec} 天  |  近5日累涨: {pct_5d}
  量能趋势(今日量/5日均量): {vol_trend}

【资金流向（大单+特大单，近 5 日）】
  今日主力净流入: {mf_today_str}（占比 {mf_pct}）
  近5日累计净流入: {mf_5d_str}
  连续净流入天数: {mf_consec} 天
  今日上龙虎榜: {on_top}

【今日相关新闻（情感: {news_sent_str} / 分值 {news_sent_val:.2f}）】
{news_block}

【综合量化评分】{score} / 1.0

请综合以上量化数据与新闻信息，严格以 JSON 格式输出（不要加代码块标记和注释）:
{{
  "推荐": "买入关注" 或 "谨慎观望" 或 "建议回避",
  "信心度": 1到5的整数,
  "追高风险": "高" 或 "中" 或 "低",
  "核心逻辑": "25字以内核心理由（可结合新闻）",
  "操作建议": "35字以内具体操作提示（含入场/止损条件）"
}}"""
    return prompt


# ============================================================
# Ollama / OpenAI 调用（与前版相同）
# ============================================================

def _call_ollama(prompt: str, debug: bool = False) -> str:
    url = f"{LLM_BASE_URL.rstrip('/')}/api/generate"
    resp = requests.post(
        url,
        json={"model": LLM_MODEL, "prompt": prompt, "stream": True},
        timeout=LLM_TIMEOUT,
        stream=True,
    )
    resp.raise_for_status()

    collected = []
    for raw_line in resp.iter_lines():
        if not raw_line:
            continue
        try:
            data = json.loads(raw_line.decode("utf-8"))
            token = data.get("response", "")
            collected.append(token)
            if debug and token:
                print(token, end="", flush=True)
            if data.get("done"):
                break
        except json.JSONDecodeError:
            continue
    if debug:
        print()
    return "".join(collected)


def _call_openai(prompt: str, debug: bool = False) -> str:
    if not LLM_API_KEY:
        raise RuntimeError("未配置 OPENAI_API_KEY 或 LLM_API_KEY")

    if LLM_API_MODE == "responses":
        return _call_openai_responses(prompt, debug)
    return _call_openai_chat_completions(prompt, debug)


def _call_openai_responses(prompt: str, debug: bool = False) -> str:
    """Call OpenAI's official Responses API."""
    url = f"{LLM_BASE_URL.rstrip('/')}/v1/responses"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
    }
    payload = {
        "model": LLM_MODEL,
        "instructions": "你是专业A股短线量化分析师，只输出合法JSON。",
        "input": prompt,
        "max_output_tokens": 900,
    }
    if LLM_REASONING_EFFORT:
        payload["reasoning"] = {"effort": LLM_REASONING_EFFORT}

    resp = requests.post(url, headers=headers, json=payload, timeout=LLM_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    text = _extract_responses_text(data)
    if not text:
        raise RuntimeError(f"OpenAI Responses API 未返回文本: {str(data)[:200]}")
    return text


def _extract_responses_text(data: dict) -> str:
    if data.get("output_text"):
        return str(data["output_text"])

    chunks: list[str] = []
    for item in data.get("output", []) or []:
        for content in item.get("content", []) or []:
            if content.get("type") in {"output_text", "text"} and content.get("text"):
                chunks.append(str(content["text"]))
    return "".join(chunks)


def _call_openai_chat_completions(prompt: str, debug: bool = False) -> str:
    """Call OpenAI-compatible Chat Completions APIs."""
    url = f"{LLM_BASE_URL.rstrip('/')}/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LLM_API_KEY}",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "你是专业A股短线量化分析师，只输出合法JSON。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 512,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=LLM_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


# ============================================================
# 响应解析
# ============================================================

def _parse_response(text: str) -> dict:
    default = {
        "推荐": "谨慎观望", "信心度": 3, "追高风险": "中",
        "核心逻辑": "模型返回解析失败", "操作建议": "建议人工复核",
        "error": "",
    }
    text = text.strip()

    for attempt_text in [text, _extract_json_block(text)]:
        if not attempt_text:
            continue
        try:
            obj = json.loads(attempt_text)
            return _validate(obj, default)
        except json.JSONDecodeError:
            continue

    default["error"] = f"JSON解析失败，原始: {text[:100]}"
    return default


def _extract_json_block(text: str) -> str:
    match = re.search(r'\{[\s\S]*?\}', text)
    return match.group() if match else ""


def _validate(obj: dict, default: dict) -> dict:
    result = dict(default)
    if obj.get("推荐") in {"买入关注", "谨慎观望", "建议回避"}:
        result["推荐"] = obj["推荐"]
    try:
        result["信心度"] = max(1, min(5, int(obj.get("信心度", 3))))
    except (TypeError, ValueError):
        pass
    if obj.get("追高风险") in {"高", "中", "低"}:
        result["追高风险"] = obj["追高风险"]
    if obj.get("核心逻辑"):
        result["核心逻辑"] = str(obj["核心逻辑"])[:40]
    if obj.get("操作建议"):
        result["操作建议"] = str(obj["操作建议"])[:60]
    result["error"] = ""
    return result


def _error_result(msg: str) -> dict:
    return {
        "推荐": "谨慎观望", "信心度": 0, "追高风险": "高",
        "核心逻辑": "AI不可用", "操作建议": "建议人工判断",
        "raw": "", "error": msg,
    }


# ============================================================
# 买入计划生成（汇总所有推荐股票 → 分配 3 万本金）
# ============================================================

def generate_buy_plan(selected, analyses: list, capital: float = 30000.0,
                      debug: bool = False) -> dict:
    """
    根据全部推荐股票及其 AI 分析结果，调用大模型生成具体买入计划。

    参数:
        selected   - run_strategy 返回的 DataFrame（10 只股票）
        analyses   - 与 selected 行一一对应的 AI 分析 dict 列表
        capital    - 可用本金（元），默认 30000
        debug      - 是否打印原始 prompt / response

    返回:
        {
          "portfolio": [
              {
                "ts_code": "...", "name": "...",
                "仓位比例": 15,          # %
                "建议金额": 4500,        # 元
                "参考买入价": "...",
                "止损位": "...",
                "目标位": "...",
                "理由": "..."
              }, ...
          ],
          "空仓比例": 10,               # 建议留的现金比例
          "总结": "...",
          "风险提示": "...",
          "error": ""
        }
    """
    prompt = _build_plan_prompt(selected, analyses, capital)

    if debug:
        print("\n[BuyPlan Prompt]\n" + prompt)

    try:
        if LLM_PROVIDER == "ollama":
            raw = _call_ollama(prompt, debug)
        elif LLM_PROVIDER == "openai":
            raw = _call_openai(prompt, debug)
        elif LLM_PROVIDER == "deepseek":
            from llm.deepseek_langchain_analyzer import generate_deepseek_buy_plan
            return generate_deepseek_buy_plan(selected, analyses, capital, debug)
        else:
            return _plan_error(f"不支持的 LLM_PROVIDER: {LLM_PROVIDER}")
    except Exception as e:
        return _plan_error(f"LLM 调用异常: {e}")

    if debug:
        print(f"\n[BuyPlan Raw]\n{raw}")

    return _parse_plan_response(raw, capital)


def _build_plan_prompt(selected, analyses: list, capital: float) -> str:
    """构建买入计划 prompt：包含所有股票的量化数据 + AI 分析摘要。"""

    def _f(val, fmt=".2f", suffix="", na="N/A"):
        try:
            return f"{float(val):{fmt}}{suffix}" if val is not None else na
        except (TypeError, ValueError):
            return na

    lines = []
    lines.append(f"你是专业的 A 股短线交易员，今天量化系统为我筛选出以下候选股票。")
    lines.append(f"我的可用本金为 {capital:,.0f} 元，请帮我制定今日买入计划。\n")
    lines.append("【候选股票汇总】")
    lines.append(
        f"{'#':<3} {'代码':<12} {'涨幅':>6} {'换手':>6} {'RSI':>5} "
        f"{'今日主力流入(万)':>14} {'新闻':>4} {'AI推荐':<8} {'信心':>3} {'风险':>4} {'评分':>6}"
    )
    lines.append("-" * 88)

    for i, (_, row) in enumerate(selected.iterrows()):
        ai = analyses[i] if i < len(analyses) else {}
        rec = ai.get('推荐', '谨慎观望')
        conf = ai.get('信心度', 3)
        risk = ai.get('追高风险', '中')

        sent = float(row.get('news_sentiment', 0.5) or 0.5)
        sent_tag = "正" if sent >= 0.65 else ("负" if sent <= 0.35 else "中")

        mf_today = float(row.get('net_mf_today', 0) or 0)
        lines.append(
            f"{_f(row.get('rank'), '.0f', ''):<3} "
            f"{row.get('ts_code', ''):<12} "
            f"{_f(row.get('pct_chg'), '.2f', '%'):>6} "
            f"{_f(row.get('turnover_rate'), '.2f', '%'):>6} "
            f"{_f(row.get('rsi_14'), '.1f'):>5} "
            f"{mf_today:>+13.0f}万 "
            f"{sent_tag:>4} "
            f"{rec:<8} {conf:>3} {risk:>4} "
            f"{_f(row.get('score'), '.4f'):>6}"
        )

    lines.append("")
    lines.append("【各股 AI 核心逻辑】")
    for i, (_, row) in enumerate(selected.iterrows()):
        ai = analyses[i] if i < len(analyses) else {}
        logic = ai.get('核心逻辑', '暂无')
        adv = ai.get('操作建议', '暂无')
        ts = row.get('ts_code', '')
        lines.append(f"  {ts}: {logic} → {adv}")

    lines.append("")
    lines.append(
        f"【任务】请基于以上数据，为我分配 {capital:,.0f} 元本金制定今日短线买入计划。\n"
        "要求:\n"
        "1. 优先选择'买入关注'且信心度≥4、追高风险不为'高'的股票；\n"
        "2. 每只股票仓位不超过总资金的 25%，单日最多同时持有 4-6 只；\n"
        "3. 建议保留 10%-20% 现金（空仓比例）以防回调补仓；\n"
        "4. 每只股票给出：参考买入价区间（当日收盘价附近）、止损位（跌破此价离场）、目标位（短线目标）；\n"
        "5. 止损幅度控制在 3%-5%，目标盈利不低于 6%（1:2 盈亏比）。\n"
    )
    lines.append(
        "请严格以 JSON 格式输出（不要加代码块标记和注释）:\n"
        "{\n"
        '  "portfolio": [\n'
        '    {\n'
        '      "ts_code": "股票代码",\n'
        '      "name": "简称或代码",\n'
        '      "仓位比例": 仓位百分比(整数),\n'
        f'      "建议金额": 建议投入金额(元整数，合计≤{capital:,.0f}),\n'
        '      "参考买入价": "价格区间描述",\n'
        '      "止损位": "价格或描述",\n'
        '      "目标位": "价格或描述",\n'
        '      "理由": "30字以内"\n'
        '    }\n'
        '  ],\n'
        '  "空仓比例": 留现金百分比(整数),\n'
        '  "总结": "50字以内整体策略",\n'
        '  "风险提示": "30字以内主要风险"\n'
        "}"
    )
    return "\n".join(lines)


def _parse_plan_response(text: str, capital: float) -> dict:
    """解析大模型返回的买入计划 JSON。"""
    default = {
        "portfolio": [],
        "空仓比例": 20,
        "总结": "模型返回解析失败，建议人工判断",
        "风险提示": "请谨慎操作",
        "error": "",
    }
    text = text.strip()

    for attempt in [text, _extract_json_block(text)]:
        if not attempt:
            continue
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict) and "portfolio" in obj:
                # 校验/补全
                portfolio = []
                for item in obj.get("portfolio", []):
                    if not isinstance(item, dict):
                        continue
                    amt = item.get("建议金额", 0)
                    try:
                        amt = int(float(amt))
                    except (TypeError, ValueError):
                        amt = 0
                    item["建议金额"] = amt
                    pct = item.get("仓位比例", 0)
                    try:
                        item["仓位比例"] = int(float(pct))
                    except (TypeError, ValueError):
                        item["仓位比例"] = 0
                    portfolio.append(item)
                default["portfolio"] = portfolio
                try:
                    default["空仓比例"] = int(float(obj.get("空仓比例", 20)))
                except (TypeError, ValueError):
                    pass
                default["总结"] = str(obj.get("总结", ""))[:100]
                default["风险提示"] = str(obj.get("风险提示", ""))[:80]
                default["error"] = ""
                return default
        except json.JSONDecodeError:
            continue

    default["error"] = f"JSON解析失败，原始: {text[:120]}"
    return default


def _plan_error(msg: str) -> dict:
    return {
        "portfolio": [],
        "空仓比例": 20,
        "总结": "AI不可用，建议人工分配",
        "风险提示": "请谨慎操作",
        "error": msg,
    }
