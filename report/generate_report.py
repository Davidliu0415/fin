# report/generate_report.py — 报告生成（增强版 v5.0，含复盘 + ML 修正）
from __future__ import annotations

import os
from datetime import datetime
from config import REPORT_DIR, SAVE_REPORT


def generate_report(df, analyses: list,
                    market_news: list | None = None,
                    market_sentiment: float = 0.5,
                    review_data: dict | None = None,
                    ml_corrector=None,
                    quant_plan: dict | None = None,
                    buy_plan: dict | None = None,
                    capital: float = 30000.0) -> str:
    now = datetime.now()
    lines = []

    trade_date = df.iloc[0].get('trade_date', '未知') if not df.empty else '未知'

    # ── 市场情绪标签 ─────────────────────────────────────────
    if market_sentiment >= 0.65:
        mkt_label = "偏正面"
    elif market_sentiment <= 0.35:
        mkt_label = "偏负面"
    else:
        mkt_label = "中性"

    # ── ML 状态 ──────────────────────────────────────────────
    ml_status = ml_corrector.summary() if ml_corrector else "ML修正: 未启用"

    # ── 报告头 ───────────────────────────────────────────────
    lines += [
        "=" * 76,
        "   A 股短线量化选股报告  v5.0",
        f"   生成时间: {now.strftime('%Y-%m-%d %H:%M:%S')}",
        f"   交易日期: {trade_date}   入选: {len(df)} 只",
        "   因子: 动能 | 量价 | 技术(RSI/MACD/MA) | 资金流向 | 市值 | 估值 | 新闻 | ML修正",
        f"   大盘新闻情绪: {mkt_label}（情感分 {market_sentiment:.2f}）",
        f"   {ml_status}",
        "=" * 76, "",
    ]

    # ── 昨日复盘结果 ─────────────────────────────────────────
    if review_data:
        lines += _format_review_section(review_data)

    # ── 市场整体新闻 ─────────────────────────────────────────
    if market_news:
        lines.append("【今日市场重要快讯（TOP 10）】")
        for item in market_news[:10]:
            title = item.get("title", "")
            t = item.get("time", "")
            if title:
                lines.append(f"  • {title}" + (f"（{t}）" if t else ""))
        lines.append("")

    # ── 量化指标表 ───────────────────────────────────────────
    has_ml = 'score_ml' in df.columns and (df['score_ml'] != 0.5).any()
    lines.append("【量化指标汇总】")
    header = (
        f"{'#':<3} {'代码':<11} {'涨幅%':>6} {'换手%':>6} "
        f"{'RSI':>5} {'MACD柱':>7} {'主力净流入(万)':>14} {'新闻':>4}"
        + (f" {'ML':>5}" if has_ml else "")
        + f" {'评分':>7}"
    )
    lines.append(header)
    lines.append("-" * (76 + (6 if has_ml else 0)))

    for _, r in df.iterrows():
        mf_t = _sf(r.get('net_mf_today'), 0)
        sent = _sf(r.get('news_sentiment'), 0.5)
        sent_tag = "正" if sent >= 0.65 else ("负" if sent <= 0.35 else "中")
        ml_part = f" {_sf(r.get('score_ml'), 0.5):>5.2f}" if has_ml else ""
        lines.append(
            f"{_si(r.get('rank')):<3} {r.get('ts_code', ''):<11} "
            f"{_sf(r.get('pct_chg')):>6.2f} {_sf(r.get('turnover_rate')):>5.2f}% "
            f"{_sf(r.get('rsi_14'), 50):>5.1f} "
            f"{_sf(r.get('macd_hist')):>+7.3f} "
            f"{mf_t:>+13.0f} "
            f"{sent_tag:>4}"
            f"{ml_part} "
            f"{_sf(r.get('score')):>7.4f}"
        )
    lines.append("")

    # ── 纯量化三强优选 ─────────────────────────────────────
    if quant_plan:
        lines += _format_quant_plan_section(quant_plan, capital)

    # ── 逐股 AI 分析 ─────────────────────────────────────────
    lines.append("【大模型智能分析】")
    lines.append("=" * 76)

    for i, (_, r) in enumerate(df.iterrows()):
        ai = analyses[i] if i < len(analyses) else {}

        rec   = ai.get('推荐', '谨慎观望')
        conf  = ai.get('信心度', '-')
        risk  = ai.get('追高风险', '-')
        logic = ai.get('核心逻辑', '暂无')
        adv   = ai.get('操作建议', '暂无')
        err   = ai.get('error', '')

        mark = {"买入关注": "★", "谨慎观望": "◆", "建议回避": "▼"}.get(rec, "◆")
        stars = "★" * int(conf) if isinstance(conf, int) and conf > 0 else str(conf)
        circ_b = _sf(r.get('circ_mv'), 0) / 10000
        mf_t = _sf(r.get('net_mf_today'), 0)
        mf_5 = _sf(r.get('net_mf_5d'), 0)

        sent = _sf(r.get('news_sentiment'), 0.5)
        sent_label = "正面" if sent >= 0.65 else ("负面" if sent <= 0.35 else "中性")
        news_summary = r.get('news_summary', '暂无')

        tags = []
        if r.get('ma_bullish'):
            tags.append("均线多头")
        if r.get('macd_expanding'):
            tags.append("MACD放大")
        if r.get('on_top_list'):
            tags.append("龙虎榜")
        if r.get('consecutive_inflow', 0) >= 3:
            tags.append(f"连续{r['consecutive_inflow']}日资金流入")
        if sent >= 0.65:
            tags.append("新闻利好")
        elif sent <= 0.35:
            tags.append("新闻利空")
        ml_score = _sf(r.get('score_ml'), 0.5)
        if has_ml:
            if ml_score >= 0.65:
                tags.append(f"ML看涨({ml_score:.0%})")
            elif ml_score <= 0.35:
                tags.append(f"ML看跌({ml_score:.0%})")
        tag_str = "  ".join(tags) if tags else "无"

        ml_line = (
            f"   ML盈利概率: {ml_score:.1%}"
            if has_ml else ""
        )

        lines += [
            f"\n{mark} #{_si(r.get('rank'))} {r.get('ts_code', '')}",
            f"   推荐: {rec}  |  信心: {stars}/5  |  追高风险: {risk}",
            f"   涨幅 {_sf(r.get('pct_chg')):.2f}%  换手 {_sf(r.get('turnover_rate')):.2f}%  "
            f"量比 {_sf(r.get('volume_ratio')):.2f}  市值 {circ_b:.1f}亿",
            f"   RSI {_sf(r.get('rsi_14'), 50):.1f}  "
            f"MACD柱 {_sf(r.get('macd_hist')):+.3f}  "
            f"连涨 {_si(r.get('consecutive_up'))}天  近5日 {_sf(r.get('pct_5d')):.2f}%",
            f"   主力净流入: 今日 {mf_t:+.0f}万  5日 {mf_5:+.0f}万  "
            f"连续流入 {_si(r.get('consecutive_inflow'))}天",
            f"   新闻情感: {sent_label}（{sent:.2f}）  {news_summary}",
        ]
        if ml_line:
            lines.append(ml_line)
        lines += [
            f"   技术标签: {tag_str}",
            f"   核心逻辑: {logic}",
            f"   操作建议: {adv}",
        ]
        if err:
            lines.append(f"   [注意] {err}")
        lines.append("-" * 76)

    # ── 买入计划 ─────────────────────────────────────────────
    if buy_plan:
        lines += _format_buy_plan_section(buy_plan, capital)

    # ── 报告尾 ───────────────────────────────────────────────
    lines += [
        "", "【免责声明】",
        "本报告由量化模型和AI大模型自动生成，仅供学习研究参考，",
        "不构成任何投资建议。股市有风险，投资须谨慎。",
        "=" * 76,
    ]

    text = "\n".join(lines)
    print(text)

    if SAVE_REPORT:
        _save(text, now)

    return text


# ============================================================
# 复盘区块格式化
# ============================================================

def _format_review_section(review_data: dict) -> list:
    """将复盘字典渲染为报告文本行列表。"""
    rec_date    = review_data.get('rec_date', '未知')
    total       = review_data.get('total', 0)
    win_count   = review_data.get('win_count', 0)
    lose_count  = review_data.get('lose_count', 0)
    win_rate    = review_data.get('win_rate', 0.0)
    avg_pnl_pct = review_data.get('avg_pnl_pct', 0.0)
    total_pnl   = review_data.get('total_pnl', 0.0)
    records     = review_data.get('records', [])

    sign_t = "+" if total_pnl >= 0 else ""
    sign_a = "+" if avg_pnl_pct >= 0 else ""

    lines = [
        "【昨日复盘结果】",
        f"  推荐日: {rec_date}   共 {total} 只   "
        f"盈利 {win_count} / 亏损 {lose_count}   "
        f"胜率 {win_rate:.1f}%   "
        f"平均涨跌 {sign_a}{avg_pnl_pct:.2f}%   "
        f"总盈亏 {sign_t}{total_pnl:.0f} 元",
        f"  {'#':<3} {'代码':<12} {'名称':<8} "
        f"{'推荐价':>8} {'复盘价':>8} {'盈亏%':>8} {'盈亏(元)':>9}",
        "  " + "-" * 60,
    ]

    for r in sorted(records, key=lambda x: x.get('rank_no', 99)):
        p = float(r.get('pnl_pct', 0) or 0)
        pnl = float(r.get('pnl', 0) or 0)
        sign = "+" if p > 0 else ""
        ind = "▲" if p > 0 else ("▼" if p < 0 else "─")
        lines.append(
            f"  {int(r.get('rank_no', 0)):<3} "
            f"{r.get('ts_code', ''):<12} "
            f"{str(r.get('stock_name', '')):<8} "
            f"{float(r.get('buy_price', 0) or 0):>8.3f} "
            f"{float(r.get('next_close', 0) or 0):>8.3f} "
            f"{sign}{p:>7.2f}% "
            f"{sign}{pnl:>8.0f}元 {ind}"
        )
    lines.append("")
    return lines


# ============================================================
# 纯量化三强区块格式化
# ============================================================

def _format_quant_plan_section(plan: dict, capital: float) -> list:
    items = plan.get("items", [])
    lines = [
        "【纯量化三强优选（不调用大模型）】",
        f"  可用本金: {capital:,.0f} 元   "
        f"说明: {plan.get('summary', '基于量化指标优选')}",
    ]

    if not items:
        lines.append(f"  {plan.get('summary', '今日无量化优选标的')}")
        lines.append("")
        return lines

    lines.append(
        f"  {'#':<3} {'代码':<11} {'原排':>4} {'优选分':>7} "
        f"{'仓位':>6} {'金额(元)':>9} {'建议买入价':>17} "
        f"{'止损':>7} {'目标':>7} {'风险':>4}"
    )
    lines.append("  " + "-" * 90)
    for p in items:
        lines.append(
            f"  {p.get('rank', ''):<3} "
            f"{p.get('ts_code', ''):<11} "
            f"{p.get('原排名', 0):>4} "
            f"{float(p.get('量化优选分', 0) or 0):>7.4f} "
            f"{float(p.get('建议仓位', 0) or 0):>5.1f}% "
            f"{int(p.get('建议金额', 0) or 0):>9,} "
            f"{p.get('建议买入价', ''):>17} "
            f"{p.get('止损位', ''):>7} "
            f"{p.get('目标位', ''):>7} "
            f"{p.get('风险等级', ''):>4}"
        )
        lines.append(f"      买入条件: {p.get('买入条件', '')}")
        lines.append(f"      核心理由: {p.get('核心理由', '')}")

    lines.append(f"  风险提示: {plan.get('risk_tip', '')}")
    lines.append("")
    return lines


# ============================================================
# 买入计划区块格式化
# ============================================================

def _format_buy_plan_section(plan: dict, capital: float) -> list:
    err = plan.get("error", "")
    portfolio = plan.get("portfolio", [])
    cash_pct = plan.get("空仓比例", 0)
    summary = plan.get("总结", "")
    risk_tip = plan.get("风险提示", "")

    lines = [
        "",
        "=" * 76,
        f"【今日买入计划（AI 智能分配 · 本金 {capital:,.0f} 元）】",
        "=" * 76,
    ]

    if err:
        lines.append(f"  [错误] 买入计划生成失败: {err}")
        return lines

    if not portfolio:
        lines.append("  大模型建议今日持币观望，不建议操作。")
    else:
        total_allocated = sum(p.get("建议金额", 0) for p in portfolio)
        lines.append(
            f"  {'代码':<12} {'仓位':>5} {'金额(元)':>9} "
            f"{'参考买入价':>12} {'止损位':>8} {'目标位':>8}  理由"
        )
        lines.append("  " + "-" * 80)
        for p in portfolio:
            lines.append(
                f"  {p.get('ts_code', ''):<12} "
                f"{p.get('仓位比例', 0):>4}% "
                f"{p.get('建议金额', 0):>9,} "
                f"{str(p.get('参考买入价', '')):>12} "
                f"{str(p.get('止损位', '')):>8} "
                f"{str(p.get('目标位', '')):>8}  "
                f"{p.get('理由', '')}"
            )
        lines.append(
            f"\n  建仓合计: {total_allocated:,} 元  |  "
            f"空仓留存: {cash_pct}%（约 {capital * cash_pct / 100:,.0f} 元）"
        )

    lines += [
        "",
        f"  策略总结: {summary}",
        f"  风险提示: {risk_tip}",
        "=" * 76,
    ]
    return lines


# ── 工具 ──────────────────────────────────────────────────────

def _sf(val, default=0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default

def _si(val, default=0) -> int:
    try:
        return int(val) if val is not None else default
    except (TypeError, ValueError):
        return default

def _save(text: str, dt: datetime):
    os.makedirs(REPORT_DIR, exist_ok=True)
    path = os.path.join(REPORT_DIR, dt.strftime("report_%Y%m%d_%H%M%S.txt"))
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\n[报告] 已保存: {path}")
    except OSError as e:
        print(f"\n[报告] 保存失败: {e}")
