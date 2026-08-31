# strategy/short_strategy.py — 多因子短线选股策略（增强版 v4.0）
# 流程: 初筛 → 60日历史技术分析 → 5日资金流向分析 → 新闻情感分析 → 7因子综合评分
from __future__ import annotations

import time

import pandas as pd
import numpy as np

from data.data_fetcher import (
    get_last_trade_date,
    get_merged_daily,
    get_prev_trade_dates,
    get_multi_day_daily,
    get_multi_day_moneyflow,
    get_top_list,
    get_stock_names,
)
from data.news_fetcher import (
    get_stock_news,
    get_market_news,
    calc_news_sentiment,
    format_news_for_report,
    sentiment_label,
)
from data.github_news_skill import (
    enhance_stock_sentiment,
    get_market_news_skill,
)
from strategy.indicators import (
    compute_stock_hist_factors,
    compute_stock_mf_factors,
    compute_enhanced_scores,
)
from config import (
    MIN_PCT_CHG, MIN_TURNOVER, MIN_VOLUME_RATIO,
    MIN_CIRC_MV, MAX_CIRC_MV,
    TOP_N, HIST_DAYS, MONEYFLOW_DAYS,
    NEWS_PER_STOCK, NEWS_FETCH_DELAY, MARKET_NEWS_N,
    WEIGHT_ML,
)


# ============================================================
# 主策略入口
# ============================================================

def run_strategy(ml_corrector=None) -> pd.DataFrame:
    """
    短线多因子选股，完整流程：

        Phase 1    获取今日数据 → 初步筛选（涨幅/换手/量比/市值/排除ST）
        Phase 2    拉取 60 日历史行情 → 计算 RSI / MACD / MA / 连涨 / 量趋势
        Phase 3    拉取 5 日资金流向 → 计算主力净流入 / 连续净流入
        Phase 3.5  龙虎榜标注
        Phase 3.7  爬取个股新闻 → 情感分析（新增）
        Phase 4    7 因子加权评分 → 排序返回 TOP_N

    API 调用统计（约）:
        交易日历   1–2 次
        今日行情   2 次（daily + daily_basic）
        历史行情   60 次（每日 1 次，批量拉取全市场）
        资金流向   5 次（每日 1 次）
        新闻爬取   N 次（每只候选股 1 次，HTTP 请求）
        合计       ~75 次 + 新闻 HTTP，耗时约 25–40 秒
    """

    print("=" * 62)
    print("  短线多因子量化选股系统  v5.0")
    print("  因子: 动能 | 量价 | 技术 | 资金流向 | 市值 | 估值 | 新闻情感 | ML修正")
    print("=" * 62)

    # ── Phase 1: 今日数据 + 初步筛选 ─────────────────────────
    trade_date = get_last_trade_date()
    print(f"\n[Phase 1] 交易日期: {trade_date}")

    df = get_merged_daily(trade_date)
    print(f"  全市场股票: {len(df)}")

    df_f = _primary_filter(df)
    if df_f.empty:
        print("  初筛后无符合条件股票，策略结束。")
        return df_f
    print(f"  初筛通过: {len(df_f)} 只")

    # ── Phase 2: 历史技术因子 ────────────────────────────────
    print(f"\n[Phase 2] 拉取 {HIST_DAYS} 日历史行情...")
    trade_dates = get_prev_trade_dates(trade_date, HIST_DAYS)
    df_hist_all = get_multi_day_daily(trade_dates)

    candidate_codes = set(df_f['ts_code'].tolist())
    print(f"  计算 {len(candidate_codes)} 只候选股技术指标...")

    hist_factors = {}
    for i, code in enumerate(candidate_codes, 1):
        hist = df_hist_all[df_hist_all['ts_code'] == code].sort_values('trade_date')
        hist_factors[code] = compute_stock_hist_factors(hist)
        if i % 50 == 0 or i == len(candidate_codes):
            print(f"  技术指标: {i}/{len(candidate_codes)}", end='\r')
    print()

    # 写入 DataFrame
    for col in ['rsi_14', 'macd_hist', 'macd_expanding', 'ma_bullish',
                'consecutive_up', 'pct_5d', 'vol_trend',
                'ma5', 'ma10', 'ma20']:
        df_f[col] = df_f['ts_code'].map(
            lambda x, c=col: hist_factors.get(x, {}).get(c, 0)
        )

    # ── Phase 3: 资金流向因子 ────────────────────────────────
    print(f"\n[Phase 3] 拉取 {MONEYFLOW_DAYS} 日资金流向...")
    mf_dates = trade_dates[-MONEYFLOW_DAYS:]
    df_mf_all = get_multi_day_moneyflow(mf_dates)

    has_mf = not df_mf_all.empty
    if has_mf:
        print(f"  计算资金因子...")
        mf_factors = {}
        for code in candidate_codes:
            mf_factors[code] = compute_stock_mf_factors(df_mf_all, code)

        for col in ['net_mf_today', 'big_net_mf_pct', 'net_mf_5d', 'consecutive_inflow']:
            df_f[col] = df_f['ts_code'].map(
                lambda x, c=col: mf_factors.get(x, {}).get(c, 0)
            )
    else:
        print("  [跳过] 资金流向数据不可用，该因子使用中性分")
        for col in ['net_mf_today', 'big_net_mf_pct', 'net_mf_5d', 'consecutive_inflow']:
            df_f[col] = 0.0

    # ── Phase 3.5 (可选): 龙虎榜标注 ────────────────────────
    df_top = get_top_list(trade_date)
    if not df_top.empty and 'ts_code' in df_top.columns:
        top_codes = set(df_top['ts_code'].tolist())
        df_f['on_top_list'] = df_f['ts_code'].isin(top_codes)
        top_cnt = df_f['on_top_list'].sum()
        if top_cnt > 0:
            print(f"  龙虎榜匹配: {top_cnt} 只")
    else:
        df_f['on_top_list'] = False

    # ── Phase 3.7: 新闻情感因子 ─────────────────────────────
    print(f"\n[Phase 3.7] 爬取候选股票新闻并进行情感分析...")

    # 获取股票名称映射（用于搜索关键词）
    stock_name_map = get_stock_names()

    news_sentiment_map: dict = {}   # ts_code -> float [0,1]
    news_summary_map: dict = {}     # ts_code -> str（格式化标题，供报告/LLM使用）
    news_skill_source_map: dict = {}
    news_skill_label_map: dict = {}

    total_candidates = len(candidate_codes)
    for i, code in enumerate(candidate_codes, 1):
        name = stock_name_map.get(code, "")
        try:
            news = get_stock_news(code, name, n=NEWS_PER_STOCK)
            sentiment = calc_news_sentiment(news)
            enhanced = enhance_stock_sentiment(
                code,
                name,
                news,
                local_score=sentiment,
                n=NEWS_PER_STOCK,
            )
            sentiment = enhanced.get("score", sentiment)
            summary = enhanced.get("detail") or format_news_for_report(news, max_items=3)
            skill_source = enhanced.get("source", "local_cn")
            skill_label = enhanced.get("label", sentiment_label(sentiment))
        except Exception as e:
            news = []
            sentiment = 0.5
            summary = "暂无"
            skill_source = "local_cn"
            skill_label = "中性"

        news_sentiment_map[code] = sentiment
        news_summary_map[code] = summary
        news_skill_source_map[code] = skill_source
        news_skill_label_map[code] = skill_label

        if NEWS_FETCH_DELAY > 0:
            time.sleep(NEWS_FETCH_DELAY)

        if i % 10 == 0 or i == total_candidates:
            print(f"  新闻爬取: {i}/{total_candidates}", end='\r')

    print(f"  新闻爬取: {total_candidates}/{total_candidates} 完成")

    # 写入 DataFrame
    df_f['news_sentiment'] = df_f['ts_code'].map(
        lambda x: news_sentiment_map.get(x, 0.5)
    )
    df_f['news_summary'] = df_f['ts_code'].map(
        lambda x: news_summary_map.get(x, "暂无")
    )
    df_f['news_skill_source'] = df_f['ts_code'].map(
        lambda x: news_skill_source_map.get(x, "local_cn")
    )
    df_f['news_skill_label'] = df_f['ts_code'].map(
        lambda x: news_skill_label_map.get(x, "中性")
    )

    # 市场整体新闻情绪（仅打印，不影响个股评分，但传入全局上下文）
    market_news = get_market_news(n=15)
    market_news_ctx = get_market_news_skill(market_news, n=MARKET_NEWS_N)
    market_news = market_news_ctx.get("items", market_news)
    market_sentiment = market_news_ctx.get("score", calc_news_sentiment(market_news))
    market_sent_label = market_news_ctx.get("label", sentiment_label(market_sentiment))
    print(f"  市场整体新闻情绪: {market_sent_label}（{market_sentiment:.2f}）"
          f"  基于 {len(market_news)} 条快讯")

    # ── Phase 4: 综合评分 ────────────────────────────────────
    print(f"\n[Phase 4] 7 因子加权评分...")
    df_scored = compute_enhanced_scores(df_f)

    # ── Phase 4.5: ML 修正因子（基于历史复盘）─────────────────
    if ml_corrector is not None and ml_corrector.trained:
        print(f"\n[Phase 4.5] 应用 ML 修正因子（权重 {WEIGHT_ML:.0%}）...")
        ml_scores = ml_corrector.predict(df_scored)
        df_scored['score_ml'] = ml_scores
        # 叠加修正: final = base*(1-w) + ml*w，保持量纲不变
        df_scored['score'] = (
            df_scored['score'] * (1.0 - WEIGHT_ML) +
            df_scored['score_ml'] * WEIGHT_ML
        )
        avg_ml = float(ml_scores.mean())
        top_ml = float(ml_scores.max())
        print(f"  ML盈利概率  均值: {avg_ml:.2%}  最高: {top_ml:.2%}")
    else:
        df_scored['score_ml'] = 0.5
        if ml_corrector is not None:
            print(f"\n[Phase 4.5] ML 修正因子: 未启用（样本积累中）")

    # 排序取 TOP_N
    df_result = df_scored.sort_values('score', ascending=False).head(TOP_N).copy()
    df_result.insert(0, 'rank', range(1, len(df_result) + 1))

    _print_summary(df_result, trade_date)
    # 将市场情绪挂到结果（供 main.py 使用）
    df_result.attrs['market_sentiment'] = market_sentiment
    df_result.attrs['market_news'] = market_news
    df_result.attrs['market_news_source'] = market_news_ctx.get("source", "local_cn")
    df_result.attrs['market_news_label'] = market_sent_label
    return df_result


# ============================================================
# 初步筛选
# ============================================================

def _primary_filter(df: pd.DataFrame) -> pd.DataFrame:
    """
    初步条件过滤:
      - 涨幅 > MIN_PCT_CHG
      - 换手率 > MIN_TURNOVER
      - 量比 > MIN_VOLUME_RATIO
      - 流通市值在 [MIN, MAX] 范围
      - 排除北交所 / ST
      - 排除已封死涨停（无法买入）
    """
    cond = (
        (df['pct_chg'] > MIN_PCT_CHG) &
        (df['turnover_rate'] > MIN_TURNOVER)
    )

    if 'volume_ratio' in df.columns:
        vr = pd.to_numeric(df['volume_ratio'], errors='coerce').fillna(0)
        cond &= (vr >= MIN_VOLUME_RATIO)

    if 'circ_mv' in df.columns:
        cond &= (df['circ_mv'] >= MIN_CIRC_MV) & (df['circ_mv'] <= MAX_CIRC_MV)

    df_f = df[cond].copy()

    # 排除北交所（4/8 开头）、科创板（688 开头）、创业板（30 开头，含300/301等）
    df_f = df_f[~df_f['ts_code'].str.startswith(('4', '8', '688', '30'))]

    # 排除涨停封板（涨幅接近上限 + 量比极低 = 封死无法买入）
    if 'volume_ratio' in df_f.columns:
        sealed = (
            (df_f['pct_chg'] >= 9.8) &
            (pd.to_numeric(df_f['volume_ratio'], errors='coerce').fillna(99) < 0.3)
        )
        df_f = df_f[~sealed]

    return df_f.reset_index(drop=True)


# ============================================================
# 格式化输出
# ============================================================

def _print_summary(df: pd.DataFrame, trade_date: str) -> None:
    print(f"\n{'='*76}")
    print(f"  选股日期: {trade_date}   入选: {len(df)} 只")
    print(f"{'='*76}")
    has_ml = 'score_ml' in df.columns and (df['score_ml'] != 0.5).any()
    header = (
        f"{'#':<3} {'代码':<11} {'涨幅%':>6} {'换手%':>6} "
        f"{'量比':>5} {'RSI':>5} {'MACD':>6} "
        f"{'主力净流入(万)':>14} {'市值(亿)':>9} {'新闻':>4}"
        + (f" {'ML':>5}" if has_ml else "")
        + f" {'评分':>7}"
    )
    print(header)
    print("-" * (76 + (6 if has_ml else 0)))
    for _, r in df.iterrows():
        circ_b = float(r.get('circ_mv', 0) or 0) / 10000
        mf_t = float(r.get('net_mf_today', 0) or 0)
        ma_tag = " ▲" if r.get('ma_bullish') else ""
        top_tag = " ★" if r.get('on_top_list') else ""
        sent = float(r.get('news_sentiment', 0.5) or 0.5)
        sent_tag = "正" if sent >= 0.65 else ("负" if sent <= 0.35 else "中")
        ml_part = f" {float(r.get('score_ml', 0.5)):>5.2f}" if has_ml else ""
        print(
            f"{r['rank']:<3} {r['ts_code']:<11} "
            f"{r['pct_chg']:>6.2f} {r['turnover_rate']:>5.2f}% "
            f"{float(r.get('volume_ratio', 0) or 0):>5.2f} "
            f"{float(r.get('rsi_14', 50)):>5.1f} "
            f"{float(r.get('macd_hist', 0)):>+6.3f} "
            f"{mf_t:>+13.0f} "
            f"{circ_b:>8.1f} "
            f"{sent_tag:>4}"
            f"{ml_part} "
            f"{r['score']:>7.4f}"
            f"{ma_tag}{top_tag}"
        )
    print("=" * (76 + (6 if has_ml else 0)))
    print("  ▲ = 均线多头排列   ★ = 今日龙虎榜   新闻: 正/中/负"
          + ("   ML = 历史复盘模型盈利概率" if has_ml else ""))
