# strategy/backtest_review.py — 每日复盘计算（前一推荐日 → 今日价格 → 盈亏）
from __future__ import annotations

import pandas as pd

from data.db_manager import (
    get_unreviewed_recommendations,
    update_review_results,
)
from data.data_fetcher import get_daily_data

INVESTMENT_PER_STOCK = 10_000   # 每只股票模拟投入金额（元）


# ============================================================
# 主入口
# ============================================================

def run_review(today_trade_date: str) -> pd.DataFrame:
    """
    执行每日复盘流程：
        1. 从 DB 获取最近一个未复盘的推荐交易日记录
        2. 用今日行情计算盈亏（以推荐日收盘价为买入参考价）
        3. 将结果写回 DB
        4. 打印复盘摘要

    today_trade_date : 今日交易日 YYYYMMDD
    返回              : 复盘结果 DataFrame（空 = 无待复盘记录）
    """
    print("\n[复盘] 查询待复盘推荐记录...")
    prev_recs = get_unreviewed_recommendations(today_trade_date)

    if prev_recs.empty:
        print("  [复盘] 暂无待复盘记录，跳过（首次运行属正常）")
        return pd.DataFrame()

    prev_date = str(prev_recs['trade_date'].iloc[0])
    print(f"  [复盘] 发现 {len(prev_recs)} 条待复盘记录（推荐日期: {prev_date}）")

    # 获取今日行情
    try:
        today_daily = get_daily_data(today_trade_date)
    except Exception as e:
        print(f"  [复盘] 获取今日行情失败: {e}，跳过复盘")
        return pd.DataFrame()

    if today_daily is None or today_daily.empty:
        print("  [复盘] 今日行情数据为空，跳过复盘")
        return pd.DataFrame()

    # 建立价格映射: ts_code -> {open, close, pct_chg}
    price_map: dict[str, dict] = {}
    for _, row in today_daily.iterrows():
        price_map[str(row['ts_code'])] = {
            'open':    float(row.get('open', 0) or 0),
            'close':   float(row.get('close', 0) or 0),
            'pct_chg': float(row.get('pct_chg', 0) or 0),
        }

    # ── 计算盈亏 ──────────────────────────────────────────────
    review_records: list[dict] = []   # 写回 DB
    result_rows:    list[dict] = []   # 供展示

    for _, rec in prev_recs.iterrows():
        ts_code   = str(rec['ts_code'])
        buy_price = float(rec.get('buy_price') or 0)
        prices    = price_map.get(ts_code)

        if prices and buy_price > 0:
            next_open  = prices['open']
            next_close = prices['close']
            # 盈亏: 以推荐日收盘价买入 → 今日收盘卖出
            pnl_pct = (next_close - buy_price) / buy_price * 100
            pnl     = round(INVESTMENT_PER_STOCK * pnl_pct / 100, 2)
            pnl_pct = round(pnl_pct, 4)
        else:
            # 停牌 / 未上市 / 数据缺失 → 视为持平
            next_open  = 0.0
            next_close = 0.0
            pnl        = 0.0
            pnl_pct    = 0.0

        review_records.append({
            'ts_code':     ts_code,
            'trade_date':  str(rec['trade_date']),
            'next_open':   next_open,
            'next_close':  next_close,
            'pnl':         pnl,
            'pnl_pct':     pnl_pct,
            'review_date': today_trade_date,
        })

        result_rows.append({
            'rank_no':    int(rec.get('rank_no') or 0),
            'ts_code':    ts_code,
            'stock_name': str(rec.get('stock_name') or ts_code),
            'rec_date':   str(rec['trade_date']),
            'buy_price':  buy_price,
            'next_open':  next_open,
            'next_close': next_close,
            'pnl':        pnl,
            'pnl_pct':    pnl_pct,
        })

    # ── 写回数据库 ────────────────────────────────────────────
    updated = update_review_results(review_records)
    print(f"  [复盘] 已更新 {updated} 条复盘记录到数据库")

    result_df = pd.DataFrame(result_rows)

    # ── 打印摘要 ──────────────────────────────────────────────
    _print_review_summary(result_df, prev_date, today_trade_date)

    return result_df


# ============================================================
# 摘要打印
# ============================================================

def _print_review_summary(df: pd.DataFrame,
                           rec_date: str,
                           review_date: str) -> None:
    if df.empty:
        return

    total_pnl   = df['pnl'].sum()
    win_count   = int((df['pnl_pct'] > 0).sum())
    lose_count  = int((df['pnl_pct'] < 0).sum())
    flat_count  = int((df['pnl_pct'] == 0).sum())
    win_rate    = win_count / len(df) * 100 if len(df) > 0 else 0
    avg_pnl_pct = df['pnl_pct'].mean()

    W = 68
    print(f"\n{'='*W}")
    print(f"  【每日复盘】  推荐日: {rec_date}  →  今日: {review_date}")
    print(f"{'='*W}")
    print(
        f"  {'#':<3} {'代码':<12} {'名称':<8} "
        f"{'推荐价':>8} {'今开':>8} {'今收':>8} "
        f"{'盈亏%':>8} {'盈亏(元)':>10}"
    )
    print(f"  {'-'*(W-2)}")

    for _, r in df.sort_values('rank_no').iterrows():
        p = r['pnl_pct']
        sign = "+" if p > 0 else ""
        indicator = "▲" if p > 0 else ("▼" if p < 0 else "─")
        print(
            f"  {int(r['rank_no']):<3} {r['ts_code']:<12} {str(r['stock_name']):<8} "
            f"{r['buy_price']:>8.3f} {r['next_open']:>8.3f} {r['next_close']:>8.3f} "
            f"{sign}{p:>7.2f}% {sign}{r['pnl']:>9.0f}元  {indicator}"
        )

    sign_t = "+" if total_pnl >= 0 else ""
    sign_a = "+" if avg_pnl_pct >= 0 else ""
    print(f"  {'─'*(W-2)}")
    print(
        f"  合计: {len(df)} 只  "
        f"盈利 {win_count} 只  亏损 {lose_count} 只  停牌/平 {flat_count} 只"
    )
    print(
        f"  胜率: {win_rate:.1f}%   "
        f"平均涨跌: {sign_a}{avg_pnl_pct:.2f}%   "
        f"总盈亏: {sign_t}{total_pnl:.0f} 元"
        f"（{len(df)} 只各投 {INVESTMENT_PER_STOCK/10000:.0f} 万）"
    )
    print(f"{'='*W}\n")


# ============================================================
# 复盘 DataFrame 转字典（供报告使用）
# ============================================================

def review_df_to_dict(df: pd.DataFrame) -> dict:
    """将复盘结果 DataFrame 转为报告友好的字典格式。"""
    if df.empty:
        return {}
    total_pnl   = df['pnl'].sum()
    win_count   = int((df['pnl_pct'] > 0).sum())
    lose_count  = int((df['pnl_pct'] < 0).sum())
    win_rate    = win_count / len(df) * 100 if len(df) > 0 else 0
    avg_pnl_pct = float(df['pnl_pct'].mean())
    return {
        'rec_date':    df['rec_date'].iloc[0] if not df.empty else '',
        'total':       len(df),
        'win_count':   win_count,
        'lose_count':  lose_count,
        'win_rate':    round(win_rate, 1),
        'avg_pnl_pct': round(avg_pnl_pct, 2),
        'total_pnl':   round(float(total_pnl), 2),
        'records':     df.to_dict('records'),
    }
