# backtest/metrics.py — 回测绩效指标计算
"""
职责:
  计算回测核心绩效指标:
    - 总收益率 / 年化收益率
    - 最大回撤 / 最大回撤持续时间
    - 胜率 / 盈亏比
    - 交易次数（买入/卖出）
    - Sharpe Ratio / Sortino Ratio
    - 日均收益 / 日收益标准差
"""

from __future__ import annotations
import logging

import pandas as pd
import numpy as np

from backtest.config_backtest import INITIAL_CAPITAL

logger = logging.getLogger("backtest.metrics")

TRADING_DAYS_PER_YEAR = 244   # A股年交易日
RISK_FREE_RATE = 0.025        # 无风险利率（年化）


def compute_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
) -> dict:
    """
    计算完整回测绩效指标。

    参数:
        equity_df:  每日净值 DataFrame（含 '总净值', '日收益率' 列）
        trades_df:  交易记录 DataFrame（含 '方向', '盈亏' 列）

    返回:
        dict: 所有指标的字典
    """
    metrics = {}

    if equity_df.empty:
        logger.warning("净值数据为空，无法计算指标")
        return _empty_metrics()

    equity = equity_df['总净值'].values
    daily_returns = equity_df['日收益率'].values

    # ── 1. 收益率指标 ───────────────────────────────────────
    final_equity = equity[-1]
    total_return = (final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL
    trading_days = len(equity)

    # 年化收益率
    if trading_days > 1:
        annualized_return = (1 + total_return) ** (TRADING_DAYS_PER_YEAR / trading_days) - 1
    else:
        annualized_return = 0.0

    metrics['初始资金'] = INITIAL_CAPITAL
    metrics['最终净值'] = round(final_equity, 2)
    metrics['总收益率'] = round(total_return * 100, 2)         # %
    metrics['年化收益率'] = round(annualized_return * 100, 2)   # %
    metrics['交易天数'] = trading_days

    # ── 2. 风险指标 ─────────────────────────────────────────
    # 最大回撤
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_drawdown = float(np.min(drawdown))
    metrics['最大回撤'] = round(max_drawdown * 100, 2)         # %

    # 最大回撤持续时间（交易日）
    dd_duration = _calc_max_dd_duration(equity)
    metrics['最大回撤持续天数'] = dd_duration

    # 日收益统计
    daily_ret_mean = float(np.mean(daily_returns))
    daily_ret_std = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.0
    metrics['日均收益率'] = round(daily_ret_mean * 100, 4)     # %
    metrics['日收益标准差'] = round(daily_ret_std * 100, 4)     # %

    # Sharpe Ratio（年化）
    rf_daily = RISK_FREE_RATE / TRADING_DAYS_PER_YEAR
    excess_returns = daily_returns - rf_daily
    if daily_ret_std > 0:
        sharpe = float(np.mean(excess_returns) / daily_ret_std * np.sqrt(TRADING_DAYS_PER_YEAR))
    else:
        sharpe = 0.0
    metrics['Sharpe Ratio'] = round(sharpe, 3)

    # Sortino Ratio（仅考虑下行风险）
    downside = daily_returns[daily_returns < 0]
    if len(downside) > 1:
        downside_std = float(np.std(downside, ddof=1))
        sortino = float(np.mean(excess_returns) / downside_std * np.sqrt(TRADING_DAYS_PER_YEAR)) if downside_std > 0 else 0.0
    else:
        sortino = 0.0
    metrics['Sortino Ratio'] = round(sortino, 3)

    # Calmar Ratio（年化收益 / 最大回撤）
    if max_drawdown != 0:
        calmar = annualized_return / abs(max_drawdown)
    else:
        calmar = 0.0
    metrics['Calmar Ratio'] = round(calmar, 3)

    # ── 3. 交易统计 ─────────────────────────────────────────
    if not trades_df.empty:
        buy_trades = trades_df[trades_df['方向'] == 'BUY']
        sell_trades = trades_df[trades_df['方向'] == 'SELL']

        metrics['总交易次数'] = len(trades_df)
        metrics['买入次数'] = len(buy_trades)
        metrics['卖出次数'] = len(sell_trades)

        # 胜率（基于卖出交易的盈亏）
        if len(sell_trades) > 0:
            winners = sell_trades[sell_trades['盈亏'] > 0]
            losers = sell_trades[sell_trades['盈亏'] < 0]
            even = sell_trades[sell_trades['盈亏'] == 0]

            win_count = len(winners)
            lose_count = len(losers)
            total_closed = len(sell_trades)

            metrics['盈利次数'] = win_count
            metrics['亏损次数'] = lose_count
            metrics['持平次数'] = len(even)
            metrics['胜率'] = round(win_count / total_closed * 100, 2) if total_closed > 0 else 0.0

            # 盈亏比
            avg_win = float(winners['盈亏'].mean()) if win_count > 0 else 0.0
            avg_loss = float(losers['盈亏'].mean()) if lose_count > 0 else 0.0
            metrics['平均盈利'] = round(avg_win, 2)
            metrics['平均亏损'] = round(avg_loss, 2)
            metrics['盈亏比'] = round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else float('inf')

            # 最大单笔
            metrics['最大单笔盈利'] = round(float(sell_trades['盈亏'].max()), 2)
            metrics['最大单笔亏损'] = round(float(sell_trades['盈亏'].min()), 2)

            # 总手续费
            total_commission = float(trades_df['佣金'].sum())
            total_tax = float(trades_df['印花税'].sum())
            total_slippage = float(trades_df['滑点成本'].sum())
            metrics['总佣金'] = round(total_commission, 2)
            metrics['总印花税'] = round(total_tax, 2)
            metrics['总滑点成本'] = round(total_slippage, 2)
            metrics['总交易成本'] = round(total_commission + total_tax + total_slippage, 2)
        else:
            _fill_trade_zeros(metrics)
    else:
        metrics['总交易次数'] = 0
        _fill_trade_zeros(metrics)

    return metrics


def _calc_max_dd_duration(equity: np.ndarray) -> int:
    """计算最大回撤持续天数。"""
    peak = np.maximum.accumulate(equity)
    in_drawdown = equity < peak

    max_duration = 0
    current_duration = 0
    for dd in in_drawdown:
        if dd:
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            current_duration = 0
    return max_duration


def _fill_trade_zeros(metrics: dict):
    for key in ['盈利次数', '亏损次数', '持平次数', '胜率',
                '平均盈利', '平均亏损', '盈亏比',
                '最大单笔盈利', '最大单笔亏损',
                '总佣金', '总印花税', '总滑点成本', '总交易成本']:
        metrics[key] = 0


def _empty_metrics() -> dict:
    return {
        '初始资金': INITIAL_CAPITAL,
        '最终净值': INITIAL_CAPITAL,
        '总收益率': 0.0,
        '年化收益率': 0.0,
        '交易天数': 0,
        '最大回撤': 0.0,
        '总交易次数': 0,
    }


def print_metrics(metrics: dict):
    """格式化打印回测指标。"""
    print(f"\n{'='*60}")
    print(f"  回测绩效报告")
    print(f"{'='*60}")

    sections = [
        ("收益指标", ['初始资金', '最终净值', '总收益率', '年化收益率', '交易天数']),
        ("风险指标", ['最大回撤', '最大回撤持续天数', '日均收益率', '日收益标准差',
                       'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio']),
        ("交易统计", ['总交易次数', '买入次数', '卖出次数',
                       '盈利次数', '亏损次数', '胜率',
                       '平均盈利', '平均亏损', '盈亏比',
                       '最大单笔盈利', '最大单笔亏损']),
        ("交易成本", ['总佣金', '总印花税', '总滑点成本', '总交易成本']),
    ]

    for title, keys in sections:
        print(f"\n  ── {title} {'─'*(40-len(title)*2)}")
        for key in keys:
            val = metrics.get(key, 'N/A')
            if isinstance(val, float):
                if '率' in key or '回撤' in key:
                    val_str = f"{val:+.2f}%"
                elif 'Ratio' in key:
                    val_str = f"{val:.3f}"
                elif '资金' in key or '净值' in key or '盈利' in key or '亏损' in key or '成本' in key or '佣金' in key or '印花税' in key:
                    val_str = f"{val:>12,.2f}"
                else:
                    val_str = f"{val:.2f}"
            else:
                val_str = str(val)
            print(f"  {key:<18s} {val_str}")

    print(f"\n{'='*60}")
