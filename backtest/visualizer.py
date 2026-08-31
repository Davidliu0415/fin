# backtest/visualizer.py — 回测结果可视化
"""
职责:
  1. 绘制资金曲线（equity curve）
  2. 绘制回撤曲线（drawdown curve）
  3. 绘制月度收益热力图
  4. 保存图表到文件
"""

from __future__ import annotations
import os
import logging

import pandas as pd
import numpy as np

from backtest.config_backtest import (
    OUTPUT_DIR, SAVE_PLOT, SHOW_PLOT, INITIAL_CAPITAL,
)

logger = logging.getLogger("backtest.visualizer")

# 设置中文字体
import matplotlib
matplotlib.use('Agg')  # 无界面后端（服务器兼容）
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 中文显示配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120


def plot_backtest_results(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    metrics: dict,
    run_id: str = "",
):
    """
    绘制回测结果图表。

    生成:
      1. 资金曲线 + 回撤曲线（双子图）
      2. 交易标记（买/卖点）
    """
    if equity_df.empty:
        logger.warning("净值数据为空，跳过绘图")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 解析日期
    dates = pd.to_datetime(equity_df['日期'], format='%Y%m%d')
    equity = equity_df['总净值'].values
    cash = equity_df['现金'].values

    # ── 图1: 资金曲线 + 回撤 ────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                    gridspec_kw={'height_ratios': [3, 1]},
                                    sharex=True)

    # 上图: 资金曲线
    ax1.plot(dates, equity, color='#2196F3', linewidth=1.8, label='总净值')
    ax1.axhline(y=INITIAL_CAPITAL, color='gray', linestyle='--',
                alpha=0.5, label=f'初始资金 {INITIAL_CAPITAL:,.0f}')

    # 标记买卖点
    if not trades_df.empty:
        buy_trades = trades_df[trades_df['方向'] == 'BUY']
        sell_trades = trades_df[trades_df['方向'] == 'SELL']

        for _, t in buy_trades.iterrows():
            t_date = pd.to_datetime(t['交易日期'], format='%Y%m%d')
            eq_row = equity_df[equity_df['日期'] == t['交易日期']]
            if not eq_row.empty:
                y_val = eq_row.iloc[0]['总净值']
                ax1.scatter(t_date, y_val, marker='^', color='red',
                           s=60, zorder=5, alpha=0.7)

        for _, t in sell_trades.iterrows():
            t_date = pd.to_datetime(t['交易日期'], format='%Y%m%d')
            eq_row = equity_df[equity_df['日期'] == t['交易日期']]
            if not eq_row.empty:
                y_val = eq_row.iloc[0]['总净值']
                ax1.scatter(t_date, y_val, marker='v', color='green',
                           s=60, zorder=5, alpha=0.7)

    # 填充盈利/亏损区域
    ax1.fill_between(dates, INITIAL_CAPITAL, equity,
                     where=(equity >= INITIAL_CAPITAL),
                     alpha=0.15, color='red', label='盈利区间')
    ax1.fill_between(dates, INITIAL_CAPITAL, equity,
                     where=(equity < INITIAL_CAPITAL),
                     alpha=0.15, color='green', label='亏损区间')

    # 指标文字
    total_ret = metrics.get('总收益率', 0)
    max_dd = metrics.get('最大回撤', 0)
    sharpe = metrics.get('Sharpe Ratio', 0)
    win_rate = metrics.get('胜率', 0)
    info_text = (
        f"总收益: {total_ret:+.2f}%  |  最大回撤: {max_dd:.2f}%  |  "
        f"Sharpe: {sharpe:.3f}  |  胜率: {win_rate:.1f}%"
    )
    ax1.set_title(f'回测资金曲线  [{run_id}]', fontsize=14, fontweight='bold')
    ax1.text(0.5, 0.02, info_text, transform=ax1.transAxes,
             fontsize=10, ha='center', alpha=0.8,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

    ax1.set_ylabel('净值 (元)', fontsize=11)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:,.0f}'))

    # 下图: 回撤曲线
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak * 100
    ax2.fill_between(dates, 0, drawdown, color='#FF5722', alpha=0.4)
    ax2.plot(dates, drawdown, color='#FF5722', linewidth=1.0)
    ax2.set_ylabel('回撤 (%)', fontsize=11)
    ax2.set_xlabel('日期', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    ax2.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()

    if SAVE_PLOT:
        path = os.path.join(OUTPUT_DIR, f'backtest_{run_id}.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"  图表已保存: {path}")

    if SHOW_PLOT:
        try:
            plt.show()
        except Exception:
            pass  # 无GUI环境

    plt.close(fig)

    # ── 图2: 每日收益柱状图 ─────────────────────────────────
    fig2, ax3 = plt.subplots(figsize=(14, 4))
    daily_ret = equity_df['日收益率'].values * 100
    colors = ['red' if r >= 0 else 'green' for r in daily_ret]
    ax3.bar(dates, daily_ret, color=colors, alpha=0.6, width=0.8)
    ax3.axhline(y=0, color='black', linewidth=0.5)
    ax3.set_title('每日收益率', fontsize=13, fontweight='bold')
    ax3.set_ylabel('收益率 (%)', fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
    plt.tight_layout()

    if SAVE_PLOT:
        path2 = os.path.join(OUTPUT_DIR, f'daily_returns_{run_id}.png')
        fig2.savefig(path2, dpi=150, bbox_inches='tight')
        print(f"  图表已保存: {path2}")

    plt.close(fig2)
