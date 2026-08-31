# backtest/engine.py — 回测引擎核心
"""
职责:
  1. 按交易日逐日驱动回测循环
  2. 接收策略信号并执行模拟交易
  3. 管理持仓、资金、交易记录
  4. 计算每日净值（equity curve）
  5. 输出完整回测结果
"""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import numpy as np
from tqdm import tqdm

from backtest.config_backtest import (
    INITIAL_CAPITAL,
    COMMISSION_RATE, STAMP_TAX_RATE, SLIPPAGE, MIN_COMMISSION,
    MAX_POSITION_PCT, MAX_HOLDING_STOCKS, MAX_TOTAL_POSITION,
    POSITION_UNIT,
)
from backtest.strategy_adapter import StrategyAdapter, Signal

logger = logging.getLogger("backtest.engine")


# ============================================================
# 数据结构
# ============================================================

@dataclass
class Position:
    ts_code: str
    name: str
    buy_price: float
    buy_date: str
    shares: int
    cost: float          # 含手续费的总成本
    holding_days: int = 0

    @property
    def market_value(self) -> float:
        return self.shares * self._current_price

    def update_price(self, price: float):
        self._current_price = price

    _current_price: float = field(default=0.0, init=False, repr=False)


@dataclass
class Trade:
    trade_date: str
    ts_code: str
    name: str
    direction: str       # "BUY" / "SELL"
    price: float
    shares: int
    amount: float        # 成交金额
    commission: float    # 佣金
    tax: float           # 印花税
    slippage_cost: float # 滑点成本
    total_cost: float    # 含手续费总成本
    reason: str = ""
    pnl: float = 0.0     # 仅卖出时有意义


@dataclass
class DailySnapshot:
    date: str
    cash: float
    market_value: float
    total_equity: float
    daily_return: float
    positions_count: int
    trades_count: int


# ============================================================
# 回测引擎
# ============================================================

class BacktestEngine:
    """
    事件驱动型回测引擎。

    流程:
      1. load_data()       — 预加载行情 + 资金流向
      2. run()             — 逐日驱动
      3. get_results()     — 返回交易记录 + 日净值 + 持仓快照
    """

    def __init__(self, strategy: StrategyAdapter, stock_names: dict[str, str] = None):
        self.strategy = strategy
        self.stock_names = stock_names or {}

        # 资金 & 持仓
        self.cash: float = INITIAL_CAPITAL
        self.positions: dict[str, Position] = {}     # ts_code -> Position

        # 记录
        self.trades: list[Trade] = []
        self.daily_snapshots: list[DailySnapshot] = []
        self.trade_dates: list[str] = []

        # 数据
        self._daily_data: dict[str, pd.DataFrame] = {}
        self._mf_data: dict[str, pd.DataFrame] = {}

        logger.info(f"回测引擎初始化: 初始资金 {INITIAL_CAPITAL:,.0f}")

    def set_data(self, daily_data: dict, mf_data: dict):
        """设置预加载的行情 + 资金流向数据。"""
        self._daily_data = daily_data
        self._mf_data = mf_data
        self.strategy.set_hist_cache(daily_data)

    def run(self, trade_dates: list[str]):
        """
        执行回测主循环。

        参数:
            trade_dates: 回测期间的交易日列表（升序）
        """
        self.trade_dates = trade_dates
        total = len(trade_dates)
        prev_equity = INITIAL_CAPITAL

        print(f"\n{'='*60}")
        print(f"  回测引擎启动")
        print(f"  日期范围: {trade_dates[0]} ~ {trade_dates[-1]}")
        print(f"  交易日数: {total}")
        print(f"  初始资金: {INITIAL_CAPITAL:,.0f}")
        print(f"{'='*60}\n")

        pbar = tqdm(
            trade_dates,
            desc="  回测进度",
            unit="天",
            bar_format="{l_bar}{bar:30}{r_bar}",
            ncols=100,
        )

        for date in pbar:
            daily_df = self._daily_data.get(date, pd.DataFrame())

            # ── 更新持仓价格 & 天数 ─────────────────────────
            self._update_positions(date, daily_df)

            # ── 获取策略信号 ─────────────────────────────────
            holdings_info = {
                code: {
                    'buy_price': pos.buy_price,
                    'buy_date': pos.buy_date,
                    'holding_days': pos.holding_days,
                }
                for code, pos in self.positions.items()
            }

            signals = self.strategy.generate_signals(
                date, daily_df, self._mf_data, holdings_info
            )

            # ── 执行交易（先卖后买） ─────────────────────────
            day_trades = 0

            # 先处理卖出
            for sig in signals:
                if sig.signal == Signal.SELL and sig.ts_code in self.positions:
                    self._execute_sell(date, sig, daily_df)
                    day_trades += 1

            # 再处理买入
            for sig in signals:
                if sig.signal == Signal.BUY and sig.ts_code not in self.positions:
                    if len(self.positions) >= MAX_HOLDING_STOCKS:
                        continue
                    self._execute_buy(date, sig, daily_df)
                    day_trades += 1

            # ── 记录每日快照 ─────────────────────────────────
            mv = self._total_market_value(daily_df)
            equity = self.cash + mv
            daily_ret = (equity - prev_equity) / prev_equity if prev_equity > 0 else 0.0
            prev_equity = equity

            snap = DailySnapshot(
                date=date,
                cash=self.cash,
                market_value=mv,
                total_equity=equity,
                daily_return=daily_ret,
                positions_count=len(self.positions),
                trades_count=day_trades,
            )
            self.daily_snapshots.append(snap)

            # 更新进度条右侧信息
            ret_pct = (equity / INITIAL_CAPITAL - 1) * 100
            pos_str = f"{len(self.positions)}只" if self.positions else "空仓"
            trade_str = f" T{day_trades}" if day_trades else ""
            pbar.set_postfix_str(
                f"{date} 净值:{equity:,.0f} {ret_pct:+.1f}% {pos_str}{trade_str}",
                refresh=True,
            )

            # 有交易时在进度条下方额外打印
            if day_trades > 0:
                tqdm.write(
                    f"    {date}  交易{day_trades}笔  "
                    f"净值:{equity:>10,.2f}  收益:{ret_pct:+.2f}%  持仓:{pos_str}"
                )

        # ── 回测结束：强制清仓 ───────────────────────────────
        last_date = trade_dates[-1]
        last_df = self._daily_data.get(last_date, pd.DataFrame())
        self._force_close_all(last_date, last_df)

        final_equity = self.cash + self._total_market_value(last_df)
        print(f"\n{'='*60}")
        print(f"  回测完成")
        print(f"  最终净值: {final_equity:,.2f}")
        print(f"  总收益率: {(final_equity/INITIAL_CAPITAL - 1):+.2%}")
        print(f"  总交易数: {len(self.trades)}")
        print(f"{'='*60}")

    # ── 交易执行 ─────────────────────────────────────────────

    def _execute_buy(self, date: str, sig, daily_df: pd.DataFrame):
        """执行买入。"""
        stock_row = daily_df[daily_df['ts_code'] == sig.ts_code]
        if stock_row.empty:
            return

        close_price = float(stock_row.iloc[0]['close'])
        # 加滑点
        exec_price = close_price * (1 + SLIPPAGE)

        # 仓位控制
        total_equity = self.cash + self._total_market_value(daily_df)
        max_amount = min(
            total_equity * MAX_POSITION_PCT,
            self.cash * 0.95,  # 保留 5% 现金
        )

        # 检查总仓位
        current_mv = self._total_market_value(daily_df)
        if current_mv / total_equity >= MAX_TOTAL_POSITION:
            return

        # 计算可买股数（整手）
        shares = int(max_amount / exec_price / POSITION_UNIT) * POSITION_UNIT
        if shares < POSITION_UNIT:
            return

        # 成本计算
        amount = shares * exec_price
        commission = max(amount * COMMISSION_RATE, MIN_COMMISSION)
        slippage_cost = shares * close_price * SLIPPAGE
        total_cost = amount + commission

        if total_cost > self.cash:
            shares -= POSITION_UNIT
            if shares < POSITION_UNIT:
                return
            amount = shares * exec_price
            commission = max(amount * COMMISSION_RATE, MIN_COMMISSION)
            slippage_cost = shares * close_price * SLIPPAGE
            total_cost = amount + commission

        # 扣款 & 建仓
        self.cash -= total_cost
        name = self.stock_names.get(sig.ts_code, "")

        self.positions[sig.ts_code] = Position(
            ts_code=sig.ts_code,
            name=name,
            buy_price=exec_price,
            buy_date=date,
            shares=shares,
            cost=total_cost,
        )

        trade = Trade(
            trade_date=date,
            ts_code=sig.ts_code,
            name=name,
            direction="BUY",
            price=exec_price,
            shares=shares,
            amount=amount,
            commission=commission,
            tax=0.0,
            slippage_cost=slippage_cost,
            total_cost=total_cost,
            reason=sig.reason,
        )
        self.trades.append(trade)
        logger.debug(f"BUY  {date} {sig.ts_code} x{shares} @{exec_price:.2f} 原因:{sig.reason}")

    def _execute_sell(self, date: str, sig, daily_df: pd.DataFrame):
        """执行卖出。"""
        pos = self.positions.get(sig.ts_code)
        if not pos:
            return

        stock_row = daily_df[daily_df['ts_code'] == sig.ts_code]
        if stock_row.empty:
            return

        close_price = float(stock_row.iloc[0]['close'])
        exec_price = close_price * (1 - SLIPPAGE)  # 卖出滑点

        amount = pos.shares * exec_price
        commission = max(amount * COMMISSION_RATE, MIN_COMMISSION)
        tax = amount * STAMP_TAX_RATE
        slippage_cost = pos.shares * close_price * SLIPPAGE
        net_proceeds = amount - commission - tax

        # 计算盈亏
        pnl = net_proceeds - pos.cost

        # 回款
        self.cash += net_proceeds

        trade = Trade(
            trade_date=date,
            ts_code=sig.ts_code,
            name=pos.name,
            direction="SELL",
            price=exec_price,
            shares=pos.shares,
            amount=amount,
            commission=commission,
            tax=tax,
            slippage_cost=slippage_cost,
            total_cost=commission + tax,
            reason=sig.reason,
            pnl=pnl,
        )
        self.trades.append(trade)
        logger.debug(
            f"SELL {date} {sig.ts_code} x{pos.shares} @{exec_price:.2f} "
            f"PnL:{pnl:+.2f} 原因:{sig.reason}"
        )

        del self.positions[sig.ts_code]

    def _force_close_all(self, date: str, daily_df: pd.DataFrame):
        """回测结束时强制清仓。"""
        codes_to_close = list(self.positions.keys())
        for code in codes_to_close:
            from backtest.strategy_adapter import TradeSignal
            sig = TradeSignal(code, Signal.SELL, reason="回测结束清仓")
            self._execute_sell(date, sig, daily_df)

    # ── 持仓管理 ─────────────────────────────────────────────

    def _update_positions(self, date: str, daily_df: pd.DataFrame):
        """更新持仓天数和当前价格。"""
        for code, pos in self.positions.items():
            pos.holding_days += 1
            stock_row = daily_df[daily_df['ts_code'] == code]
            if not stock_row.empty:
                pos.update_price(float(stock_row.iloc[0]['close']))

    def _total_market_value(self, daily_df: pd.DataFrame) -> float:
        """计算当前总持仓市值。"""
        total = 0.0
        for code, pos in self.positions.items():
            stock_row = daily_df[daily_df['ts_code'] == code]
            if not stock_row.empty:
                price = float(stock_row.iloc[0]['close'])
            else:
                price = pos.buy_price  # 停牌用买入价
            total += pos.shares * price
        return total

    # ── 结果输出 ─────────────────────────────────────────────

    def get_trades_df(self) -> pd.DataFrame:
        """返回所有交易记录 DataFrame。"""
        if not self.trades:
            return pd.DataFrame()
        records = []
        for t in self.trades:
            records.append({
                '交易日期': t.trade_date,
                '代码': t.ts_code,
                '名称': t.name,
                '方向': t.direction,
                '成交价': round(t.price, 3),
                '数量': t.shares,
                '成交金额': round(t.amount, 2),
                '佣金': round(t.commission, 2),
                '印花税': round(t.tax, 2),
                '滑点成本': round(t.slippage_cost, 2),
                '盈亏': round(t.pnl, 2),
                '原因': t.reason,
            })
        return pd.DataFrame(records)

    def get_equity_df(self) -> pd.DataFrame:
        """返回每日净值 DataFrame。"""
        if not self.daily_snapshots:
            return pd.DataFrame()
        records = []
        for s in self.daily_snapshots:
            records.append({
                '日期': s.date,
                '现金': round(s.cash, 2),
                '持仓市值': round(s.market_value, 2),
                '总净值': round(s.total_equity, 2),
                '日收益率': round(s.daily_return, 6),
                '持仓数': s.positions_count,
                '交易笔数': s.trades_count,
            })
        return pd.DataFrame(records)
