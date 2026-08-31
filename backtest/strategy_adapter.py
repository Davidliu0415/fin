# backtest/strategy_adapter.py — 策略适配器（将现有模型作为黑盒接入回测）
"""
职责:
  1. 封装现有多因子选股策略为标准接口: predict(market_data) -> signals
  2. 独立实现6因子评分（动能/量价/技术/资金/市值/估值），不依赖主程序代码
  3. 生成 BUY / SELL / HOLD 信号
  4. 支持持仓股的止损/止盈/超时卖出判断
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from enum import Enum

import pandas as pd
import numpy as np

from backtest.config_backtest import (
    EXCLUDE_PREFIX, EXCLUDE_ST,
    FILTER_MIN_PCT_CHG, FILTER_MIN_TURNOVER,
    FILTER_MIN_VOLUME_RATIO, FILTER_MIN_CIRC_MV, FILTER_MAX_CIRC_MV,
    SCORE_BUY_THRESHOLD, SCORE_SELL_THRESHOLD, TAKE_PROFIT_THRESHOLD,
    MAX_HOLDING_DAYS, MAX_BUY_PER_DAY,
    WEIGHT_MOMENTUM, WEIGHT_VOLUME, WEIGHT_TECHNICAL,
    WEIGHT_MONEYFLOW, WEIGHT_MV, WEIGHT_PE,
)

logger = logging.getLogger("backtest.strategy")


class Signal(Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class TradeSignal:
    ts_code: str
    signal: Signal
    score: float = 0.0
    reason: str = ""


# ============================================================
# 技术指标计算（独立实现，与主系统 indicators.py 逻辑一致）
# ============================================================

def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _calc_macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _calc_consecutive_up(pct_chg: pd.Series) -> int:
    count = 0
    for val in reversed(pct_chg.dropna().tolist()):
        if val > 0:
            count += 1
        else:
            break
    return count


def _compute_hist_factors(hist_df: pd.DataFrame) -> dict:
    """从单股60日历史数据提取技术因子。"""
    default = {
        'rsi_14': 50.0, 'macd_hist': 0.0, 'macd_expanding': False,
        'ma_bullish': False, 'consecutive_up': 0,
        'pct_5d': 0.0, 'vol_trend': 1.0,
    }
    if hist_df is None or len(hist_df) < 15:
        return default

    close = hist_df['close'].astype(float)
    pct_chg = hist_df['pct_chg'].astype(float)
    vol = hist_df['vol'].astype(float)

    # RSI
    rsi = _calc_rsi(close, 14)
    if not rsi.empty and not pd.isna(rsi.iloc[-1]):
        default['rsi_14'] = float(rsi.iloc[-1])

    # MACD
    _, _, macd_h = _calc_macd(close)
    if len(macd_h) >= 2:
        h_now, h_prev = macd_h.iloc[-1], macd_h.iloc[-2]
        if not pd.isna(h_now):
            default['macd_hist'] = float(h_now)
            default['macd_expanding'] = (
                not pd.isna(h_prev) and
                ((h_now > 0 and h_now > h_prev) or (h_now < 0 and h_now > h_prev))
            )

    # MA
    ma5 = close.rolling(5).mean().iloc[-1]
    ma10 = close.rolling(10).mean().iloc[-1]
    ma20 = close.rolling(20).mean().iloc[-1]
    lc = float(close.iloc[-1])
    ma5 = float(ma5) if not pd.isna(ma5) else lc
    ma10 = float(ma10) if not pd.isna(ma10) else lc
    ma20 = float(ma20) if not pd.isna(ma20) else lc
    default['ma_bullish'] = (lc >= ma5 >= ma10 >= ma20)

    # 连涨 / 5日涨幅 / 量趋势
    default['consecutive_up'] = _calc_consecutive_up(pct_chg)
    recent = pct_chg.dropna()
    default['pct_5d'] = float(recent.tail(5).sum()) if len(recent) >= 5 else float(recent.sum())
    if len(vol) >= 5:
        vol_ma5 = float(vol.tail(5).mean())
        default['vol_trend'] = float(vol.iloc[-1]) / vol_ma5 if vol_ma5 > 0 else 1.0

    return default


def _compute_mf_factors(mf_df: pd.DataFrame, ts_code: str) -> dict:
    """从资金流向数据提取因子。"""
    default = {
        'net_mf_today': 0.0, 'big_net_mf_pct': 0.0,
        'net_mf_5d': 0.0, 'consecutive_inflow': 0,
    }
    if mf_df is None or mf_df.empty:
        return default

    stock_mf = mf_df[mf_df['ts_code'] == ts_code].sort_values('trade_date')
    if stock_mf.empty:
        return default

    def _safe(row, col):
        v = row.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return 0.0
        try:
            return float(v)
        except:
            return 0.0

    def _net_big(row):
        buy = _safe(row, 'buy_lg_amount') + _safe(row, 'buy_elg_amount')
        sell = _safe(row, 'sell_lg_amount') + _safe(row, 'sell_elg_amount')
        return buy - sell

    latest = stock_mf.iloc[-1]
    net = _net_big(latest)
    total = sum(_safe(latest, f'{s}_{sz}_amount')
                for s in ['buy', 'sell'] for sz in ['sm', 'md', 'lg', 'elg'])
    default['net_mf_today'] = net
    default['big_net_mf_pct'] = (net / total * 100) if total > 0 else 0.0

    cum = sum(_net_big(row) for _, row in stock_mf.iterrows())
    default['net_mf_5d'] = cum

    consec = 0
    for _, row in stock_mf.iloc[::-1].iterrows():
        if _net_big(row) > 0:
            consec += 1
        else:
            break
    default['consecutive_inflow'] = consec
    return default


# ============================================================
# 归一化 & 评分
# ============================================================

def _normalize(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)


def _score_rsi(rsi: pd.Series) -> pd.Series:
    score = pd.Series(0.5, index=rsi.index, dtype=float)
    score[(rsi >= 55) & (rsi <= 65)] = 1.0
    score[(rsi >= 50) & (rsi < 55)] = 0.85
    score[(rsi > 65) & (rsi <= 70)] = 0.85
    score[(rsi >= 40) & (rsi < 50)] = 0.55
    score[(rsi > 70) & (rsi <= 80)] = 0.45
    score[rsi > 80] = 0.15
    score[rsi < 40] = 0.25
    return score


def _compute_scores(df: pd.DataFrame) -> pd.DataFrame:
    """6因子综合评分。"""
    out = df.copy()

    # Factor 1: 动能
    pct = pd.to_numeric(out['pct_chg'], errors='coerce').fillna(0).clip(lower=0)
    pct5 = pd.to_numeric(out['pct_5d'], errors='coerce').fillna(0).clip(-5, 30)
    consec = pd.to_numeric(out['consecutive_up'], errors='coerce').fillna(0).clip(upper=5)
    out['score_momentum'] = (
        _normalize(np.log1p(pct)) * 0.50 +
        _normalize(pct5) * 0.30 +
        _normalize(consec) * 0.20
    )

    # Factor 2: 量价
    tr = pd.to_numeric(out['turnover_rate'], errors='coerce').fillna(0).clip(upper=30)
    vr = pd.to_numeric(out.get('volume_ratio', pd.Series(1.0, index=out.index)),
                        errors='coerce').fillna(1).clip(0, 6)
    vt = pd.to_numeric(out['vol_trend'], errors='coerce').fillna(1).clip(0.2, 5)
    out['score_volume'] = (
        _normalize(tr) * 0.40 +
        _normalize(vr) * 0.30 +
        _normalize(vt) * 0.30
    )

    # Factor 3: 技术
    rsi = pd.to_numeric(out['rsi_14'], errors='coerce').fillna(50)
    macd_h = pd.to_numeric(out['macd_hist'], errors='coerce').fillna(0)
    ma_bull = out['ma_bullish'].astype(float)
    macd_exp = out['macd_expanding'].astype(float)
    out['score_technical'] = (
        _score_rsi(rsi) * 0.30 +
        _normalize(macd_h) * 0.25 +
        macd_exp * 0.20 +
        ma_bull * 0.25
    )

    # Factor 4: 资金
    mf_t = pd.to_numeric(out['net_mf_today'], errors='coerce').fillna(0)
    mf_5 = pd.to_numeric(out['net_mf_5d'], errors='coerce').fillna(0)
    mf_p = pd.to_numeric(out['big_net_mf_pct'], errors='coerce').fillna(0)
    mf_c = pd.to_numeric(out['consecutive_inflow'], errors='coerce').fillna(0).clip(upper=5)
    out['score_moneyflow'] = (
        _normalize(mf_t) * 0.30 +
        _normalize(mf_5) * 0.25 +
        _normalize(mf_p) * 0.25 +
        _normalize(mf_c) * 0.20
    )

    # Factor 5: 市值
    circ = pd.to_numeric(out['circ_mv'], errors='coerce')
    circ = circ.fillna(circ.median())
    log_circ = np.log(circ.clip(lower=1))
    optimal_log = np.log(100_0000)
    distance = (log_circ - optimal_log).abs()
    out['score_mv'] = 1.0 - _normalize(distance)

    # Factor 6: 估值
    pe = pd.to_numeric(out['pe'], errors='coerce')
    pe = pe.where(pe > 0, other=999.0).fillna(999.0).clip(upper=200)
    out['score_pe'] = 1.0 - _normalize(pe)

    # 加权综合
    out['score'] = (
        out['score_momentum'] * WEIGHT_MOMENTUM +
        out['score_volume'] * WEIGHT_VOLUME +
        out['score_technical'] * WEIGHT_TECHNICAL +
        out['score_moneyflow'] * WEIGHT_MONEYFLOW +
        out['score_mv'] * WEIGHT_MV +
        out['score_pe'] * WEIGHT_PE
    )

    return out


# ============================================================
# 策略适配器 — 主入口
# ============================================================

class StrategyAdapter:
    """
    将现有多因子模型封装为回测引擎可调用的标准接口。

    使用方式:
        adapter = StrategyAdapter()
        signals = adapter.generate_signals(
            trade_date, merged_daily_df,
            hist_data_dict, mf_data_dict,
            current_holdings
        )
    """

    def __init__(self):
        self._hist_cache: dict[str, pd.DataFrame] = {}
        logger.info("策略适配器初始化完成")

    def set_hist_cache(self, all_daily: dict[str, pd.DataFrame]):
        """设置历史行情缓存（由 engine 在回测开始前批量加载）。"""
        self._hist_cache = all_daily

    def _get_hist_for_stock(self, ts_code: str, trade_date: str,
                            lookback: int = 60) -> pd.DataFrame:
        """从缓存中提取某股票截至 trade_date 的历史行情。"""
        frames = []
        for date, df in sorted(self._hist_cache.items()):
            if date > trade_date:
                break
            stock_row = df[df['ts_code'] == ts_code]
            if not stock_row.empty:
                frames.append(stock_row)

        if not frames:
            return pd.DataFrame()

        hist = pd.concat(frames, ignore_index=True).tail(lookback)
        return hist.sort_values('trade_date').reset_index(drop=True)

    def _primary_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """初步筛选（与主系统逻辑一致）。"""
        cond = (
            (df['pct_chg'] > FILTER_MIN_PCT_CHG) &
            (df['turnover_rate'] > FILTER_MIN_TURNOVER)
        )
        if 'volume_ratio' in df.columns:
            vr = pd.to_numeric(df['volume_ratio'], errors='coerce').fillna(0)
            cond &= (vr >= FILTER_MIN_VOLUME_RATIO)
        if 'circ_mv' in df.columns:
            cond &= (df['circ_mv'] >= FILTER_MIN_CIRC_MV) & (df['circ_mv'] <= FILTER_MAX_CIRC_MV)

        df_f = df[cond].copy()

        # 排除板块
        df_f = df_f[~df_f['ts_code'].str.startswith(EXCLUDE_PREFIX)]

        # 排除涨停封板
        if 'volume_ratio' in df_f.columns:
            sealed = (
                (df_f['pct_chg'] >= 9.8) &
                (pd.to_numeric(df_f['volume_ratio'], errors='coerce').fillna(99) < 0.3)
            )
            df_f = df_f[~sealed]

        return df_f.reset_index(drop=True)

    def generate_signals(
        self,
        trade_date: str,
        daily_df: pd.DataFrame,
        mf_data: dict[str, pd.DataFrame],
        current_holdings: dict,
    ) -> list[TradeSignal]:
        """
        核心接口: 为指定交易日生成交易信号。

        参数:
            trade_date:       当前交易日 YYYYMMDD
            daily_df:         当日合并行情
            mf_data:          资金流向数据 {date: df}
            current_holdings: 当前持仓 {ts_code: {'buy_price', 'buy_date', 'holding_days'}}

        返回:
            [TradeSignal, ...]
        """
        signals: list[TradeSignal] = []

        # ── 1. 卖出信号（对持仓股判断） ─────────────────────────
        for code, holding in current_holdings.items():
            stock_row = daily_df[daily_df['ts_code'] == code]
            if stock_row.empty:
                # 停牌则 HOLD
                signals.append(TradeSignal(code, Signal.HOLD, reason="停牌"))
                continue

            current_price = float(stock_row.iloc[0]['close'])
            buy_price = holding['buy_price']
            holding_days = holding['holding_days']
            pnl_pct = (current_price - buy_price) / buy_price

            # 止损
            if pnl_pct <= SCORE_SELL_THRESHOLD:
                signals.append(TradeSignal(
                    code, Signal.SELL, score=pnl_pct,
                    reason=f"止损 {pnl_pct:.2%}"
                ))
                continue

            # 止盈
            if pnl_pct >= TAKE_PROFIT_THRESHOLD:
                signals.append(TradeSignal(
                    code, Signal.SELL, score=pnl_pct,
                    reason=f"止盈 {pnl_pct:.2%}"
                ))
                continue

            # 超时卖出
            if holding_days >= MAX_HOLDING_DAYS:
                signals.append(TradeSignal(
                    code, Signal.SELL, score=pnl_pct,
                    reason=f"持仓{holding_days}天到期"
                ))
                continue

            signals.append(TradeSignal(code, Signal.HOLD, reason="继续持有"))

        # ── 2. 买入信号（对全市场筛选） ──────────────────────────
        if daily_df.empty:
            return signals

        df_f = self._primary_filter(daily_df)
        if df_f.empty:
            return signals

        # 排除已持仓
        held_codes = set(current_holdings.keys())
        df_f = df_f[~df_f['ts_code'].isin(held_codes)]
        if df_f.empty:
            return signals

        # 计算技术因子
        candidates = df_f['ts_code'].tolist()
        hist_factors = {}
        for code in candidates:
            hist = self._get_hist_for_stock(code, trade_date)
            hist_factors[code] = _compute_hist_factors(hist)

        for col in ['rsi_14', 'macd_hist', 'macd_expanding', 'ma_bullish',
                     'consecutive_up', 'pct_5d', 'vol_trend']:
            df_f[col] = df_f['ts_code'].map(
                lambda x, c=col: hist_factors.get(x, {}).get(c, 0)
            )

        # 计算资金因子
        # 收集截至 trade_date 最近5日的资金流向
        recent_mf_dates = sorted([d for d in mf_data if d <= trade_date])[-5:]
        if recent_mf_dates:
            mf_frames = [mf_data[d] for d in recent_mf_dates if not mf_data[d].empty]
            mf_combined = pd.concat(mf_frames, ignore_index=True) if mf_frames else pd.DataFrame()
        else:
            mf_combined = pd.DataFrame()

        for code in candidates:
            mf_factors = _compute_mf_factors(mf_combined, code)
            for col, val in mf_factors.items():
                df_f.loc[df_f['ts_code'] == code, col] = val

        # 补齐缺失列
        for col in ['net_mf_today', 'big_net_mf_pct', 'net_mf_5d', 'consecutive_inflow']:
            if col not in df_f.columns:
                df_f[col] = 0.0

        # 评分
        if len(df_f) < 2:
            # 样本太少，归一化无意义
            return signals

        df_scored = _compute_scores(df_f)

        # 取分数 >= 阈值的股票，排序后限制每日买入数
        buy_candidates = df_scored[df_scored['score'] >= SCORE_BUY_THRESHOLD]
        buy_candidates = buy_candidates.sort_values('score', ascending=False)
        buy_candidates = buy_candidates.head(MAX_BUY_PER_DAY)

        for _, row in buy_candidates.iterrows():
            signals.append(TradeSignal(
                row['ts_code'], Signal.BUY,
                score=float(row['score']),
                reason=f"评分 {row['score']:.4f}"
            ))

        return signals
