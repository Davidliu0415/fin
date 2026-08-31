# strategy/indicators.py — 技术指标 & 因子评分（增强版 v4.0）
from __future__ import annotations

import pandas as pd
import numpy as np

from config import (
    WEIGHT_MOMENTUM, WEIGHT_VOLUME, WEIGHT_TECHNICAL,
    WEIGHT_MONEYFLOW, WEIGHT_MV, WEIGHT_PE, WEIGHT_NEWS,
)


# ============================================================
#  基础技术指标计算
# ============================================================

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI 相对强弱指数（EMA 平滑）。"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(close: pd.Series,
              fast: int = 12, slow: int = 26, signal: int = 9
              ) -> tuple:
    """MACD 计算，返回 (macd_line, signal_line, histogram)。"""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calc_ma(close: pd.Series, periods: list = None) -> dict:
    """移动平均线，返回 {'ma5': Series, 'ma10': ...}。"""
    if periods is None:
        periods = [5, 10, 20]
    return {f'ma{p}': close.rolling(p).mean() for p in periods}


def calc_consecutive_up(pct_chg: pd.Series) -> int:
    """从末尾往回数连涨天数。"""
    count = 0
    for val in reversed(pct_chg.dropna().tolist()):
        if val > 0:
            count += 1
        else:
            break
    return count


# ============================================================
#  单股历史因子提取（输入为一只股票的 60 日历史 DataFrame）
# ============================================================

def compute_stock_hist_factors(hist_df: pd.DataFrame) -> dict:
    """
    从单股历史日线数据（升序）计算技术因子。

    输入 columns: trade_date, open, high, low, close, pct_chg, vol, amount
    返回 dict:
        rsi_14            : float
        macd_hist         : float （当前柱状图值）
        macd_expanding    : bool  （柱状图是否在放大）
        ma5 / ma10 / ma20 : float
        ma_bullish        : bool  （均线多头排列: close>=MA5>=MA10>=MA20）
        consecutive_up    : int   （连涨天数）
        pct_5d            : float （近 5 日累计涨幅 %）
        vol_trend         : float （今日成交量 / 5日均量）
    """
    factors = _default_hist_factors()

    if hist_df is None or len(hist_df) < 15:
        return factors

    close = hist_df['close'].astype(float)
    pct_chg = hist_df['pct_chg'].astype(float)
    vol = hist_df['vol'].astype(float)

    # RSI
    rsi = calc_rsi(close, 14)
    if not rsi.empty and not pd.isna(rsi.iloc[-1]):
        factors['rsi_14'] = float(rsi.iloc[-1])

    # MACD
    _, _, macd_hist = calc_macd(close)
    if len(macd_hist) >= 2:
        h_now = macd_hist.iloc[-1]
        h_prev = macd_hist.iloc[-2]
        if not pd.isna(h_now):
            factors['macd_hist'] = float(h_now)
            factors['macd_expanding'] = (
                not pd.isna(h_prev) and
                ((h_now > 0 and h_now > h_prev) or (h_now < 0 and h_now > h_prev))
            )

    # 均线
    ma_dict = calc_ma(close, [5, 10, 20])
    last_close = float(close.iloc[-1])
    for key in ['ma5', 'ma10', 'ma20']:
        val = ma_dict[key].iloc[-1]
        factors[key] = float(val) if not pd.isna(val) else last_close

    factors['ma_bullish'] = (
        last_close >= factors['ma5'] >= factors['ma10'] >= factors['ma20']
    )

    # 连涨天数
    factors['consecutive_up'] = calc_consecutive_up(pct_chg)

    # 近 5 日累计涨幅
    recent = pct_chg.dropna()
    factors['pct_5d'] = float(recent.tail(5).sum()) if len(recent) >= 5 else float(recent.sum())

    # 量能趋势
    if len(vol) >= 5:
        vol_ma5 = float(vol.tail(5).mean())
        factors['vol_trend'] = float(vol.iloc[-1]) / vol_ma5 if vol_ma5 > 0 else 1.0
    else:
        factors['vol_trend'] = 1.0

    return factors


def _default_hist_factors() -> dict:
    return {
        'rsi_14': 50.0,
        'macd_hist': 0.0,
        'macd_expanding': False,
        'ma5': 0.0, 'ma10': 0.0, 'ma20': 0.0,
        'ma_bullish': False,
        'consecutive_up': 0,
        'pct_5d': 0.0,
        'vol_trend': 1.0,
    }


# ============================================================
#  单股资金流向因子提取
# ============================================================

def compute_stock_mf_factors(mf_df: pd.DataFrame, ts_code: str) -> dict:
    """
    从资金流向表中提取该股票的因子。

    输入: 多日 moneyflow DataFrame（含 ts_code 列），ts_code
    返回 dict:
        net_mf_today         : float  今日主力净流入（万元，大单+特大单）
        big_net_mf_pct       : float  今日主力净流入占成交额比例（%）
        net_mf_5d            : float  近 5 日累计主力净流入
        consecutive_inflow   : int    连续主力净流入天数
    """
    default = {
        'net_mf_today': 0.0,
        'big_net_mf_pct': 0.0,
        'net_mf_5d': 0.0,
        'consecutive_inflow': 0,
    }

    if mf_df is None or mf_df.empty:
        return default

    stock_mf = mf_df[mf_df['ts_code'] == ts_code].sort_values('trade_date')
    if stock_mf.empty:
        return default

    # 辅助：计算一行的主力净流入（大单+特大单 买入-卖出）
    def _row_net_big(row):
        buy = _safe(row, 'buy_lg_amount') + _safe(row, 'buy_elg_amount')
        sell = _safe(row, 'sell_lg_amount') + _safe(row, 'sell_elg_amount')
        return buy - sell

    def _row_total_amount(row):
        """双边总成交额（近似）"""
        total = 0.0
        for side in ['buy', 'sell']:
            for size in ['sm', 'md', 'lg', 'elg']:
                total += _safe(row, f'{side}_{size}_amount')
        return total

    # 今日主力净流入
    latest = stock_mf.iloc[-1]
    net_today = _row_net_big(latest)
    total_amt = _row_total_amount(latest)
    default['net_mf_today'] = net_today
    default['big_net_mf_pct'] = (net_today / total_amt * 100) if total_amt > 0 else 0.0

    # 近 N 日累计
    cum = 0.0
    for _, row in stock_mf.iterrows():
        cum += _row_net_big(row)
    default['net_mf_5d'] = cum

    # 连续净流入天数（从最新一天往回数）
    consec = 0
    for _, row in stock_mf.iloc[::-1].iterrows():
        if _row_net_big(row) > 0:
            consec += 1
        else:
            break
    default['consecutive_inflow'] = consec

    return default


def _safe(row, col, default=0.0) -> float:
    """安全取值，None / NaN 返回 default。"""
    val = row.get(col)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# ============================================================
#  DataFrame 级别归一化工具
# ============================================================

def _normalize(s: pd.Series) -> pd.Series:
    """Min-Max 归一化到 [0, 1]，全相同返回 0.5。"""
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)


def _score_rsi_vec(rsi: pd.Series) -> pd.Series:
    """
    RSI 向量化评分。
    最佳区间 50–70（短线关注），>80 过热，<40 弱势。
    """
    score = pd.Series(0.5, index=rsi.index, dtype=float)

    score[(rsi >= 55) & (rsi <= 65)] = 1.0
    score[(rsi >= 50) & (rsi < 55)] = 0.85
    score[(rsi > 65) & (rsi <= 70)] = 0.85
    score[(rsi >= 40) & (rsi < 50)] = 0.55
    score[(rsi > 70) & (rsi <= 80)] = 0.45
    score[rsi > 80] = 0.15
    score[rsi < 40] = 0.25
    return score


# ============================================================
#  增强版多因子评分（6 因子）
# ============================================================

def compute_enhanced_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    对已附加好历史因子 + 资金因子的 DataFrame 计算综合评分。

    预期额外列（由 short_strategy 写入）:
        rsi_14, macd_hist, macd_expanding, ma_bullish,
        consecutive_up, pct_5d, vol_trend,
        net_mf_today, big_net_mf_pct, net_mf_5d, consecutive_inflow
    基础列（来自 merged_daily）:
        pct_chg, turnover_rate, volume_ratio, circ_mv, pe
    """
    out = df.copy()

    # ── Factor 1: 动能 (WEIGHT_MOMENTUM) ─────────────────────
    pct = pd.to_numeric(out['pct_chg'], errors='coerce').fillna(0).clip(lower=0)
    pct5 = pd.to_numeric(out['pct_5d'], errors='coerce').fillna(0).clip(lower=-5, upper=30)
    consec = pd.to_numeric(out['consecutive_up'], errors='coerce').fillna(0).clip(upper=5)

    out['score_momentum'] = (
        _normalize(np.log1p(pct))  * 0.50 +
        _normalize(pct5)           * 0.30 +
        _normalize(consec)         * 0.20
    )

    # ── Factor 2: 量价 (WEIGHT_VOLUME) ───────────────────────
    tr = pd.to_numeric(out['turnover_rate'], errors='coerce').fillna(0).clip(upper=30)
    vr = pd.to_numeric(out['volume_ratio'], errors='coerce').fillna(1).clip(lower=0, upper=6)
    vt = pd.to_numeric(out['vol_trend'], errors='coerce').fillna(1).clip(lower=0.2, upper=5)

    out['score_volume'] = (
        _normalize(tr) * 0.40 +
        _normalize(vr) * 0.30 +
        _normalize(vt) * 0.30
    )

    # ── Factor 3: 技术 (WEIGHT_TECHNICAL) ────────────────────
    rsi = pd.to_numeric(out['rsi_14'], errors='coerce').fillna(50)
    s_rsi = _score_rsi_vec(rsi)

    macd_h = pd.to_numeric(out['macd_hist'], errors='coerce').fillna(0)
    s_macd = _normalize(macd_h)  # 正值越大越好

    ma_bull = out['ma_bullish'].astype(float)  # 1.0 if True

    macd_exp = out['macd_expanding'].astype(float)  # MACD 柱状图放大

    out['score_technical'] = (
        s_rsi      * 0.30 +
        s_macd     * 0.25 +
        macd_exp   * 0.20 +
        ma_bull    * 0.25
    )

    # ── Factor 4: 资金 (WEIGHT_MONEYFLOW) ────────────────────
    mf_today = pd.to_numeric(out['net_mf_today'], errors='coerce').fillna(0)
    mf_5d = pd.to_numeric(out['net_mf_5d'], errors='coerce').fillna(0)
    mf_pct = pd.to_numeric(out['big_net_mf_pct'], errors='coerce').fillna(0)
    mf_consec = pd.to_numeric(out['consecutive_inflow'], errors='coerce').fillna(0).clip(upper=5)

    out['score_moneyflow'] = (
        _normalize(mf_today)  * 0.30 +
        _normalize(mf_5d)     * 0.25 +
        _normalize(mf_pct)    * 0.25 +
        _normalize(mf_consec) * 0.20
    )

    # ── Factor 5: 市值 (WEIGHT_MV) ──────────────────────────
    circ_num = pd.to_numeric(out['circ_mv'], errors='coerce')
    circ = circ_num.fillna(circ_num.median())
    log_circ = np.log(circ.clip(lower=1))
    optimal_log = np.log(100_0000)   # 100 亿（万元单位）
    distance = (log_circ - optimal_log).abs()
    out['score_mv'] = 1.0 - _normalize(distance)

    # ── Factor 6: 估值 (WEIGHT_PE) ──────────────────────────
    pe_num = pd.to_numeric(out['pe'], errors='coerce')
    pe_filled = pe_num.where(pe_num > 0, other=999.0).fillna(999.0).clip(upper=200)
    out['score_pe'] = 1.0 - _normalize(pe_filled)

    # ── Factor 7: 新闻情感 (WEIGHT_NEWS) ────────────────────
    # news_sentiment 已由 short_strategy 写入（0.0–1.0，0.5 为中性）
    # 若列不存在（旧调用兼容），默认 0.5
    if 'news_sentiment' in out.columns:
        ns = pd.to_numeric(out['news_sentiment'], errors='coerce').fillna(0.5)
        ns = ns.clip(lower=0.0, upper=1.0)
    else:
        ns = pd.Series(0.5, index=out.index)
    out['score_news'] = ns

    # ── 综合评分（7 因子） ────────────────────────────────────
    out['score'] = (
        out['score_momentum']  * WEIGHT_MOMENTUM  +
        out['score_volume']    * WEIGHT_VOLUME     +
        out['score_technical'] * WEIGHT_TECHNICAL  +
        out['score_moneyflow'] * WEIGHT_MONEYFLOW  +
        out['score_mv']        * WEIGHT_MV         +
        out['score_pe']        * WEIGHT_PE         +
        out['score_news']      * WEIGHT_NEWS
    )

    return out
