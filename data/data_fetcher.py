# data/data_fetcher.py — Tushare 数据获取层（带缓存 + 频率控制）
# 2000 积分可用接口：daily / daily_basic / moneyflow / limit_list_d / top_list

from __future__ import annotations
import time
import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
from config import (
    TUSHARE_TOKEN,
    API_CALL_INTERVAL,
    TUSHARE_MAX_RETRIES,
    TUSHARE_RETRY_BACKOFF,
    TUSHARE_REQUEST_TIMEOUT,
)

# ---------- 初始化 ----------
pro = ts.pro_api(TUSHARE_TOKEN, timeout=TUSHARE_REQUEST_TIMEOUT)
_cache: dict = {}


def _rate_limit():
    """简单频率控制，避免触发 Tushare 频率墙。"""
    time.sleep(API_CALL_INTERVAL)


def _call_tushare(api_name: str, **kwargs):
    """Call a Tushare API with small retries for transient connection resets."""
    last_error = None
    for attempt in range(1, TUSHARE_MAX_RETRIES + 1):
        _rate_limit()
        try:
            return getattr(pro, api_name)(**kwargs)
        except Exception as e:
            last_error = e
            if attempt >= TUSHARE_MAX_RETRIES:
                break
            wait = TUSHARE_RETRY_BACKOFF * attempt
            print(
                f"  [警告] Tushare {api_name} 调用失败 "
                f"({attempt}/{TUSHARE_MAX_RETRIES}): {e}，{wait:.1f}s 后重试"
            )
            time.sleep(wait)
    raise last_error


# ============================================================
# 交易日历
# ============================================================

def get_last_trade_date() -> str:
    """获取最近一个已收盘交易日（YYYYMMDD）。"""
    cache_key = "last_trade_date"
    if cache_key in _cache:
        return _cache[cache_key]

    today = datetime.now()
    today_str = today.strftime('%Y%m%d')
    start_str = (today - timedelta(days=60)).strftime('%Y%m%d')

    trade_cal = _call_tushare(
        'trade_cal',
        exchange='SSE', is_open='1',
        start_date=start_str, end_date=today_str,
        fields='cal_date'
    )
    last_date = trade_cal['cal_date'].max()
    _cache[cache_key] = last_date
    return last_date


def get_prev_trade_dates(end_date: str, n: int = 60) -> list:
    """获取 end_date 往前 n 个交易日列表（升序）。"""
    cache_key = f"trade_dates_{end_date}_{n}"
    if cache_key in _cache:
        return _cache[cache_key]

    end_dt = datetime.strptime(end_date, '%Y%m%d')
    start_str = (end_dt - timedelta(days=n * 2)).strftime('%Y%m%d')

    trade_cal = _call_tushare(
        'trade_cal',
        exchange='SSE', is_open='1',
        start_date=start_str, end_date=end_date,
        fields='cal_date'
    )
    dates = sorted(trade_cal['cal_date'].tolist())
    result = dates[-n:] if len(dates) >= n else dates
    _cache[cache_key] = result
    return result


# ============================================================
# 当日行情 + 基本面
# ============================================================

def get_daily_data(trade_date: str) -> pd.DataFrame:
    """当日全市场行情（OHLCV、涨跌幅）。"""
    cache_key = f"daily_{trade_date}"
    if cache_key not in _cache:
        df = _call_tushare('daily', trade_date=trade_date)
        _cache[cache_key] = df
    return _cache[cache_key].copy()


def get_daily_basic(trade_date: str) -> pd.DataFrame:
    """当日全市场基本面指标。"""
    cache_key = f"basic_{trade_date}"
    if cache_key not in _cache:
        df = _call_tushare(
            'daily_basic',
            trade_date=trade_date,
            fields=(
                "ts_code,trade_date,"
                "turnover_rate,turnover_rate_f,volume_ratio,"
                "pe,pe_ttm,pb,"
                "total_mv,circ_mv"
            )
        )
        _cache[cache_key] = df
    return _cache[cache_key].copy()


def get_merged_daily(trade_date: str) -> pd.DataFrame:
    """合并当日行情与基本面。"""
    cache_key = f"merged_{trade_date}"
    if cache_key not in _cache:
        df_daily = get_daily_data(trade_date)
        df_basic = get_daily_basic(trade_date)
        df = pd.merge(df_daily, df_basic, on=["ts_code", "trade_date"])
        _cache[cache_key] = df
    return _cache[cache_key].copy()


# ============================================================
# 批量历史日线（按日期批量拉取，高效利用 API 配额）
# ============================================================

def get_multi_day_daily(trade_dates: list) -> pd.DataFrame:
    """
    批量获取多日全市场行情数据。
    每日一次 API 调用，然后 concat 合并。

    返回 DataFrame 列: ts_code, trade_date, open, high, low, close,
                        pre_close, change, pct_chg, vol, amount
    """
    cache_key = f"multi_daily_{trade_dates[0]}_{trade_dates[-1]}_{len(trade_dates)}"
    if cache_key in _cache:
        return _cache[cache_key].copy()

    frames = []
    total = len(trade_dates)
    for i, date in enumerate(trade_dates):
        try:
            df = get_daily_data(date)       # 内部已有缓存 + rate_limit
            if df is not None and not df.empty:
                frames.append(df)
        except Exception as e:
            print(f"\n  [警告] 历史行情获取失败({date}): {e}，已跳过")
        if (i + 1) % 10 == 0:
            print(f"  历史行情: {i+1}/{total}", end='\r')

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    _cache[cache_key] = result
    print(f"  历史行情: {total}/{total} 完成，共 {len(result)} 条记录")
    return result.copy()


# ============================================================
# 资金流向（moneyflow，2000 积分可用）
# ============================================================

def get_moneyflow(trade_date: str) -> pd.DataFrame:
    """
    获取当日全市场资金流向。
    字段: ts_code, trade_date,
          buy_sm/md/lg/elg_amount, sell_sm/md/lg/elg_amount,
          net_mf_vol, net_mf_amount  (万元)
    """
    cache_key = f"moneyflow_{trade_date}"
    if cache_key not in _cache:
        try:
            df = _call_tushare('moneyflow', trade_date=trade_date)
            _cache[cache_key] = df if df is not None else pd.DataFrame()
        except Exception as e:
            print(f"  [警告] 资金流向获取失败({trade_date}): {e}")
            _cache[cache_key] = pd.DataFrame()
    return _cache[cache_key].copy()


def get_multi_day_moneyflow(trade_dates: list) -> pd.DataFrame:
    """
    批量获取多日全市场资金流向。
    若某日数据不可用则跳过。
    """
    cache_key = f"multi_mf_{trade_dates[0]}_{trade_dates[-1]}_{len(trade_dates)}"
    if cache_key in _cache:
        return _cache[cache_key].copy()

    frames = []
    total = len(trade_dates)
    for i, date in enumerate(trade_dates):
        df = get_moneyflow(date)
        if not df.empty:
            frames.append(df)
        print(f"  资金流向: {i+1}/{total}", end='\r')

    if not frames:
        print(f"\n  [警告] 未获取到任何资金流向数据，该因子将使用中性分")
        result = pd.DataFrame()
    else:
        result = pd.concat(frames, ignore_index=True)
        print(f"  资金流向: {total}/{total} 完成，共 {len(result)} 条记录")

    _cache[cache_key] = result
    return result.copy()


# ============================================================
# 龙虎榜（top_list，300 积分可用）
# ============================================================

def get_top_list(trade_date: str) -> pd.DataFrame:
    """
    获取当日龙虎榜明细。
    字段: ts_code, trade_date, name, close, pct_change,
          turnover_rate, amount, l_sell, l_buy, net_amount, ...
    """
    cache_key = f"top_list_{trade_date}"
    if cache_key not in _cache:
        try:
            df = _call_tushare('top_list', trade_date=trade_date)
            _cache[cache_key] = df if df is not None else pd.DataFrame()
        except Exception:
            _cache[cache_key] = pd.DataFrame()
    return _cache[cache_key].copy()


# ============================================================
# 股票基本信息（名称等）
# ============================================================

def get_stock_names() -> dict:
    """
    获取全市场股票代码 -> 名称映射字典。
    返回: {'000001.SZ': '平安银行', ...}
    """
    cache_key = "stock_names"
    if cache_key in _cache:
        return _cache[cache_key]
    try:
        df = _call_tushare(
            'stock_basic',
            exchange='',
            list_status='L',
            fields='ts_code,name'
        )
        mapping = dict(zip(df['ts_code'], df['name']))
    except Exception as e:
        print(f"  [警告] 获取股票名称失败: {e}")
        mapping = {}
    _cache[cache_key] = mapping
    return mapping


# ============================================================
# 单股历史（保留，技术指标计算时备用）
# ============================================================

def get_stock_history(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """获取单只股票历史日线（升序）。"""
    cache_key = f"hist_{ts_code}_{start_date}_{end_date}"
    if cache_key not in _cache:
        df = _call_tushare('daily', ts_code=ts_code, start_date=start_date, end_date=end_date)
        if df is not None and not df.empty:
            df = df.sort_values('trade_date').reset_index(drop=True)
        _cache[cache_key] = df
    return _cache[cache_key].copy()
