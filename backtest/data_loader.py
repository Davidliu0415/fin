# backtest/data_loader.py — 回测数据获取模块（独立于主系统）
"""
职责:
  1. 通过 TuShare API 获取回测所需的历史行情 + 基本面数据
  2. 获取交易日历（自动识别交易日）
  3. 获取资金流向数据
  4. 提供股票名称映射
  5. 数据缓存，避免重复 API 调用
"""

from __future__ import annotations
import time
import logging
import tushare as ts
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm

from backtest.config_backtest import (
    TUSHARE_TOKEN,
    API_CALL_INTERVAL,
    HIST_WARMUP_DAYS,
    TUSHARE_MAX_RETRIES,
    TUSHARE_RETRY_BACKOFF,
)

logger = logging.getLogger("backtest.data_loader")

# ── TuShare 初始化 ─────────────────────────────────────────
_pro = ts.pro_api(TUSHARE_TOKEN)
_cache: dict = {}


def _rate_limit():
    time.sleep(API_CALL_INTERVAL)


def _call_tushare(api_name: str, **kwargs):
    """Call a Tushare API with retries for transient network failures."""
    last_error = None
    for attempt in range(1, TUSHARE_MAX_RETRIES + 1):
        _rate_limit()
        try:
            return getattr(_pro, api_name)(**kwargs)
        except Exception as e:
            last_error = e
            if attempt >= TUSHARE_MAX_RETRIES:
                break
            wait = TUSHARE_RETRY_BACKOFF * attempt
            logger.warning(
                "Tushare %s 调用失败 (%s/%s): %s，%.1fs 后重试",
                api_name, attempt, TUSHARE_MAX_RETRIES, e, wait,
            )
            time.sleep(wait)
    raise last_error


# ============================================================
# 交易日历
# ============================================================

def get_trade_dates(start_date: str, end_date: str) -> list[str]:
    """
    获取 [start_date, end_date] 区间内的所有交易日（升序）。
    返回 YYYYMMDD 格式列表。
    """
    key = f"trade_dates_{start_date}_{end_date}"
    if key in _cache:
        return _cache[key]

    cal = _call_tushare(
        'trade_cal',
        exchange='SSE', is_open='1',
        start_date=start_date, end_date=end_date,
        fields='cal_date'
    )
    dates = sorted(cal['cal_date'].tolist())
    _cache[key] = dates
    logger.info(f"交易日历: {start_date}~{end_date}, 共 {len(dates)} 个交易日")
    return dates


def get_warmup_start_date(start_date: str) -> str:
    """
    计算技术指标预热期的起始日期。
    回测 start_date 之前需要 HIST_WARMUP_DAYS 个交易日的数据。
    """
    dt = datetime.strptime(start_date, '%Y%m%d')
    # 多取一些自然日以覆盖交易日需求
    warmup_start = (dt - timedelta(days=HIST_WARMUP_DAYS * 2)).strftime('%Y%m%d')

    all_dates = get_trade_dates(warmup_start, start_date)
    if len(all_dates) > HIST_WARMUP_DAYS:
        return all_dates[-(HIST_WARMUP_DAYS + 1)]
    return all_dates[0] if all_dates else warmup_start


# ============================================================
# 行情数据
# ============================================================

def get_daily(trade_date: str) -> pd.DataFrame:
    """获取某日全市场行情。"""
    key = f"daily_{trade_date}"
    if key not in _cache:
        try:
            df = _call_tushare('daily', trade_date=trade_date)
            _cache[key] = df if df is not None else pd.DataFrame()
        except Exception as e:
            logger.warning(f"获取行情失败 {trade_date}: {e}")
            _cache[key] = pd.DataFrame()
    return _cache[key].copy()


def get_daily_basic(trade_date: str) -> pd.DataFrame:
    """获取某日全市场基本面指标。"""
    key = f"basic_{trade_date}"
    if key not in _cache:
        try:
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
            _cache[key] = df if df is not None else pd.DataFrame()
        except Exception as e:
            logger.warning(f"获取基本面失败 {trade_date}: {e}")
            _cache[key] = pd.DataFrame()
    return _cache[key].copy()


def get_merged_daily(trade_date: str) -> pd.DataFrame:
    """合并当日行情 + 基本面。"""
    key = f"merged_{trade_date}"
    if key not in _cache:
        df_d = get_daily(trade_date)
        df_b = get_daily_basic(trade_date)
        if df_d.empty or df_b.empty:
            _cache[key] = df_d if not df_d.empty else pd.DataFrame()
        else:
            _cache[key] = pd.merge(df_d, df_b, on=["ts_code", "trade_date"])
    return _cache[key].copy()


def get_moneyflow(trade_date: str) -> pd.DataFrame:
    """获取某日全市场资金流向。"""
    key = f"mf_{trade_date}"
    if key not in _cache:
        try:
            df = _call_tushare('moneyflow', trade_date=trade_date)
            _cache[key] = df if df is not None else pd.DataFrame()
        except Exception as e:
            logger.warning(f"获取资金流向失败 {trade_date}: {e}")
            _cache[key] = pd.DataFrame()
    return _cache[key].copy()


# ============================================================
# 批量数据获取
# ============================================================

def bulk_load_daily(trade_dates: list[str]) -> dict[str, pd.DataFrame]:
    """
    批量预加载多日行情（合并后的数据），返回 {date: df} 字典。
    自带 tqdm 进度条和 ETA 显示。
    """
    result = {}
    pbar = tqdm(
        trade_dates,
        desc="  行情数据加载",
        unit="天",
        bar_format="{l_bar}{bar:30}{r_bar}",
        ncols=80,
    )
    for date in pbar:
        df = get_merged_daily(date)
        result[date] = df
        pbar.set_postfix_str(date, refresh=False)
    return result


def bulk_load_moneyflow(trade_dates: list[str]) -> dict[str, pd.DataFrame]:
    """批量预加载多日资金流向，返回 {date: df} 字典。"""
    result = {}
    pbar = tqdm(
        trade_dates,
        desc="  资金流向加载",
        unit="天",
        bar_format="{l_bar}{bar:30}{r_bar}",
        ncols=80,
    )
    for date in pbar:
        df = get_moneyflow(date)
        result[date] = df
        pbar.set_postfix_str(date, refresh=False)
    return result


def get_stock_history(ts_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """获取单只股票在区间内的历史日线（升序）。"""
    key = f"hist_{ts_code}_{start_date}_{end_date}"
    if key not in _cache:
        try:
            df = _call_tushare('daily', ts_code=ts_code, start_date=start_date, end_date=end_date)
            if df is not None and not df.empty:
                df = df.sort_values('trade_date').reset_index(drop=True)
            _cache[key] = df if df is not None else pd.DataFrame()
        except Exception as e:
            logger.warning(f"获取 {ts_code} 历史行情失败: {e}")
            _cache[key] = pd.DataFrame()
    return _cache[key].copy()


# ============================================================
# 股票名称
# ============================================================

def get_stock_names() -> dict[str, str]:
    """返回 {ts_code: name} 全市场映射。"""
    key = "stock_names"
    if key in _cache:
        return _cache[key]
    try:
        df = _call_tushare('stock_basic', exchange='', list_status='L', fields='ts_code,name')
        mapping = dict(zip(df['ts_code'], df['name']))
    except Exception as e:
        logger.warning(f"获取股票名称失败: {e}")
        mapping = {}
    _cache[key] = mapping
    return mapping


# ============================================================
# 缓存管理
# ============================================================

def clear_cache():
    """清空缓存（回测完毕后释放内存）。"""
    global _cache
    _cache.clear()
    logger.info("数据缓存已清空")
