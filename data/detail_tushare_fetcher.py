"""Best-effort Tushare enrichment for the individual stock detail page.

The account's actual Tushare permission set is discovered by making a bounded,
cached request per source. Optional source failures are kept as source status
metadata; they never turn valid daily bars into an empty trading plan.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import pandas as pd
import tushare as ts

from config import API_CALL_INTERVAL, TUSHARE_DETAIL_REQUEST_TIMEOUT, TUSHARE_TOKEN


DETAIL_CACHE_TTL_SECONDS = 600
_DETAIL_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_DETAIL_PRO = ts.pro_api(TUSHARE_TOKEN, timeout=TUSHARE_DETAIL_REQUEST_TIMEOUT)


SOURCE_LABELS = {
    "daily": "日线行情",
    "daily_basic": "每日估值与换手",
    "adj_factor": "复权因子",
    "moneyflow": "个股资金流",
    "stk_limit": "涨跌停价格",
    "limit_list_d": "涨跌停表现",
    "top_list": "龙虎榜",
    "top_inst": "龙虎榜机构席位",
    "margin_detail": "融资融券",
    "hk_hold": "北向持股",
    "hsgt_top": "沪深港通成交",
    "cyq_perf": "筹码分布",
    "block_trade": "大宗交易",
}


def get_stock_detail_enrichment(
    ts_code: str,
    trade_date: str,
    start_date: str,
    call_api: Callable[..., pd.DataFrame] | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch detail-only Tushare sources and return compact quantitative facts."""
    code = str(ts_code).upper().strip()
    key = (code, str(trade_date), str(start_date))
    now = time.monotonic()
    cached = _DETAIL_CACHE.get(key)
    if cached and not force_refresh and now - cached["created_at"] < DETAIL_CACHE_TTL_SECONDS:
        return cached["value"]

    query = call_api or _call_detail_tushare
    statuses: list[dict[str, Any]] = [
        {
            "source": "daily",
            "label": SOURCE_LABELS["daily"],
            "state": "available",
            "rows": 60,
            "message": "K-line data has been loaded by the chart service.",
        }
    ]
    frames: dict[str, pd.DataFrame] = {}
    network_failures = 0

    def fetch(source: str, loader: Callable[[], pd.DataFrame], filter_code: bool = False) -> None:
        nonlocal network_failures
        if network_failures >= 2:
            statuses.append({
                "source": source,
                "label": SOURCE_LABELS.get(source, source),
                "state": "network_error",
                "rows": 0,
                "message": "Skipped after repeated Tushare network failures. Check proxy or VPN.",
            })
            frames[source] = pd.DataFrame()
            return
        try:
            frame = loader()
            if frame is None:
                frame = pd.DataFrame()
            if filter_code and not frame.empty and "ts_code" in frame.columns:
                frame = frame[frame["ts_code"].astype(str).str.upper() == code].copy()
            frames[source] = frame
            statuses.append(_source_status(source, frame))
        except Exception as e:
            frames[source] = pd.DataFrame()
            status = _source_status(source, pd.DataFrame(), error=e)
            statuses.append(status)
            if status["state"] == "network_error":
                network_failures += 1

    # Per-stock time series sources.
    fetch("daily_basic", lambda: query("daily_basic", ts_code=code, start_date=start_date, end_date=trade_date))
    fetch("adj_factor", lambda: query("adj_factor", ts_code=code, start_date=start_date, end_date=trade_date))
    fetch("moneyflow", lambda: query("moneyflow", ts_code=code, start_date=start_date, end_date=trade_date))
    fetch("margin_detail", lambda: query("margin_detail", ts_code=code, start_date=start_date, end_date=trade_date))
    fetch("hk_hold", lambda: query("hk_hold", ts_code=code, start_date=start_date, end_date=trade_date))
    fetch("block_trade", lambda: query("block_trade", ts_code=code, start_date=start_date, end_date=trade_date))

    # Recommendation-day market-wide sources are filtered locally to the stock.
    fetch("stk_limit", lambda: query("stk_limit", trade_date=trade_date), filter_code=True)
    fetch("limit_list_d", lambda: query("limit_list_d", trade_date=trade_date), filter_code=True)
    fetch("top_list", lambda: query("top_list", trade_date=trade_date), filter_code=True)
    fetch("top_inst", lambda: query("top_inst", trade_date=trade_date), filter_code=True)
    fetch("hsgt_top", lambda: _load_hsgt_top(query, trade_date), filter_code=True)
    fetch("cyq_perf", lambda: query("cyq_perf", ts_code=code, trade_date=trade_date))

    value = {
        "ts_code": code,
        "trade_date": trade_date,
        "source_status": statuses,
        "data_coverage": _coverage(statuses),
        "factors": _summarize_frames(frames),
    }
    _DETAIL_CACHE[key] = {"created_at": now, "value": value}
    _clear_expired(now)
    return value


def clear_detail_enrichment_cache() -> None:
    _DETAIL_CACHE.clear()


def _call_detail_tushare(api_name: str, **kwargs) -> pd.DataFrame:
    """Call an optional detail source once with a short client timeout."""
    time.sleep(API_CALL_INTERVAL)
    return getattr(_DETAIL_PRO, api_name)(**kwargs)


def _load_hsgt_top(query: Callable[..., pd.DataFrame], trade_date: str) -> pd.DataFrame:
    """Support both current and older Tushare northbound ranking endpoints."""
    try:
        return query("hsgt_top", trade_date=trade_date)
    except Exception as e:
        if "正确的接口名" not in str(e):
            raise
        return query("hsgt_top10", trade_date=trade_date)


def _source_status(source: str, frame: pd.DataFrame, error: Exception | None = None) -> dict[str, Any]:
    if error is None and frame is not None and not frame.empty:
        state, message = "available", "数据已加载"
    elif error is None:
        state, message = "no_data", "接口可用，但该股票或日期暂无数据"
    else:
        state, message = _classify_error(error)
    return {
        "source": source,
        "label": SOURCE_LABELS.get(source, source),
        "state": state,
        "rows": int(len(frame)) if frame is not None else 0,
        "message": message,
    }


def _classify_error(error: Exception) -> tuple[str, str]:
    raw = str(error).strip()
    lowered = raw.lower()
    if any(token in raw for token in ("权限", "积分", "没有访问", "无权限")) or "permission" in lowered:
        state = "no_permission"
    elif any(token in lowered for token in ("timeout", "timed out", "connection", "proxy", "network")):
        state = "network_error"
    else:
        state = "error"
    return state, raw[:220] or "接口调用失败"


def _coverage(statuses: list[dict[str, Any]]) -> dict[str, Any]:
    available = sum(item["state"] == "available" for item in statuses)
    total = len(statuses)
    unavailable = [item["source"] for item in statuses if item["state"] != "available"]
    return {
        "available": available,
        "total": total,
        "ratio": round(available / total, 2) if total else 0.0,
        "unavailable_sources": unavailable,
    }


def _summarize_frames(frames: dict[str, pd.DataFrame]) -> dict[str, float | str | bool | None]:
    factors: dict[str, float | str | bool | None] = {}
    basic = _latest(frames.get("daily_basic"))
    for column in ("turnover_rate", "volume_ratio", "pe_ttm", "pb", "total_mv", "circ_mv"):
        factors[column] = _value(basic, column)

    adj = frames.get("adj_factor", pd.DataFrame())
    if not adj.empty and "adj_factor" in adj.columns:
        values = pd.to_numeric(adj["adj_factor"], errors="coerce").dropna()
        factors["adj_factor_change"] = _ratio(values.iloc[-1], values.iloc[0]) if len(values) >= 2 else 1.0

    moneyflow = frames.get("moneyflow", pd.DataFrame())
    if not moneyflow.empty:
        ordered = _ordered(moneyflow)
        net = _series(ordered, "net_mf_amount")
        factors["moneyflow_5d"] = _sum_tail(net, 5)
        factors["moneyflow_20d"] = _sum_tail(net, 20)
        factors["moneyflow_positive_days"] = int((net.tail(20) > 0).sum()) if not net.empty else None

    limits = _latest(frames.get("stk_limit"))
    factors["up_limit"] = _value(limits, "up_limit")
    factors["down_limit"] = _value(limits, "down_limit")

    limit_list = _latest(frames.get("limit_list_d"))
    factors["limit_type"] = _text(limit_list, "limit") or _text(limit_list, "limit_type")
    factors["limit_open_times"] = _value(limit_list, "open_times")
    factors["limit_seal_amount"] = _value(limit_list, "fd_amount")

    top_list = _latest(frames.get("top_list"))
    factors["lhb_net_amount"] = _value(top_list, "net_amount")
    factors["on_top_list"] = not frames.get("top_list", pd.DataFrame()).empty

    top_inst = frames.get("top_inst", pd.DataFrame())
    if not top_inst.empty:
        buy = _sum(_series(top_inst, "buy"))
        sell = _sum(_series(top_inst, "sell"))
        factors["institution_net_amount"] = _finite(buy - sell)

    margin = frames.get("margin_detail", pd.DataFrame())
    if not margin.empty:
        ordered = _ordered(margin)
        rzmre = _series(ordered, "rzmre")
        rzche = _series(ordered, "rzche")
        factors["margin_financing_flow_5d"] = _finite(_sum_tail(rzmre - rzche, 5))
        factors["margin_balance"] = _value(_latest(ordered), "rzye")

    hk_hold = frames.get("hk_hold", pd.DataFrame())
    if not hk_hold.empty:
        ordered = _ordered(hk_hold)
        holding = _series(ordered, "vol")
        factors["northbound_holding_change_5d"] = _finite(_tail_change(holding, 5))
        factors["northbound_holding"] = _value(_latest(ordered), "vol")

    hsgt = _latest(frames.get("hsgt_top"))
    factors["northbound_net_amount"] = _value(hsgt, "net_amount")

    cyq = _latest(frames.get("cyq_perf"))
    for column in ("winner_rate", "cost_5pct", "cost_15pct", "cost_50pct", "cost_85pct", "cost_95pct"):
        factors[f"chip_{column}"] = _value(cyq, column)

    block = frames.get("block_trade", pd.DataFrame())
    if not block.empty:
        factors["block_trade_amount"] = _sum(_series(block, "amount"))
        factors["block_trade_count"] = int(len(block))

    return {key: value for key, value in factors.items() if value is not None}


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    if "trade_date" not in frame.columns:
        return frame.copy()
    return frame.sort_values("trade_date")


def _latest(frame: pd.DataFrame | None) -> pd.Series:
    if frame is None or frame.empty:
        return pd.Series(dtype=object)
    return _ordered(frame).iloc[-1]


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").dropna()


def _value(row: pd.Series, column: str) -> float | None:
    if row.empty or column not in row:
        return None
    return _finite(row.get(column))


def _text(row: pd.Series, column: str) -> str | None:
    if row.empty or column not in row or pd.isna(row.get(column)):
        return None
    return str(row.get(column))


def _sum(series: pd.Series) -> float:
    return float(series.sum()) if not series.empty else 0.0


def _sum_tail(series: pd.Series, count: int) -> float | None:
    return _finite(series.tail(count).sum()) if not series.empty else None


def _tail_change(series: pd.Series, days: int) -> float | None:
    if len(series) < 2:
        return None
    start = series.iloc[max(0, len(series) - days)]
    return _finite(series.iloc[-1] - start)


def _ratio(last: Any, first: Any) -> float | None:
    first_number = _finite(first)
    last_number = _finite(last)
    if first_number in (None, 0) or last_number is None:
        return None
    return _finite(last_number / first_number)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
        return round(number, 6) if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _clear_expired(now: float) -> None:
    for key, cached in list(_DETAIL_CACHE.items()):
        if now - cached["created_at"] >= DETAIL_CACHE_TTL_SECONDS:
            _DETAIL_CACHE.pop(key, None)
