# strategy/quant_invest_picker.py — 纯量化三强优选与买入价建议
from __future__ import annotations

import math
from typing import Any

import pandas as pd


def generate_quant_investment_plan(
    selected: pd.DataFrame,
    capital: float = 30000.0,
    top_n: int = 3,
) -> dict:
    """
    从 run_strategy 返回的 10 只候选股中，纯基于量化字段选出 top_n 只。

    不调用 LLM。输出包含量化优选分、建议买入价区间、止损位、目标位、
    仓位建议和主要量化理由。
    """
    if selected is None or selected.empty:
        return {
            "items": [],
            "summary": "今日无量化候选股",
            "risk_tip": "无可评估标的",
            "error": "",
        }

    df = selected.copy()
    df["_quant_pick_score"] = df.apply(_calc_pick_score, axis=1)
    df = df.sort_values("_quant_pick_score", ascending=False).head(top_n).copy()

    weights = _position_weights(df["_quant_pick_score"].tolist())
    items = []
    for i, ((_, row), weight) in enumerate(zip(df.iterrows(), weights), 1):
        entry = _calc_entry_plan(row)
        amount = _round_lot_amount(capital * weight)
        items.append({
            "rank": i,
            "ts_code": row.get("ts_code", ""),
            "原排名": _safe_int(row.get("rank"), i),
            "量化优选分": round(float(row["_quant_pick_score"]), 4),
            "建议仓位": round(weight * 100, 1),
            "建议金额": amount,
            "建议买入价": entry["buy_range"],
            "参考价": entry["reference_price"],
            "止损位": entry["stop_loss"],
            "目标位": entry["target_price"],
            "买入条件": entry["condition"],
            "风险等级": entry["risk_level"],
            "核心理由": _build_reason(row),
        })

    return {
        "items": items,
        "summary": "纯量化优选，优先考虑综合评分、资金流、技术结构和可买入性",
        "risk_tip": "参考价基于当日收盘和均线支撑，次日高开过多不追",
        "error": "",
    }


def _calc_pick_score(row: pd.Series) -> float:
    base_score = _clip(_safe_float(row.get("score"), 0.5), 0.0, 1.0)

    score_ml = _safe_float(row.get("score_ml"), 0.5)
    ml_score = _clip(score_ml, 0.0, 1.0) if not math.isclose(score_ml, 0.5, abs_tol=1e-6) else 0.5

    fund_score = _clip(_safe_float(row.get("score_moneyflow"), 0.5), 0.0, 1.0)
    tech_score = _clip(_safe_float(row.get("score_technical"), 0.5), 0.0, 1.0)
    news_score = _clip(_safe_float(row.get("news_sentiment"), 0.5), 0.0, 1.0)
    entry_score = _entry_quality(row)
    risk_penalty = _risk_penalty(row)

    raw = (
        base_score * 0.45 +
        ml_score * 0.15 +
        fund_score * 0.15 +
        tech_score * 0.15 +
        entry_score * 0.07 +
        news_score * 0.03 -
        risk_penalty
    )
    return _clip(raw, 0.0, 1.0)


def _entry_quality(row: pd.Series) -> float:
    close = _safe_float(row.get("close"), 0.0)
    ma5 = _safe_float(row.get("ma5"), 0.0)
    rsi = _safe_float(row.get("rsi_14"), 50.0)
    pct_chg = _safe_float(row.get("pct_chg"), 0.0)

    score = 0.65
    if ma5 > 0 and close > 0:
        stretch = (close - ma5) / ma5
        if -0.01 <= stretch <= 0.04:
            score += 0.20
        elif 0.04 < stretch <= 0.08:
            score += 0.08
        elif stretch > 0.12:
            score -= 0.18
        elif stretch < -0.03:
            score -= 0.10

    if 55 <= rsi <= 68:
        score += 0.12
    elif 68 < rsi <= 75:
        score += 0.03
    elif rsi > 80:
        score -= 0.16

    if pct_chg >= 9.8:
        score -= 0.12
    elif 3.0 <= pct_chg <= 7.0:
        score += 0.06

    return _clip(score, 0.0, 1.0)


def _risk_penalty(row: pd.Series) -> float:
    penalty = 0.0
    close = _safe_float(row.get("close"), 0.0)
    ma5 = _safe_float(row.get("ma5"), 0.0)
    pct_chg = _safe_float(row.get("pct_chg"), 0.0)
    rsi = _safe_float(row.get("rsi_14"), 50.0)
    turnover = _safe_float(row.get("turnover_rate"), 0.0)
    net_mf = _safe_float(row.get("net_mf_today"), 0.0)
    news = _safe_float(row.get("news_sentiment"), 0.5)

    if pct_chg >= 9.8:
        penalty += 0.07
    if rsi >= 80:
        penalty += 0.07
    if ma5 > 0 and close > ma5 * 1.10:
        penalty += 0.05
    if turnover >= 25:
        penalty += 0.04
    if net_mf < 0:
        penalty += 0.06
    if news <= 0.35:
        penalty += 0.06
    return penalty


def _calc_entry_plan(row: pd.Series) -> dict:
    close = _safe_float(row.get("close"), 0.0)
    if close <= 0:
        return {
            "buy_range": "价格数据不足",
            "reference_price": "-",
            "stop_loss": "-",
            "target_price": "-",
            "condition": "等待价格数据确认",
            "risk_level": "高",
        }

    ma5 = _safe_float(row.get("ma5"), 0.0)
    ma10 = _safe_float(row.get("ma10"), 0.0)
    pct_chg = _safe_float(row.get("pct_chg"), 0.0)
    rsi = _safe_float(row.get("rsi_14"), 50.0)
    net_mf = _safe_float(row.get("net_mf_today"), 0.0)

    overheated = pct_chg >= 9.8 or rsi >= 80
    support_candidates = [
        p for p in (ma5, ma10)
        if p > 0 and close * 0.88 <= p <= close * 1.03
    ]
    support = max(support_candidates) if support_candidates else close * 0.97

    if overheated:
        low = max(close * 0.955, support * 0.995)
        high = min(close * 0.985, close)
        condition = "高位强势，等回踩承接后低吸，不追一字高开"
    elif net_mf > 0 and _bool(row.get("ma_bullish")):
        low = max(close * 0.975, support)
        high = close * 1.005
        condition = "回踩不破5日线或放量突破昨收附近可分批"
    else:
        low = max(close * 0.965, support * 0.99)
        high = close * 0.995
        condition = "等回踩到均线支撑区再考虑，量能不足则放弃"

    if low > high:
        low = min(high, close * 0.97)

    stop_base = ma10 if ma10 > 0 and ma10 < close else low
    stop_loss = min(low * 0.965, stop_base * 0.985)
    target_mult = 1.06 if overheated else 1.08
    target_price = max(high * target_mult, close * 1.055)

    risk_level = "高" if overheated or net_mf < 0 else ("低" if 55 <= rsi <= 68 else "中")

    return {
        "buy_range": f"{_price(low)} - {_price(high)}",
        "reference_price": _price(close),
        "stop_loss": _price(stop_loss),
        "target_price": _price(target_price),
        "condition": condition,
        "risk_level": risk_level,
    }


def _build_reason(row: pd.Series) -> str:
    parts: list[str] = []
    if _safe_float(row.get("score"), 0) >= 0.60:
        parts.append("综合评分靠前")
    if _safe_float(row.get("net_mf_today"), 0) > 0:
        parts.append("主力净流入")
    if _bool(row.get("ma_bullish")):
        parts.append("均线多头")
    if _bool(row.get("macd_expanding")):
        parts.append("MACD放大")
    rsi = _safe_float(row.get("rsi_14"), 50)
    if 55 <= rsi <= 70:
        parts.append("RSI区间较优")
    elif rsi > 80:
        parts.append("RSI偏热需等回踩")
    score_ml = _safe_float(row.get("score_ml"), 0.5)
    if score_ml >= 0.60:
        parts.append(f"ML胜率{score_ml:.0%}")
    if row.get("on_top_list"):
        parts.append("龙虎榜活跃")
    return "，".join(parts[:4]) if parts else "量化排序靠前，等待买点确认"


def _position_weights(scores: list[float]) -> list[float]:
    if not scores:
        return []
    positives = [max(0.05, s) for s in scores]
    total = sum(positives)
    if total <= 0:
        return [1 / len(scores)] * len(scores)
    weights = [s / total for s in positives]
    # 控制单只过度集中，三只总资金仍全部分配在该量化篮子中。
    capped = [min(0.40, max(0.25, w)) for w in weights]
    total_capped = sum(capped)
    return [w / total_capped for w in capped]


def _round_lot_amount(amount: float) -> int:
    return int(round(amount / 100.0) * 100)


def _price(value: float) -> str:
    if value <= 0 or not math.isfinite(value):
        return "-"
    return f"{value:.2f}"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or pd.isna(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
