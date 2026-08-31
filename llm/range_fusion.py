"""Structured AI range analysis and guarded fusion with quantitative ranges."""
from __future__ import annotations

import json
import math
import re
from typing import Any


RANGE_KEYS = ("buy_low", "buy_high", "sell_low", "sell_high", "stop_loss")


def build_ai_range_prompt(detail: dict[str, Any]) -> str:
    payload = _prompt_payload(detail)
    return (
        "你是A股短线量化研究助手。仅依据输入数据，独立给出1-5个交易日的观察区间。"
        "不自动下单，不使用外部信息。返回严格JSON，不要代码块，结构必须为："
        '{"view":"string","buy_low":number,"buy_high":number,"sell_low":number,'
        '"sell_high":number,"stop_loss":number,"confidence":number,'
        '"positive_factors":["string"],"risk_factors":["string"],"execution_notes":["string"]}。\n'
        "价格可以与纯量化结果不同，但必须符合输入K线的支撑、阻力和波动范围。\nDATA:\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def build_fusion_prompt(quantitative: dict[str, Any], ai_plan: dict[str, Any], detail: dict[str, Any]) -> str:
    payload = {
        "quantitative_plan": _range_payload(quantitative),
        "ai_plan": _range_payload(ai_plan),
        "market_context": _prompt_payload(detail),
    }
    return (
        "你是A股短线交易区间融合器。融合纯量化计划和AI独立分析，输出最终1-5个交易日观察区间。"
        "必须以量化支撑、阻力、ATR和涨跌停价格为硬边界；发生分歧时偏向纯量化。"
        "不要自动下单，不要使用输入外的信息。返回严格JSON，不要代码块，结构必须为："
        '{"view":"string","buy_low":number,"buy_high":number,"sell_low":number,'
        '"sell_high":number,"stop_loss":number,"confidence":number,"agreement":"string",'
        '"positive_factors":["string"],"risk_factors":["string"],"execution_notes":["string"]}。\nDATA:\n'
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_ai_range(raw: str) -> dict[str, Any]:
    value = _extract_json(raw)
    if not isinstance(value, dict):
        return {
            "structured": False,
            "view": str(raw or "").strip()[:800] or "模型未返回可解析的结构化结果。",
            "positive_factors": [],
            "risk_factors": [],
            "execution_notes": [],
            "confidence": None,
        }
    result = {
        "structured": True,
        "view": _text(value.get("view")),
        "positive_factors": _text_list(value.get("positive_factors")),
        "risk_factors": _text_list(value.get("risk_factors")),
        "execution_notes": _text_list(value.get("execution_notes")),
        "agreement": _text(value.get("agreement")),
        "confidence": _bounded_number(value.get("confidence"), 0.0, 100.0),
    }
    for key in RANGE_KEYS:
        result[key] = _positive_number(value.get(key))
    return result


def validate_range_candidate(
    quantitative: dict[str, Any],
    candidate: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    """Clamp a model range to quantitative volatility and price constraints."""
    if not quantitative.get("has_price_plan"):
        return _fallback(quantitative, source, "量化基础数据不足，无法进行AI价格融合。")

    atr = _positive_number((quantitative.get("indicators") or {}).get("atr14")) or 0.01
    q_buy_low = _positive_number(quantitative.get("buy_low"))
    q_buy_high = _positive_number(quantitative.get("buy_high"))
    q_sell_low = _positive_number(quantitative.get("sell_low"))
    q_sell_high = _positive_number(quantitative.get("sell_high"))
    q_stop = _positive_number(quantitative.get("stop_loss"))
    if not all((q_buy_low, q_buy_high, q_sell_low, q_sell_high, q_stop)):
        return _fallback(quantitative, source, "量化价格边界不完整，已保留原始结果。")

    candidate_values = {key: _positive_number(candidate.get(key)) for key in RANGE_KEYS}
    if not all(candidate_values.values()):
        return _fallback(quantitative, source, "模型未返回完整价格字段，已保留纯量化区间。")
    if not (
        candidate_values["buy_low"] <= candidate_values["buy_high"]
        and candidate_values["stop_loss"] < candidate_values["buy_low"]
        and candidate_values["sell_low"] > candidate_values["buy_high"]
        and candidate_values["sell_low"] <= candidate_values["sell_high"]
    ):
        return _fallback(quantitative, source, "模型价格顺序不合法，已保留纯量化区间。")

    buy_low = _clamp(candidate_values["buy_low"], max(0.01, q_buy_low - atr * 0.50), q_buy_low + atr * 0.30)
    buy_high = _clamp(candidate_values["buy_high"], q_buy_high - atr * 0.30, q_buy_high + atr * 0.50)
    if buy_high <= buy_low:
        return _fallback(quantitative, source, "模型买入区间不满足价格顺序，已保留纯量化区间。")

    stop_loss = _clamp(candidate_values["stop_loss"], max(0.01, q_stop - atr * 0.50), buy_low - 0.01)
    if stop_loss >= buy_low:
        return _fallback(quantitative, source, "模型止损位不低于买入区间，已保留纯量化区间。")

    sell_low_floor = max(buy_high + atr * 0.50, q_sell_low - atr * 0.75)
    sell_low = _clamp(candidate_values["sell_low"], sell_low_floor, q_sell_low + atr * 0.50)
    sell_high = _clamp(candidate_values["sell_high"], sell_low + 0.01, q_sell_high + atr * 0.75)
    if sell_high < sell_low:
        return _fallback(quantitative, source, "模型卖出区间不满足价格顺序，已保留纯量化区间。")

    entry = (buy_low + buy_high) / 2.0
    reward_risk = (sell_low - entry) / max(entry - stop_loss, 0.01)
    return {
        "source": source,
        "fallback": False,
        "has_price_plan": True,
        "status": quantitative.get("status", "entry"),
        "buy_low": _price(buy_low),
        "buy_high": _price(buy_high),
        "sell_low": _price(sell_low),
        "sell_high": _price(sell_high),
        "stop_loss": _price(stop_loss),
        "entry_reference": _price(entry),
        "confidence": round(_bounded_number(candidate.get("confidence"), 0.0, 100.0) or quantitative.get("confidence", 0.0), 1),
        "reward_risk": round(reward_risk, 2),
        "view": _text(candidate.get("view")),
        "agreement": _text(candidate.get("agreement")),
        "positive_factors": _text_list(candidate.get("positive_factors")),
        "risk_factors": _text_list(candidate.get("risk_factors")),
        "execution_notes": _text_list(candidate.get("execution_notes")),
        "guardrails": "融合价格已限制在量化ATR、支撑阻力和价格顺序边界内。",
    }


def _fallback(quantitative: dict[str, Any], source: str, reason: str) -> dict[str, Any]:
    result = {key: quantitative.get(key) for key in RANGE_KEYS}
    result.update({
        "source": source,
        "fallback": True,
        "has_price_plan": bool(quantitative.get("has_price_plan")),
        "status": quantitative.get("status", "risk_warning"),
        "entry_reference": quantitative.get("entry_reference"),
        "confidence": quantitative.get("confidence", 0.0),
        "reward_risk": quantitative.get("reward_risk"),
        "view": "已回退至纯量化区间。",
        "agreement": "模型结果未通过价格边界校验",
        "positive_factors": [],
        "risk_factors": [reason],
        "execution_notes": ["以纯量化区间为准，等待后续数据确认。"],
        "guardrails": reason,
    })
    return result


def _prompt_payload(detail: dict[str, Any]) -> dict[str, Any]:
    enrichment = detail.get("enrichment") or {}
    bars = detail.get("bars") or []
    return {
        "stock": {
            "ts_code": (detail.get("recommendation") or {}).get("ts_code"),
            "trade_date": (detail.get("recommendation") or {}).get("trade_date"),
        },
        "quantitative_plan": _range_payload(detail.get("prediction") or {}),
        "recommendation_snapshot": detail.get("recommendation_snapshot") or {},
        "tushare_factors": enrichment.get("factors") or {},
        "data_coverage": enrichment.get("data_coverage") or {},
        "recent_kline": bars[-12:],
    }


def _range_payload(plan: dict[str, Any]) -> dict[str, Any]:
    keys = RANGE_KEYS + ("status", "confidence", "support", "resistance", "reward_risk", "message")
    return {key: plan.get(key) for key in keys}


def _extract_json(raw: str) -> Any:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def _positive_number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None


def _bounded_number(value: Any, lower: float, upper: float) -> float | None:
    try:
        number = float(value)
        return max(lower, min(upper, number)) if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _price(value: float) -> float:
    return round(float(value), 2)


def _text(value: Any) -> str:
    return str(value).strip()[:800] if value is not None else ""


def _text_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_text(item) for item in value if _text(item)][:6]
