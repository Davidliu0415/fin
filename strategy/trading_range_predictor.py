"""Deterministic short-term trading-range estimator for stock detail pages.

The predictor intentionally has no external model dependency.  It turns the
same 60-day OHLCV history used by the strategy into a reproducible 1-5 day
entry, target, and invalidation plan.  An LLM may explain this result later,
but it must not change these numerical values.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("trade_date", "open", "close", "low", "high", "vol")


class TradingRangePredictor:
    """Build chart indicators and a transparent short-term trade plan."""

    min_history_days = 20
    horizon_days = 5

    @classmethod
    def prepare_history(cls, history: pd.DataFrame) -> pd.DataFrame:
        """Return a clean, chronological OHLCV frame with chart indicators."""
        if history is None or history.empty:
            return pd.DataFrame()

        missing = [column for column in REQUIRED_COLUMNS if column not in history.columns]
        if missing:
            raise ValueError("K线数据缺少字段: " + ", ".join(missing))

        frame = history.copy()
        for column in ("open", "close", "low", "high", "vol"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["trade_date", "open", "close", "low", "high"])
        frame = frame[(frame["open"] > 0) & (frame["close"] > 0)]
        frame = frame[(frame["high"] >= frame[["open", "close", "low"]].max(axis=1))]
        frame = frame[(frame["low"] <= frame[["open", "close", "high"]].min(axis=1))]
        frame = frame.sort_values("trade_date").drop_duplicates("trade_date", keep="last")
        frame = frame.tail(60).reset_index(drop=True)
        if frame.empty:
            return frame

        close = frame["close"]
        frame["ma5"] = close.rolling(5, min_periods=5).mean()
        frame["ma10"] = close.rolling(10, min_periods=10).mean()
        frame["ma20"] = close.rolling(20, min_periods=20).mean()
        std20 = close.rolling(20, min_periods=20).std(ddof=0)
        frame["bb_upper"] = frame["ma20"] + std20 * 2.0
        frame["bb_lower"] = frame["ma20"] - std20 * 2.0

        prev_close = close.shift(1)
        true_range = pd.concat(
            [
                frame["high"] - frame["low"],
                (frame["high"] - prev_close).abs(),
                (frame["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        frame["atr14"] = true_range.rolling(14, min_periods=14).mean()

        delta = close.diff()
        gains = delta.clip(lower=0)
        losses = -delta.clip(upper=0)
        avg_gain = gains.ewm(com=13, min_periods=14).mean()
        avg_loss = losses.ewm(com=13, min_periods=14).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        # A monotonic run has no average loss. Treat it as overbought (100),
        # rather than as an unavailable indicator. A completely flat window is
        # neutral.
        rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
        rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
        frame["rsi14"] = rsi

        macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        frame["macd"] = macd_line
        frame["macd_signal"] = signal_line
        frame["macd_hist"] = macd_line - signal_line
        frame["vol_ma5"] = frame["vol"].rolling(5, min_periods=5).mean()
        return frame

    @classmethod
    def predict(
        cls,
        history: pd.DataFrame,
        recommendation: dict[str, Any] | None = None,
        enrichment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a 1-5 day trade range, or an explicit no-trade result."""
        frame = cls.prepare_history(history)
        enrichment = enrichment or {}
        enhanced_factors = enrichment.get("factors") or {}
        if len(frame) < cls.min_history_days:
            return cls._not_actionable(
                "有效K线历史不足，至少需要20个交易日。",
                frame,
                enrichment=enrichment,
            )

        latest = frame.iloc[-1]
        required_values = ("atr14", "ma5", "ma10", "ma20", "rsi14", "macd_hist", "bb_upper", "bb_lower")
        if any(pd.isna(latest.get(name)) for name in required_values):
            return cls._not_actionable("技术指标尚未准备完成，无法生成交易区间。", frame, enrichment=enrichment)

        close = _number(latest["close"])
        atr = _number(latest["atr14"])
        ma5 = _number(latest["ma5"])
        ma10 = _number(latest["ma10"])
        ma20 = _number(latest["ma20"])
        rsi = _number(latest["rsi14"])
        bb_upper = _number(latest["bb_upper"])
        bb_lower = _number(latest["bb_lower"])
        if close <= 0 or atr <= 0:
            return cls._not_actionable("价格或波动率数据异常，无法生成交易区间。", frame, enrichment=enrichment)

        support, resistance = cls._support_and_resistance(frame, close, ma10, ma20, atr, enhanced_factors)
        recommendation = recommendation or {}
        pct_chg = _number(recommendation.get("pct_chg"), 0.0)
        net_moneyflow = _number(recommendation.get("net_mf_today"), 0.0)
        news_sentiment = _number(recommendation.get("news_sentiment"), 0.5)
        vol_ratio = _number(latest["vol"]) / max(_number(latest["vol_ma5"]), 1.0)
        trend_up = close >= ma20 and ma5 >= ma10
        extended = close >= bb_upper or close >= ma5 + atr * 1.45 or rsi >= 78

        signals: list[str] = []
        if trend_up:
            signals.append("收盘价与短期均线位于20日趋势线之上")
        else:
            signals.append("趋势结构偏震荡，若交易应降低仓位")
        if _number(latest["macd_hist"]) > 0:
            signals.append("MACD柱线保持在零轴上方")
        if 48 <= rsi <= 68:
            signals.append("RSI处于相对健康的区间")
        elif rsi >= 72:
            signals.append("RSI偏高，避免追逐高开或冲高")
        if vol_ratio >= 1.05:
            signals.append("近期成交量高于5日均量")
        if net_moneyflow > 0:
            signals.append("推荐日主力资金净流入为正")
        if news_sentiment >= 0.60:
            signals.append("新闻情绪快照偏正面")
        signals.extend(cls._enrichment_signals(enhanced_factors))

        # The entry band stays below the last close and around the nearest support.
        buy_low = max(support - atr * 0.20, close - atr * 1.15, bb_lower)
        buy_high = min(close - atr * 0.15, support + atr * 0.45)
        if buy_high <= buy_low:
            buy_low = close - atr * 1.05
            buy_high = close - atr * 0.35

        entry = (buy_low + buy_high) / 2.0
        sell_low = max(entry + atr * 1.50, resistance - atr * 0.20)
        sell_high = max(entry + atr * 2.25, resistance + atr * 0.35)
        stop_loss = min(buy_low - atr * 0.80, support - atr * 0.35)
        up_limit = _number(enhanced_factors.get("up_limit"), 0.0)
        down_limit = _number(enhanced_factors.get("down_limit"), 0.0)
        if up_limit > buy_high + atr * 0.50:
            sell_low = min(sell_low, up_limit)
            sell_high = max(sell_low + 0.01, min(sell_high, up_limit))
        if 0 < down_limit < buy_low:
            stop_loss = max(stop_loss, down_limit)
        risk = entry - stop_loss
        reward = sell_low - entry
        reward_risk = reward / risk if risk > 0 else 0.0
        if stop_loss <= 0:
            return cls._not_actionable(
                "价格边界异常，无法生成有效止损位。",
                frame,
                signals,
                support,
                resistance,
                enrichment=enrichment,
            )

        confidence = 48.0
        confidence += 12.0 if trend_up else -6.0
        confidence += 8.0 if _number(latest["macd_hist"]) > 0 else -5.0
        confidence += 7.0 if 48 <= rsi <= 68 else (-12.0 if rsi >= 72 else 0.0)
        confidence += 4.0 if vol_ratio >= 1.05 else 0.0
        confidence += 5.0 if net_moneyflow > 0 else -4.0
        confidence += 3.0 if news_sentiment >= 0.60 else (-3.0 if news_sentiment <= 0.35 else 0.0)
        confidence += cls._enrichment_confidence_delta(enhanced_factors)

        if extended or pct_chg >= 9.8:
            status = "pullback_watch"
            actionable = False
            confidence -= 15.0
            message = "价格偏热，保留回踩观察区间；只有回落至买入区间并确认承接后再考虑。"
        elif reward_risk < 1.4:
            status = "risk_warning"
            actionable = False
            confidence -= 12.0
            message = "风险收益比较低，区间仅供观察，暂不宜主动扩大仓位。"
        else:
            status = "entry"
            actionable = True
            message = "等待价格进入买入区间；本计划仅作参考，不构成自动下单指令。"

        return {
            "ok": True,
            "actionable": actionable,
            "has_price_plan": True,
            "status": status,
            "message": message,
            "buy_low": _round_price(buy_low),
            "buy_high": _round_price(buy_high),
            "sell_low": _round_price(sell_low),
            "sell_high": _round_price(sell_high),
            "stop_loss": _round_price(stop_loss),
            "entry_reference": _round_price(entry),
            "expected_horizon_days": cls.horizon_days,
            "confidence": round(float(np.clip(confidence, 15.0, 90.0)), 1),
            "reward_risk": round(float(reward_risk), 2),
            "support": _round_price(support),
            "resistance": _round_price(resistance),
            "signals": signals or ["暂无强确认信号，需等待价格进一步确认。"],
            "risk_tip": "区间依据历史波动率计算，跳空、突发新闻或大盘快速变化都可能使其失效。",
            "indicators": cls._latest_indicators(latest, vol_ratio),
            "data_coverage": enrichment.get("data_coverage") or {"available": 0, "total": 0, "ratio": 0.0},
            "source_status": enrichment.get("source_status") or [],
            "factor_breakdown": cls._factor_breakdown(enhanced_factors),
        }

    @classmethod
    def _not_actionable(
        cls,
        message: str,
        frame: pd.DataFrame,
        signals: list[str] | None = None,
        support: float | None = None,
        resistance: float | None = None,
        enrichment: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        latest = frame.iloc[-1] if not frame.empty else pd.Series(dtype=float)
        vol_ratio = 0.0
        if not frame.empty:
            vol_ratio = _number(latest.get("vol")) / max(_number(latest.get("vol_ma5")), 1.0)
        return {
            "ok": True,
            "actionable": False,
            "has_price_plan": False,
            "status": "no_trade",
            "message": message,
            "buy_low": None,
            "buy_high": None,
            "sell_low": None,
            "sell_high": None,
            "stop_loss": None,
            "entry_reference": None,
            "expected_horizon_days": cls.horizon_days,
            "confidence": 0.0,
            "reward_risk": None,
            "support": _round_price(support) if support else None,
            "resistance": _round_price(resistance) if resistance else None,
            "signals": signals or [message],
            "risk_tip": "量化条件不足，因此不展示买卖区间。",
            "indicators": cls._latest_indicators(latest, vol_ratio),
            "data_coverage": (enrichment or {}).get("data_coverage") or {"available": 0, "total": 0, "ratio": 0.0},
            "source_status": (enrichment or {}).get("source_status") or [],
            "factor_breakdown": cls._factor_breakdown((enrichment or {}).get("factors") or {}),
        }

    @staticmethod
    def _support_and_resistance(
        frame: pd.DataFrame,
        close: float,
        ma10: float,
        ma20: float,
        atr: float,
        enhanced_factors: dict[str, Any] | None = None,
    ) -> tuple[float, float]:
        recent = frame.tail(20)
        low5 = _number(frame.tail(5)["low"].min())
        low20 = _number(recent["low"].min())
        high20 = _number(recent["high"].max())
        candidates = [value for value in (ma10, ma20, low5, low20) if 0 < value <= close * 1.015]
        support = max(candidates) if candidates else close - atr * 1.25
        resistance = max(high20, close + atr * 1.50)
        chip_mid = _number((enhanced_factors or {}).get("chip_cost_50pct"), 0.0)
        if close * 0.80 <= chip_mid <= close * 1.02:
            support = max(support, chip_mid)
        return float(support), float(resistance)

    @staticmethod
    def _enrichment_signals(factors: dict[str, Any]) -> list[str]:
        signals: list[str] = []
        if _number(factors.get("moneyflow_5d"), 0.0) > 0:
            signals.append("近5日资金流累计为正")
        if _number(factors.get("institution_net_amount"), 0.0) > 0:
            signals.append("龙虎榜机构席位净买入")
        if _number(factors.get("margin_financing_flow_5d"), 0.0) > 0:
            signals.append("近5日融资资金净流入")
        if _number(factors.get("northbound_holding_change_5d"), 0.0) > 0:
            signals.append("北向持股近5日增加")
        if _number(factors.get("northbound_net_amount"), 0.0) > 0:
            signals.append("沪深港通成交净额为正")
        winner_rate = _number(factors.get("chip_winner_rate"), -1.0)
        if 0.45 <= winner_rate <= 0.80:
            signals.append("筹码获利比例处于可控区间")
        if factors.get("limit_type") in {"U", "涨停"}:
            signals.append("推荐日出现涨停相关表现，需防范高开追涨")
        return signals

    @staticmethod
    def _enrichment_confidence_delta(factors: dict[str, Any]) -> float:
        delta = 0.0
        delta += 4.0 if _number(factors.get("moneyflow_5d"), 0.0) > 0 else 0.0
        delta += 4.0 if _number(factors.get("institution_net_amount"), 0.0) > 0 else 0.0
        delta += 3.0 if _number(factors.get("margin_financing_flow_5d"), 0.0) > 0 else 0.0
        delta += 3.0 if _number(factors.get("northbound_holding_change_5d"), 0.0) > 0 else 0.0
        winner_rate = _number(factors.get("chip_winner_rate"), -1.0)
        if winner_rate > 0.90:
            delta -= 5.0
        elif 0.45 <= winner_rate <= 0.80:
            delta += 2.0
        return delta

    @staticmethod
    def _factor_breakdown(factors: dict[str, Any]) -> list[dict[str, Any]]:
        keys = (
            ("moneyflow_5d", "近5日资金流"),
            ("institution_net_amount", "机构席位净额"),
            ("margin_financing_flow_5d", "近5日融资净流"),
            ("northbound_holding_change_5d", "北向持股变化"),
            ("northbound_net_amount", "北向成交净额"),
            ("chip_winner_rate", "筹码获利比例"),
            ("block_trade_amount", "大宗交易金额"),
        )
        return [
            {"key": key, "label": label, "value": factors[key]}
            for key, label in keys
            if factors.get(key) is not None
        ]

    @staticmethod
    def _latest_indicators(latest: pd.Series, vol_ratio: float) -> dict[str, float | None]:
        return {
            "close": _round_price(_number(latest.get("close"))) if not latest.empty else None,
            "atr14": _round_price(_number(latest.get("atr14"))) if not latest.empty else None,
            "ma5": _round_price(_number(latest.get("ma5"))) if not latest.empty else None,
            "ma10": _round_price(_number(latest.get("ma10"))) if not latest.empty else None,
            "ma20": _round_price(_number(latest.get("ma20"))) if not latest.empty else None,
            "rsi14": round(_number(latest.get("rsi14")), 1) if not latest.empty else None,
            "macd_hist": round(_number(latest.get("macd_hist")), 4) if not latest.empty else None,
            "volume_ratio_5d": round(vol_ratio, 2) if vol_ratio > 0 else None,
        }


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or pd.isna(value):
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _round_price(value: float) -> float | None:
    if value <= 0 or not math.isfinite(value):
        return None
    return round(float(value), 2)
