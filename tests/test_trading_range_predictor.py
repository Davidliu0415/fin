from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from strategy.trading_range_predictor import TradingRangePredictor


def make_history(days: int = 60, trend: float = 0.03, spike: bool = False) -> pd.DataFrame:
    base = np.linspace(10.0, 10.0 + trend * (days - 1), days)
    wobble = np.sin(np.arange(days) * 1.8) * 0.08
    close = base + wobble
    if spike:
        close[-1] = close[-2] * 1.13
    return pd.DataFrame({
        "trade_date": pd.date_range("2026-01-01", periods=days, freq="B").strftime("%Y%m%d"),
        "open": close - 0.04,
        "close": close,
        "low": close - 0.15,
        "high": close + 0.17,
        "vol": np.linspace(100000, 150000, days),
    })


class TradingRangePredictorTests(unittest.TestCase):
    def test_uptrend_has_ordered_ranges(self):
        result = TradingRangePredictor.predict(make_history(), {"net_mf_today": 100.0, "news_sentiment": 0.7})
        self.assertTrue(result["ok"])
        self.assertTrue(result["actionable"])
        self.assertLess(result["stop_loss"], result["buy_low"])
        self.assertLess(result["buy_low"], result["buy_high"])
        self.assertLess(result["buy_high"], result["sell_low"])
        self.assertLess(result["sell_low"], result["sell_high"])
        self.assertEqual(result["expected_horizon_days"], 5)

    def test_short_history_returns_no_trade(self):
        result = TradingRangePredictor.predict(make_history(days=19))
        self.assertFalse(result["actionable"])
        self.assertFalse(result["has_price_plan"])
        self.assertIn("历史不足", result["message"])

    def test_overheated_stock_keeps_pullback_watch_range(self):
        result = TradingRangePredictor.predict(make_history(spike=True), {"pct_chg": 10.0})
        self.assertFalse(result["actionable"])
        self.assertTrue(result["has_price_plan"])
        self.assertEqual(result["status"], "pullback_watch")
        self.assertLess(result["stop_loss"], result["buy_low"])
        self.assertLess(result["buy_low"], result["buy_high"])
        self.assertLess(result["buy_high"], result["sell_low"])

    def test_optional_enrichment_adjusts_confidence_without_being_required(self):
        base = TradingRangePredictor.predict(make_history(), {"net_mf_today": 100.0, "news_sentiment": 0.7})
        enriched = TradingRangePredictor.predict(
            make_history(),
            {"net_mf_today": 100.0, "news_sentiment": 0.7},
            {"factors": {"moneyflow_5d": 100.0, "institution_net_amount": 80.0, "chip_winner_rate": 0.6}},
        )
        self.assertTrue(enriched["has_price_plan"])
        self.assertGreaterEqual(enriched["confidence"], base["confidence"])
        self.assertTrue(enriched["factor_breakdown"])

    def test_invalid_prices_are_excluded(self):
        history = make_history()
        history.loc[0, "close"] = 0
        prepared = TradingRangePredictor.prepare_history(history)
        self.assertTrue((prepared["close"] > 0).all())


if __name__ == "__main__":
    unittest.main()
