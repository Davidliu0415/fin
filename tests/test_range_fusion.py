from __future__ import annotations

import unittest

from llm.range_fusion import parse_ai_range, validate_range_candidate


QUANTITATIVE = {
    "has_price_plan": True,
    "status": "entry",
    "buy_low": 10.0,
    "buy_high": 10.3,
    "sell_low": 10.9,
    "sell_high": 11.3,
    "stop_loss": 9.5,
    "entry_reference": 10.15,
    "confidence": 65.0,
    "reward_risk": 1.5,
    "indicators": {"atr14": 0.4},
}


class RangeFusionTests(unittest.TestCase):
    def test_json_with_preamble_is_parsed_and_clamped(self):
        parsed = parse_ai_range(
            '模型结论如下：{"view":"趋势偏强","buy_low":10.1,"buy_high":10.35,'
            '"sell_low":11.0,"sell_high":11.4,"stop_loss":9.7,"confidence":75,'
            '"positive_factors":["资金"],"risk_factors":[],"execution_notes":[]}'
        )
        result = validate_range_candidate(QUANTITATIVE, parsed, "ai_independent")
        self.assertFalse(result["fallback"])
        self.assertLess(result["stop_loss"], result["buy_low"])
        self.assertLess(result["buy_high"], result["sell_low"])

    def test_invalid_model_order_falls_back_to_quantitative_plan(self):
        candidate = {"buy_low": 11.0, "buy_high": 10.0, "sell_low": 9.0, "sell_high": 8.0, "stop_loss": 12.0}
        result = validate_range_candidate(QUANTITATIVE, candidate, "deepseek_fusion")
        self.assertTrue(result["fallback"])
        self.assertEqual(result["buy_low"], QUANTITATIVE["buy_low"])

    def test_no_quantitative_plan_never_invents_model_prices(self):
        result = validate_range_candidate({"has_price_plan": False}, {"buy_low": 1.0}, "deepseek_fusion")
        self.assertTrue(result["fallback"])
        self.assertFalse(result["has_price_plan"])
