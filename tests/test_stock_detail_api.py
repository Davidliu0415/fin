from __future__ import annotations

import unittest
from unittest.mock import patch

from tests.test_trading_range_predictor import make_history
import web_app


RECOMMENDATION = {
    "ts_code": "000001.SZ",
    "stock_name": "Test Stock",
    "trade_date": "20260731",
    "rank_no": 1,
    "score": 0.72,
    "pct_chg": 2.1,
    "rsi_14": 61.2,
    "macd_hist": 0.04,
    "news_sentiment": 0.68,
    "net_mf_today": 200.0,
    "turnover_rate": 8.0,
    "volume_ratio": 1.4,
}


class StockDetailApiTests(unittest.TestCase):
    def setUp(self):
        self.client = web_app.app.test_client()
        self.original_recommendation = web_app._get_latest_stock_recommendation
        self.original_history = web_app._load_recommendation_history
        self.original_enrichment = web_app._load_detail_enrichment
        web_app._STOCK_DETAIL_CACHE.clear()
        web_app._get_latest_stock_recommendation = lambda code, trade_date: RECOMMENDATION.copy()
        web_app._load_recommendation_history = lambda code, trade_date: make_history()
        web_app._load_detail_enrichment = lambda code, trade_date, force_refresh=False: {
            "factors": {"moneyflow_5d": 100.0},
            "data_coverage": {"available": 2, "total": 13, "ratio": 0.15},
            "source_status": [{"source": "daily", "label": "K-line", "state": "available", "rows": 60, "message": "ok"}],
        }

    def tearDown(self):
        web_app._get_latest_stock_recommendation = self.original_recommendation
        web_app._load_recommendation_history = self.original_history
        web_app._load_detail_enrichment = self.original_enrichment
        web_app._STOCK_DETAIL_CACHE.clear()

    def test_chart_endpoint_returns_sixty_or_fewer_bars(self):
        response = self.client.get("/api/stocks/000001.SZ/chart?trade_date=20260731")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["ts_code"], "000001.SZ")
        self.assertEqual(len(payload["bars"]), 60)
        self.assertEqual(set(payload["bars"][-1]), {
            "date", "open", "close", "low", "high", "volume",
            "ma5", "ma10", "ma20", "macd", "macd_signal", "macd_hist",
        })

    def test_prediction_endpoint_returns_quantitative_range(self):
        response = self.client.get("/api/stocks/000001.SZ/prediction?trade_date=20260731")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["prediction"]["actionable"])
        self.assertEqual(payload["prediction"]["expected_horizon_days"], 5)
        self.assertEqual(payload["enrichment"]["data_coverage"]["total"], 13)

    def test_manual_fusion_runs_two_model_calls_and_keeps_guarded_prices(self):
        responses = iter([
            '{"view":"AI","buy_low":10.1,"buy_high":10.3,"sell_low":10.8,"sell_high":11.1,"stop_loss":9.7,"confidence":72,"positive_factors":[],"risk_factors":[],"execution_notes":[]}',
            '{"view":"Fusion","agreement":"aligned","buy_low":10.15,"buy_high":10.35,"sell_low":10.85,"sell_high":11.15,"stop_loss":9.75,"confidence":75,"positive_factors":[],"risk_factors":[],"execution_notes":[]}',
        ])
        with patch("llm.deepseek_langchain_analyzer.call_deepseek_text", side_effect=lambda *args, **kwargs: next(responses)) as call:
            with patch.object(web_app, "_deepseek_status", return_value={"configured": True, "model": "test-model"}):
                response = self.client.post("/api/stocks/000001.SZ/fusion-analysis?trade_date=20260731")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(call.call_count, 2)
        self.assertTrue(payload["fusion"]["has_price_plan"])
        self.assertLess(payload["fusion"]["stop_loss"], payload["fusion"]["buy_low"])

    def test_kline_source_error_is_exposed_without_traceback(self):
        def unavailable(code, trade_date):
            raise web_app.StockDetailError("Unable to load 60-day K-line data from Tushare. Check proxy.")

        web_app._load_recommendation_history = unavailable
        response = self.client.get("/api/stocks/000001.SZ/chart?trade_date=20260731")
        payload = response.get_json()
        self.assertEqual(response.status_code, 502)
        self.assertFalse(payload["ok"])
        self.assertIn("Check proxy", payload["error"])

    def test_deepseek_json_preamble_is_normalized_without_price_fields(self):
        parsed = web_app._parse_stock_deepseek_response(
            '说明如下：{"view":"趋势偏强",'
            '"positive_factors":["资金流入"],'
            '"risk_factors":["波动较大"],'
            '"execution_notes":["等待确认"],'
            '"disclaimer":"仅供参考",'
            '"buy_price":"999.99"}'
        )
        self.assertTrue(parsed["structured"])
        self.assertEqual(parsed["view"], "趋势偏强")
        self.assertNotIn("buy_price", parsed)


if __name__ == "__main__":
    unittest.main()
