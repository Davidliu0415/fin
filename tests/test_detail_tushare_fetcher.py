from __future__ import annotations

import unittest

import pandas as pd

from data.detail_tushare_fetcher import clear_detail_enrichment_cache, get_stock_detail_enrichment


class DetailTushareFetcherTests(unittest.TestCase):
    def setUp(self):
        clear_detail_enrichment_cache()

    def tearDown(self):
        clear_detail_enrichment_cache()

    def test_available_data_is_summarized_and_permission_failure_is_isolated(self):
        def fake(api_name, **kwargs):
            if api_name == "daily_basic":
                return pd.DataFrame([{"trade_date": "20260731", "turnover_rate": 6.2, "volume_ratio": 1.4}])
            if api_name == "moneyflow":
                return pd.DataFrame([{"trade_date": "20260730", "net_mf_amount": 10.0}, {"trade_date": "20260731", "net_mf_amount": 20.0}])
            if api_name == "stk_limit":
                return pd.DataFrame([{"ts_code": "000001.SZ", "up_limit": 12.0, "down_limit": 9.0}])
            if api_name == "hsgt_top":
                raise RuntimeError("请指定正确的接口名")
            if api_name == "hsgt_top10":
                return pd.DataFrame([{"ts_code": "000001.SZ", "net_amount": 35.0}])
            if api_name == "top_inst":
                raise RuntimeError("抱歉，您没有权限访问该接口")
            return pd.DataFrame()

        result = get_stock_detail_enrichment("000001.SZ", "20260731", "20260301", call_api=fake)
        status = {item["source"]: item for item in result["source_status"]}
        self.assertEqual(status["daily_basic"]["state"], "available")
        self.assertEqual(status["top_inst"]["state"], "no_permission")
        self.assertEqual(result["factors"]["up_limit"], 12.0)
        self.assertEqual(result["factors"]["moneyflow_5d"], 30.0)
        self.assertEqual(result["factors"]["northbound_net_amount"], 35.0)

    def test_repeated_network_failures_are_marked_without_raising(self):
        def offline(api_name, **kwargs):
            raise RuntimeError("HTTPConnectionPool: Read timed out through proxy")

        result = get_stock_detail_enrichment("000001.SZ", "20260731", "20260301", call_api=offline)
        states = [item["state"] for item in result["source_status"]]
        self.assertIn("network_error", states)
        self.assertEqual(len(result["source_status"]), 13)
        self.assertLessEqual(result["data_coverage"]["available"], 1)
