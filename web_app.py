from __future__ import annotations

import math
import contextlib
import json
import queue
import re
import sys
import threading
import time
import traceback
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from config import (
    DEEPSEEK_MODEL,
    LLM_PROVIDER,
    WEB_DEBUG,
    WEB_HOST,
    WEB_PORT,
)
from strategy.quant_invest_picker import generate_quant_investment_plan


BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "web" / "templates"),
    static_folder=str(BASE_DIR / "web" / "static"),
    static_url_path="/static",
)

try:
    from flask_cors import CORS

    CORS(app)
except ImportError:
    pass


_RUN_LOCK = threading.Lock()
_STOCK_DETAIL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_STOCK_DETAIL_CACHE_LOCK = threading.Lock()
_STOCK_DETAIL_CACHE_TTL_SECONDS = 600


class StockDetailError(RuntimeError):
    """Expected errors shown in the individual stock page."""


class StockNotRecommendedError(StockDetailError):
    """The requested code is not in the current recommendation batch."""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/run-quant")
def run_quant_page():
    return render_template("run_quant.html")


@app.route("/stocks/<ts_code>")
def stock_detail_page(ts_code: str):
    try:
        recommendation = _get_latest_stock_recommendation(ts_code, request.args.get("trade_date"))
        return render_template(
            "stock_detail.html",
            ts_code=recommendation["ts_code"],
            trade_date=recommendation["trade_date"],
            stock_name=recommendation.get("stock_name") or recommendation["ts_code"],
            page_error="",
        )
    except StockDetailError as e:
        return render_template(
            "stock_detail.html",
            ts_code=ts_code.upper(),
            trade_date=request.args.get("trade_date", ""),
            stock_name=ts_code.upper(),
            page_error=str(e),
        ), 404


@app.get("/api/health")
def api_health():
    deepseek = _deepseek_status()
    db = _db_status()
    return jsonify({
        "ok": True,
        "app": "fin personal investment dashboard",
        "llm": {
            "provider": LLM_PROVIDER,
            "model": DEEPSEEK_MODEL if LLM_PROVIDER == "deepseek" else None,
            "deepseek": deepseek,
        },
        "db": db,
    })


@app.get("/api/recommendations/latest")
def api_latest_recommendations():
    limit = _int_arg("limit", 10)
    rows = _latest_recommendation_rows(limit=limit)
    df = _rows_to_quant_df(rows)
    quant_plan = generate_quant_investment_plan(df, capital=30000.0, top_n=3) if not df.empty else {
        "items": [],
        "summary": "暂无推荐记录",
        "risk_tip": "",
        "error": "",
    }
    return jsonify({
        "trade_date": rows[0]["trade_date"] if rows else "",
        "count": len(rows),
        "items": _jsonable(rows),
        "quant_top3": _jsonable(quant_plan),
    })


@app.get("/api/reviews/stats")
def api_review_stats():
    try:
        from data.db_manager import get_review_stats

        stats = get_review_stats()
    except Exception as e:
        stats = {"error": str(e)}

    latest = []
    try:
        conn = _get_db_conn()
        cur = conn.cursor(dictionary=True)
        cur.execute(
            """
            SELECT trade_date, COUNT(*) AS total,
                   SUM(pnl_pct > 0) AS wins,
                   ROUND(AVG(pnl_pct), 4) AS avg_pnl_pct,
                   ROUND(SUM(pnl), 2) AS total_pnl
            FROM daily_recommendations
            WHERE pnl_pct IS NOT NULL
            GROUP BY trade_date
            ORDER BY trade_date DESC
            LIMIT 12
            """
        )
        latest = cur.fetchall()
        cur.close()
        conn.close()
    except Exception:
        latest = []

    return jsonify({"stats": _jsonable(stats), "recent": _jsonable(latest)})


@app.get("/api/news/sentiment")
def api_news_sentiment():
    try:
        from data.github_news_skill import get_market_news_skill
        from data.news_fetcher import get_market_news
        from config import MARKET_NEWS_N

        local_news = get_market_news(n=15)
        result = get_market_news_skill(local_news, n=MARKET_NEWS_N)
        return jsonify({"ok": True, "market": _jsonable(result)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "market": {"score": 0.5, "label": "中性", "items": []}}), 200


@app.post("/api/run-strategy")
def api_run_strategy():
    if not _RUN_LOCK.acquire(blocking=False):
        return jsonify({"ok": False, "error": "量化任务正在运行，请稍后再试"}), 409

    try:
        from main import _init_db_and_ml, _save_today_recommendations
        from strategy.short_strategy import run_strategy

        ml_corrector = _init_db_and_ml()
        selected = run_strategy(ml_corrector=ml_corrector)
        if selected is None or selected.empty:
            return jsonify({"ok": True, "count": 0, "items": [], "quant_top3": {"items": []}})

        _save_today_recommendations(selected)
        quant_plan = generate_quant_investment_plan(selected, capital=30000.0, top_n=3)
        return jsonify({
            "ok": True,
            "count": int(len(selected)),
            "items": _jsonable(selected.to_dict(orient="records")),
            "quant_top3": _jsonable(quant_plan),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    finally:
        _RUN_LOCK.release()


@app.get("/api/run-strategy/stream")
def api_run_strategy_stream():
    def generate():
        if not _RUN_LOCK.acquire(blocking=False):
            yield _sse("error", {"message": "量化任务正在运行，请稍后再试"})
            yield _sse("done", {"ok": False})
            return

        events: queue.Queue[dict] = queue.Queue()
        worker = threading.Thread(target=_run_quant_worker, args=(events,), daemon=True)
        worker.start()

        while True:
            try:
                event = events.get(timeout=1.0)
            except queue.Empty:
                yield ": heartbeat\n\n"
                continue

            event_type = event.pop("type", "message")
            yield _sse(event_type, event)
            if event_type == "done":
                break

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(stream_with_context(generate()), mimetype="text/event-stream", headers=headers)


@app.post("/api/deepseek/analyze")
def api_deepseek_analyze():
    status = _deepseek_status()
    if not status.get("configured"):
        return jsonify({"ok": False, "error": "未配置 DEEPSEEK_API_KEY"}), 400

    payload = request.get_json(silent=True) or {}
    rows = payload.get("items") or _latest_recommendation_rows(limit=10)
    if not rows:
        return jsonify({"ok": False, "error": "暂无可分析的推荐记录"}), 400

    try:
        from llm.deepseek_langchain_analyzer import call_deepseek_text

        prompt = _build_web_deepseek_prompt(rows)
        text = call_deepseek_text(prompt, max_tokens=1200, temperature=0.2)
        return jsonify({"ok": True, "analysis": text, "model": status.get("model")})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.get("/api/stocks/<ts_code>/chart")
def api_stock_chart(ts_code: str):
    try:
        detail = _get_stock_detail(
            ts_code,
            request.args.get("trade_date"),
            force_refresh=request.args.get("refresh") == "1",
        )
        return jsonify({
            "ok": True,
            "ts_code": detail["recommendation"]["ts_code"],
            "stock_name": detail["recommendation"].get("stock_name") or detail["recommendation"]["ts_code"],
            "trade_date": detail["recommendation"]["trade_date"],
            "bars": detail["bars"],
            "recommendation": _recommendation_snapshot(detail["recommendation"]),
            "data_coverage": detail["enrichment"].get("data_coverage") or {},
            "source_status": detail["enrichment"].get("source_status") or [],
        })
    except StockNotRecommendedError as e:
        return jsonify({"ok": False, "error": str(e)}), 404
    except StockDetailError as e:
        return jsonify({"ok": False, "error": str(e)}), 502


@app.get("/api/stocks/<ts_code>/prediction")
def api_stock_prediction(ts_code: str):
    try:
        detail = _get_stock_detail(ts_code, request.args.get("trade_date"))
        return jsonify({
            "ok": True,
            "ts_code": detail["recommendation"]["ts_code"],
            "stock_name": detail["recommendation"].get("stock_name") or detail["recommendation"]["ts_code"],
            "trade_date": detail["recommendation"]["trade_date"],
            "prediction": detail["prediction"],
            "enrichment": {
                "data_coverage": detail["enrichment"].get("data_coverage") or {},
                "source_status": detail["enrichment"].get("source_status") or [],
                "factors": detail["enrichment"].get("factors") or {},
            },
        })
    except StockNotRecommendedError as e:
        return jsonify({"ok": False, "error": str(e)}), 404
    except StockDetailError as e:
        return jsonify({"ok": False, "error": str(e)}), 502


@app.post("/api/stocks/<ts_code>/fusion-analysis")
def api_stock_fusion_analysis(ts_code: str):
    """Run two manual DeepSeek calls and guard every generated price level."""
    status = _deepseek_status()
    if not status.get("configured"):
        return jsonify({"ok": False, "error": "DeepSeek API key is not configured."}), 400

    try:
        detail = _get_stock_detail(ts_code, request.args.get("trade_date"))
        quantitative = detail["prediction"]
        if not quantitative.get("has_price_plan"):
            return jsonify({
                "ok": True,
                "skipped": True,
                "model": status.get("model"),
                "quantitative": quantitative,
                "error": "Valid K-line data is insufficient, so the model fusion was not started.",
            })

        from llm.deepseek_langchain_analyzer import call_deepseek_text
        from llm.range_fusion import (
            build_ai_range_prompt,
            build_fusion_prompt,
            parse_ai_range,
            validate_range_candidate,
        )

        independent_raw = call_deepseek_text(
            build_ai_range_prompt(detail),
            max_tokens=900,
            temperature=0.15,
        )
        independent_analysis = parse_ai_range(independent_raw)
        independent_plan = validate_range_candidate(
            quantitative,
            independent_analysis,
            source="ai_independent",
        )

        fusion_raw = call_deepseek_text(
            build_fusion_prompt(quantitative, independent_plan, detail),
            max_tokens=900,
            temperature=0.10,
        )
        fusion_analysis = parse_ai_range(fusion_raw)
        fusion_plan = validate_range_candidate(
            quantitative,
            fusion_analysis,
            source="deepseek_fusion",
        )
        return jsonify({
            "ok": True,
            "model": status.get("model"),
            "quantitative": quantitative,
            "ai_analysis": independent_analysis,
            "ai_plan": independent_plan,
            "fusion_analysis": fusion_analysis,
            "fusion": fusion_plan,
            "data_coverage": detail["enrichment"].get("data_coverage") or {},
            "source_status": detail["enrichment"].get("source_status") or [],
        })
    except StockNotRecommendedError as e:
        return jsonify({"ok": False, "error": str(e)}), 404
    except StockDetailError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"DeepSeek fusion analysis failed: {e}"}), 500


@app.post("/api/stocks/<ts_code>/deepseek-analysis")
def api_stock_deepseek_analysis(ts_code: str):
    status = _deepseek_status()
    if not status.get("configured"):
        return jsonify({"ok": False, "error": "DeepSeek API key is not configured."}), 400

    try:
        detail = _get_stock_detail(ts_code, request.args.get("trade_date"))
        from llm.deepseek_langchain_analyzer import call_deepseek_text

        raw = call_deepseek_text(
            _build_stock_deepseek_prompt(detail),
            max_tokens=900,
            temperature=0.2,
        )
        return jsonify({
            "ok": True,
            "model": status.get("model"),
            "analysis": _parse_stock_deepseek_response(raw),
        })
    except StockNotRecommendedError as e:
        return jsonify({"ok": False, "error": str(e)}), 404
    except StockDetailError as e:
        return jsonify({"ok": False, "error": str(e)}), 502
    except Exception as e:
        return jsonify({"ok": False, "error": f"DeepSeek analysis failed: {e}"}), 500


def _get_latest_stock_recommendation(ts_code: str, requested_trade_date: str | None) -> dict[str, Any]:
    code = str(ts_code or "").upper().strip()
    if not re.fullmatch(r"\d{6}\.(?:SH|SZ|BJ)", code):
        raise StockNotRecommendedError("Invalid stock code.")

    trade_date = str(requested_trade_date or "").strip()
    if trade_date and not re.fullmatch(r"\d{8}", trade_date):
        raise StockNotRecommendedError("Invalid recommendation trade date.")

    try:
        conn = _get_db_conn()
        cur = conn.cursor(dictionary=True)
        if trade_date:
            cur.execute(
                """
                SELECT * FROM daily_recommendations
                WHERE ts_code = %s
                  AND trade_date = %s
                  AND trade_date = (SELECT MAX(trade_date) FROM daily_recommendations)
                LIMIT 1
                """,
                (code, trade_date),
            )
        else:
            cur.execute(
                """
                SELECT * FROM daily_recommendations
                WHERE ts_code = %s
                  AND trade_date = (SELECT MAX(trade_date) FROM daily_recommendations)
                LIMIT 1
                """,
                (code,),
            )
        row = cur.fetchone()
        cur.close()
        conn.close()
    except Exception as e:
        raise StockDetailError(f"Unable to validate the recommended stock: {e}") from e

    if not row:
        raise StockNotRecommendedError("This stock is not in the latest 10-stock recommendation batch.")
    return row


def _get_stock_detail(
    ts_code: str,
    requested_trade_date: str | None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    recommendation = _get_latest_stock_recommendation(ts_code, requested_trade_date)
    key = (recommendation["ts_code"], recommendation["trade_date"])
    now = time.monotonic()

    if not force_refresh:
        with _STOCK_DETAIL_CACHE_LOCK:
            cached = _STOCK_DETAIL_CACHE.get(key)
            if cached and now - cached["created_at"] < _STOCK_DETAIL_CACHE_TTL_SECONDS:
                return cached["detail"]

    history = _load_recommendation_history(key[0], key[1])
    enrichment = _load_detail_enrichment(key[0], key[1], force_refresh=force_refresh)
    try:
        from strategy.trading_range_predictor import TradingRangePredictor

        frame = TradingRangePredictor.prepare_history(history)
        prediction = TradingRangePredictor.predict(history, recommendation, enrichment)
    except Exception as e:
        raise StockDetailError(f"Unable to calculate the chart indicators: {e}") from e

    if frame.empty:
        raise StockDetailError("No valid K-line data was returned for this recommendation date.")

    detail = {
        "recommendation": recommendation,
        "recommendation_snapshot": _recommendation_snapshot(recommendation),
        "bars": _chart_bars(frame),
        "prediction": prediction,
        "enrichment": enrichment,
    }
    with _STOCK_DETAIL_CACHE_LOCK:
        _STOCK_DETAIL_CACHE[key] = {"created_at": now, "detail": detail}
        expired_keys = [
            cache_key
            for cache_key, value in _STOCK_DETAIL_CACHE.items()
            if now - value["created_at"] >= _STOCK_DETAIL_CACHE_TTL_SECONDS
        ]
        for cache_key in expired_keys:
            _STOCK_DETAIL_CACHE.pop(cache_key, None)
    return detail


def _load_recommendation_history(ts_code: str, trade_date: str) -> pd.DataFrame:
    try:
        end_date = datetime.strptime(trade_date, "%Y%m%d")
    except ValueError as e:
        raise StockDetailError("The recommendation date is invalid.") from e

    # 150 calendar days reliably contains at least 60 A-share trading days.
    start_date = end_date - timedelta(days=150)
    try:
        from data.data_fetcher import get_stock_history

        history = get_stock_history(
            ts_code,
            start_date.strftime("%Y%m%d"),
            end_date.strftime("%Y%m%d"),
        )
    except Exception as e:
        raise StockDetailError(
            "Unable to load 60-day K-line data from Tushare. Check the network or proxy settings. "
            f"Detail: {e}"
        ) from e

    if history is None or history.empty:
        raise StockDetailError("Tushare returned no K-line data for this stock and recommendation date.")
    return history


def _load_detail_enrichment(
    ts_code: str,
    trade_date: str,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Load optional Tushare factors without letting them block the chart."""
    try:
        from data.detail_tushare_fetcher import get_stock_detail_enrichment

        start_date = _history_start_date(trade_date)
        return get_stock_detail_enrichment(
            ts_code,
            trade_date,
            start_date,
            force_refresh=force_refresh,
        )
    except Exception as e:
        return {
            "ts_code": ts_code,
            "trade_date": trade_date,
            "source_status": [{
                "source": "detail_enrichment",
                "label": "Enhanced Tushare factors",
                "state": "error",
                "rows": 0,
                "message": f"Optional data loading failed: {e}",
            }],
            "data_coverage": {
                "available": 0,
                "total": 1,
                "ratio": 0.0,
                "unavailable_sources": ["detail_enrichment"],
            },
            "factors": {},
        }


def _history_start_date(trade_date: str) -> str:
    try:
        end_date = datetime.strptime(trade_date, "%Y%m%d")
    except ValueError as e:
        raise StockDetailError("The recommendation date is invalid.") from e
    return (end_date - timedelta(days=150)).strftime("%Y%m%d")


def _chart_bars(frame: pd.DataFrame) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    indicator_columns = ("ma5", "ma10", "ma20", "macd", "macd_signal", "macd_hist")
    for _, row in frame.iterrows():
        bar = {
            "date": _display_trade_date(row.get("trade_date")),
            "open": _finite_float(row.get("open")),
            "close": _finite_float(row.get("close")),
            "low": _finite_float(row.get("low")),
            "high": _finite_float(row.get("high")),
            "volume": _finite_float(row.get("vol")),
        }
        for column in indicator_columns:
            bar[column] = _finite_float(row.get(column))
        bars.append(bar)
    return bars


def _display_trade_date(value: Any) -> str:
    raw = str(value or "")
    if len(raw) == 8 and raw.isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return raw


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
        return round(number, 6) if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _recommendation_snapshot(recommendation: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "rank_no",
        "buy_price",
        "score",
        "pct_chg",
        "rsi_14",
        "macd_hist",
        "news_sentiment",
        "net_mf_today",
        "turnover_rate",
        "volume_ratio",
    )
    return {key: _jsonable(recommendation.get(key)) for key in keys}


def _build_stock_deepseek_prompt(detail: dict[str, Any]) -> str:
    recommendation = _recommendation_snapshot(detail["recommendation"])
    prediction = detail["prediction"]
    bars = detail["bars"][-5:]
    payload = {
        "stock": {
            "ts_code": detail["recommendation"]["ts_code"],
            "stock_name": detail["recommendation"].get("stock_name", ""),
            "trade_date": detail["recommendation"]["trade_date"],
        },
        "quantitative_prediction": prediction,
        "recommendation_snapshot": recommendation,
        "recent_kline": bars,
    }
    return (
        "You are an A-share short-term research assistant. Analyze only the supplied data. "
        "The quantitative buy, sell, and stop prices are fixed inputs. Do not create, change, repeat, "
        "or recommend any price levels. Do not give automatic trading instructions. "
        "Return strict JSON only with this exact shape: "
        '{"view":"string","positive_factors":["string"],"risk_factors":["string"],'
        '"execution_notes":["string"],"disclaimer":"string"}. '
        "Use concise Chinese text.\n\nDATA:\n"
        + json.dumps(_jsonable(payload), ensure_ascii=False)
    )


def _parse_stock_deepseek_response(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        # Some reasoning-capable responses place a short preamble before their
        # final JSON object. Extract that object without accepting any price
        # fields from it.
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                value = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                value = None
        else:
            value = None
        if value is None:
            return {
                "structured": False,
                "view": text or "No analysis returned.",
                "positive_factors": [],
                "risk_factors": [],
                "execution_notes": [],
                "disclaimer": "Model output is explanatory only and does not change the quantitative ranges.",
            }

    if not isinstance(value, dict):
        value = {}
    return {
        "structured": True,
        "view": _clean_text(value.get("view")),
        "positive_factors": _clean_text_list(value.get("positive_factors")),
        "risk_factors": _clean_text_list(value.get("risk_factors")),
        "execution_notes": _clean_text_list(value.get("execution_notes")),
        "disclaimer": _clean_text(value.get("disclaimer")) or "Model output is explanatory only and does not change the quantitative ranges.",
    }


def _clean_text(value: Any) -> str:
    return str(value).strip()[:800] if value is not None else ""


def _clean_text_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_clean_text(item) for item in value if _clean_text(item)][:6]


def _latest_recommendation_rows(limit: int = 10) -> list[dict]:
    try:
        conn = _get_db_conn()
        cur = conn.cursor(dictionary=True)
        cur.execute(
            """
            SELECT *
            FROM daily_recommendations
            WHERE trade_date = (SELECT MAX(trade_date) FROM daily_recommendations)
            ORDER BY rank_no ASC
            LIMIT %s
            """,
            (limit,),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows
    except Exception:
        return []


class _QueueWriter:
    def __init__(self, events: queue.Queue[dict], original):
        self.events = events
        self.original = original
        self.buffer = ""

    def write(self, text: str) -> int:
        if not text:
            return 0
        try:
            self.original.write(text)
            self.original.flush()
        except Exception:
            pass

        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            line = line.rstrip()
            if line:
                self.events.put({"type": "log", "message": line})
        return len(text)

    def flush(self) -> None:
        if self.buffer.strip():
            self.events.put({"type": "log", "message": self.buffer.strip()})
        self.buffer = ""
        try:
            self.original.flush()
        except Exception:
            pass


def _run_quant_worker(events: queue.Queue[dict]) -> None:
    started = time.time()
    writer = _QueueWriter(events, sys.__stdout__)
    err_writer = _QueueWriter(events, sys.__stderr__)

    try:
        with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(err_writer):
            _emit_step(events, "db_ml", "初始化数据库 / 复盘 / ML训练", "running")
            from main import _init_db_and_ml, _save_today_recommendations
            from strategy.short_strategy import run_strategy

            ml_corrector = _init_db_and_ml()
            _emit_step(events, "db_ml", "初始化数据库 / 复盘 / ML训练", "done")

            _emit_step(events, "quote", "拉取当日行情与60个交易日历史数据", "running")
            _emit_step(events, "moneyflow", "计算资金流向、龙虎榜和技术指标", "pending")
            _emit_step(events, "news", "抓取新闻并计算情绪分", "pending")
            selected = run_strategy(ml_corrector=ml_corrector)
            _emit_step(events, "quote", "拉取当日行情与60个交易日历史数据", "done")
            _emit_step(events, "moneyflow", "计算资金流向、龙虎榜和技术指标", "done")
            _emit_step(events, "news", "抓取新闻并计算情绪分", "done")

            _emit_step(events, "score", "综合评分与ML修正", "running")
            if selected is None or selected.empty:
                _emit_step(events, "score", "综合评分与ML修正", "done")
                events.put({
                    "type": "success",
                    "message": "今日无符合条件的候选股票。",
                    "count": 0,
                    "items": [],
                    "quant_top3": {"items": []},
                    "elapsed": round(time.time() - started, 1),
                })
                return
            _emit_step(events, "score", "综合评分与ML修正", "done")

            _emit_step(events, "save", "保存推荐记录到数据库", "running")
            _save_today_recommendations(selected)
            _emit_step(events, "save", "保存推荐记录到数据库", "done")

            _emit_step(events, "top3", "生成纯量化三强和建议买入价", "running")
            quant_plan = generate_quant_investment_plan(selected, capital=30000.0, top_n=3)
            _emit_step(events, "top3", "生成纯量化三强和建议买入价", "done")

            trade_date = ""
            if "trade_date" in selected.columns and not selected.empty:
                trade_date = str(selected.iloc[0].get("trade_date") or "")

            events.put({
                "type": "success",
                "message": "量化运行完成。",
                "trade_date": trade_date,
                "count": int(len(selected)),
                "items": _jsonable(selected.to_dict(orient="records")),
                "quant_top3": _jsonable(quant_plan),
                "elapsed": round(time.time() - started, 1),
            })
    except Exception as e:
        _mark_running_steps_failed(events)
        events.put({
            "type": "error",
            "message": str(e),
            "traceback": traceback.format_exc(limit=8),
            "elapsed": round(time.time() - started, 1),
        })
    finally:
        writer.flush()
        err_writer.flush()
        events.put({"type": "done", "ok": True, "elapsed": round(time.time() - started, 1)})
        _RUN_LOCK.release()


def _emit_step(events: queue.Queue[dict], key: str, title: str, status: str) -> None:
    events.put({
        "type": "step",
        "key": key,
        "title": title,
        "status": status,
        "time": datetime.now().strftime("%H:%M:%S"),
    })


def _mark_running_steps_failed(events: queue.Queue[dict]) -> None:
    for key, title in [
        ("quote", "拉取当日行情与60个交易日历史数据"),
        ("moneyflow", "计算资金流向、龙虎榜和技术指标"),
        ("news", "抓取新闻并计算情绪分"),
        ("score", "综合评分与ML修正"),
        ("save", "保存推荐记录到数据库"),
        ("top3", "生成纯量化三强和建议买入价"),
    ]:
        _emit_step(events, key, title, "failed")


def _sse(event: str, payload: dict) -> str:
    data = json.dumps(_jsonable(payload), ensure_ascii=False)
    return f"event: {event}\ndata: {data}\n\n"


def _rows_to_quant_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "buy_price" in df.columns and "close" not in df.columns:
        df["close"] = df["buy_price"]
    if "rank_no" in df.columns and "rank" not in df.columns:
        df["rank"] = df["rank_no"]
    for col in ["ma5", "ma10", "ma20", "ma_bullish", "macd_expanding", "on_top_list"]:
        if col not in df.columns:
            df[col] = 0
    if "ma5" in df.columns and "close" in df.columns:
        close = pd.to_numeric(df["close"], errors="coerce").fillna(0)
        df["ma5"] = pd.to_numeric(df["ma5"], errors="coerce").fillna(close * 0.98)
        df["ma10"] = pd.to_numeric(df["ma10"], errors="coerce").fillna(close * 0.96)
    return df


def _db_status() -> dict:
    try:
        from data.db_manager import MYSQL_OK

        if not MYSQL_OK:
            return {"ok": False, "error": "mysql-connector-python 未安装"}
        conn = _get_db_conn()
        cur = conn.cursor(dictionary=True)
        cur.execute(
            """
            SELECT COUNT(*) AS total,
                   COUNT(review_date) AS reviewed,
                   SUM(review_date IS NULL) AS unreviewed,
                   MIN(trade_date) AS min_date,
                   MAX(trade_date) AS max_date
            FROM daily_recommendations
            """
        )
        row = cur.fetchone() or {}
        cur.close()
        conn.close()
        row["ok"] = True
        return _jsonable(row)
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _get_db_conn():
    from data.db_manager import _get_conn

    return _get_conn()


def _deepseek_status() -> dict:
    try:
        from llm.deepseek_langchain_analyzer import get_deepseek_status

        return get_deepseek_status()
    except Exception as e:
        return {
            "provider": "deepseek",
            "model": DEEPSEEK_MODEL,
            "configured": False,
            "error": str(e),
        }


def _build_web_deepseek_prompt(rows: list[dict]) -> str:
    lines = [
        "请基于下面个人量化选股结果，给出短线投资组合分析。",
        "要求：只做投资参考，不假设可自动下单；输出分为总体观点、重点关注、回避风险、仓位建议四段。",
        "",
        "候选股票：",
    ]
    for row in rows[:10]:
        lines.append(
            "- {code} {name} 排名{rank} 评分{score} 涨幅{pct}% RSI{rsi} "
            "新闻情绪{news} 主力净流入{mf}万 参考价{price}".format(
                code=row.get("ts_code", ""),
                name=row.get("stock_name", ""),
                rank=row.get("rank_no", row.get("rank", "")),
                score=_fmt(row.get("score"), 4),
                pct=_fmt(row.get("pct_chg"), 2),
                rsi=_fmt(row.get("rsi_14"), 1),
                news=_fmt(row.get("news_sentiment"), 2),
                mf=_fmt(row.get("net_mf_today"), 0),
                price=_fmt(row.get("buy_price") or row.get("close"), 2),
            )
        )
    return "\n".join(lines)


def _fmt(value: Any, digits: int) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def _int_arg(name: str, default: int) -> int:
    try:
        return int(request.args.get(name, default))
    except (TypeError, ValueError):
        return default


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if pd.isna(value) if not isinstance(value, (str, bytes, bytearray)) else False:
        return None
    return value


if __name__ == "__main__":
    app.run(host=WEB_HOST, port=WEB_PORT, debug=WEB_DEBUG, threaded=True)
