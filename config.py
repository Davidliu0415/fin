# config.py — 全局配置文件
from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_dotenv() -> None:
    """Load simple KEY=VALUE pairs from .env without adding extra dependencies."""
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _configure_stdio() -> None:
    """Use UTF-8 console output so Chinese reports and symbols print reliably."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


_load_dotenv()
_configure_stdio()

# ============================================================
# MySQL 数据库配置（复盘机制）
# ============================================================
DB_HOST = os.getenv("FIN_DB_HOST", os.getenv("DB_HOST", "localhost"))
DB_PORT = _env_int("FIN_DB_PORT", _env_int("DB_PORT", 3306))
DB_USER = os.getenv("FIN_DB_USER", os.getenv("DB_USER", "root"))
DB_PASS = os.getenv("FIN_DB_PASS", os.getenv("DB_PASS", "123456"))
DB_NAME = os.getenv("FIN_DB_NAME", "fin_quant")          # 数据库名（自动创建）

# ============================================================
# Tushare 数据源配置
# ============================================================
TUSHARE_TOKEN = os.getenv(
    "TUSHARE_TOKEN",
    "ac2a6be2b2aaed99dc2165d366c26ea0eb51d20f1a8997289b3c661c",
)

# ============================================================
# LLM 大模型配置
# ============================================================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "deepseek").lower()  # "ollama" | "openai" | "deepseek"
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    DEEPSEEK_BASE_URL if LLM_PROVIDER == "deepseek" else "https://api.openai.com",
)
LLM_API_KEY  = (
    os.getenv("LLM_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or (DEEPSEEK_API_KEY if LLM_PROVIDER == "deepseek" else "")
)
LLM_MODEL    = os.getenv(
    "LLM_MODEL",
    DEEPSEEK_MODEL if LLM_PROVIDER == "deepseek" else "gpt-5.4-mini",
)
LLM_API_MODE = os.getenv("LLM_API_MODE", "responses")        # "responses" | "chat_completions"
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "")
LLM_TIMEOUT = _env_int("LLM_TIMEOUT", 1800)

# ============================================================
# 数据回溯配置（充分利用 2000 积分数据权限）
# ============================================================
HIST_DAYS       = _env_int("HIST_DAYS", 60)      # 历史日线回溯交易日数（RSI/MACD/MA 计算用）
MONEYFLOW_DAYS  = _env_int("MONEYFLOW_DAYS", 5)       # 资金流向回溯天数
API_CALL_INTERVAL = _env_float("API_CALL_INTERVAL", 0.25)  # API 调用间隔（秒），2000 积分约 500次/分钟
TUSHARE_MAX_RETRIES = _env_int("TUSHARE_MAX_RETRIES", 3)
TUSHARE_RETRY_BACKOFF = _env_float("TUSHARE_RETRY_BACKOFF", 1.5)
TUSHARE_REQUEST_TIMEOUT = _env_int("TUSHARE_REQUEST_TIMEOUT", 35)
# Detail-page enrichment is best effort. Keep a shorter per-source timeout so
# an unavailable local proxy cannot hold the stock page hostage.
TUSHARE_DETAIL_REQUEST_TIMEOUT = _env_int("TUSHARE_DETAIL_REQUEST_TIMEOUT", 12)

# ============================================================
# 策略筛选参数
# ============================================================
MIN_PCT_CHG      = 3.0       # 最低日涨幅（%）
MIN_TURNOVER     = 5.0       # 最低换手率（%）
MIN_VOLUME_RATIO = 1.5       # 最低量比
MIN_CIRC_MV      = 200000    # 最小流通市值（万元 = 20 亿）
MAX_CIRC_MV      = 5000000   # 最大流通市值（万元 = 500 亿）
TOP_N            = 10        # 最终推荐数量

# ============================================================
# 多因子评分权重（7 大因子，合计 = 1.0）
#
#   动能因子 : 涨幅 + 5 日累涨 + 连涨天数
#   量价因子 : 换手率 + 量比 + 量能趋势（今日成交量/5日均量）
#   技术因子 : RSI(14) + MACD(12,26,9) + 均线多头排列
#   资金因子 : 主力净流入额 + 5日累计净流入 + 连续净流入天数
#   市值因子 : 偏爱 30–300 亿中小盘
#   估值因子 : 低 PE 优先
#   新闻因子 : 当日个股相关新闻情感分析（正面/负面/中性）
# ============================================================
WEIGHT_MOMENTUM  = 0.13
WEIGHT_VOLUME    = 0.13
WEIGHT_TECHNICAL = 0.23
WEIGHT_MONEYFLOW = 0.18
WEIGHT_MV        = 0.13
WEIGHT_PE        = 0.10
WEIGHT_NEWS      = 0.10   # 新增：新闻情感因子

# ============================================================
# 新闻爬虫配置
# ============================================================
NEWS_PER_STOCK   = 5      # 每只股票最多爬取新闻条数
MARKET_NEWS_N    = 20     # 市场整体新闻条数
NEWS_FETCH_DELAY = 0.3    # 新闻请求间隔（秒），避免触发反爬
NEWS_SKILL_ENABLED = os.getenv("NEWS_SKILL_ENABLED", "1") not in {"0", "false", "False"}
NEWS_SKILL_WEIGHT = _env_float("NEWS_SKILL_WEIGHT", 0.35)
NEWS_RSS_TIMEOUT = _env_int("NEWS_RSS_TIMEOUT", 10)
_NEWS_RSS_RAW = os.getenv(
    "NEWS_RSS_SOURCES",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EDJI,%5EIXIC,%5EGSPC&region=US&lang=en-US;"
    "https://www.investing.com/rss/news_25.rss;"
    "https://www.reutersagency.com/feed/?best-topics=business-finance&post_type=best",
)
NEWS_RSS_SOURCES = [item.strip() for item in _NEWS_RSS_RAW.split(";") if item.strip()]

# ============================================================
# Web 程序配置
# ============================================================
WEB_HOST = os.getenv("WEB_HOST", "127.0.0.1")
WEB_PORT = _env_int("WEB_PORT", 5000)
WEB_DEBUG = os.getenv("WEB_DEBUG", "0") in {"1", "true", "True"}

# ============================================================
# ML 修正因子配置
# ============================================================
# 当历史复盘样本充足时，ML 预测盈利概率将叠加到最终评分中：
#   score_final = score_base * (1 - WEIGHT_ML) + score_ml * WEIGHT_ML
# 若 ML 未启用（样本不足 / sklearn 未安装），此权重无效，评分不变。
WEIGHT_ML         = 0.15       # ML 修正因子权重（对综合评分的影响比例）
ML_MIN_SAMPLES    = 10         # 触发 ML 训练所需的最少历史复盘条数

# ============================================================
# 报告输出配置
# ============================================================
REPORT_DIR  = "reports"
SAVE_REPORT = True
