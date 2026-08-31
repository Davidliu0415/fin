# backtest/config_backtest.py — 回测系统独立配置文件
# 完全独立于主系统，不引用主 config.py

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path


def _load_dotenv() -> None:
    """Load simple KEY=VALUE pairs from project .env without extra dependencies."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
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

# ============================================================
# Tushare 数据源
# ============================================================
TUSHARE_TOKEN = os.getenv(
    "TUSHARE_TOKEN",
    "ac2a6be2b2aaed99dc2165d366c26ea0eb51d20f1a8997289b3c661c",
)
API_CALL_INTERVAL = _env_float("BACKTEST_API_CALL_INTERVAL", _env_float("API_CALL_INTERVAL", 0.25))
TUSHARE_MAX_RETRIES = _env_int("BACKTEST_TUSHARE_MAX_RETRIES", _env_int("TUSHARE_MAX_RETRIES", 3))
TUSHARE_RETRY_BACKOFF = _env_float("BACKTEST_TUSHARE_RETRY_BACKOFF", _env_float("TUSHARE_RETRY_BACKOFF", 1.5))

# ============================================================
# 回测时间范围（默认: 当前日期往前推1个月）
# ============================================================
BACKTEST_END_DATE = datetime.now().strftime('%Y%m%d')      # 结束日期
BACKTEST_START_DATE = (datetime.now() - timedelta(days=35)).strftime('%Y%m%d')  # 起始日期（多取5天保证覆盖1个月交易日）
HIST_WARMUP_DAYS = 60          # 技术指标预热期（回测开始前需要60日数据）

# ============================================================
# 股票池过滤
# ============================================================
STOCK_POOL = []                # 指定股票池（空=全市场筛选）
EXCLUDE_PREFIX = ('4', '8', '688', '30')   # 排除: 北交所/科创板/创业板
EXCLUDE_ST = True              # 排除 ST 股

# ============================================================
# 交易参数
# ============================================================
INITIAL_CAPITAL = 100000.0     # 初始资金（元）
COMMISSION_RATE = 0.0003       # 佣金费率（万三）
STAMP_TAX_RATE = 0.0005        # 印花税率（万五，仅卖出时收取）
SLIPPAGE = 0.001               # 滑点（0.1%）
MIN_COMMISSION = 5.0           # 最低佣金（元）

# ============================================================
# 仓位管理
# ============================================================
MAX_POSITION_PCT = 0.10        # 单只股票最大仓位比例（10%）
MAX_HOLDING_STOCKS = 10        # 最大同时持有股数
MAX_TOTAL_POSITION = 0.80      # 最大总仓位比例（80%）
POSITION_UNIT = 100            # 交易单位（手 = 100 股）

# ============================================================
# 策略参数（影响信号生成）
# ============================================================
# 初筛参数
FILTER_MIN_PCT_CHG = 3.0       # 买入信号: 最低日涨幅（%）
FILTER_MIN_TURNOVER = 5.0      # 最低换手率（%）
FILTER_MIN_VOLUME_RATIO = 1.5  # 最低量比
FILTER_MIN_CIRC_MV = 200000    # 最小流通市值（万元 = 20亿）
FILTER_MAX_CIRC_MV = 5000000   # 最大流通市值（万元 = 500亿）

# 评分阈值
SCORE_BUY_THRESHOLD = 0.60     # 综合评分 >= 此值发出买入信号
SCORE_SELL_THRESHOLD = -0.03   # 持仓亏损超过此比例强制卖出（止损 -3%）
TAKE_PROFIT_THRESHOLD = 0.08   # 持仓盈利超过此比例止盈（+8%）
MAX_HOLDING_DAYS = 5           # 最大持仓天数（短线策略）

# 评分权重（6因子，无新闻/ML）
WEIGHT_MOMENTUM = 0.15
WEIGHT_VOLUME = 0.15
WEIGHT_TECHNICAL = 0.25
WEIGHT_MONEYFLOW = 0.20
WEIGHT_MV = 0.13
WEIGHT_PE = 0.12

# 每日最多买入股票数
MAX_BUY_PER_DAY = 3

# ============================================================
# MySQL 数据库（回测专用，独立于主系统）
# ============================================================
DB_HOST = os.getenv("BACKTEST_DB_HOST", os.getenv("DB_HOST", "localhost"))
DB_PORT = _env_int("BACKTEST_DB_PORT", _env_int("DB_PORT", 3306))
DB_USER = os.getenv("BACKTEST_DB_USER", os.getenv("DB_USER", "root"))
DB_PASS = os.getenv("BACKTEST_DB_PASS", os.getenv("DB_PASS", "123456"))
DB_NAME = os.getenv("BACKTEST_DB_NAME", "fin_backtest")       # 独立数据库名

# ============================================================
# 输出配置
# ============================================================
OUTPUT_DIR = "backtest/output"
SAVE_CSV = True                # 是否导出 CSV
SHOW_PLOT = True               # 是否显示图表
SAVE_PLOT = True               # 是否保存图表

# ============================================================
# 日志配置
# ============================================================
LOG_LEVEL = "INFO"             # DEBUG / INFO / WARNING
LOG_FILE = "backtest/output/backtest.log"
