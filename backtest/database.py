# backtest/database.py — 回测专用数据库模块（独立于主系统）
"""
职责:
  1. 创建独立数据库 fin_backtest
  2. 管理三张表: backtest_trades / backtest_positions / backtest_results
  3. 保存回测结果，支持多次回测历史对比
"""

from __future__ import annotations
import logging
from datetime import datetime

import pandas as pd

from backtest.config_backtest import DB_HOST, DB_PORT, DB_USER, DB_PASS, DB_NAME

logger = logging.getLogger("backtest.database")

# 尝试导入 MySQL 驱动
try:
    import mysql.connector
    MYSQL_OK = True
except ImportError:
    MYSQL_OK = False
    logger.warning("mysql-connector-python 未安装，数据库功能不可用")


def _get_conn():
    """获取数据库连接（自动建库）。"""
    if not MYSQL_OK:
        return None
    try:
        conn = mysql.connector.connect(
            host=DB_HOST, port=DB_PORT,
            user=DB_USER, password=DB_PASS,
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
                       f"DEFAULT CHARACTER SET utf8mb4")
        cursor.close()
        conn.database = DB_NAME
        return conn
    except Exception as e:
        logger.error(f"数据库连接失败: {e}")
        return None


def init_db() -> bool:
    """初始化回测数据库表结构。"""
    conn = _get_conn()
    if conn is None:
        return False

    try:
        cursor = conn.cursor()

        # 回测运行记录
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS backtest_results (
                id              INT AUTO_INCREMENT PRIMARY KEY,
                run_id          VARCHAR(32) NOT NULL,
                run_time        DATETIME NOT NULL,
                start_date      VARCHAR(8),
                end_date        VARCHAR(8),
                initial_capital DOUBLE,
                final_equity    DOUBLE,
                total_return    DOUBLE,
                annualized_return DOUBLE,
                max_drawdown    DOUBLE,
                sharpe_ratio    DOUBLE,
                win_rate        DOUBLE,
                total_trades    INT,
                metrics_json    TEXT,
                UNIQUE KEY (run_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)

        # 交易记录
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS backtest_trades (
                id              INT AUTO_INCREMENT PRIMARY KEY,
                run_id          VARCHAR(32) NOT NULL,
                trade_date      VARCHAR(8),
                ts_code         VARCHAR(12),
                name            VARCHAR(20),
                direction       VARCHAR(4),
                price           DOUBLE,
                shares          INT,
                amount          DOUBLE,
                commission      DOUBLE,
                tax             DOUBLE,
                slippage_cost   DOUBLE,
                pnl             DOUBLE,
                reason          VARCHAR(100),
                INDEX idx_run (run_id),
                INDEX idx_date (trade_date)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)

        # 每日净值
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS backtest_equity (
                id              INT AUTO_INCREMENT PRIMARY KEY,
                run_id          VARCHAR(32) NOT NULL,
                trade_date      VARCHAR(8),
                cash            DOUBLE,
                market_value    DOUBLE,
                total_equity    DOUBLE,
                daily_return    DOUBLE,
                positions_count INT,
                INDEX idx_run (run_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)

        conn.commit()
        cursor.close()
        conn.close()
        logger.info("回测数据库初始化完成")
        return True

    except Exception as e:
        logger.error(f"数据库初始化失败: {e}")
        if conn:
            conn.close()
        return False


def save_backtest_results(
    run_id: str,
    metrics: dict,
    trades_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> bool:
    """保存完整回测结果到数据库。"""
    conn = _get_conn()
    if conn is None:
        logger.warning("数据库不可用，跳过保存")
        return False

    try:
        import json
        cursor = conn.cursor()

        # 1. 保存运行摘要
        cursor.execute("""
            INSERT INTO backtest_results
                (run_id, run_time, start_date, end_date,
                 initial_capital, final_equity, total_return,
                 annualized_return, max_drawdown, sharpe_ratio,
                 win_rate, total_trades, metrics_json)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                run_time=VALUES(run_time),
                final_equity=VALUES(final_equity),
                total_return=VALUES(total_return),
                metrics_json=VALUES(metrics_json)
        """, (
            run_id,
            datetime.now(),
            start_date, end_date,
            metrics.get('初始资金', 0),
            metrics.get('最终净值', 0),
            metrics.get('总收益率', 0),
            metrics.get('年化收益率', 0),
            metrics.get('最大回撤', 0),
            metrics.get('Sharpe Ratio', 0),
            metrics.get('胜率', 0),
            metrics.get('总交易次数', 0),
            json.dumps(metrics, ensure_ascii=False),
        ))

        # 2. 保存交易记录
        if not trades_df.empty:
            # 先删除旧记录
            cursor.execute("DELETE FROM backtest_trades WHERE run_id=%s", (run_id,))
            for _, row in trades_df.iterrows():
                cursor.execute("""
                    INSERT INTO backtest_trades
                        (run_id, trade_date, ts_code, name, direction,
                         price, shares, amount, commission, tax,
                         slippage_cost, pnl, reason)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """, (
                    run_id,
                    row.get('交易日期', ''),
                    row.get('代码', ''),
                    row.get('名称', ''),
                    row.get('方向', ''),
                    row.get('成交价', 0),
                    row.get('数量', 0),
                    row.get('成交金额', 0),
                    row.get('佣金', 0),
                    row.get('印花税', 0),
                    row.get('滑点成本', 0),
                    row.get('盈亏', 0),
                    row.get('原因', ''),
                ))

        # 3. 保存每日净值
        if not equity_df.empty:
            cursor.execute("DELETE FROM backtest_equity WHERE run_id=%s", (run_id,))
            for _, row in equity_df.iterrows():
                cursor.execute("""
                    INSERT INTO backtest_equity
                        (run_id, trade_date, cash, market_value,
                         total_equity, daily_return, positions_count)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)
                """, (
                    run_id,
                    row.get('日期', ''),
                    row.get('现金', 0),
                    row.get('持仓市值', 0),
                    row.get('总净值', 0),
                    row.get('日收益率', 0),
                    row.get('持仓数', 0),
                ))

        conn.commit()
        cursor.close()
        conn.close()
        logger.info(f"回测结果已保存到数据库 (run_id={run_id})")
        return True

    except Exception as e:
        logger.error(f"保存回测结果失败: {e}")
        if conn:
            conn.close()
        return False


def list_backtest_runs() -> pd.DataFrame:
    """列出所有历史回测记录。"""
    conn = _get_conn()
    if conn is None:
        return pd.DataFrame()

    try:
        df = pd.read_sql(
            "SELECT run_id, run_time, start_date, end_date, "
            "total_return, max_drawdown, sharpe_ratio, win_rate, total_trades "
            "FROM backtest_results ORDER BY run_time DESC",
            conn
        )
        conn.close()
        return df
    except Exception as e:
        logger.error(f"查询回测历史失败: {e}")
        if conn:
            conn.close()
        return pd.DataFrame()
