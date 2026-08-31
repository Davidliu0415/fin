# data/db_manager.py — MySQL 数据库管理（复盘机制 v1.0）
# 依赖: pip install mysql-connector-python
from __future__ import annotations

import pandas as pd
try:
    import mysql.connector
    from mysql.connector import Error as MySQLError
    MYSQL_OK = True
except ImportError:
    MYSQL_OK = False
    MySQLError = Exception

from config import DB_HOST, DB_PORT, DB_USER, DB_PASS, DB_NAME


# ============================================================
# 连接工具
# ============================================================

def _get_conn(with_db: bool = True):
    """获取 MySQL 连接。with_db=False 时不指定 database（用于建库）。"""
    if not MYSQL_OK:
        raise RuntimeError("mysql-connector-python 未安装，请执行: pip install mysql-connector-python")
    kwargs = dict(host=DB_HOST, port=DB_PORT, user=DB_USER,
                  password=DB_PASS, charset='utf8mb4',
                  connect_timeout=10)
    if with_db:
        kwargs['database'] = DB_NAME
    return mysql.connector.connect(**kwargs)


# ============================================================
# 初始化
# ============================================================

def init_db() -> bool:
    """
    初始化数据库（建库 + 建表）。
    返回: 是否成功
    """
    if not MYSQL_OK:
        print("[DB] 错误: mysql-connector-python 未安装")
        print("     请执行: pip install mysql-connector-python")
        return False
    try:
        conn = _get_conn(with_db=False)
        cur = conn.cursor()
        cur.execute(
            f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` "
            f"DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        cur.execute(f"USE `{DB_NAME}`")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS daily_recommendations (
                id               INT AUTO_INCREMENT PRIMARY KEY,
                trade_date       VARCHAR(8)     NOT NULL COMMENT '推荐交易日 YYYYMMDD',
                ts_code          VARCHAR(12)    NOT NULL COMMENT '股票代码',
                stock_name       VARCHAR(20)    DEFAULT '' COMMENT '股票名称',

                -- 推荐日价格 & 排名
                buy_price        DECIMAL(10,3)  DEFAULT 0 COMMENT '推荐日收盘价（参考买入价）',
                rank_no          INT            DEFAULT 0 COMMENT '当日排名',

                -- 综合因子评分
                score            DECIMAL(10,6)  DEFAULT 0,
                score_momentum   DECIMAL(10,6)  DEFAULT 0,
                score_volume     DECIMAL(10,6)  DEFAULT 0,
                score_technical  DECIMAL(10,6)  DEFAULT 0,
                score_moneyflow  DECIMAL(10,6)  DEFAULT 0,
                score_mv         DECIMAL(10,6)  DEFAULT 0,
                score_pe         DECIMAL(10,6)  DEFAULT 0,
                score_news       DECIMAL(10,6)  DEFAULT 0,

                -- 关键指标快照
                pct_chg          DECIMAL(8,4)   DEFAULT 0  COMMENT '推荐日涨幅%',
                rsi_14           DECIMAL(8,4)   DEFAULT 0,
                macd_hist        DECIMAL(10,6)  DEFAULT 0,
                news_sentiment   DECIMAL(6,4)   DEFAULT 0.5,
                net_mf_today     DECIMAL(14,2)  DEFAULT 0  COMMENT '当日主力净流入(万)',
                turnover_rate    DECIMAL(8,4)   DEFAULT 0,
                volume_ratio     DECIMAL(8,4)   DEFAULT 0,
                circ_mv          DECIMAL(16,2)  DEFAULT 0  COMMENT '流通市值(万元)',
                pe               DECIMAL(10,4)  DEFAULT 0,

                -- 假设投资
                investment_amount DECIMAL(12,2) DEFAULT 10000 COMMENT '模拟投入金额(元)',

                -- 复盘结果（次日填写）
                next_open        DECIMAL(10,3)  DEFAULT NULL COMMENT '次交易日开盘价',
                next_close       DECIMAL(10,3)  DEFAULT NULL COMMENT '次交易日收盘价',
                pnl              DECIMAL(12,2)  DEFAULT NULL COMMENT '盈亏金额(元)',
                pnl_pct          DECIMAL(8,4)   DEFAULT NULL COMMENT '盈亏百分比',
                review_date      VARCHAR(8)     DEFAULT NULL COMMENT '复盘交易日',

                created_at       TIMESTAMP      DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uk_date_code (trade_date, ts_code)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='每日推荐股票及复盘记录'
        """)
        conn.commit()
        cur.close()
        conn.close()
        print("[DB] 数据库初始化完成")
        return True
    except MySQLError as e:
        print(f"[DB] 初始化失败: {e}")
        return False


# ============================================================
# 写入今日推荐
# ============================================================

def save_recommendations(df: pd.DataFrame,
                          trade_date: str,
                          stock_name_map: dict | None = None) -> int:
    """
    保存当日推荐股票到数据库（已存在则忽略）。

    df             : run_strategy() 返回的 DataFrame
    trade_date     : 交易日 YYYYMMDD
    stock_name_map : {ts_code: name}
    返回            : 成功插入行数
    """
    if not MYSQL_OK:
        return 0
    if stock_name_map is None:
        stock_name_map = {}

    def _f(row, col, default=0.0):
        v = row.get(col)
        try:
            if v is None or pd.isna(v):
                return default
            return float(v)
        except (TypeError, ValueError):
            return default

    rows = []
    for _, r in df.iterrows():
        ts_code = r.get('ts_code', '')
        rows.append((
            trade_date,
            ts_code,
            stock_name_map.get(ts_code, ''),
            _f(r, 'close'),
            int(r.get('rank', 0) or 0),
            _f(r, 'score'),
            _f(r, 'score_momentum'),
            _f(r, 'score_volume'),
            _f(r, 'score_technical'),
            _f(r, 'score_moneyflow'),
            _f(r, 'score_mv'),
            _f(r, 'score_pe'),
            _f(r, 'score_news'),
            _f(r, 'pct_chg'),
            _f(r, 'rsi_14', 50.0),
            _f(r, 'macd_hist'),
            _f(r, 'news_sentiment', 0.5),
            _f(r, 'net_mf_today'),
            _f(r, 'turnover_rate'),
            _f(r, 'volume_ratio'),
            _f(r, 'circ_mv'),
            _f(r, 'pe'),
        ))

    if not rows:
        return 0

    sql = """
        INSERT IGNORE INTO daily_recommendations
        (trade_date, ts_code, stock_name, buy_price, rank_no,
         score, score_momentum, score_volume, score_technical,
         score_moneyflow, score_mv, score_pe, score_news,
         pct_chg, rsi_14, macd_hist, news_sentiment,
         net_mf_today, turnover_rate, volume_ratio, circ_mv, pe)
        VALUES (%s,%s,%s,%s,%s, %s,%s,%s,%s, %s,%s,%s,%s,
                %s,%s,%s,%s, %s,%s,%s,%s,%s)
    """
    try:
        conn = _get_conn()
        cur = conn.cursor()
        cur.executemany(sql, rows)
        conn.commit()
        n = cur.rowcount
        cur.close()
        conn.close()
        return n
    except MySQLError as e:
        print(f"[DB] 保存推荐失败: {e}")
        return 0


# ============================================================
# 查询待复盘记录
# ============================================================

def get_unreviewed_recommendations(today_trade_date: str) -> pd.DataFrame:
    """
    获取最近一个还未复盘的推荐交易日记录。

    today_trade_date : 今日交易日 YYYYMMDD（排除自身）
    返回              : DataFrame（空表示无待复盘数据）
    """
    if not MYSQL_OK:
        return pd.DataFrame()
    # 先找最近一个未复盘的 trade_date
    sql_date = """
        SELECT trade_date FROM daily_recommendations
        WHERE review_date IS NULL AND trade_date < %s
        ORDER BY trade_date DESC LIMIT 1
    """
    try:
        conn = _get_conn()
        cur = conn.cursor()
        cur.execute(sql_date, (today_trade_date,))
        row = cur.fetchone()
        cur.close()
        if not row:
            conn.close()
            return pd.DataFrame()
        prev_date = row[0]
        cur2 = conn.cursor(dictionary=True)
        cur2.execute(
            "SELECT * FROM daily_recommendations WHERE trade_date = %s ORDER BY rank_no",
            (prev_date,)
        )
        rows = cur2.fetchall()
        cur2.close()
        conn.close()
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception as e:
        print(f"[DB] 查询待复盘记录失败: {e}")
        return pd.DataFrame()


# ============================================================
# 更新复盘结果
# ============================================================

def update_review_results(records: list[dict]) -> int:
    """
    批量更新复盘结果。

    records: list of dict，每条包含:
        trade_date, ts_code, next_open, next_close, pnl, pnl_pct, review_date
    """
    if not MYSQL_OK or not records:
        return 0
    sql = """
        UPDATE daily_recommendations
        SET next_open = %s, next_close = %s,
            pnl = %s, pnl_pct = %s, review_date = %s
        WHERE trade_date = %s AND ts_code = %s
    """
    rows = [
        (r['next_open'], r['next_close'],
         r['pnl'], r['pnl_pct'], r['review_date'],
         r['trade_date'], r['ts_code'])
        for r in records
    ]
    try:
        conn = _get_conn()
        cur = conn.cursor()
        cur.executemany(sql, rows)
        conn.commit()
        n = cur.rowcount
        cur.close()
        conn.close()
        return n
    except MySQLError as e:
        print(f"[DB] 更新复盘结果失败: {e}")
        return 0


# ============================================================
# 查询历史复盘数据（用于训练 ML 模型）
# ============================================================

def get_all_reviewed_records() -> pd.DataFrame:
    """
    获取所有已完成复盘的历史记录，用于训练 ML 修正模型。
    """
    if not MYSQL_OK:
        return pd.DataFrame()
    sql = """
        SELECT * FROM daily_recommendations
        WHERE pnl_pct IS NOT NULL
        ORDER BY trade_date ASC, rank_no ASC
    """
    try:
        conn = _get_conn()
        cur = conn.cursor(dictionary=True)
        cur.execute(sql)
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception as e:
        print(f"[DB] 获取历史复盘数据失败: {e}")
        return pd.DataFrame()


# ============================================================
# 复盘统计汇总（可选，供报告使用）
# ============================================================

def get_review_stats() -> dict:
    """
    返回历史复盘整体统计：总推荐次数、胜率、平均盈亏等。
    """
    if not MYSQL_OK:
        return {}
    sql = """
        SELECT
            COUNT(*)                         AS total,
            SUM(pnl_pct > 0)                 AS win_count,
            SUM(pnl_pct < 0)                 AS lose_count,
            ROUND(AVG(pnl_pct), 4)           AS avg_pnl_pct,
            ROUND(SUM(pnl), 2)               AS total_pnl,
            COUNT(DISTINCT trade_date)       AS trading_days
        FROM daily_recommendations
        WHERE pnl_pct IS NOT NULL
    """
    try:
        conn = _get_conn()
        cur = conn.cursor(dictionary=True)
        cur.execute(sql)
        row = cur.fetchone()
        cur.close()
        conn.close()
        return row if row else {}
    except MySQLError as e:
        print(f"[DB] 统计查询失败: {e}")
        return {}
