# backtest/run_backtest.py — 回测系统主入口
"""
独立回测系统入口脚本。

用法:
    cd D:/code/fin
    python -m backtest.run_backtest

    # 或指定日期范围:
    python -m backtest.run_backtest --start 20260301 --end 20260408

    # 指定股票池:
    python -m backtest.run_backtest --stocks 000001.SZ,600519.SH

功能:
    1. 自动获取回测期间的交易日历
    2. 批量加载行情 + 资金流向数据（含60日预热期）
    3. 调用策略模型生成买卖信号
    4. 模拟交易并记录
    5. 计算绩效指标
    6. 生成可视化图表
    7. 保存结果到数据库/CSV
"""

from __future__ import annotations
import os
import sys
import time
import logging
import argparse
from datetime import datetime

# 确保项目根目录在路径中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backtest.config_backtest import (
    BACKTEST_START_DATE, BACKTEST_END_DATE,
    INITIAL_CAPITAL, OUTPUT_DIR, SAVE_CSV, LOG_LEVEL, LOG_FILE,
)
from backtest.data_loader import (
    get_trade_dates, get_warmup_start_date,
    bulk_load_daily, bulk_load_moneyflow,
    get_stock_names, clear_cache,
)
from backtest.strategy_adapter import StrategyAdapter
from backtest.engine import BacktestEngine
from backtest.metrics import compute_metrics, print_metrics
from backtest.visualizer import plot_backtest_results
from backtest.database import init_db, save_backtest_results


def setup_logging():
    """配置日志。"""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE, encoding='utf-8'),
            logging.StreamHandler(sys.stdout),
        ]
    )


def parse_args():
    parser = argparse.ArgumentParser(description='A股短线量化回测系统')
    parser.add_argument('--start', type=str, default=BACKTEST_START_DATE,
                        help='回测起始日期 YYYYMMDD')
    parser.add_argument('--end', type=str, default=BACKTEST_END_DATE,
                        help='回测结束日期 YYYYMMDD')
    parser.add_argument('--stocks', type=str, default='',
                        help='指定股票池（逗号分隔，空=全市场）')
    parser.add_argument('--capital', type=float, default=INITIAL_CAPITAL,
                        help='初始资金')
    parser.add_argument('--no-db', action='store_true',
                        help='不保存到数据库')
    parser.add_argument('--no-plot', action='store_true',
                        help='不生成图表')
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging()
    logger = logging.getLogger("backtest.main")

    t0 = time.time()
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')

    print("\n" + "=" * 64)
    print("  A股短线量化 — 独立回测系统 v1.0")
    print(f"  回测区间: {args.start} ~ {args.end}")
    print(f"  初始资金: {args.capital:,.0f}")
    print(f"  运行编号: {run_id}")
    print("=" * 64)

    # ── Step 0: 初始化数据库 ────────────────────────────────
    if not args.no_db:
        print("\n[Step 0] 初始化回测数据库...")
        db_ok = init_db()
        if not db_ok:
            print("  数据库初始化失败，回测结果将不保存到数据库")
    else:
        db_ok = False

    # ── Step 1: 获取交易日历 ────────────────────────────────
    print("\n[Step 1] 获取交易日历...")
    backtest_dates = get_trade_dates(args.start, args.end)
    if not backtest_dates:
        print("  错误: 指定区间内无交易日!")
        sys.exit(1)
    print(f"  回测交易日: {len(backtest_dates)} 天")
    print(f"  首日: {backtest_dates[0]}  末日: {backtest_dates[-1]}")

    # 预热期：技术指标需要回测开始前60日的数据
    warmup_start = get_warmup_start_date(backtest_dates[0])
    all_dates = get_trade_dates(warmup_start, args.end)
    print(f"  预热期起始: {warmup_start} (含{len(all_dates)-len(backtest_dates)}天预热)")

    # ── Step 2: 批量加载数据 ────────────────────────────────
    t1 = time.time()
    print(f"\n[Step 2] 批量加载行情数据（共 {len(all_dates)} 个交易日）...")
    daily_data = bulk_load_daily(all_dates)

    print(f"\n  加载资金流向数据...")
    mf_data = bulk_load_moneyflow(all_dates)

    print(f"\n  加载股票名称映射...")
    stock_names = get_stock_names()
    print(f"  数据加载完成，耗时: {time.time()-t1:.1f}秒")

    # ── Step 3: 初始化策略 & 引擎 ──────────────────────────
    print("\n[Step 3] 初始化策略适配器和回测引擎...")
    strategy = StrategyAdapter()
    engine = BacktestEngine(strategy, stock_names)
    engine.set_data(daily_data, mf_data)

    # 修改初始资金（如果通过参数指定）
    if args.capital != INITIAL_CAPITAL:
        engine.cash = args.capital

    # ── Step 4: 执行回测 ────────────────────────────────────
    print("\n[Step 4] 开始回测...")
    t2 = time.time()
    engine.run(backtest_dates)
    print(f"\n  回测执行耗时: {time.time()-t2:.1f}秒")

    # ── Step 5: 提取结果 ────────────────────────────────────
    print("\n[Step 5] 计算绩效指标...")
    trades_df = engine.get_trades_df()
    equity_df = engine.get_equity_df()
    metrics = compute_metrics(equity_df, trades_df)
    print_metrics(metrics)

    # ── Step 6: 可视化 ──────────────────────────────────────
    if not args.no_plot:
        print("\n[Step 6] 生成可视化图表...")
        try:
            plot_backtest_results(equity_df, trades_df, metrics, run_id)
        except Exception as e:
            print(f"  图表生成失败: {e}")

    # ── Step 7: 保存结果 ────────────────────────────────────
    print("\n[Step 7] 保存回测结果...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # CSV 导出
    if SAVE_CSV:
        trades_path = os.path.join(OUTPUT_DIR, f'trades_{run_id}.csv')
        equity_path = os.path.join(OUTPUT_DIR, f'equity_{run_id}.csv')

        if not trades_df.empty:
            trades_df.to_csv(trades_path, index=False, encoding='utf-8-sig')
            print(f"  交易记录: {trades_path}")
        if not equity_df.empty:
            equity_df.to_csv(equity_path, index=False, encoding='utf-8-sig')
            print(f"  每日净值: {equity_path}")

        # 指标摘要
        import json
        metrics_path = os.path.join(OUTPUT_DIR, f'metrics_{run_id}.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"  绩效指标: {metrics_path}")

    # 数据库保存
    if db_ok:
        save_backtest_results(
            run_id, metrics, trades_df, equity_df,
            backtest_dates[0], backtest_dates[-1]
        )

    # ── 完成 ────────────────────────────────────────────────
    total_time = time.time() - t0
    print(f"\n{'='*64}")
    print(f"  回测全部完成!")
    print(f"  总耗时: {total_time:.1f}秒")
    print(f"  输出目录: {os.path.abspath(OUTPUT_DIR)}")
    print(f"{'='*64}\n")

    # 清理缓存
    clear_cache()

    return metrics


if __name__ == "__main__":
    main()
