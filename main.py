# main.py — 入口：量化选股 + 复盘机制 + 新闻情感 + 大模型智能分析 + 报告输出  v5.0
import sys
import time
from strategy.short_strategy import run_strategy
from strategy.quant_invest_picker import generate_quant_investment_plan
from llm.llm_analyzer import get_advice, generate_buy_plan
from report.generate_report import generate_report
from config import LLM_PROVIDER, LLM_MODEL


def main():
    t0 = time.time()

    print("\n" + "=" * 76)
    print("  A 股短线量化 + 复盘反馈 + 新闻情感 + 大模型智能选股系统  v5.0")
    print(f"  LLM: {LLM_PROVIDER.upper()}  模型: {LLM_MODEL}")
    print("  数据: 60日历史行情 + 5日资金流向 + 龙虎榜 + 实时新闻 + 历史复盘ML修正")
    print("=" * 76 + "\n")

    # ── Step 0: 初始化数据库 ──────────────────────────────────
    ml_corrector = _init_db_and_ml()

    # ── Step 1: 量化策略选股（含 ML 修正） ───────────────────
    try:
        selected = run_strategy(ml_corrector=ml_corrector)
    except Exception as e:
        print(f"\n[错误] 策略执行失败: {e}")
        print("请检查 Tushare Token、网络连接、积分权限（需 2000 分）。")
        sys.exit(1)

    if selected.empty:
        print("\n今日无符合条件的短线候选股票，程序退出。")
        sys.exit(0)

    # 先保存今日推荐，避免后续 AI / 报告阶段异常导致明日无复盘记录。
    _save_today_recommendations(selected)

    t1 = time.time()
    print(f"\n[耗时] 量化选股 + 新闻爬取阶段: {t1 - t0:.1f} 秒")

    # ── Step 1.5: 纯量化三强优选（不调用大模型）──────────────
    CAPITAL = 30000.0
    quant_plan = generate_quant_investment_plan(selected, capital=CAPITAL, top_n=3)
    _print_quant_plan(quant_plan, CAPITAL)

    # ── Step 2: 大模型逐股分析 ───────────────────────────────
    print(f"\n[AI] 对 {len(selected)} 只股票进行大模型分析（含新闻）...")
    print(f"     {LLM_PROVIDER.upper()} / {LLM_MODEL}")
    print("-" * 72)

    analyses = []
    for i, (_, row) in enumerate(selected.iterrows(), 1):
        ts_code = row.get('ts_code', '?')
        print(f"  [{i}/{len(selected)}] {ts_code} ...", end="", flush=True)

        result = get_advice(row, debug=False)
        rec = result.get("推荐", "N/A")
        conf = result.get("信心度", "-")
        err = result.get("error", "")
        stars = "★" * int(conf) if isinstance(conf, int) and conf > 0 else str(conf)

        if err:
            print(f"  {rec}  [{err[:35]}]")
        else:
            print(f"  {rec} ({stars})")

        analyses.append(result)

    t2 = time.time()
    print(f"\n[耗时] AI 分析阶段: {t2 - t1:.1f} 秒")

    # ── Step 2.5: 大模型生成买入计划（3 万本金分配） ────────
    print(f"\n[AI] 正在生成买入计划（本金 {CAPITAL:,.0f} 元）...")
    print("-" * 72)
    buy_plan = generate_buy_plan(selected, analyses, capital=CAPITAL, debug=False)
    _print_buy_plan(buy_plan, CAPITAL)

    t25 = time.time()
    print(f"\n[耗时] 买入计划生成: {t25 - t2:.1f} 秒")

    # ── Step 3: 完整报告（含复盘结果） ──────────────────────
    print("\n" + "=" * 76)
    print("  生成完整报告...")
    print("=" * 76 + "\n")

    market_news = selected.attrs.get('market_news', [])
    market_sentiment = selected.attrs.get('market_sentiment', 0.5)
    review_data = _REVIEW_CACHE.get('data', {})

    generate_report(
        selected, analyses,
        market_news=market_news,
        market_sentiment=market_sentiment,
        review_data=review_data,
        ml_corrector=ml_corrector,
        quant_plan=quant_plan,
        buy_plan=buy_plan,
        capital=CAPITAL,
    )

    print(f"\n[总耗时] {time.time() - t0:.1f} 秒")
    print("程序执行完毕。")


# ============================================================
# 辅助: 数据库初始化 + 复盘 + ML 训练
# ============================================================

def _init_db_and_ml():
    """
    初始化 MySQL、执行昨日复盘、训练 ML 修正模型。
    任何环节失败都不中断主流程，返回 None 或未训练的 MLCorrector。
    """
    from strategy.ml_corrector import MLCorrector

    # 尝试导入数据库模块
    try:
        from data.db_manager import (
            init_db,
            get_all_reviewed_records,
            MYSQL_OK,
        )
    except ImportError as e:
        print(f"[DB] 跳过复盘模块: {e}")
        return None

    if not MYSQL_OK:
        print("[DB] mysql-connector-python 未安装，跳过复盘与 ML 修正")
        print("     安装命令: pip install mysql-connector-python")
        return None

    # ── 初始化数据库 ─────────────────────────────────────────
    print("[Step 0] 初始化数据库...")
    ok = init_db()
    if not ok:
        print("[DB] 数据库初始化失败，跳过复盘与 ML 修正")
        return None

    # ── 执行昨日复盘 ─────────────────────────────────────────
    from data.data_fetcher import get_last_trade_date
    from strategy.backtest_review import run_review

    try:
        today = get_last_trade_date()
        review_df = run_review(today)
    except Exception as e:
        print(f"[复盘] 复盘执行异常: {e}，继续主流程")
        review_df = None

    # ── 训练 ML 修正模型 ─────────────────────────────────────
    print("\n[ML] 加载历史复盘数据，训练 ML 修正模型...")
    corrector = MLCorrector()
    try:
        history_df = get_all_reviewed_records()
        corrector.train(history_df)
    except Exception as e:
        print(f"[ML] 训练异常: {e}，将跳过 ML 修正")

    # 把复盘结果挂到全局，供报告使用
    if review_df is not None and not review_df.empty:
        from strategy.backtest_review import review_df_to_dict
        _REVIEW_CACHE['data'] = review_df_to_dict(review_df)

    return corrector


# 全局缓存（在 Step 0 与 Step 3 之间传递复盘结果，无需改动 run_strategy 签名）
_REVIEW_CACHE: dict = {}


def _save_today_recommendations(selected):
    """将今日推荐的 10 只股票写入 MySQL，供明日复盘使用。"""
    try:
        from data.db_manager import save_recommendations, MYSQL_OK
        from data.data_fetcher import get_last_trade_date, get_stock_names
    except ImportError:
        return

    if not MYSQL_OK:
        return

    try:
        if selected is not None and not selected.empty and 'trade_date' in selected.columns:
            trade_date = str(selected.iloc[0].get('trade_date') or '')
        else:
            trade_date = ''
        if not trade_date:
            trade_date = get_last_trade_date()
        stock_name_map = get_stock_names()
        n = save_recommendations(selected, trade_date, stock_name_map)
        if n > 0:
            print(f"\n[DB] 今日 {n} 条推荐记录已存入数据库（交易日: {trade_date}）")
        else:
            print(f"\n[DB] 今日推荐已存在，无需重复写入（交易日: {trade_date}）")
    except Exception as e:
        print(f"\n[DB] 保存推荐记录失败: {e}")


def _print_quant_plan(plan: dict, capital: float):
    """在终端打印纯量化三强优选。"""
    items = plan.get("items", [])
    print(f"\n{'=' * 76}")
    print(f"  纯量化三强优选（不调用大模型）  可用本金: {capital:,.0f} 元")
    print(f"{'=' * 76}")

    if not items:
        print(f"  {plan.get('summary', '今日无量化优选标的')}")
        print(f"{'=' * 76}")
        return

    print(
        f"  {'#':<3} {'代码':<11} {'原排':>4} {'优选分':>7} "
        f"{'仓位':>6} {'金额(元)':>9} {'买入价区间':>17} "
        f"{'止损':>7} {'目标':>7} {'风险':>4}"
    )
    print("  " + "-" * 92)
    for p in items:
        print(
            f"  {p.get('rank', ''):<3} "
            f"{p.get('ts_code', ''):<11} "
            f"{p.get('原排名', 0):>4} "
            f"{p.get('量化优选分', 0):>7.4f} "
            f"{p.get('建议仓位', 0):>5.1f}% "
            f"{p.get('建议金额', 0):>9,} "
            f"{p.get('建议买入价', ''):>17} "
            f"{p.get('止损位', ''):>7} "
            f"{p.get('目标位', ''):>7} "
            f"{p.get('风险等级', ''):>4}"
        )
        print(f"      条件: {p.get('买入条件', '')}")
        print(f"      理由: {p.get('核心理由', '')}")

    print(f"\n  策略说明: {plan.get('summary', '')}")
    print(f"  风险提示: {plan.get('risk_tip', '')}")
    print(f"{'=' * 76}")


def _print_buy_plan(plan: dict, capital: float):
    """在终端打印买入计划摘要。"""
    err = plan.get("error", "")
    if err:
        print(f"  [买入计划] 生成失败: {err}")
        return

    portfolio = plan.get("portfolio", [])
    cash_pct  = plan.get("空仓比例", 0)
    summary   = plan.get("总结", "")
    risk_tip  = plan.get("风险提示", "")

    print(f"\n{'=' * 72}")
    print(f"  今日买入计划  （可用本金: {capital:,.0f} 元）")
    print(f"{'=' * 72}")

    if not portfolio:
        print("  大模型建议今日不操作，持币观望。")
    else:
        total_allocated = sum(p.get("建议金额", 0) for p in portfolio)
        print(
            f"  {'代码':<12} {'仓位':>5} {'金额(元)':>9} "
            f"{'参考买入价':>12} {'止损位':>8} {'目标位':>8}  理由"
        )
        print("  " + "-" * 80)
        for p in portfolio:
            print(
                f"  {p.get('ts_code', ''):<12} "
                f"{p.get('仓位比例', 0):>4}% "
                f"{p.get('建议金额', 0):>9,} "
                f"{str(p.get('参考买入价', '')):>12} "
                f"{str(p.get('止损位', '')):>8} "
                f"{str(p.get('目标位', '')):>8}  "
                f"{p.get('理由', '')}"
            )
        print(f"\n  建仓合计: {total_allocated:,} 元  |  空仓留存: {cash_pct}%"
              f"（约 {capital * cash_pct / 100:,.0f} 元）")

    print(f"\n  策略总结: {summary}")
    print(f"  风险提示: {risk_tip}")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
