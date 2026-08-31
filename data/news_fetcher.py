# data/news_fetcher.py — 财经新闻爬虫（多源 + 情感分析）
# 数据源: 东方财富 / 新浪财经（公开接口，无需登录）
# 情感分析: A股语境关键词词典（离线，快速稳定，无需额外LLM调用）

from __future__ import annotations

import json
import random
import re
import time
from typing import Dict, List, Optional

import requests

# ──────────────────────────────────────────────────────────────
# 模块级缓存（避免同一运行内重复爬取）
# ──────────────────────────────────────────────────────────────
_cache: dict = {}
_TIMEOUT = 8  # 每次 HTTP 请求超时秒数


# ============================================================
# A 股语境情感词典
# ============================================================

_POSITIVE_WORDS = [
    '利好', '涨停', '上涨', '增长', '盈利', '超预期', '突破', '新高',
    '扩产', '中标', '获批', '获奖', '合作', '签约', '回购', '分红', '送股',
    '业绩增长', '营收增长', '净利润增长', '政策支持', '受益',
    '看好', '强势', '放量', '资金流入', '机构增持', '大幅增长',
    '超额完成', '创纪录', '战略布局', '领先', '创新高',
    '订单', '中签', '减税', '补贴', '拉升', '主力买入',
]

_NEGATIVE_WORDS = [
    '利空', '下跌', '亏损', '减少', '暴跌', '跌停', '风险', '警示',
    '违规', '处罚', '诉讼', '调查', '退市', '减持', '解禁', '债务',
    '裁员', '停产', '业绩下滑', '营收下滑', '净利润下滑', '亏损扩大',
    '质押', '爆仓', '债务违约', '负债', '拖欠', '信用风险',
    '被罚', '被查', '重大损失', '信息披露违规', '强制平仓', '资不抵债',
    '连续跌停', '跌破', '阴跌', '主力出货', '大跌', '熊市',
]

# 词典权重（部分高权重词）
_STRONG_POSITIVE = {'利好', '涨停', '超预期', '大幅增长', '创纪录', '回购', '中标'}
_STRONG_NEGATIVE = {'利空', '跌停', '亏损', '退市', '被查', '债务违约', '爆仓', '强制平仓'}


# ============================================================
# HTTP 工具
# ============================================================

def _default_headers(referer: str = "https://www.eastmoney.com/") -> dict:
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": referer,
    }


def _safe_get(
    url: str,
    params: dict = None,
    headers: dict = None,
    timeout: int = _TIMEOUT,
) -> Optional[requests.Response]:
    """带异常保护的 GET 请求，失败返回 None。"""
    try:
        resp = requests.get(
            url,
            params=params,
            headers=headers or _default_headers(),
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp
    except Exception:
        return None


def _merge_news(primary: List[Dict], fallback: List[Dict], n: int) -> List[Dict]:
    """Merge news lists while keeping order and de-duplicating by title."""
    merged: List[Dict] = []
    seen: set[str] = set()
    for item in [*(primary or []), *(fallback or [])]:
        title = str(item.get("title", "")).strip()
        if not title or title in seen:
            continue
        merged.append(item)
        seen.add(title)
        if len(merged) >= n:
            break
    return merged


# ============================================================
# 东方财富 — 个股新闻快讯搜索
# ============================================================

def _fetch_eastmoney_fast_news(keyword: str, n: int = 5) -> List[Dict]:
    """东方财富快讯搜索接口（主力接口）。"""
    url = "https://np-listapi.eastmoney.com/comm/web/getFastListInfo"
    params = {
        "client": "web",
        "biz": "web_news_search",
        "keyword": keyword,
        "pageSize": n,
        "pageIndex": 1,
        "_": int(time.time() * 1000),
    }
    resp = _safe_get(url, params=params)
    if resp is None:
        return []
    try:
        data = resp.json()
        items = (
            data.get("data", {}).get("fastInfoList", [])
            or data.get("data", {}).get("list", [])
            or []
        )
        result = []
        for item in items[:n]:
            title = (
                item.get("title")
                or item.get("Title")
                or item.get("content", "")[:50]
            )
            pub_time = item.get("showTime") or item.get("ShowTime") or ""
            if title:
                result.append(
                    {"title": title.strip(), "time": str(pub_time), "source": "东方财富"}
                )
        return result
    except Exception:
        return []


def _fetch_eastmoney_search_news(keyword: str, n: int = 5) -> List[Dict]:
    """东方财富 JSONP 新闻搜索接口（备用）。"""
    callback = f"jQuery_{random.randint(10**14, 10**15)}"
    param_obj = {
        "uid": "",
        "keyword": keyword,
        "type": ["cmsarticle"],
        "client": "web",
        "clientType": "web",
        "clientVersion": "curr",
        "param": {
            "cmsarticle": {
                "searchScope": "default",
                "sort": "default",
                "pageIndex": 1,
                "pageSize": n,
                "preTag": "",
                "postTag": "",
            }
        },
    }
    url = "https://search-api-web.eastmoney.com/search/jsonp"
    params = {
        "cb": callback,
        "param": json.dumps(param_obj, ensure_ascii=False),
        "_": int(time.time() * 1000),
    }
    resp = _safe_get(url, params=params)
    if resp is None:
        return []
    try:
        text = resp.text
        # 解析 JSONP: callback({...})
        match = re.search(r"\((\{.*\})\)\s*;?\s*$", text, re.DOTALL)
        if not match:
            return []
        data = json.loads(match.group(1))
        items = (
            data.get("data", {})
            .get("cmsarticle", {})
            .get("data", [])
        )
        result = []
        for item in items[:n]:
            title = item.get("title", "")
            if title:
                result.append(
                    {
                        "title": re.sub(r"<[^>]+>", "", title).strip(),
                        "time": item.get("datetime", ""),
                        "source": "东方财富",
                    }
                )
        return result
    except Exception:
        return []


# ============================================================
# 新浪财经 — 市场快讯 / 个股新闻
# ============================================================

def _fetch_sina_roll_news(lid: int = 2510, n: int = 15) -> List[Dict]:
    """
    新浪财经滚动新闻接口。
    lid=2510: 股票新闻  lid=2514: 沪深A股  lid=2516: 市场快讯
    """
    url = "https://feed.mix.sina.com.cn/api/roll/get"
    params = {
        "pageid": 153,
        "lid": lid,
        "num": n,
        "page": 1,
        "r": random.random(),
    }
    resp = _safe_get(
        url,
        params=params,
        headers=_default_headers("https://finance.sina.com.cn/"),
    )
    if resp is None:
        return []
    try:
        data = resp.json()
        items = data.get("result", {}).get("data", [])
        result = []
        for item in items[:n]:
            title = item.get("title", "")
            if title:
                result.append(
                    {
                        "title": title.strip(),
                        "time": item.get("ctime", ""),
                        "source": "新浪财经",
                    }
                )
        return result
    except Exception:
        return []


def _fetch_sina_stock_news(stock_name: str, n: int = 5) -> List[Dict]:
    """新浪财经股票关键词搜索（备用）。"""
    url = "https://interface.sina.cn/news/wap/search/search.d.json"
    params = {
        "q": stock_name,
        "c": "news",
        "num": n,
        "page": 1,
    }
    resp = _safe_get(
        url,
        params=params,
        headers=_default_headers("https://finance.sina.com.cn/"),
    )
    if resp is None:
        return []
    try:
        data = resp.json()
        items = (
            data.get("result", {}).get("data", [])
            or data.get("data", [])
            or []
        )
        result = []
        for item in items[:n]:
            title = item.get("title", "") or item.get("t", "")
            if title:
                result.append(
                    {
                        "title": re.sub(r"<[^>]+>", "", title).strip(),
                        "time": item.get("ctime", ""),
                        "source": "新浪财经",
                    }
                )
        return result
    except Exception:
        return []


# ============================================================
# 腾讯证券 — 个股公告与新闻（备用来源）
# ============================================================

def _fetch_tencent_stock_news(ts_code: str, n: int = 5) -> List[Dict]:
    """腾讯证券个股新闻接口（备用）。"""
    # ts_code: '000001.SZ' -> '000001'
    code_num = ts_code.split(".")[0]
    url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfeed/getFeed"
    params = {
        "code": code_num,
        "type": 0,
        "count": n,
        "action": 0,
    }
    resp = _safe_get(
        url,
        params=params,
        headers=_default_headers("https://finance.qq.com/"),
    )
    if resp is None:
        return []
    try:
        data = resp.json()
        items = data.get("data", {}).get("feed", []) or []
        result = []
        for item in items[:n]:
            title = item.get("title", "")
            if title:
                result.append(
                    {
                        "title": title.strip(),
                        "time": item.get("datetime", ""),
                        "source": "腾讯证券",
                    }
                )
        return result
    except Exception:
        return []


# ============================================================
# 对外接口
# ============================================================

def get_stock_news(ts_code: str, stock_name: str = "", n: int = 5) -> List[Dict]:
    """
    获取个股相关新闻（多源降级策略）。

    参数:
        ts_code    : '000001.SZ'
        stock_name : '平安银行'（可为空，自动使用代码数字部分）
        n          : 最多返回条数

    返回:
        [{'title': '...', 'time': '...', 'source': '...'}, ...]
        失败时返回 []
    """
    cache_key = f"news_{ts_code}"
    if cache_key in _cache:
        return _cache[cache_key]

    keyword = stock_name if stock_name else ts_code.split(".")[0]

    # 来源 1: 东方财富快讯搜索
    news = _fetch_eastmoney_fast_news(keyword, n)

    # 来源 2: 东方财富 JSONP 搜索
    if len(news) < 2:
        news = _merge_news(news, _fetch_eastmoney_search_news(keyword, n), n)

    # 来源 3: 新浪财经搜索
    if len(news) < 2 and stock_name:
        news = _merge_news(news, _fetch_sina_stock_news(stock_name, n), n)

    # 来源 4: 腾讯证券
    if len(news) < 2:
        news = _merge_news(news, _fetch_tencent_stock_news(ts_code, n), n)

    _cache[cache_key] = news
    return news


def get_market_news(n: int = 20) -> List[Dict]:
    """
    获取当日 A 股市场整体财经快讯（用于判断大盘情绪）。

    返回:
        [{'title': '...', 'time': '...', 'source': '...'}, ...]
    """
    cache_key = "market_news"
    if cache_key in _cache:
        return _cache[cache_key]

    # 来源 1: 新浪财经市场快讯 (lid=2516)
    news = _fetch_sina_roll_news(lid=2516, n=n)

    # 来源 2: 新浪财经股票新闻 (lid=2510)
    if len(news) < n:
        news = _merge_news(news, _fetch_sina_roll_news(lid=2510, n=n), n)

    # 来源 3: 东方财富"A股"关键词搜索
    if len(news) < n:
        news = _merge_news(news, _fetch_eastmoney_fast_news("A股", n), n)

    _cache[cache_key] = news
    return news


# ============================================================
# 情感分析
# ============================================================

def calc_news_sentiment(news_list: List[Dict]) -> float:
    """
    对新闻标题列表计算情感得分，返回 [0.0, 1.0]。
    0.5 = 中性，> 0.6 偏正面，< 0.4 偏负面。

    采用加权关键词法，强权重词贡献更大，无需 LLM 调用。
    """
    if not news_list:
        return 0.5

    total_score = 0.0
    total_weight = 0

    for item in news_list:
        title = item.get("title", "")
        if not title:
            continue

        pos_score = 0.0
        neg_score = 0.0

        for w in _POSITIVE_WORDS:
            if w in title:
                pos_score += 2.0 if w in _STRONG_POSITIVE else 1.0

        for w in _NEGATIVE_WORDS:
            if w in title:
                neg_score += 2.0 if w in _STRONG_NEGATIVE else 1.0

        net = pos_score - neg_score
        total_score += net
        total_weight += 1

    if total_weight == 0:
        return 0.5

    # 平均净分 [-4, +4] → 归一化到 [0, 1]
    avg = total_score / total_weight
    normalized = (avg + 4) / 8
    return float(max(0.0, min(1.0, normalized)))


def sentiment_label(score: float) -> str:
    """将 [0,1] 情感分转换为可读标签。"""
    if score >= 0.65:
        return "正面"
    elif score <= 0.35:
        return "负面"
    else:
        return "中性"


def format_news_for_prompt(news_list: List[Dict], max_items: int = 5) -> str:
    """将新闻列表格式化为 LLM prompt 可用的字符串。"""
    if not news_list:
        return "  暂无相关新闻"
    lines = []
    for item in news_list[:max_items]:
        t = item.get("time", "")
        title = item.get("title", "")
        lines.append(f"  • {title}" + (f"（{t}）" if t else ""))
    return "\n".join(lines)


def format_news_for_report(news_list: List[Dict], max_items: int = 3) -> str:
    """将新闻列表格式化为报告可用的单行字符串。"""
    if not news_list:
        return "暂无"
    titles = [item.get("title", "") for item in news_list[:max_items] if item.get("title")]
    return " | ".join(titles) if titles else "暂无"
