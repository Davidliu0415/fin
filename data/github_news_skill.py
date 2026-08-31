"""RSS + VADER market-news sentiment skill.

The implementation is inspired by the open-source
ShaonINT/breaking_news_market_sentiment project pattern: collect finance RSS
items, score headlines with VADER, and expose compact sentiment signals. It
does not vendor or copy code from that repository.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import requests

from config import (
    NEWS_RSS_SOURCES,
    NEWS_RSS_TIMEOUT,
    NEWS_SKILL_ENABLED,
    NEWS_SKILL_WEIGHT,
)


_cache: dict[str, list[dict]] = {}
_vader = None


@dataclass(frozen=True)
class SentimentResult:
    score: float
    label: str
    items: list[dict]
    source: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "label": self.label,
            "items": self.items,
            "source": self.source,
            "detail": self.detail,
        }


def enhance_stock_sentiment(
    ts_code: str,
    stock_name: str,
    local_news: list[dict],
    local_score: Optional[float] = None,
    n: int = 5,
) -> dict:
    """Blend existing Chinese stock-news sentiment with RSS/VADER when relevant."""
    from data.news_fetcher import calc_news_sentiment, format_news_for_report

    if local_score is None:
        local_score = calc_news_sentiment(local_news)
    local_score = _clip_score(local_score)

    if not NEWS_SKILL_ENABLED:
        return SentimentResult(
            score=local_score,
            label=sentiment_label(local_score),
            items=local_news[:n],
            source="local_cn",
            detail=format_news_for_report(local_news, max_items=min(3, n)),
        ).to_dict()

    keywords = _stock_keywords(ts_code, stock_name)
    rss_items = fetch_rss_news(n=n, keywords=keywords)
    rss_score = vader_sentiment(rss_items) if rss_items else None
    blended = _blend(local_score, rss_score)
    items = _merge_news(local_news, rss_items, n)

    return SentimentResult(
        score=blended,
        label=sentiment_label(blended),
        items=items,
        source="local_cn+github_rss_vader" if rss_items else "local_cn",
        detail=format_news_for_report(items, max_items=min(3, n)),
    ).to_dict()


def get_market_news_skill(existing_news: Optional[list[dict]] = None, n: int = 20) -> dict:
    """Return blended market sentiment from existing Chinese news and RSS/VADER."""
    from data.news_fetcher import calc_news_sentiment

    existing_news = existing_news or []
    local_score = calc_news_sentiment(existing_news) if existing_news else 0.5
    rss_items = fetch_rss_news(n=n)
    rss_score = vader_sentiment(rss_items) if rss_items else None
    score = _blend(local_score, rss_score)
    items = _merge_news(existing_news, rss_items, n)

    return SentimentResult(
        score=score,
        label=sentiment_label(score),
        items=items,
        source="local_cn+github_rss_vader" if rss_items else "local_cn",
        detail=f"local={local_score:.2f}; rss={rss_score:.2f}" if rss_score is not None else f"local={local_score:.2f}",
    ).to_dict()


def fetch_rss_news(n: int = 20, keywords: Optional[Iterable[str]] = None) -> list[dict]:
    """Fetch finance RSS headlines and optionally filter them by keywords."""
    if not NEWS_SKILL_ENABLED or not NEWS_RSS_SOURCES:
        return []

    keyword_list = [k.lower() for k in (keywords or []) if k]
    cache_key = f"rss:{n}:{'|'.join(keyword_list)}"
    if cache_key in _cache:
        return _cache[cache_key]

    feedparser = _import_feedparser()
    if feedparser is None:
        return []

    results: list[dict] = []
    seen: set[str] = set()
    for url in NEWS_RSS_SOURCES:
        for item in _fetch_one_feed(feedparser, url):
            text = f"{item.get('title', '')} {item.get('summary', '')}".lower()
            if keyword_list and not any(k in text for k in keyword_list):
                continue
            title = str(item.get("title", "")).strip()
            if not title or title in seen:
                continue
            seen.add(title)
            results.append(item)
            if len(results) >= n:
                _cache[cache_key] = results
                return results

    _cache[cache_key] = results
    return results


def vader_sentiment(news_list: list[dict]) -> float:
    if not news_list:
        return 0.5
    analyzer = _get_vader()
    if analyzer is None:
        return 0.5

    scores = []
    for item in news_list:
        text = f"{item.get('title', '')}. {item.get('summary', '')}".strip()
        if not text:
            continue
        compound = analyzer.polarity_scores(text)["compound"]
        scores.append((compound + 1.0) / 2.0)
    if not scores:
        return 0.5
    return _clip_score(sum(scores) / len(scores))


def sentiment_label(score: float) -> str:
    score = _clip_score(score)
    if score >= 0.65:
        return "正面"
    if score <= 0.35:
        return "负面"
    return "中性"


def _fetch_one_feed(feedparser, url: str) -> list[dict]:
    try:
        resp = requests.get(
            url,
            timeout=NEWS_RSS_TIMEOUT,
            headers={
                "User-Agent": "Mozilla/5.0 fin-quant-news-skill/1.0",
                "Accept": "application/rss+xml, application/xml, text/xml, */*",
            },
        )
        resp.raise_for_status()
        parsed = feedparser.parse(resp.content)
    except Exception:
        return []

    feed_title = str(getattr(parsed, "feed", {}).get("title", "") or "RSS").strip()
    items = []
    for entry in getattr(parsed, "entries", []) or []:
        title = str(entry.get("title", "")).strip()
        if not title:
            continue
        items.append({
            "title": title,
            "summary": _strip_html(str(entry.get("summary", "") or entry.get("description", ""))),
            "time": str(entry.get("published", "") or entry.get("updated", "")),
            "source": feed_title,
            "url": str(entry.get("link", "")),
        })
    return items


def _merge_news(primary: list[dict], fallback: list[dict], n: int) -> list[dict]:
    merged: list[dict] = []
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


def _stock_keywords(ts_code: str, stock_name: str) -> list[str]:
    code_num = str(ts_code or "").split(".")[0]
    keywords = [stock_name, code_num, ts_code]
    return [str(k).strip() for k in keywords if str(k).strip()]


def _blend(local_score: float, rss_score: Optional[float]) -> float:
    local_score = _clip_score(local_score)
    if rss_score is None:
        return local_score
    weight = max(0.0, min(1.0, float(NEWS_SKILL_WEIGHT)))
    return _clip_score(local_score * (1.0 - weight) + _clip_score(rss_score) * weight)


def _clip_score(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.5


def _strip_html(text: str) -> str:
    import re

    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _import_feedparser():
    try:
        import feedparser

        return feedparser
    except ImportError:
        return None


def _get_vader():
    global _vader
    if _vader is not None:
        return _vader
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        return None
    _vader = SentimentIntensityAnalyzer()
    return _vader
