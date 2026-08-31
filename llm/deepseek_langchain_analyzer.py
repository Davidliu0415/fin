"""DeepSeek model analysis built on LangChain.

This module intentionally reuses the prompt builders and JSON validators from
``llm_analyzer`` so provider switching does not change the public result shape.
"""
from __future__ import annotations

import os
from typing import Any

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_TIMEOUT,
)


SYSTEM_PROMPT = "你是专业A股短线量化分析师，只输出合法JSON。"


def get_deepseek_status() -> dict:
    return {
        "provider": "deepseek",
        "model": DEEPSEEK_MODEL,
        "base_url": DEEPSEEK_BASE_URL,
        "configured": bool(DEEPSEEK_API_KEY),
    }


def get_deepseek_advice(stock: Any, debug: bool = False) -> dict:
    from llm.llm_analyzer import _build_prompt, _error_result, _parse_response

    try:
        prompt = _build_prompt(stock)
        raw = call_deepseek_text(prompt, max_tokens=900, temperature=0.2, debug=debug)
        parsed = _parse_response(raw)
        parsed["raw"] = raw
        return parsed
    except Exception as e:
        return _error_result(f"DeepSeek/LangChain 调用异常: {e}")


def generate_deepseek_buy_plan(
    selected,
    analyses: list,
    capital: float = 30000.0,
    debug: bool = False,
) -> dict:
    from llm.llm_analyzer import _build_plan_prompt, _parse_plan_response, _plan_error

    try:
        prompt = _build_plan_prompt(selected, analyses, capital)
        raw = call_deepseek_text(prompt, max_tokens=1400, temperature=0.2, debug=debug)
        return _parse_plan_response(raw, capital)
    except Exception as e:
        return _plan_error(f"DeepSeek/LangChain 调用异常: {e}")


def call_deepseek_text(
    prompt: str,
    max_tokens: int = 900,
    temperature: float = 0.2,
    debug: bool = False,
) -> str:
    llm = _make_chat_model(max_tokens=max_tokens, temperature=temperature)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", prompt),
    ]
    response = llm.invoke(messages)
    content = response.content
    if isinstance(content, list):
        text = "".join(_content_part_to_text(part) for part in content)
    else:
        text = str(content)
    if debug:
        print("\n[DeepSeek Raw]\n" + text)
    return text


def _make_chat_model(max_tokens: int, temperature: float):
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY")

    try:
        from langchain_deepseek import ChatDeepSeek
    except ImportError as e:
        raise RuntimeError("未安装 langchain-deepseek，请先执行 pip install -r requirements.txt") from e

    os.environ.setdefault("DEEPSEEK_API_KEY", DEEPSEEK_API_KEY)

    kwargs = {
        "model": DEEPSEEK_MODEL,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "timeout": LLM_TIMEOUT,
        "max_retries": 2,
    }
    # The official integration uses DeepSeek's hosted endpoint by default. Keep
    # a configured base URL in env for compatibility with OpenAI-compatible forks.
    if DEEPSEEK_BASE_URL:
        os.environ.setdefault("DEEPSEEK_API_BASE", DEEPSEEK_BASE_URL)
    return ChatDeepSeek(**kwargs)


def _content_part_to_text(part: Any) -> str:
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        return str(part.get("text") or part.get("content") or "")
    return str(part)
