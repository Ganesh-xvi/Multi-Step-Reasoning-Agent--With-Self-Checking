"""
Shared parsing helpers for LLM node outputs.
"""

from __future__ import annotations

import json
import re
from typing import Any

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks produced by reasoning models (e.g. Qwen)."""
    cleaned = _THINK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def extract_json(text: str) -> dict[str, Any]:
    """
    Extract the last valid JSON object from an LLM response.

    Checks fenced ```json blocks first, then raw JSON, then the last
    brace-delimited object in the cleaned text.
    """
    cleaned = strip_thinking(text)

    # 1. Try fenced code blocks (take the last match in case examples were echoed)
    fenced_matches = _JSON_FENCE_RE.findall(cleaned)
    for candidate in reversed(fenced_matches):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 2. Try parsing the entire cleaned text
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 3. Fallback: scan from the last '{' to the last '}'
    start = cleaned.rfind("{")
    end = cleaned.rfind("}")
    while start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        start = cleaned.rfind("{", 0, start)

    return {}
