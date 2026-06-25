"""Utilities for parsing LLM JSON output."""

from __future__ import annotations

import json
import re
from typing import Any


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse JSON from a model response that may contain markdown fences."""
    content = text.strip()
    fenced = _FENCED_JSON_RE.search(content)
    if fenced:
        content = fenced.group(1).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start_candidates = [idx for idx in (content.find("["), content.find("{")) if idx != -1]
        if not start_candidates:
            raise
        start = min(start_candidates)
        end = max(content.rfind("]"), content.rfind("}"))
        if end <= start:
            raise
        return json.loads(content[start : end + 1])


def _truncate_repr(value: Any, limit: int = 400) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def ensure_json_array(
    value: Any,
    key_candidates: tuple[str, ...] = (
        "items",
        "results",
        "findings",
        "threat_models",
        "vulnerabilities",
        "evaluations",
        "data",
        "output",
    ),
) -> list[dict[str, Any]]:
    """Normalize a parsed JSON value into a list of objects."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]

    if isinstance(value, dict):
        if not value:
            return []

        for key in key_candidates:
            nested = value.get(key)
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]

        list_values = [nested for nested in value.values() if isinstance(nested, list)]
        if len(list_values) == 1:
            return [item for item in list_values[0] if isinstance(item, dict)]

        if "requirement_id" in value:
            return [value]

    raise ValueError(
        "Expected a JSON array of objects. "
        f"Received type={type(value).__name__}, value={_truncate_repr(value)}"
    )


def ensure_json_object(value: Any) -> dict[str, Any]:
    """Normalize a parsed JSON value into an object."""
    if isinstance(value, dict):
        return value
    raise ValueError("Expected a JSON object.")
