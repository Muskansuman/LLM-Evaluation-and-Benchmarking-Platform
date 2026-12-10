"""Deterministic instruction/format constraint checkers."""
from __future__ import annotations

import json
import re


def _json_answer(text: str):
    try:
        obj = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(obj, dict) and set(obj) == {"answer"} and isinstance(obj["answer"], str):
        return obj["answer"]
    return None


def check_constraint(text: str, constraint: dict) -> bool:
    text = text or ""
    ctype, value = constraint.get("type"), constraint.get("value")
    if ctype == "json":
        return _json_answer(text) is not None
    if ctype == "uppercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if ctype == "max_words":
        n = len(text.split())
        return 0 < n <= int(value)
    if ctype == "prefix":
        return text.strip().startswith(str(value))
    if ctype == "bullet":
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        return len(lines) == 1 and re.match(r"^\s*[-*] \S", lines[0]) is not None
    raise ValueError(f"unknown constraint type {ctype!r}")


def extract_answer(text: str, constraint: dict | None) -> str:
    """Strip the formatting wrapper so answer content can be scored separately."""
    text = (text or "").strip()
    ctype = (constraint or {}).get("type")
    if ctype == "json":
        ans = _json_answer(text)
        return ans if ans is not None else text
    if ctype == "prefix":
        return re.sub(r"^\s*answer:\s*", "", text, flags=re.I)
    if ctype == "bullet":
        return re.sub(r"^\s*[-*]\s+", "", text)
    return text
