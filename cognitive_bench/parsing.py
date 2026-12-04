"""Deterministic answer extraction and language-integrity helpers."""

from __future__ import annotations

import fractions
import json
import re
from typing import Any


def extract_final_answer(text: str) -> str:
    """Extract the last `FINAL_ANSWER: ...` line, falling back to the last non-empty line."""
    matches = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _scan_balanced_json(text: str, open_ch: str, close_ch: str, expected_type: type) -> Any | None:
    """Find the last valid top-level JSON value delimited by open_ch/close_ch (handles nesting & strings)."""
    found: list[Any] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != open_ch:
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        end_idx = -1
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        end_idx = j
                        break
        if end_idx != -1:
            snippet = text[i : end_idx + 1]
            try:
                obj = json.loads(snippet)
                if isinstance(obj, expected_type):
                    found.append(obj)
                    i = end_idx + 1
                    continue
            except Exception:
                pass
        i += 1
    return found[-1] if found else None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid top-level JSON object from fenced blocks or raw text."""
    blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    for cand in reversed(blocks):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            sub = _scan_balanced_json(cand, "{", "}", dict)
            if sub is not None:
                return sub
    return _scan_balanced_json(text, "{", "}", dict)


def extract_json_list(text: str) -> list[Any] | None:
    """Extract the last valid top-level JSON array from fenced blocks or raw text."""
    blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S)
    for cand in reversed(blocks):
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                return obj
        except Exception:
            sub = _scan_balanced_json(cand, "[", "]", list)
            if sub is not None:
                return sub
    return _scan_balanced_json(text, "[", "]", list)


def parse_number(s: str) -> fractions.Fraction | None:
    cleaned = s.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    cleaned = re.sub(r"^\*\*|\*\*$", "", cleaned).strip().rstrip(".")
    m = re.search(r"(-?\d+\s*/\s*\d+|-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return None
    tok = m.group(1).replace(" ", "")
    try:
        return fractions.Fraction(tok)
    except Exception:
        return None


def check_language_integrity(text: str) -> tuple[bool, str]:
    """Flag severe repetition loops or unexpected non-Latin gibberish collapse."""
    if not text or len(text) < 40:
        return True, "ok"
    # 1. N-gram repetition loop check (same 5-word window repeated >= 6 times)
    words = re.findall(r"\S+", text.lower())
    if len(words) >= 35:
        seen: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 4):
            gram = tuple(words[i : i + 5])
            seen[gram] = seen.get(gram, 0) + 1
            if seen[gram] >= 6:
                return False, "repetition_loop"
    # 2. Unexpected CJK / Cyrillic bleed (>15% of characters in English benchmark)
    non_latin = sum(
        1 for ch in text if ("\u4e00" <= ch <= "\u9fff") or ("\u0400" <= ch <= "\u04ff")
    )
    if non_latin >= 12 and (non_latin / max(1, len(text))) > 0.15:
        return False, "script_bleed"
    return True, "ok"
