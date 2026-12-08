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


def check_language_integrity(text: str, *, is_reasoning: bool = False) -> tuple[bool, str]:
    """Flag severe repetition loops or unexpected non-Latin gibberish collapse.

    When `is_reasoning=True`, uses a degenerate-loop detector tuned for long
    chain-of-thought scratchpads so normal multi-step phrasing ("apply rule A to
    the current...") does not trigger false-positive repetition flags.
    """
    if not text or len(text) < 40:
        return True, "ok"
    words = re.findall(r"\S+", text.lower())

    # 1a. Consecutive stuck-loop check (phase-independent, O(N) per period):
    # - Single alphabetic word repeated >= 12 times consecutively ("wait wait wait ...")
    # - Multi-word phrase of period 3..12 containing >= 2 alphabetic & >= 2 distinct words
    #   repeated >= 5 times back-to-back (ignores numeric matrices and markdown tables)
    n_words = len(words)
    if n_words >= 12:
        run = 1
        for i in range(1, n_words):
            if words[i] == words[i - 1] and any(c.isalpha() for c in words[i]):
                run += 1
                if run >= 12:
                    return False, "repetition_loop"
            else:
                run = 1

    if n_words >= 15:
        for p in range(3, 13):
            if n_words < 5 * p:
                break
            match_run = 0
            need = 4 * p  # 1 original + 4 consecutive matching copies = 5x back-to-back
            for i in range(p, n_words):
                if words[i] == words[i - p]:
                    match_run += 1
                    if match_run >= need:
                        pat = words[i - p + 1 : i + 1]
                        if (
                            len(set(pat)) >= 2
                            and sum(1 for w in pat if any(c.isalpha() for c in w)) >= 2
                        ):
                            return False, "repetition_loop"
                else:
                    match_run = 0

    # 1b. Global n-gram repetition check (stricter on final content, higher threshold inside <think>)
    win = 8 if is_reasoning else 5
    limit = 10 if is_reasoning else 6
    min_words = 60 if is_reasoning else 35
    if n_words >= min_words:
        seen: dict[tuple[str, ...], int] = {}
        for i in range(n_words - (win - 1)):
            gram = tuple(words[i : i + win])
            # Ignore pure-punctuation / numeric / markdown-table spans
            if sum(1 for w in gram if any(c.isalpha() for c in w)) < 2:
                continue
            seen[gram] = seen.get(gram, 0) + 1
            if seen[gram] >= limit:
                return False, "repetition_loop"

    # 2. Unexpected CJK / Cyrillic bleed (>15% of characters in English benchmark)
    non_latin = sum(
        1 for ch in text if ("\u4e00" <= ch <= "\u9fff") or ("\u0400" <= ch <= "\u04ff")
    )
    if non_latin >= 12 and (non_latin / max(1, len(text))) > 0.15:
        return False, "script_bleed"
    return True, "ok"


def check_turn_integrity(content: str, reasoning: str) -> tuple[bool, str]:
    """Run separate integrity checks on final assistant content and optional reasoning trace."""
    ok_c, reason_c = check_language_integrity(content, is_reasoning=False)
    if not ok_c:
        return False, reason_c
    ok_r, reason_r = check_language_integrity(reasoning, is_reasoning=True)
    if not ok_r:
        return False, reason_r
    return True, "ok"
