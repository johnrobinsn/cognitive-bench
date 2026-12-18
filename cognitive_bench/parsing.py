"""Deterministic answer extraction and language-integrity helpers."""

from __future__ import annotations

import fractions
import json
import re
import unicodedata
from typing import Any


def _strip_edge_emojis(s: str) -> str:
    """Strip leading/trailing Unicode emojis, pictographs, variation selectors, and ZWJ (non-ASCII symbols only)."""
    def _is_deco(ch: str) -> bool:
        if ord(ch) < 0x2000:
            return False
        cat = unicodedata.category(ch)
        return cat in ("So", "Cf", "Mn") or ch in ("\u200d", "\ufe0e", "\ufe0f")

    i, j = 0, len(s)
    while i < j and (_is_deco(s[i]) or s[i].isspace()):
        i += 1
    while j > i and (_is_deco(s[j - 1]) or s[j - 1].isspace()):
        j -= 1
    return s[i:j]


def _unwrap_latex_cmd(s: str, cmd: str) -> str:
    """Unwrap an outer LaTeX command like \\boxed{...} or \\text{...} with balanced braces."""
    prefix = f"\\{cmd}"
    if not s.startswith(prefix):
        return s
    rest = s[len(prefix) :].lstrip()
    if not rest.startswith("{"):
        return s
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                if i == len(rest) - 1:
                    return rest[1:i].strip()
                return s
    return s


def strip_formatting(text: str) -> str:
    """Strip harmless markdown, LaTeX display wrappers, and trailing sentence punctuation.

    Preserves meaningful content such as snake_case identifiers (`route_b1`),
    colons (`COMMITTED:cl-101`), negative signs, fractions, and decimals.
    """
    s = text.strip()
    for _ in range(8):
        prev = s
        s = _strip_edge_emojis(s)
        # Balanced LaTeX math delimiters: $$...$$, $...$, \(...\), \[...\]
        for open_d, close_d in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if len(s) >= len(open_d) + len(close_d) and s.startswith(open_d) and s.endswith(close_d):
                s = s[len(open_d) : len(s) - len(close_d)].strip()
        # Outer LaTeX display commands: \boxed{...}, \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}
        for cmd in ("boxed", "text", "mathrm", "mathbf", "textbf", "texttt"):
            s = _unwrap_latex_cmd(s, cmd)
        # Balanced markdown/code/quote wrappers
        for open_d, close_d in (("**", "**"), ("__", "__"), ("*", "*"), ("`", "`"), ('"', '"'), ("'", "'")):
            if len(s) >= len(open_d) + len(close_d) and s.startswith(open_d) and s.endswith(close_d):
                s = s[len(open_d) : len(s) - len(close_d)].strip()
        # Unmatched stray emphasis/code/math tokens left over from e.g. `**FINAL_ANSWER: route_b1**`
        s = re.sub(r"^(?:\*{1,2}|`|\$)+", "", s).strip()
        s = re.sub(r"(?:\*{1,2}|`|\$)+$", "", s).strip()
        # Trailing sentence punctuation (keep decimal digits intact; strip trailing `.` or `;`)
        s = re.sub(r"[.;]+$", "", s).strip()
        if s == prev:
            break
    return s


def extract_final_answer(text: str) -> str:
    """Extract the last `FINAL_ANSWER: ...` value (canonicalized), falling back to the last non-empty line."""
    matches = re.findall(
        r"FINAL_ANSWER[\*_`]*\s*:[\*_` \t]*(?:(?=\n)\n[ \t]*)?([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    if matches:
        return strip_formatting(matches[-1])
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return strip_formatting(lines[-1]) if lines else ""


def _loads_json_relaxed(snippet: str) -> Any | None:
    """Parse strict JSON first; only fall back to stripping harmless trailing commas."""
    try:
        return json.loads(snippet)
    except Exception:
        cleaned = re.sub(r",\s*([}\]])", r"\1", snippet)
        if cleaned != snippet:
            try:
                return json.loads(cleaned)
            except Exception:
                return None
        return None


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
            obj = _loads_json_relaxed(snippet)
            if isinstance(obj, expected_type):
                found.append(obj)
                i = end_idx + 1
                continue
        i += 1
    return found[-1] if found else None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid top-level JSON object from fenced blocks or raw text."""
    blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    for cand in reversed(blocks):
        obj = _loads_json_relaxed(cand)
        if isinstance(obj, dict):
            return obj
        sub = _scan_balanced_json(cand, "{", "}", dict)
        if sub is not None:
            return sub
    return _scan_balanced_json(text, "{", "}", dict)


def extract_json_list(text: str) -> list[Any] | None:
    """Extract the last valid top-level JSON array from fenced blocks or raw text."""
    blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    for cand in reversed(blocks):
        obj = _loads_json_relaxed(cand)
        if isinstance(obj, list):
            return obj
        sub = _scan_balanced_json(cand, "[", "]", list)
        if sub is not None:
            return sub
    return _scan_balanced_json(text, "[", "]", list)


def parse_number(s: str) -> fractions.Fraction | None:
    """Parse an exact numeric value (integer, decimal, fraction, LaTeX \\frac, or scientific notation)."""
    cleaned = strip_formatting(s)
    # Normalize unicode minus/en-dash and remove thousands commas / currency / percent signs
    cleaned = cleaned.replace("\u2212", "-").replace("\u2013", "-")
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    cleaned = cleaned.replace("$", "").replace("%", "").strip()
    cleaned = cleaned.replace(r"\left", "").replace(r"\right", "")

    # 1. LaTeX fractions: \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}, -\frac{a}{b}
    m_frac = re.search(
        r"(-?)\s*\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(-?\d+)\s*\}",
        cleaned,
    )
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        num = int(m_frac.group(2))
        den = int(m_frac.group(3))
        if den != 0:
            return fractions.Fraction(sign * num, den)
        return None

    # 2. LaTeX scientific notation: a \times 10^{b}
    m_sci = re.search(
        r"(-?\d+(?:\.\d+)?)\s*\\times\s*10\s*\^\s*\{?\s*(-?\d+)\s*\}?",
        cleaned,
    )
    if m_sci:
        try:
            return fractions.Fraction(m_sci.group(1)) * (fractions.Fraction(10) ** int(m_sci.group(2)))
        except Exception:
            return None

    # 3. Standard fraction, scientific notation, decimal, or integer
    m = re.search(r"(-?\d+\s*/\s*-?\d+|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", cleaned)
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
            # Ignore pure-punctuation / numeric / markdown-table / single-letter-algebra spans
            if "|" in gram or any(w.startswith("|") or w.endswith("|") for w in gram):
                continue
            if sum(1 for w in gram if sum(ch.isalpha() for ch in w) >= 2) < 2:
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
