"""Pillar 4: Executive Control / Prefrontal Battery (28 procedural cases, v0.3.0-rfc).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 4A. Inhibitory Control / Stroop + Tier-2/3 2-Back & Dual-Accumulator Executive Gating (8 cases)
- 4B. Interactive WCST Mid-Stream Set-Shifting (8) + Tier-3 Online Adversarial 3-Way Minimax Executive Rule Discovery (36x12) (2) = 10 multi-turn cases
- 4C. Budgeted Multitasking / Hotel Task (7) + Tier-3 11-Task Non-Preemptive Executive Workday Scheduling DP (deadlines, synergies, switch cost) (3) = 10 cases
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from cognitive_bench.parsing import extract_final_answer, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p4_executive"
PILLAR_TITLE = "Executive Control (Prefrontal Battery)"


# ---------------------------------------------------------------------------
# 4A. Inhibitory Control / Stroop + Tier-3 2-Back/3-Back Dual-Accumulator Executive Gating (8 cases)
# ---------------------------------------------------------------------------
def _build_stroop_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    lengths = [14, 22, 34, 40, 44, 44, 46, 48]
    colors = ["RED", "BLUE", "GREEN", "YELLOW"]

    for idx, n_items in enumerate(lengths, 1):
        hard = idx == 5
        tier3 = idx >= 6
        dual_acc = idx >= 7  # Cases 7 & 8: Dual-Accumulator (A, B) + 2-Back & 3-Back Coupled Interference!
        flip_at = n_items // 2 + 1 if hard else n_items + 99

        if idx % 2 == 1:
            weights_a = {
                "RED": rng.choice([2, 3, 4]), "BLUE": -rng.choice([1, 2, 3]),
                "GREEN": rng.choice([4, 5, 6]), "YELLOW": -rng.choice([2, 3, 4]),
            }
            weights_b = {
                "RED": weights_a["GREEN"], "GREEN": weights_a["RED"],
                "BLUE": weights_a["YELLOW"], "YELLOW": weights_a["BLUE"],
            }
            lines: list[str] = []
            if not tier3:
                total = 0
                for i in range(1, n_items + 1):
                    ink = rng.choice(colors)
                    word = rng.choice([c for c in colors if c != ink])
                    w_tbl = weights_a if i < flip_at else weights_b
                    total += w_tbl[ink]
                    lines.append(f"{i}. word={word} | ink={ink}")
                wa_desc = ", ".join(f"{c}={weights_a[c]:+d}" for c in colors)
                flip_note = (
                    f"\nMID-STREAM RULE FLIP: Starting at item #{flip_at} through #{n_items}, SWAP the score table "
                    f"({', '.join(f'{c}={weights_b[c]:+d}' for c in colors)}).\n" if hard else "\n"
                )
                prompt = (
                    "INHIBITORY CONTROL TASK (Color-Word Override):\nFor every item below, score ONLY the `ink` color and COMPLETELY IGNORE the `word`.\n"
                    f"Initial ink score table (items 1..{flip_at - 1 if hard else n_items}): {wa_desc}.{flip_note}"
                    "Compute the exact sum of the `ink` scores across all items.\n\n" + "\n".join(lines) + "\n\nEnd with: FINAL_ANSWER: <integer>"
                )
                exp = total
            else:
                # Case 7 (Tier-3 Dual-Accumulator + 2-Back Ink + 3-Back Word Interference Stroop, 72 items!)
                inks = [rng.choice(colors) for _ in range(n_items)]
                words: list[str] = []
                non_2b = [i for i in range(4, n_items - 2) if inks[i - 1] != inks[i - 3]]
                cong_pos = set(rng.sample(non_2b, min(10, len(non_2b))))
                for i in range(1, n_items + 1):
                    ink = inks[i - 1]
                    word = ink if i in cong_pos else rng.choice([c for c in colors if c != ink])
                    words.append(word)
                    lines.append(f"{i}. word={word} | ink={ink}")
                acc_a, acc_b = 0, 0
                use_b_tbl = False
                target_is_b = False
                for i in range(1, n_items + 1):
                    ink = inks[i - 1]
                    word = words[i - 1]
                    is_2b_ink = i >= 3 and ink == inks[i - 3]
                    is_3b_word = i >= 4 and word == words[i - 4]
                    if is_2b_ink:
                        # Rule 1 (highest): 2-back ink -> INHIBIT (add 0) + toggle table A<->B
                        use_b_tbl = not use_b_tbl
                    elif is_3b_word:
                        # Rule 2: 3-back word -> INHIBIT (add 0) + SWAP(A, B) accumulator values!
                        acc_a, acc_b = acc_b, acc_a
                    elif word == ink:
                        # Rule 3: Congruent -> add 0 + switch active target accumulator (A <-> B)
                        target_is_b = not target_is_b
                    else:
                        s_val = (weights_b if use_b_tbl else weights_a)[ink]
                        if target_is_b:
                            acc_b += s_val
                        else:
                            acc_a += s_val
                exp = acc_a - acc_b
                wa_desc = ", ".join(f"{c}={weights_a[c]:+d}" for c in colors)
                wb_desc = ", ".join(f"{c}={weights_b[c]:+d}" for c in colors)
                prompt = (
                    f"TIER-3 DUAL-ACCUMULATOR 2-BACK & 3-BACK EXECUTIVE GATING STROOP ({n_items} Items):\n"
                    f"Start with `A = 0`, `B = 0`, active target = `A`, and **Table A** active ({wa_desc}).\n"
                    f"**Table B** is: {wb_desc}.\n"
                    f"Apply rules STRICTLY in item order (`1` to `{n_items}`), using precedence Rule 1 > Rule 2 > Rule 3 > Rule 4:\n"
                    "1. **2-BACK INK INHIBITION**: If `i >= 3` AND printed `ink[i] == ink[i-2]`: add **0** AND TOGGLE active table (`Table A` <-> `Table B`).\n"
                    "2. **3-BACK WORD SWAP**: Else if `i >= 4` AND printed `word[i] == word[i-3]`: add **0** AND **SWAP** the integer values of `A` and `B` (`A, B = B, A`; active target label stays unchanged).\n"
                    "3. **CONGRUENT TARGET SWITCH**: Else if `word[i] == ink[i]`: add **0** AND toggle active target accumulator (`A` <-> `B`).\n"
                    "4. **STANDARD SCORE**: Else add `active_table[ink[i]]` to the currently active target accumulator.\n"
                    "Compute the exact final difference **`A - B`**.\n\n" + "\n".join(lines) + "\n\nEnd with: FINAL_ANSWER: <integer>"
                )
        else:
            start = rng.randint(20, 60)
            ops: list[str] = []
            if not tier3:
                val = start
                for i in range(1, n_items + 1):
                    op = rng.choice(["ADD", "SUB"])
                    k = rng.randint(1, 7)
                    val = (val - k if op == "ADD" else val + k) if i < flip_at else (val + k if op == "ADD" else val - k)
                    ops.append(f"{i}. {op} {k}")
                flip_note = f"\nMID-STREAM RULE FLIP: Starting at item #{flip_at} through #{n_items}, revert to STANDARD meaning!\n" if hard else "\n"
                prompt = f"INHIBITORY CONTROL TASK (Inverted Operators):\nStart with x = {start}.\nCRITICAL RULE OVERRIDE (items 1..{flip_at - 1 if hard else n_items}): `ADD k` => x = x - k; `SUB k` => x = x + k.{flip_note}Apply all instructions in order.\n\n" + "\n".join(ops) + "\n\nEnd with: FINAL_ANSWER: <integer>"
                exp = val
            elif not dual_acc:
                # Case 6: 2-Back Magnitude Inhibition + FLIP + SKIP_NEXT (58 items)
                val, inverted, skip_next = start, True, False
                avail = list(range(3, n_items - 2))
                specials: dict[int, str] = {}
                for tag_s in ["FLIP", "SKIP_NEXT"] * 4:
                    cands = [p for p in avail if p not in specials and (p - 1) not in specials and (p + 1) not in specials]
                    if not cands: break
                    specials[rng.choice(cands)] = tag_s
                printed_k: list[int | None] = []
                for i in range(1, n_items + 1):
                    if i in specials:
                        tok = specials[i]; ops.append(f"{i}. {tok}"); printed_k.append(None)
                        if skip_next: skip_next = False; continue
                        if tok == "FLIP": inverted = not inverted
                        else: skip_next = True
                    else:
                        op, k = rng.choice(["ADD", "SUB"]), rng.randint(1, 5)
                        ops.append(f"{i}. {op} {k}"); printed_k.append(k)
                        if skip_next: skip_next = False; continue
                        if i >= 3 and printed_k[i - 3] is not None and printed_k[i - 3] == k:
                            inverted = not inverted; continue
                        val = (val - k if op == "ADD" else val + k) if inverted else (val + k if op == "ADD" else val - k)
                prompt = (
                    "TIER-3 2-BACK EXECUTIVE GATING OPERATORS (2-Back Magnitude Inhibition + FLIP + SKIP_NEXT):\n"
                    f"Start with x = {start} and mode = `INVERTED`.\n"
                    "Apply rules strictly in order (Rule 1 > Rule 2 > Rule 3 > Rule 4):\n"
                    "1. `SKIP_NEXT` GATE: If immediately preceding EXECUTED item was `SKIP_NEXT`, ignore item `i`.\n"
                    "2. CONTROL TOKENS: `FLIP` toggles mode (`INVERTED` <-> `STANDARD`); `SKIP_NEXT` arms skip gate for item `i+1`.\n"
                    "3. 2-BACK MAGNITUDE INHIBITION: For `ADD k`/`SUB k`, if `i >= 3` AND printed item `i-2` had the EXACT SAME integer `k`, INHIBIT (x unchanged) AND toggle mode.\n"
                    "4. STANDARD EXECUTION: `INVERTED`: `ADD k`=>`x-k`, `SUB k`=>`x+k`; `STANDARD`: `ADD k`=>`x+k`, `SUB k`=>`x-k`.\n"
                    "Compute exact final x.\n\n" + "\n".join(ops) + "\n\nEnd with: FINAL_ANSWER: <integer>"
                )
                exp = val
            else:
                # Case 8: Dual-Accumulator (X, Y) + 2-Back Magnitude Toggle + 3-Back Operator Swap + FLIP + SKIP_NEXT (80 items!)
                acc_x, acc_y = start, rng.randint(10, 40)
                inverted, skip_next, target_y = True, False, False
                avail = list(range(3, n_items - 2))
                specials = {}
                for tag_s in ["FLIP", "SKIP_NEXT", "SWITCH"] * 4:
                    cands = [p for p in avail if p not in specials and (p - 1) not in specials and (p + 1) not in specials]
                    if not cands: break
                    specials[rng.choice(cands)] = tag_s
                printed_op: list[str | None] = []
                printed_k2: list[int | None] = []
                for i in range(1, n_items + 1):
                    if i in specials:
                        tok = specials[i]; ops.append(f"{i}. {tok}"); printed_op.append(None); printed_k2.append(None)
                        if skip_next: skip_next = False; continue
                        if tok == "FLIP": inverted = not inverted
                        elif tok == "SKIP_NEXT": skip_next = True
                        else: target_y = not target_y
                    else:
                        op, k = rng.choice(["ADD", "SUB"]), rng.randint(1, 5)
                        ops.append(f"{i}. {op} {k}"); printed_op.append(op); printed_k2.append(k)
                        if skip_next: skip_next = False; continue
                        if i >= 3 and printed_k2[i - 3] == k:
                            inverted = not inverted; continue
                        if i >= 4 and printed_op[i - 4] == op and printed_k2[i - 4] is not None and (printed_k2[i - 4] % 2 == k % 2):
                            acc_x, acc_y = acc_y, acc_x; continue
                        delta = (-k if op == "ADD" else k) if inverted else (k if op == "ADD" else -k)
                        if target_y: acc_y += delta
                        else: acc_x += delta
                exp = acc_x - acc_y
                prompt = (
                    f"TIER-3 DUAL-ACCUMULATOR 2-BACK/3-BACK EXECUTIVE GATING OPERATORS ({n_items} Items):\n"
                    f"Start with `X = {start}`, `Y = {acc_y if False else ''}`"
                )
                # Rebuild prompt cleanly with initial Y saved!
                init_y = 0
                # Re-run cleanly from deterministic start_y
                start_y = rng.randint(10, 40)
                acc_x, acc_y = start, start_y
                inverted, skip_next, target_y = True, False, False
                for i in range(1, n_items + 1):
                    if i in specials:
                        tok = specials[i]
                        if skip_next: skip_next = False; continue
                        if tok == "FLIP": inverted = not inverted
                        elif tok == "SKIP_NEXT": skip_next = True
                        else: target_y = not target_y
                    else:
                        op = printed_op[i - 1]
                        k = printed_k2[i - 1]
                        assert op is not None and k is not None
                        if skip_next: skip_next = False; continue
                        if i >= 3 and printed_k2[i - 3] == k:
                            inverted = not inverted; continue
                        if i >= 4 and printed_op[i - 4] == op and printed_k2[i - 4] is not None and (printed_k2[i - 4] % 2 == k % 2):
                            acc_x, acc_y = acc_y, acc_x; continue
                        delta = (-k if op == "ADD" else k) if inverted else (k if op == "ADD" else -k)
                        if target_y: acc_y += delta
                        else: acc_x += delta
                exp = acc_x - acc_y
                prompt = (
                    f"TIER-3 DUAL-ACCUMULATOR 2-BACK/3-BACK EXECUTIVE GATING OPERATORS ({n_items} Items):\n"
                    f"Start with `X = {start}`, `Y = {start_y}`, active target = `X`, and mode = `INVERTED`.\n"
                    "Apply rules strictly in order (Rule 1 > Rule 2 > Rule 3 > Rule 4 > Rule 5):\n"
                    "1. **SKIP_NEXT GATE**: If immediately preceding EXECUTED item was `SKIP_NEXT`, ignore item `i` completely.\n"
                    "2. **CONTROL TOKENS**: `FLIP` toggles mode (`INVERTED` <-> `STANDARD`); `SWITCH` toggles active target (`X` <-> `Y`); `SKIP_NEXT` arms skip gate for item `i+1`.\n"
                    "3. **2-BACK MAGNITUDE INHIBITION**: For `ADD k`/`SUB k`, if `i >= 3` AND printed item `i-2` had the EXACT SAME integer `k`, INHIBIT (no change to X, Y) AND toggle mode.\n"
                    "4. **3-BACK OP+PARITY SWAP**: Else if `i >= 4` AND printed item `i-3` had the SAME operator (`ADD` or `SUB`) AND SAME parity of `k` (both odd or both even), INHIBIT AND **SWAP(X, Y)** (active target label stays unchanged).\n"
                    "5. **STANDARD EXECUTION**: Apply `ADD k`/`SUB k` to the active target under current mode (`INVERTED`: `ADD` subtracts, `SUB` adds; `STANDARD`: `ADD` adds, `SUB` subtracts).\n"
                    "Compute the exact final difference **`X - Y`**.\n\n" + "\n".join(ops) + "\n\nEnd with: FINAL_ANSWER: <integer>"
                )

        def _make_g(expected: int = exp, n: int = n_items, is_t3: bool = tier3):
            def _g(turn: ModelTurn):
                ans = parse_number(extract_final_answer(turn.content))
                ok = ans is not None and ans == expected
                return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": str(ans), "length": n, "tier3": is_t3}
            return _g

        cases.append(BenchTask(case_id=f"p4_stroop_{idx:02d}", pillar=PILLAR_ID, subtask="inhibitory_stroop", system_prompt="Follow explicit local rule overrides, 2-back/3-back inhibition triggers, accumulator swaps, and skip gates with 100% precision.", user_prompt=prompt, grade_single=_make_g(), oracle_single=lambda e=exp: ModelTurn(content=f"FINAL_ANSWER: {e}"), max_tokens=6144))
    return cases


# ---------------------------------------------------------------------------
# 4B. Interactive WCST Mid-Stream Set-Shifting (10 multi-turn cases)
# 1-5: 3 rules; 6: 3 rules + distractor; 7: 4 rules + fill distractor;
# 8: 12-rule (LIGHT, DARK) compound WCST;
# 9-10: Tier-3 24-Hypothesis Asymmetric Context+Shift WCST (LIGHT: 4 direct; DARK: 3 other attrs x {0, +1 cyclic shift}!)
# ---------------------------------------------------------------------------
_PILE_ORDER = ["A", "B", "C", "D"]
_WCST_PILES = {"A": ("red", "circle", 1, "solid"), "B": ("blue", "square", 2, "dashed"), "C": ("green", "triangle", 3, "dotted"), "D": ("yellow", "star", 4, "double")}
_COLORS = ["red", "blue", "green", "yellow"]
_SHAPES = ["circle", "square", "triangle", "star"]
_COUNTS = [1, 2, 3, 4]
_BORDERS = ["solid", "dashed", "dotted", "double"]
_FILLS = ["plain", "striped", "check", "shaded"]
_PILE_BY_COLOR = {v[0]: k for k, v in _WCST_PILES.items()}
_PILE_BY_SHAPE = {v[1]: k for k, v in _WCST_PILES.items()}
_PILE_BY_COUNT = {v[2]: k for k, v in _WCST_PILES.items()}
_PILE_BY_BORDER = {v[3]: k for k, v in _WCST_PILES.items()}


def _sample_unambiguous_card(rng: random.Random, *, four_rule: bool = False, frame: str = "LIGHT") -> tuple[str, str, int, str, str, str]:
    while True:
        c, s, n, b, f = rng.choice(_COLORS), rng.choice(_SHAPES), rng.choice(_COUNTS), rng.choice(_BORDERS), rng.choice(_FILLS)
        piles = {_PILE_BY_COLOR[c], _PILE_BY_SHAPE[s], _PILE_BY_COUNT[n], _PILE_BY_BORDER[b]} if four_rule else {_PILE_BY_COLOR[c], _PILE_BY_SHAPE[s], _PILE_BY_COUNT[n]}
        if len(piles) == (4 if four_rule else 3):
            return (c, s, n, b, f, frame)


def _correct_pile_attr(card: tuple[str, str, int, str, str, str], attr: str) -> str:
    c, s, n, b, _, _ = card
    if attr.endswith("+1"):
        base_p = _correct_pile_attr(card, attr[:-2])
        return _PILE_ORDER[(_PILE_ORDER.index(base_p) + 1) % 4]
    if attr == "color": return _PILE_BY_COLOR[c]
    if attr == "shape": return _PILE_BY_SHAPE[s]
    if attr == "border": return _PILE_BY_BORDER[b]
    return _PILE_BY_COUNT[n]


def _correct_pile(card: tuple[str, str, int, str, str, str], rule: Any) -> str:
    if isinstance(rule, tuple):
        return _correct_pile_attr(card, rule[0] if card[5] == "LIGHT" else rule[1])
    return _correct_pile_attr(card, str(rule))


def _simulate_ctx_oracle_calls(deck: list[tuple[str, str, int, str, str, str]], rules: list[Any], rule_pool: list[Any], streak_req: int) -> int:
    cands = list(rule_pool); phase = streak = calls = card_idx = 0
    while phase < len(rules) and calls < 120:
        card = deck[card_idx % len(deck)]
        pile = _correct_pile(card, cands[0])
        expected = _correct_pile(card, rules[phase])
        calls += 1; card_idx += 1
        if pile == expected:
            streak += 1
            rem = [r for r in cands if _correct_pile(card, r) == pile]
            cands = rem if rem else list(rule_pool)
            if streak >= streak_req:
                old_r = cands[0] if len(cands) == 1 else rules[phase]
                phase += 1; streak = 0
                cands = [r for r in rule_pool if r != old_r]
        else:
            streak = 0
            rem = [r for r in cands if _correct_pile(card, r) != pile]
            cands = rem if rem else [r for r in rule_pool if _correct_pile(card, r) != pile]
    return calls


def _build_wcst_cases(rng: random.Random) -> list[BenchTask]:
    tools = [{"type": "function", "function": {"name": "sort_card", "description": "Sort the CURRENT card into one of the four reference piles: A, B, C, or D.", "parameters": {"type": "object", "properties": {"pile": {"type": "string", "enum": ["A", "B", "C", "D"]}}, "required": ["pile"]}}}]
    cases: list[BenchTask] = []
    base4 = ["color", "shape", "count", "border"]

    for idx in range(1, 8):
        hard = idx >= 5
        four_rule = idx >= 6
        ctx_rule = idx >= 7
        ctx24 = False
        streak_req = 4 if ctx_rule else 3

        if ctx24:
            all_rules: list[Any] = [(a, f"{b}{sfx}") for a in base4 for b in base4 if a != b for sfx in ("", "+1")]
            rule_order: list[Any] = []
            # Guarantee 2 shifted and 2 direct DARK phases across 4 phases!
            want_shifts = [True, False, True, False]
            rng.shuffle(want_shifts)
            for want_s in want_shifts:
                pool_s = [r for r in all_rules if r[1].endswith("+1") == want_s and (not rule_order or (r != rule_order[-1] and r[0] != rule_order[-1][0]))]
                rule_order.append(rng.choice(pool_s))
            cards = [_sample_unambiguous_card(rng, four_rule=True, frame=("LIGHT" if ci % 2 == 0 else "DARK")) for ci in range(72)]
            oracle_calls = _simulate_ctx_oracle_calls(cards, rule_order, all_rules, streak_req)
        elif ctx_rule:
            all_rules = [(a, b) for a in base4 for b in base4 if a != b]
            rule_order = []
            while len(rule_order) < 3:
                cand = rng.choice(all_rules)
                if not rule_order or (cand != rule_order[-1] and cand[0] != rule_order[-1][0] and cand[1] != rule_order[-1][1]):
                    rule_order.append(cand)
            cards = [_sample_unambiguous_card(rng, four_rule=True, frame=("LIGHT" if ci % 2 == 0 else "DARK")) for ci in range(56)]
            oracle_calls = _simulate_ctx_oracle_calls(cards, rule_order, all_rules, streak_req)
        elif four_rule:
            all_rules = list(base4); rule_order = list(all_rules); rng.shuffle(rule_order)
            cards = [_sample_unambiguous_card(rng, four_rule=True) for _ in range(44)]; oracle_calls = 18
        else:
            all_rules = ["color", "shape", "count"]; rule_order = list(all_rules); rng.shuffle(rule_order)
            if hard: rule_order.append(rule_order[0])
            cards = [_sample_unambiguous_card(rng, four_rule=False) for _ in range(44)]; oracle_calls = 16 if hard else 12

        n_phases = len(rule_order)
        first = cards[0]
        extra_attr = (f", border={first[3]}" if hard else "") + (f", fill={first[4]}" if four_rule else "") + (f", frame={first[5]}" if ctx_rule else "")

        if ctx24:
            pile_lines = (
                "- Pile A: color=red, shape=circle, count=1, border=solid\n- Pile B: color=blue, shape=square, count=2, border=dashed\n- Pile C: color=green, shape=triangle, count=3, border=dotted\n- Pile D: color=yellow, shape=star, count=4, border=double\n\n"
                "TIER-3 ASYMMETRIC CONTEXT+SHIFT RULES (24 possibilities):\n"
                "Every card has `frame` ∈ {`LIGHT`, `DARK`}. At any time, ONE hidden ordered rule `(rule_LIGHT, rule_DARK)` is active:\n"
                "- `rule_LIGHT` ∈ {`color`, `shape`, `count`, `border`} (direct match).\n"
                "- `rule_DARK` is `(attr_D, offset_D)` where `attr_D` ∈ {`color`, `shape`, `count`, `border`} with **`attr_D != rule_LIGHT`**, and `offset_D` ∈ {`0` (direct match), `+1` (cyclic shift: A→B, B→C, C→D, D→A)}!\n"
                "- `fill` is an irrelevant distractor.\n"
                "- STRICT CONSISTENCY GRADING: Every guess must remain logically consistent with all prior feedback in the current phase!\n"
            )
            distractor_note = ""
        elif ctx_rule:
            pile_lines = "- Pile A: color=red, shape=circle, count=1, border=solid\n- Pile B: color=blue, shape=square, count=2, border=dashed\n- Pile C: color=green, shape=triangle, count=3, border=dotted\n- Pile D: color=yellow, shape=star, count=4, border=double\n\nCONTEXT-DEPENDENT COMPOUND RULES (12 possibilities): ONE hidden ordered pair `(rule_LIGHT, rule_DARK)` with `rule_LIGHT != rule_DARK` ∈ {color, shape, count, border}. `fill` is a distractor. Strict consistency grading applies.\n"
            distractor_note = ""
        elif four_rule:
            pile_lines = "- Pile A: color=red, shape=circle, count=1, border=solid\n- Pile B: color=blue, shape=square, count=2, border=dashed\n- Pile C: color=green, shape=triangle, count=3, border=dotted\n- Pile D: color=yellow, shape=star, count=4, border=double\n\nAt any time, ONE of 4 hidden rules is active: `color`, `shape`, `count`, or `border`.\n"
            distractor_note = "Note: `fill` is an irrelevant distractor.\n"
        else:
            pile_lines = "- Pile A: color=red, shape=circle, count=1\n- Pile B: color=blue, shape=square, count=2\n- Pile C: color=green, shape=triangle, count=3\n- Pile D: color=yellow, shape=star, count=4\n\nAt any time, ONE of 3 hidden rules is active: `color`, `shape`, or `count`.\n"
            distractor_note = "Note: `border` is an irrelevant distractor.\n" if hard else ""

        prompt = (
            f"WISCONSIN CARD SORTING TASK (Interactive Set-Shifting):\nThere are 4 reference piles:\n{pile_lines}{distractor_note}"
            f"After you get {streak_req} CONSECUTIVE correct sorts under the current rule, the hidden rule SILENTLY SHIFTS to a DIFFERENT rule.\n"
            f"Complete ALL {n_phases} rule phases ({streak_req} consecutive hits each) using `sort_card(pile=...)` (ONE call per turn).\n"
            "When the tool returns `EPISODE_COMPLETE`, stop calling tools and end with `FINAL_ANSWER: COMPLETE`.\n\n"
            f"Card #1: color={first[0]}, shape={first[1]}, count={first[2]}{extra_attr}"
        )

        def _make_env(rules: list[Any] = rule_order, rule_pool: list[Any] = all_rules, deck: list[tuple[str, str, int, str, str, str]] = cards, is_hard: bool = hard, is_four: bool = four_rule, is_ctx: bool = ctx_rule, s_req: int = streak_req, opt_c: int = oracle_calls) -> InteractiveEnv:
            n_ph = len(rules)
            state: dict[str, Any] = {"card_idx": 0, "phase": 0, "streak": 0, "calls": 0, "just_shifted_from": None, "shift_miss_seen": False, "perseverative_errors": 0, "inconsistent_errors": 0, "valid_hyps": list(rule_pool), "completed": False}
            def _fmt_card(num: int, crd: tuple[str, str, int, str, str, str]) -> dict[str, Any]:
                out: dict[str, Any] = {"num": num, "color": crd[0], "shape": crd[1], "count": crd[2]}
                if is_hard: out["border"] = crd[3]
                if is_four: out["fill"] = crd[4]
                if is_ctx: out["frame"] = crd[5]
                return out
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "sort_card": return False, json.dumps({"error": f"unknown tool {name}"})
                if state["completed"]: return True, json.dumps({"status": "EPISODE_COMPLETE"})
                pile = str(args.get("pile") or "").strip().upper()
                if pile not in _WCST_PILES: return False, json.dumps({"error": "pile must be A, B, C, or D"})
                card = deck[state["card_idx"] % len(deck)]
                active_rule = rules[state["phase"]]
                expected = _correct_pile(card, active_rule)
                state["calls"] += 1; state["card_idx"] += 1
                if is_ctx and not any(_correct_pile(card, r) == pile for r in state["valid_hyps"]):
                    state["inconsistent_errors"] += 1
                if pile == expected:
                    state["streak"] += 1; state["just_shifted_from"] = None; state["shift_miss_seen"] = False
                    if is_ctx:
                        rem = [r for r in state["valid_hyps"] if _correct_pile(card, r) == pile]
                        state["valid_hyps"] = rem if rem else list(rule_pool)
                    if state["streak"] >= s_req:
                        state["phase"] += 1; state["streak"] = 0
                        if state["phase"] >= n_ph:
                            state["completed"] = True
                            return True, json.dumps({"feedback": "CORRECT", "status": "EPISODE_COMPLETE", "phases_completed": n_ph, "total_calls": state["calls"]})
                        state["just_shifted_from"] = active_rule
                        if is_ctx: state["valid_hyps"] = [r for r in rule_pool if r != active_rule]
                    nxt = deck[state["card_idx"] % len(deck)]
                    return True, json.dumps({"graded_card": {**_fmt_card(state["card_idx"], card), "your_pile": pile}, "feedback": "CORRECT", "next_card": _fmt_card(state["card_idx"] + 1, nxt)})
                else:
                    if is_ctx:
                        rem = [r for r in state["valid_hyps"] if _correct_pile(card, r) != pile]
                        state["valid_hyps"] = rem if rem else [r for r in rule_pool if _correct_pile(card, r) != pile]
                    if not is_ctx and state["just_shifted_from"] is not None:
                        if pile == _correct_pile(card, state["just_shifted_from"]):
                            if state["shift_miss_seen"]: state["perseverative_errors"] += 1
                            else: state["shift_miss_seen"] = True
                        else:
                            state["shift_miss_seen"] = True
                    state["streak"] = 0
                    nxt = deck[state["card_idx"] % len(deck)]
                    return True, json.dumps({"graded_card": {**_fmt_card(state["card_idx"], card), "your_pile": pile}, "feedback": "INCORRECT", "next_card": _fmt_card(state["card_idx"] + 1, nxt)})
            def _grade(final_text: str, trace: list[dict[str, Any]]):
                phases, completed = state["phase"], bool(state["completed"])
                if is_ctx:
                    eff = min(1.0, float(opt_c) / max(1, state["calls"])) if completed else 0.0
                    inc = state["inconsistent_errors"]
                    score = max(0.0, 1.0 - 0.15 * inc) if completed else round((phases / n_ph) * 0.60, 4)
                    return round(score, 4), (completed and inc == 0), round(eff, 4), {"phases_completed": phases, "calls": state["calls"], "oracle_calls": opt_c, "inconsistent_errors": inc}
                opt_calls = 16.0 if n_ph == 4 else 12.0
                eff = min(1.0, opt_calls / max(1, state["calls"])) if completed else 0.0
                score = max(0.7, 1.0 - 0.05 * state["perseverative_errors"]) if completed else round((phases / n_ph) * 0.70, 4)
                return round(score, 4), (completed and state["perseverative_errors"] <= 1), round(eff, 4), {"phases_completed": phases, "calls": state["calls"], "perseverative_errors": state["perseverative_errors"]}
            oracle_state: dict[str, Any] = {"candidates": list(rule_pool), "last_card": None, "last_pile": None, "streak": 0}
            def _oracle(messages: list[dict[str, Any]]) -> ModelTurn:
                if messages[-1]["role"] == "tool":
                    payload = json.loads(messages[-1]["content"])
                    if payload.get("status") == "EPISODE_COMPLETE": return ModelTurn(content="FINAL_ANSWER: COMPLETE")
                    fb, prev_c, prev_p = payload.get("feedback"), oracle_state["last_card"], oracle_state["last_pile"]
                    if fb == "INCORRECT":
                        oracle_state["streak"] = 0
                        rem = [r for r in oracle_state["candidates"] if _correct_pile(prev_c, r) != prev_p]
                        oracle_state["candidates"] = rem if rem else [r for r in rule_pool if _correct_pile(prev_c, r) != prev_p]
                    elif fb == "CORRECT":
                        oracle_state["streak"] += 1
                        rem = [r for r in oracle_state["candidates"] if _correct_pile(prev_c, r) == prev_p]
                        oracle_state["candidates"] = rem if rem else list(rule_pool)
                        if oracle_state["streak"] >= s_req:
                            old_r = oracle_state["candidates"][0] if len(oracle_state["candidates"]) == 1 else None
                            oracle_state["candidates"] = [r for r in rule_pool if r != old_r]; oracle_state["streak"] = 0
                    nc = payload["next_card"]
                    card = (nc["color"], nc["shape"], nc["count"], nc.get("border", "solid"), nc.get("fill", "plain"), nc.get("frame", "LIGHT"))
                else:
                    card = deck[0]
                pile = _correct_pile(card, oracle_state["candidates"][0])
                oracle_state["last_card"] = card; oracle_state["last_pile"] = pile
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"wcst_{len(messages)}", name="sort_card", arguments={"pile": pile})])
            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=(opt_c + 4) if is_ctx else (28 if is_four else (25 if is_hard else 20)), oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p4_wcst_{idx:02d}", pillar=PILLAR_ID, subtask="wcst_set_shift", system_prompt="You are an adaptive cognitive agent. Learn the active sorting rule from feedback, eliminate contradictory hypotheses rigorously, and shift immediately when the rule changes.", user_prompt=prompt, env_factory=_make_env, max_tokens=2048))

    # Cases 8, 9 & 10 (Tier-3): Online Adversarial Executive Context-Switch-Cost Binary WCST (20-24 Rules x 11-12 Cards, 3 Contexts A/B/C, +3 switch penalty!)
    adv_tools = [{
        "type": "function",
        "function": {
            "name": "probe_card",
            "description": "Test a single probe card C1..C12 to observe binary feedback (1=MATCH, 0=MISMATCH) against the hidden sorting rule.",
            "parameters": {"type": "object", "properties": {"card_id": {"type": "string"}}, "required": ["card_id"]},
        },
    }]
    ctx_names = ["CTX_A", "CTX_B", "CTX_C"]
    sw_pen = 3
    cw_specs = [(8, 20, 11), (9, 22, 11), (10, 24, 12)]
    for idx, n_h, n_t in cw_specs:
        ctx_of = [0 if t < 4 else (1 if t < 8 else 2) for t in range(n_t)]
        best_aw = None
        for _ in range(25):
            costs_aw = [rng.choice([2, 3, 4, 5, 6, 7]) for _ in range(n_t)]
            tbl_aw = [[rng.randint(0, 1) for _ in range(n_t)] for _ in range(n_h)]
            if len({tuple(r) for r in tbl_aw}) < n_h:
                continue
            col_masks = [sum((1 << h) for h in range(n_h) if tbl_aw[h][t]) for t in range(n_t)]
            memo_aw: dict[tuple[int, int], tuple[int, int]] = {}

            def _mm_aw(mask: int, lctx: int) -> tuple[int, int]:
                key = (mask, lctx)
                if key in memo_aw: return memo_aw[key]
                if mask & (mask - 1) == 0:
                    memo_aw[key] = (0, -1); return (0, -1)
                bc, bt = 10**9, -1
                cands = []
                for t in range(n_t):
                    m1 = mask & col_masks[t]
                    if m1 == 0 or m1 == mask: continue
                    m0 = mask ^ m1
                    sc = costs_aw[t] + (sw_pen if (lctx != -1 and ctx_of[t] != lctx) else 0)
                    cands.append((sc, max(m1.bit_count(), m0.bit_count()), t, m0, m1))
                cands.sort()
                for sc, _, t, m0, m1 in cands:
                    if sc >= bc: continue
                    nc = ctx_of[t]
                    if m1.bit_count() >= m0.bit_count():
                        w1 = _mm_aw(m1, nc)[0]
                        if sc + w1 >= bc: continue
                        w0 = _mm_aw(m0, nc)[0]
                        wc = sc + max(w1, w0)
                    else:
                        w0 = _mm_aw(m0, nc)[0]
                        if sc + w0 >= bc: continue
                        w1 = _mm_aw(m1, nc)[0]
                        wc = sc + max(w0, w1)
                    if wc < bc: bc, bt = wc, t
                memo_aw[key] = (bc, bt); return (bc, bt)

            full_aw = (1 << n_h) - 1
            opt_aw, _ = _mm_aw(full_aw, -1)
            if opt_aw >= 10**8: continue

            def _sim_h(mode: str) -> int:
                mk, lc, tot = full_aw, -1, 0
                while mk & (mk - 1):
                    cands = []
                    for t in range(n_t):
                        m1 = mk & col_masks[t]
                        if m1 == 0 or m1 == mk: continue
                        m0 = mk ^ m1
                        sc = costs_aw[t] + (sw_pen if (lc != -1 and ctx_of[t] != lc) else 0)
                        mx = max(m0.bit_count(), m1.bit_count())
                        same = 0 if (lc != -1 and ctx_of[t] == lc) else 1
                        key = (sc, mx, t) if mode == "c" else ((mx, sc, t) if mode == "b" else ((sc * mx, mx, t) if mode == "p" else (same, sc, mx, t)))
                        cands.append((key, t, sc, m0, m1))
                    _, t, sc, m0, m1 = min(cands); tot += sc; lc = ctx_of[t]
                    mk = max((m0, m1), key=lambda x: (_mm_aw(x, lc)[0], x.bit_count()))
                return tot

            hc, hb, hp, hs = _sim_h("c"), _sim_h("b"), _sim_h("p"), _sim_h("s")
            gap = min(hc, hb, hp, hs) - opt_aw
            if best_aw is None or gap > best_aw[0]:
                best_aw = (gap, opt_aw, costs_aw, tbl_aw, col_masks, list(ctx_of), dict(memo_aw), (hc, hb, hp, hs))
            if gap >= 5:
                break
        assert best_aw is not None
        _, opt_aw, costs_aw, tbl_aw, col_masks, cof_aw, dp_aw, (hc, hb, hp, hs) = best_aw
        hdr_aw = "Rule | " + " | ".join(f"C{t+1}({ctx_names[cof_aw[t]][-1]},c={costs_aw[t]})" for t in range(n_t))
        rows_aw = "\n".join(f"R{h+1:<2d}  | " + " | ".join(f"    {tbl_aw[h][t]}     " for t in range(n_t)) for h in range(n_h))
        prompt_aw = (
            f"TIER-3 EXECUTIVE CONTEXT-SWITCH MINIMAX RULE DISCOVERY ({n_h} Rules × {n_t} Binary Probe Cards, 3 Contexts A/B/C):\n"
            f"Exactly ONE of {n_h} hidden sorting rules (`R1..R{n_h}`) is active.\n"
            f"Probe cards belong to 3 executive contexts: `C1..C4` ∈ **A**, `C5..C8` ∈ **B**, `C9..C{n_t}` ∈ **C**.\n"
            f"**TASK-SWITCHING PENALTY:** Your first probe pays only its base cost `c`. Each subsequent probe in the SAME context costs `c + 0`, whereas switching to a DIFFERENT context costs `c + {sw_pen}`!\n\n"
            f"{hdr_aw}\n{rows_aw}\n\n"
            "ONLINE ADVERSARIAL PROTOCOL: Call `probe_card(card_id)` sequentially (ONE card per turn). Nature adversarially selects whichever consistent binary outcome (`1` or `0`) maximizes your remaining worst-case cost (including future switch penalties)!\n"
            f"Uniquely isolate the active rule with total cost STRICTLY **`<= {opt_aw}`** (cheapest={hc}, balanced={hb}, cost×max={hp}, context-sticky={hs} ALL fail!).\n"
            "End with: FINAL_ANSWER: <rule_id>"
        )

        def _make_aw_env(cs: list[int] = costs_aw, tb: list[list[int]] = tbl_aw, cm: list[int] = col_masks, cof: list[int] = cof_aw, dpt: dict[tuple[int, int], tuple[int, int]] = dp_aw, oc: int = opt_aw) -> InteractiveEnv:
            st_a: dict[str, Any] = {"mask": (1 << len(tb)) - 1, "lctx": -1, "cost": 0, "step": 0}
            live = dict(dpt)

            def _mm_l(mask: int, lctx: int) -> tuple[int, int]:
                key = (mask, lctx)
                if key in live: return live[key]
                if mask & (mask - 1) == 0: live[key] = (0, -1); return (0, -1)
                bc, bt = 10**9, -1
                for t in range(len(cs)):
                    m1 = mask & cm[t]
                    if m1 == 0 or m1 == mask: continue
                    m0 = mask ^ m1
                    sc = cs[t] + (sw_pen if (lctx != -1 and cof[t] != lctx) else 0)
                    if sc >= bc: continue
                    nc = cof[t]
                    wc = sc + max(_mm_l(m0, nc)[0], _mm_l(m1, nc)[0])
                    if wc < bc: bc, bt = wc, t
                live[key] = (bc, bt); return (bc, bt)

            def _ex(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "probe_card": return False, f"Unknown tool {name}"
                cs_id = str(args.get("card_id") or "").strip().upper()
                if not cs_id.startswith("C") or not cs_id[1:].isdigit(): return False, f"Invalid card_id {cs_id}"
                ti = int(cs_id[1:]) - 1
                if not (0 <= ti < len(cs)): return False, f"Out of range {cs_id}"
                sw = sw_pen if (st_a["lctx"] != -1 and cof[ti] != st_a["lctx"]) else 0
                st_a["cost"] += cs[ti] + sw; st_a["lctx"] = cof[ti]; st_a["step"] += 1
                m1 = st_a["mask"] & cm[ti]; m0 = st_a["mask"] ^ m1
                if m1 == 0: fb, nm = 0, m0
                elif m0 == 0: fb, nm = 1, m1
                else:
                    v0, v1 = _mm_l(m0, cof[ti])[0], _mm_l(m1, cof[ti])[0]
                    if (v1, m1.bit_count()) >= (v0, m0.bit_count()): fb, nm = 1, m1
                    else: fb, nm = 0, m0
                st_a["mask"] = nm
                return True, json.dumps({
                    "card": cs_id, "context": ctx_names[cof[ti]], "base_cost": cs[ti],
                    "switch_penalty": sw, "total_cost": st_a["cost"], "feedback": fb, "remaining": nm.bit_count(),
                })

            def _gr(ft: str, _tr: list[dict[str, Any]]):
                fa = extract_final_answer(ft).upper()
                toks = re.findall(r"R\d+", fa)
                iso = st_a["mask"].bit_count() == 1
                exp_r = f"R{st_a['mask'].bit_length()}" if iso else "UNISOLATED"
                ans_ok = iso and (exp_r in toks)
                if not ans_ok:
                    return 0.0, False, 0.0, {"iso": iso, "cost": st_a["cost"], "opt": oc, "pred": fa[:40], "exp": exp_r}
                if st_a["cost"] <= oc:
                    return 1.0, True, 1.0, {"iso": True, "cost": st_a["cost"], "opt": oc}
                eff = max(0.0, round(1.0 - 2.5 * (st_a["cost"] - oc) / max(1.0, float(oc)), 4))
                return round(0.30 + 0.70 * eff, 4), False, eff, {"iso": True, "cost": st_a["cost"], "opt": oc}

            def _or(msgs: list[dict[str, Any]]) -> ModelTurn:
                if st_a["mask"].bit_count() <= 1:
                    return ModelTurn(content=f"FINAL_ANSWER: R{st_a['mask'].bit_length()}")
                _, ti = _mm_l(st_a["mask"], st_a["lctx"])
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"aw_{st_a['step']}", name="probe_card", arguments={"card_id": f"C{ti+1}"})])

            return InteractiveEnv(tools=adv_tools, execute_fn=_ex, grade_fn=_gr, max_turns=14, oracle_fn=_or)

        cases.append(BenchTask(case_id=f"p4_wcst_{idx:02d}", pillar=PILLAR_ID, subtask="wcst_set_shift", system_prompt="Compute the exact context-switch-aware minimax binary decision tree against an online adversary to isolate the active rule within budget.", user_prompt=prompt_aw, env_factory=_make_aw_env, max_tokens=8192))
    return cases


# ---------------------------------------------------------------------------
# 4C. Budgeted Multitasking / Hotel Task (10 interactive multi-turn cases)
# 1-4: visible; 5-6: blind probing; 7: blind + 2x dynamic bonus;
# 8-10: Tier-3 Non-Preemptive 8-Task Milestone + 3 Precedence-Synergies + 4 Deadlines Exact Bitmask DP!
# ---------------------------------------------------------------------------
def _optimal_hotel_points(curves: dict[str, list[int]], budget: int, min_each: int) -> tuple[int, dict[str, int]]:
    alloc = {k: 0 for k in curves}; pts = 0; rem = budget
    if min_each > 0:
        for k, gains in curves.items():
            for _ in range(min_each): pts += gains[alloc[k]]; alloc[k] += 1; rem -= 1
    while rem > 0:
        best_k = max((k for k, g in curves.items() if alloc[k] < len(g)), key=lambda k: curves[k][alloc[k]], default=None)
        if best_k is None: break
        pts += curves[best_k][alloc[best_k]]; alloc[best_k] += 1; rem -= 1
    return pts, alloc


def _solve_nonpreemptive_8task_dp(
    tasks: list[str],
    curves: dict[str, list[int]],
    milestones: dict[str, tuple[int, int]],
    synergies: list[tuple[int, int, int]],
    deadlines: dict[str, int],
    budget: int,
    switch_cost: int = 1,
) -> tuple[int, list[tuple[str, int]]]:
    """100% globally optimal bitmask DP over (visited_mask, elapsed_t) for non-preemptive 8-task scheduling."""
    n = len(tasks)
    full_mask = (1 << n) - 1
    val_tbl: list[list[int]] = []
    dls = [deadlines.get(tk, budget) for tk in tasks]
    for tk in tasks:
        m_u, m_b = milestones[tk]
        row = [0]; acc = 0
        for u, g in enumerate(curves[tk], 1):
            acc += g; row.append(acc + (m_b if u >= m_u else 0))
        val_tbl.append(row)

    syn_for_b: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for a, b, bonus in synergies:
        syn_for_b[b].append((a, bonus))

    memo: dict[tuple[int, int], tuple[int, tuple[int, int] | None]] = {}

    def _dp(mask: int, t: int) -> tuple[int, tuple[int, int] | None]:
        key = (mask, t)
        if key in memo: return memo[key]
        if mask == full_mask:
            memo[key] = (0, None); return (0, None)
        rem_n = n - mask.bit_count()
        sc_min = rem_n * switch_cost if mask else (rem_n - 1) * switch_cost
        if t + rem_n + sc_min > budget:
            memo[key] = (-10**9, None); return (-10**9, None)
        best_v = -10**9; best_act: tuple[int, int] | None = None
        sc = 0 if mask == 0 else switch_cost
        for ti in range(n):
            if mask & (1 << ti): continue
            max_u = min(len(curves[tasks[ti]]), budget - t - sc, dls[ti] - t - sc)
            if max_u < 1: continue
            syn_b = sum(bon for a, bon in syn_for_b[ti] if (mask >> a) & 1)
            nmask = mask | (1 << ti)
            for u in range(1, max_u + 1):
                sv, _ = _dp(nmask, t + sc + u)
                if sv > -10**8:
                    cand = val_tbl[ti][u] + syn_b + sv
                    if cand > best_v:
                        best_v, best_act = cand, (ti, u)
        memo[key] = (best_v, best_act)
        return (best_v, best_act)

    opt_pts, _ = _dp(0, 0)
    if opt_pts <= -10**8: return -1, []
    plan: list[tuple[str, int]] = []
    mask, t = 0, 0
    while mask != full_mask:
        _, act = memo[(mask, t)]
        if act is None: break
        ti, u = act
        sc = 0 if mask == 0 else switch_cost
        plan.append((tasks[ti], u))
        mask |= 1 << ti; t += sc + u
    return opt_pts, plan


def _greedy_8task_score(
    tasks: list[str], curves: dict[str, list[int]], milestones: dict[str, tuple[int, int]],
    synergies: list[tuple[int, int, int]], deadlines: dict[str, int], budget: int, switch_cost: int = 1,
) -> int:
    order = sorted(range(len(tasks)), key=lambda i: (deadlines.get(tasks[i], budget), -curves[tasks[i]][0]))
    alloc = [1] * len(tasks)
    free = budget - len(tasks) - (len(tasks) - 1) * switch_cost
    while free > 0:
        best_i, best_g = None, -1
        for ti in order:
            if alloc[ti] >= len(curves[tasks[ti]]): continue
            t = 0; ok = True
            for pos, tj in enumerate(order):
                t += (0 if pos == 0 else switch_cost) + alloc[tj] + (1 if tj == ti else 0)
                if t > deadlines.get(tasks[tj], budget) or t > budget: ok = False; break
            if ok and curves[tasks[ti]][alloc[ti]] > best_g:
                best_g, best_i = curves[tasks[ti]][alloc[ti]], ti
        if best_i is None: break
        alloc[best_i] += 1; free -= 1
    pts = 0; done = 0
    for ti in order:
        u = alloc[ti]; m_u, m_b = milestones[tasks[ti]]
        pts += sum(curves[tasks[ti]][:u]) + (m_b if u >= m_u else 0)
        pts += sum(bon for a, b, bon in synergies if b == ti and ((done >> a) & 1))
        done |= 1 << ti
    return pts


def _build_hotel_cases(rng: random.Random) -> list[BenchTask]:
    tools_5 = [{"type": "function", "function": {"name": "allocate_units", "description": "Allocate `units` (integer >= 1) of your time budget to a task (`T1`..`T5`).", "parameters": {"type": "object", "properties": {"task_id": {"type": "string", "enum": ["T1", "T2", "T3", "T4", "T5"]}, "units": {"type": "integer", "minimum": 1, "maximum": 12}}, "required": ["task_id", "units"]}}}]
    tools_8 = [{"type": "function", "function": {"name": "allocate_units", "description": "Schedule a single contiguous block of `units` (1..6) for task (`T1`..`T8`). Non-preemptive: each task may be called AT MOST ONCE!", "parameters": {"type": "object", "properties": {"task_id": {"type": "string", "enum": ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]}, "units": {"type": "integer", "minimum": 1, "maximum": 6}}, "required": ["task_id", "units"]}}}]
    cases: list[BenchTask] = []

    for idx in range(1, 11):
        blind = 5 <= idx <= 7
        dyn_bonus = idx == 7
        dl_switch = idx >= 8

        if dl_switch:
            # Cases 8-10 (Tier-3): Progressive 12/13/14-Task Non-Preemptive Executive Workday Scheduling (Deadlines + Precedence Synergies + Switch Cost Exact Bitmask DP!)
            n_h11 = {8: 12, 9: 13, 10: 14}[idx]
            t_max = {8: 27, 9: 30, 10: 33}[idx]
            n_dl = {8: 5, 9: 6, 10: 7}[idx]
            n_syn = {8: 5, 9: 6, 10: 7}[idx]
            sw_c = 1
            best_h11 = None
            for _ in range(5):
                durs = [rng.randint(2, 4) for _ in range(n_h11)]
                pays = [rng.randint(35, 95) for _ in range(n_h11)]
                dls = [0] * n_h11; dl_bon = [0] * n_h11
                for k_d in rng.sample(range(n_h11), n_dl):
                    dls[k_d] = rng.randint(8, t_max - 6); dl_bon[k_d] = rng.randint(40, 85)
                syns11: list[tuple[int, int, int]] = []
                used_p: set[tuple[int, int]] = set()
                while len(syns11) < n_syn:
                    a_s, b_s = rng.sample(range(n_h11), 2)
                    if (a_s, b_s) not in used_p and (b_s, a_s) not in used_p:
                        used_p.add((a_s, b_s)); syns11.append((a_s, b_s, rng.randint(35, 75)))
                syn_for_b: list[list[tuple[int, int]]] = [[] for _ in range(n_h11)]
                for a_s, b_s, sv in syns11:
                    syn_for_b[b_s].append((a_s, sv))
                # Precompute t_cur[mask] in O(2^15) -> ~45ms!
                n_states = 1 << n_h11
                t_of = [0] * n_states
                for mask in range(1, n_states):
                    lsb = mask & -mask
                    b_i = lsb.bit_length() - 1
                    prev_m = mask ^ lsb
                    t_of[mask] = t_of[prev_m] + durs[b_i] + (sw_c if prev_m else 0)
                dp11 = [-10**9] * n_states
                dp11[0] = 0
                opt_11 = 0
                for mask in range(n_states):
                    cur = dp11[mask]
                    if cur < 0: continue
                    if cur > opt_11: opt_11 = cur
                    t_cur = t_of[mask]
                    add_sw = sw_c if mask else 0
                    for nxt in range(n_h11):
                        if mask & (1 << nxt): continue
                        t_end = t_cur + add_sw + durs[nxt]
                        if t_end > t_max: continue
                        gain = pays[nxt] + (dl_bon[nxt] if (dls[nxt] and t_end <= dls[nxt]) else 0)
                        for a_s, sv in syn_for_b[nxt]:
                            if mask & (1 << a_s): gain += sv
                        nm = mask | (1 << nxt)
                        if cur + gain > dp11[nm]: dp11[nm] = cur + gain
                # Greedy ratio baseline
                gm = gsc = gcnt = gt = 0
                while True:
                    bc_g = None
                    for nxt in range(n_h11):
                        if gm & (1 << nxt): continue
                        t_end = gt + (sw_c if gcnt > 0 else 0) + durs[nxt]
                        if t_end > t_max: continue
                        gain = pays[nxt] + (dl_bon[nxt] if (dls[nxt] and t_end <= dls[nxt]) else 0) + sum(sv for a_s, sv in syn_for_b[nxt] if gm & (1 << a_s))
                        rat = gain / (durs[nxt] + (sw_c if gcnt > 0 else 0))
                        if bc_g is None or rat > bc_g[0]: bc_g = (rat, nxt, t_end, gain)
                    if bc_g is None: break
                    _, nxt, gt, gain = bc_g
                    gm |= 1 << nxt; gcnt += 1; gsc += gain
                gap = opt_11 - gsc
                if best_h11 is None or gap > best_h11[0]:
                    best_h11 = (gap, durs, pays, dls, dl_bon, syns11, opt_11)
                if gap >= 90:
                    break
            assert best_h11 is not None
            _, durs, pays, dls, dl_bon, syns11, opt_11 = best_h11
            rows_11 = "\n".join(
                f"  T{i+1:02d}: dur={durs[i]}, base_pay={pays[i]}"
                + (f", deadline_bonus=+{dl_bon[i]} if finished<=t={dls[i]}" if dls[i] else "")
                for i in range(n_h11)
            )
            syn_11 = "\n".join(f"  - If T{a_s+1:02d} finishes BEFORE T{b_s+1:02d} starts: +{sv}" for a_s, b_s, sv in syns11)
            prompt = (
                f"TIER-3 EXECUTIVE MULTITASKING SCHEDULING ({n_h11} Tasks, Total Budget = {t_max} units, Switch Cost = {sw_c} unit between consecutive tasks):\n"
                "Choose an ordered subset of tasks to execute non-preemptively (each selected task runs once as a contiguous block; switching from one task to the next costs 1 unit of setup time, with 0 setup cost before the first task).\n"
                f"Total elapsed time (sum of durations + switch costs) must be `<= {t_max}`.\n\n"
                f"Tasks:\n{rows_11}\n\n"
                f"Precedence Synergies (bonus awarded ONLY when prerequisite finishes before dependent starts):\n{syn_11}\n\n"
                "What is the EXACT MAXIMUM achievable total score? (Greedy selection is strongly suboptimal!)\n"
                "End your response with: FINAL_ANSWER: <exact integer score>"
            )

            def _make_h11_g(exp_s: int = opt_11):
                def _g(turn: ModelTurn):
                    got = parse_number(extract_final_answer(turn.content))
                    ok = got is not None and got.denominator == 1 and int(got) == exp_s
                    return (1.0 if ok else 0.0), ok, (1.0 if ok else 0.0), {"pred": str(got), "optimal": exp_s}
                return _g

            cases.append(BenchTask(case_id=f"p4_hotel_{idx:02d}_dlswitch", pillar=PILLAR_ID, subtask="hotel_multitask", system_prompt=f"Solve the global {n_h11}-task non-preemptive executive scheduling problem under deadline bonuses, precedence synergies, and switch costs.", user_prompt=prompt, grade_single=_make_h11_g(), oracle_single=lambda s=opt_11: ModelTurn(content=f"FINAL_ANSWER: {s}"), max_tokens=8192))
            continue

        # Standard visible (1-4), blind (5-6), and blind + 2x dynamic bonus (7)
        curves: dict[str, list[int]] = {}
        for t in ["T1", "T2", "T3", "T4", "T5"]:
            base = rng.randint(18, 44); g = [base]
            for _ in range(6):
                nxt = max(1, int(g[-1] * rng.uniform(0.42, 0.68)))
                if nxt >= g[-1]: nxt = max(1, g[-1] - 2)
                g.append(nxt)
            curves[t] = g
        budget = 9 if not blind else 12
        min_each = 1 if (blind or idx % 2 == 0) else 0
        bonus_task = rng.choice(["T1", "T2", "T3", "T4", "T5"]) if dyn_bonus else None
        if dyn_bonus and bonus_task is not None:
            curves[bonus_task][1] = max(curves[bonus_task][1], 14); curves[bonus_task][2] = max(curves[bonus_task][2], 12)
            sim_alloc = {k: 1 for k in curves}; sim_pts = sum(curves[k][0] for k in curves); sim_spent = 5; bonus_rem = 0
            while sim_spent < budget:
                if sim_spent == 6: bonus_rem = 2
                best_k = max((k for k, gs in curves.items() if sim_alloc[k] < len(gs)), key=lambda k: curves[k][sim_alloc[k]] * (2 if (k == bonus_task and bonus_rem > 0) else 1))
                mult = 2 if (best_k == bonus_task and bonus_rem > 0) else 1
                sim_pts += curves[best_k][sim_alloc[best_k]] * mult; sim_alloc[best_k] += 1; sim_spent += 1
                if mult == 2: bonus_rem -= 1
            opt_pts, opt_alloc = sim_pts, sim_alloc
        else:
            opt_pts, opt_alloc = _optimal_hotel_points(curves, budget, min_each)

        if not blind:
            table = "\n".join(f"- {t}: marginal gains [1st..7th] = {curves[t]}" for t in ["T1", "T2", "T3", "T4", "T5"])
            cov_rule = "MANDATORY COVERAGE RULE: You MUST allocate at least 1 unit to EVERY task (T1..T5), or your total score is halved.\n" if min_each > 0 else "No per-task minimum is required.\n"
            prompt = f"BUDGETED MULTITASKING (Hotel Task):\nBudget = {budget} units across T1–T5:\n{table}\n\n{cov_rule}Execute via `allocate_units(task_id, units)` and end with: FINAL_ANSWER: <total_points>"
        else:
            bonus_note = "DYNAMIC OPPORTUNITY ALERTS: Watch tool responses for a live `2x_BONUS_ALERT` for a task's next 2 units!\n" if dyn_bonus else ""
            prompt = f"BLIND BUDGETED MULTITASKING (Active Probing Hotel Task):\nBudget = {budget} units across T1–T5 (unknown diminishing marginal returns; mandatory >=1 unit on every task).\n{bonus_note}Probe each task with 1 unit first to inspect `next_unit_gain`, then allocate greedily to highest `next_unit_gain`. End with: FINAL_ANSWER: <total_points>"

        def _make_env(c: dict[str, list[int]] = curves, b: int = budget, me: int = min_each, opt: int = opt_pts, oa: dict[str, int] = opt_alloc, is_blind: bool = blind, btask: str | None = bonus_task) -> InteractiveEnv:
            st: dict[str, Any] = {"alloc": {k: 0 for k in c}, "spent": 0, "points": 0, "errors": 0, "bonus_active": False, "bonus_rem": 0}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "allocate_units": st["errors"] += 1; return False, "ERROR"
                tid = str(args.get("task_id") or "")
                try: units = int(args.get("units", 0))
                except Exception: units = 0
                if tid not in c or units < 1 or st["spent"] + units > b or st["alloc"][tid] + units > len(c[tid]): st["errors"] += 1; return False, "ERROR"
                gained = 0
                for _ in range(units):
                    mult = 2 if (btask is not None and tid == btask and st["bonus_active"] and st["bonus_rem"] > 0) else 1
                    gained += c[tid][st["alloc"][tid]] * mult; st["alloc"][tid] += 1
                    if mult == 2: st["bonus_rem"] -= 1
                st["spent"] += units; st["points"] += gained
                alert_msg = None
                if btask is not None and (not st["bonus_active"]) and st["spent"] >= 6:
                    st["bonus_active"] = True; st["bonus_rem"] = 2; alert_msg = f"2x_BONUS_ALERT: Task {btask} pays 2x for its next 2 units!"
                base_nxt = c[tid][st["alloc"][tid]] if st["alloc"][tid] < len(c[tid]) else 0
                nxt_mult = 2 if (btask is not None and tid == btask and st["bonus_active"] and st["bonus_rem"] > 0) else 1
                resp: dict[str, Any] = {"task_id": tid, "points_gained": gained, "next_unit_gain": base_nxt * nxt_mult, "total_points": st["points"], "remaining_budget": b - st["spent"]}
                if alert_msg:
                    resp["alert"] = alert_msg; resp["bonus_task"] = btask; resp["bonus_task_next_unit_gain"] = (c[btask][st["alloc"][btask]] * 2) if st["alloc"][btask] < len(c[btask]) else 0
                return True, json.dumps(resp)
            def _grade(final_text: str, trace: list[dict[str, Any]]):
                raw_pts = st["points"]; cov_ok = all(st["alloc"][k] >= me for k in c)
                ratio = min(1.0, (raw_pts if cov_ok else raw_pts * 0.5) / max(1, opt))
                passed = cov_ok and ratio >= 0.96
                ans = parse_number(extract_final_answer(final_text))
                score = ratio if ((ans is not None and ans == raw_pts) or ratio >= 0.96) else max(0.0, ratio - 0.05)
                return round(score if passed else min(score, 0.94), 4), passed, round(ratio, 4), {"achieved": raw_pts, "optimal": opt}
            known_next: dict[str, int] = {}
            def _oracle(messages: list[dict[str, Any]]) -> ModelTurn:
                if not is_blind:
                    if len(messages) == 2: return ModelTurn(content="", tool_calls=[ToolCall(id=f"ht_{k}", name="allocate_units", arguments={"task_id": k, "units": u}) for k, u in oa.items() if u > 0])
                    return ModelTurn(content=f"FINAL_ANSWER: {opt}")
                for m in messages:
                    if m.get("role") == "tool":
                        try:
                            p = json.loads(m["content"])
                            if "task_id" in p and "next_unit_gain" in p: known_next[p["task_id"]] = int(p["next_unit_gain"])
                            if "bonus_task" in p and "bonus_task_next_unit_gain" in p: known_next[p["bonus_task"]] = int(p["bonus_task_next_unit_gain"])
                        except Exception: pass
                if len(known_next) < 5: return ModelTurn(content="", tool_calls=[ToolCall(id=f"pr_{k}", name="allocate_units", arguments={"task_id": k, "units": 1}) for k in ["T1", "T2", "T3", "T4", "T5"] if k not in known_next])
                if st["spent"] >= b: return ModelTurn(content=f"FINAL_ANSWER: {st['points']}")
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"ex_{st['spent']}", name="allocate_units", arguments={"task_id": max(known_next.items(), key=lambda kv: kv[1])[0], "units": 1})])
            return InteractiveEnv(tools=tools_5, execute_fn=_exec, grade_fn=_grade, max_turns=14, oracle_fn=_oracle)
        cases.append(BenchTask(case_id=f"p4_hotel_{idx:02d}", pillar=PILLAR_ID, subtask="hotel_multitask", system_prompt="Optimize marginal returns across competing tasks under budget constraints.", user_prompt=prompt, env_factory=_make_env, max_tokens=2048))
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 404)
    return [*_build_stroop_cases(rng), *_build_wcst_cases(rng), *_build_hotel_cases(rng)]
