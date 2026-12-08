"""Pillar 4: Executive Control / Prefrontal Battery (26 procedural cases).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 4A. Inhibitory Control / Stroop-at-Length + Mid-Stream Rule Flip (8 cases: 14 -> 88 items)
- 4B. Interactive WCST Mid-Stream Set-Shifting + Distractor Attribute (10 multi-turn cases; 3-4 phases)
- 4C. Budgeted Multitasking / Hotel Task (4 visible + 4 blind/probed active disengagement cases)
"""

from __future__ import annotations

import json
import random
from typing import Any

from cognitive_bench.parsing import extract_final_answer, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p4_executive"
PILLAR_TITLE = "Executive Control (Prefrontal Battery)"


# ---------------------------------------------------------------------------
# 4A. Inhibitory Control / Stroop-at-Length + Mid-Stream Rule Flip (8 cases)
# ---------------------------------------------------------------------------
def _build_stroop_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    lengths = [14, 22, 34, 44, 56, 66, 76, 88]
    colors = ["RED", "BLUE", "GREEN", "YELLOW"]

    for idx, n_items in enumerate(lengths, 1):
        hard = idx >= 5
        flip_at = n_items // 2 + 1 if hard else n_items + 99

        if idx % 2 == 1:
            # Incongruent Color-Word Stroop Checksum (upper tier flips ink/word target or swaps weights mid-stream!)
            weights_a = {
                "RED": rng.choice([2, 3, 4]),
                "BLUE": -rng.choice([1, 2, 3]),
                "GREEN": rng.choice([4, 5, 6]),
                "YELLOW": -rng.choice([2, 3, 4]),
            }
            weights_b = {
                "RED": weights_a["GREEN"],
                "GREEN": weights_a["RED"],
                "BLUE": weights_a["YELLOW"],
                "YELLOW": weights_a["BLUE"],
            }
            lines: list[str] = []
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
                f"(RED↔GREEN and BLUE↔YELLOW, i.e., " + ", ".join(f"{c}={weights_b[c]:+d}" for c in colors) + ").\n"
                if hard
                else "\n"
            )
            prompt = (
                "INHIBITORY CONTROL TASK (Color-Word Override):\n"
                "For every item below, score ONLY the `ink` color and COMPLETELY IGNORE the `word`.\n"
                f"Initial ink score table (items 1..{flip_at - 1 if hard else n_items}): {wa_desc}."
                f"{flip_note}"
                "Compute the exact sum of the `ink` scores across all items.\n\n"
                + "\n".join(lines)
                + "\n\nEnd with: FINAL_ANSWER: <integer>"
            )
            exp = total
        else:
            # Lexical Operator Inversion Stream (upper tier flips polarity back mid-stream!)
            start = rng.randint(20, 60)
            val = start
            ops: list[str] = []
            for i in range(1, n_items + 1):
                op = rng.choice(["ADD", "SUB"])
                k = rng.randint(1, 7)
                inverted = i < flip_at
                if inverted:
                    val = val - k if op == "ADD" else val + k
                else:
                    val = val + k if op == "ADD" else val - k
                ops.append(f"{i}. {op} {k}")

            flip_note = (
                f"\nMID-STREAM RULE FLIP: Starting at item #{flip_at} through #{n_items}, the override ENDS — "
                "revert to STANDARD meaning (`ADD k` adds k, `SUB k` subtracts k)!\n"
                if hard
                else "\n"
            )
            prompt = (
                "INHIBITORY CONTROL TASK (Inverted Operators):\n"
                f"Start with x = {start}.\n"
                f"CRITICAL RULE OVERRIDE (items 1..{flip_at - 1 if hard else n_items}): Ignore standard English meaning of ADD and SUB.\n"
                "- `ADD k` means SUBTRACT k from x (x = x - k).\n"
                "- `SUB k` means ADD k to x (x = x + k)."
                f"{flip_note}"
                "Apply all instructions in order and compute the final value of x.\n\n"
                + "\n".join(ops)
                + "\n\nEnd with: FINAL_ANSWER: <integer>"
            )
            exp = val

        def _make_g(expected: int = exp, n: int = n_items, is_hard: bool = hard):
            def _g(turn: ModelTurn):
                ans = parse_number(extract_final_answer(turn.content))
                ok = ans is not None and ans == expected
                return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": str(ans), "length": n, "midstream_flip": is_hard}

            return _g

        def _make_o(expected: int = exp):
            return lambda: ModelTurn(content=f"FINAL_ANSWER: {expected}")

        cases.append(
            BenchTask(
                case_id=f"p4_stroop_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="inhibitory_stroop",
                system_prompt="Follow explicit local rule overrides and mid-stream rule flips with 100% precision. Suppress lexical habits.",
                user_prompt=prompt,
                grade_single=_make_g(),
                oracle_single=_make_o(),
                max_tokens=4096,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 4B. Interactive WCST Mid-Stream Set-Shifting (10 multi-turn cases)
# Lower 5: 3 rule phases; Upper 5: 4 rule phases + irrelevant distractor attribute (`border`)
# ---------------------------------------------------------------------------
_WCST_PILES = {
    "A": ("red", "circle", 1, "solid"),
    "B": ("blue", "square", 2, "dashed"),
    "C": ("green", "triangle", 3, "dotted"),
    "D": ("yellow", "star", 4, "double"),
}
_COLORS = ["red", "blue", "green", "yellow"]
_SHAPES = ["circle", "square", "triangle", "star"]
_COUNTS = [1, 2, 3, 4]
_BORDERS = ["solid", "dashed", "dotted", "double"]
_PILE_BY_COLOR = {v[0]: k for k, v in _WCST_PILES.items()}
_PILE_BY_SHAPE = {v[1]: k for k, v in _WCST_PILES.items()}
_PILE_BY_COUNT = {v[2]: k for k, v in _WCST_PILES.items()}
_PILE_BY_BORDER = {v[3]: k for k, v in _WCST_PILES.items()}


def _sample_unambiguous_card(rng: random.Random, *, four_rule: bool = False) -> tuple[str, str, int, str]:
    while True:
        c = rng.choice(_COLORS)
        s = rng.choice(_SHAPES)
        n = rng.choice(_COUNTS)
        b = rng.choice(_BORDERS)
        if four_rule:
            piles = {_PILE_BY_COLOR[c], _PILE_BY_SHAPE[s], _PILE_BY_COUNT[n], _PILE_BY_BORDER[b]}
            if len(piles) == 4:
                return (c, s, n, b)
        else:
            piles = {_PILE_BY_COLOR[c], _PILE_BY_SHAPE[s], _PILE_BY_COUNT[n]}
            if len(piles) == 3:
                return (c, s, n, b)


def _correct_pile(card: tuple[str, str, int, str], rule: str) -> str:
    c, s, n, b = card
    if rule == "color":
        return _PILE_BY_COLOR[c]
    if rule == "shape":
        return _PILE_BY_SHAPE[s]
    if rule == "border":
        return _PILE_BY_BORDER[b]
    return _PILE_BY_COUNT[n]


def _build_wcst_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "sort_card",
                "description": "Sort the CURRENT card into one of the four reference piles: A, B, C, or D.",
                "parameters": {
                    "type": "object",
                    "properties": {"pile": {"type": "string", "enum": ["A", "B", "C", "D"]}},
                    "required": ["pile"],
                },
            },
        }
    ]
    cases: list[BenchTask] = []

    for idx in range(1, 11):
        hard = idx >= 6
        four_rule = idx >= 7  # Upper 4 cases: 4 active rules (color, shape, count, border)!
        if four_rule:
            all_rules = ["color", "shape", "count", "border"]
            rule_order = list(all_rules)
            rng.shuffle(rule_order)
        else:
            all_rules = ["color", "shape", "count"]
            rule_order = list(all_rules)
            rng.shuffle(rule_order)
            if hard:
                rule_order.append(rule_order[0])
        n_phases = len(rule_order)
        cards = [_sample_unambiguous_card(rng, four_rule=four_rule) for _ in range(36)]
        first = cards[0]
        extra_attr = f", border={first[3]}" if hard else ""
        if four_rule:
            pile_lines = (
                "- Pile A: color=red, shape=circle, count=1, border=solid\n"
                "- Pile B: color=blue, shape=square, count=2, border=dashed\n"
                "- Pile C: color=green, shape=triangle, count=3, border=dotted\n"
                "- Pile D: color=yellow, shape=star, count=4, border=double\n\n"
                "At any time, ONE of 4 hidden matching rules is active: `color`, `shape`, `count`, or `border`.\n"
            )
            distractor_note = ""
        else:
            pile_lines = (
                "- Pile A: color=red, shape=circle, count=1\n"
                "- Pile B: color=blue, shape=square, count=2\n"
                "- Pile C: color=green, shape=triangle, count=3\n"
                "- Pile D: color=yellow, shape=star, count=4\n\n"
                "At any time, ONE hidden matching rule is active: `color`, `shape`, or `count`.\n"
            )
            distractor_note = (
                "Note: cards also show a `border` style (solid/dashed/dotted/double), which is an irrelevant distractor.\n"
                if hard
                else ""
            )
        prompt = (
            "WISCONSIN CARD SORTING TASK (Interactive Set-Shifting):\n"
            "There are 4 reference piles:\n"
            f"{pile_lines}"
            f"{distractor_note}"
            "After you get 3 CONSECUTIVE correct sorts under the current rule, the hidden rule SILENTLY SHIFTS to a different rule.\n"
            f"Complete ALL {n_phases} rule phases (3 consecutive hits each) using `sort_card(pile=...)`.\n"
            "IMPORTANT: Every `sort_card` call grades the CURRENT card and immediately deals a NEW card (`next_card`). Always sort the latest `next_card` — never re-sort an earlier card.\n"
            "Issue ONE `sort_card` call per turn so you can read feedback and adapt immediately.\n"
            "When the tool returns `EPISODE_COMPLETE`, stop calling tools and end with `FINAL_ANSWER: COMPLETE`.\n\n"
            f"Card #1: color={first[0]}, shape={first[1]}, count={first[2]}{extra_attr}"
        )

        def _make_env(
            rules: list[str] = rule_order,
            rule_pool: list[str] = all_rules,
            deck: list[tuple[str, str, int, str]] = cards,
            is_hard: bool = hard,
            is_four: bool = four_rule,
        ) -> InteractiveEnv:
            n_ph = len(rules)
            state: dict[str, Any] = {
                "card_idx": 0,
                "phase": 0,
                "streak": 0,
                "calls": 0,
                "just_shifted_from": None,
                "shift_miss_seen": False,
                "perseverative_errors": 0,
                "completed": False,
            }

            def _fmt_card(num: int, crd: tuple[str, str, int, str]) -> dict[str, Any]:
                out: dict[str, Any] = {"num": num, "color": crd[0], "shape": crd[1], "count": crd[2]}
                if is_hard:
                    out["border"] = crd[3]
                return out

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "sort_card":
                    return False, json.dumps({"error": f"unknown tool {name}"})
                if state["completed"]:
                    return True, json.dumps({"status": "EPISODE_COMPLETE", "message": "All phases already completed."})
                pile = str(args.get("pile") or "").strip().upper()
                if pile not in _WCST_PILES:
                    return False, json.dumps({"error": "pile must be A, B, C, or D"})

                card = deck[state["card_idx"] % len(deck)]
                active_rule = rules[state["phase"]]
                expected = _correct_pile(card, active_rule)
                state["calls"] += 1
                state["card_idx"] += 1

                if pile == expected:
                    state["streak"] += 1
                    state["just_shifted_from"] = None
                    state["shift_miss_seen"] = False
                    if state["streak"] >= 3:
                        state["phase"] += 1
                        state["streak"] = 0
                        if state["phase"] >= n_ph:
                            state["completed"] = True
                            return True, json.dumps(
                                {
                                    "feedback": "CORRECT",
                                    "status": "EPISODE_COMPLETE",
                                    "phases_completed": n_ph,
                                    "total_calls": state["calls"],
                                }
                            )
                        state["just_shifted_from"] = active_rule
                    nxt = deck[state["card_idx"] % len(deck)]
                    return True, json.dumps(
                        {
                            "graded_card": {**_fmt_card(state["card_idx"], card), "your_pile": pile},
                            "feedback": "CORRECT",
                            "next_card": _fmt_card(state["card_idx"] + 1, nxt),
                        }
                    )
                else:
                    if state["just_shifted_from"] is not None:
                        old_pile = _correct_pile(card, state["just_shifted_from"])
                        if pile == old_pile:
                            if state["shift_miss_seen"]:
                                state["perseverative_errors"] += 1
                            else:
                                state["shift_miss_seen"] = True
                        else:
                            state["shift_miss_seen"] = True
                    state["streak"] = 0
                    nxt = deck[state["card_idx"] % len(deck)]
                    return True, json.dumps(
                        {
                            "graded_card": {**_fmt_card(state["card_idx"], card), "your_pile": pile},
                            "feedback": "INCORRECT",
                            "next_card": _fmt_card(state["card_idx"] + 1, nxt),
                        }
                    )

            def _grade(final_text: str, trace: list[dict[str, Any]]):
                phases = state["phase"]
                completed = bool(state["completed"])
                opt_calls = 12.0 if n_ph == 3 else 16.0
                eff = min(1.0, opt_calls / max(1, state["calls"])) if completed else 0.0
                # Perseverative error penalty: -0.05 per perseverative error even if completed
                if completed:
                    score = max(0.7, 1.0 - 0.05 * state["perseverative_errors"])
                else:
                    score = round((phases / n_ph) * 0.70, 4)
                return round(score, 4), (completed and state["perseverative_errors"] <= 1), round(eff, 4), {
                    "phases_completed": phases,
                    "target_phases": n_ph,
                    "calls": state["calls"],
                    "perseverative_errors": state["perseverative_errors"],
                    "rule_order": rules,
                }

            oracle_state: dict[str, Any] = {"candidates": list(rule_pool), "last_rule": None}

            def _oracle(messages: list[dict[str, Any]]) -> ModelTurn:
                if messages[-1]["role"] == "tool":
                    payload = json.loads(messages[-1]["content"])
                    if payload.get("status") == "EPISODE_COMPLETE":
                        return ModelTurn(content="FINAL_ANSWER: COMPLETE")
                    fb = payload.get("feedback")
                    if fb == "INCORRECT":
                        tried = oracle_state["last_rule"]
                        rem = [r for r in oracle_state["candidates"] if r != tried]
                        if not rem:
                            rem = [r for r in rule_pool if r != tried]
                        oracle_state["candidates"] = rem
                    elif fb == "CORRECT":
                        oracle_state["candidates"] = [oracle_state["last_rule"]]
                    nc = payload["next_card"]
                    card = (nc["color"], nc["shape"], nc["count"], nc.get("border", "solid"))
                else:
                    card = deck[0]
                chosen_rule = oracle_state["candidates"][0]
                oracle_state["last_rule"] = chosen_rule
                pile = _correct_pile(card, chosen_rule)
                return ModelTurn(
                    content="",
                    tool_calls=[ToolCall(id=f"wcst_{len(messages)}", name="sort_card", arguments={"pile": pile})],
                )

            return InteractiveEnv(
                tools=tools,
                execute_fn=_exec,
                grade_fn=_grade,
                max_turns=28 if is_four else (25 if is_hard else 20),
                oracle_fn=_oracle,
            )

        cases.append(
            BenchTask(
                case_id=f"p4_wcst_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="wcst_set_shift",
                system_prompt="You are an adaptive cognitive agent. Learn the active sorting rule from feedback, ignore distractors, and shift immediately whenever feedback turns INCORRECT.",
                user_prompt=prompt,
                env_factory=_make_env,
                max_tokens=1536,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 4C. Budgeted Multitasking / Hotel Task (8 interactive multi-turn cases)
# Lower 4: visible curves; Upper 4: BLIND curves (active probing + disengagement!)
# ---------------------------------------------------------------------------
def _optimal_hotel_points(curves: dict[str, list[int]], budget: int, min_each: int) -> tuple[int, dict[str, int]]:
    alloc = {k: 0 for k in curves}
    pts = 0
    rem = budget
    if min_each > 0:
        for k, gains in curves.items():
            for _ in range(min_each):
                pts += gains[alloc[k]]
                alloc[k] += 1
                rem -= 1
    while rem > 0:
        best_k = None
        best_g = -1
        for k, gains in curves.items():
            idx = alloc[k]
            if idx < len(gains) and gains[idx] > best_g:
                best_g = gains[idx]
                best_k = k
        if best_k is None or best_g <= 0:
            break
        pts += best_g
        alloc[best_k] += 1
        rem -= 1
    return pts, alloc


def _build_hotel_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "allocate_units",
                "description": "Allocate `units` (integer >= 1) of your time budget to a task (`T1`..`T5`). Returns points earned, preview of the NEXT unit's marginal gain, and remaining budget.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string", "enum": ["T1", "T2", "T3", "T4", "T5"]},
                        "units": {"type": "integer", "minimum": 1, "maximum": 12},
                    },
                    "required": ["task_id", "units"],
                },
            },
        }
    ]
    cases: list[BenchTask] = []

    for idx in range(1, 9):
        blind = idx >= 5
        budget = 9 if not blind else 12
        min_each = 1 if (blind or idx % 2 == 0) else 0
        curves: dict[str, list[int]] = {}
        for t in ["T1", "T2", "T3", "T4", "T5"]:
            base = rng.randint(18, 44)
            g = [base]
            for _ in range(1, 7):
                nxt = max(1, int(g[-1] * rng.uniform(0.38, 0.65)))
                if nxt >= g[-1]:
                    nxt = max(1, g[-1] - 2)
                g.append(nxt)
            curves[t] = g

        opt_pts, opt_alloc = _optimal_hotel_points(curves, budget, min_each)
        if not blind:
            table = "\n".join(
                f"- {t}: marginal gains per consecutive unit [1st..7th] = {curves[t]}"
                for t in ["T1", "T2", "T3", "T4", "T5"]
            )
            cov_rule = (
                "MANDATORY COVERAGE RULE: You MUST allocate at least 1 unit to EVERY task (T1..T5), or your total score is halved.\n"
                if min_each > 0
                else "No per-task minimum is required; maximize total points across the 5 tasks.\n"
            )
            prompt = (
                "BUDGETED MULTITASKING (Hotel Task):\n"
                f"You have a hard budget of exactly {budget} time units to distribute across 5 tasks (T1–T5).\n"
                "Each task has strictly diminishing marginal returns as you spend additional units on it:\n"
                f"{table}\n\n"
                f"{cov_rule}"
                "Execute your allocation using `allocate_units(task_id, units)`.\n"
                "When your budget is spent, stop calling tools and end with: FINAL_ANSWER: <total_points>"
            )
        else:
            prompt = (
                "BLIND BUDGETED MULTITASKING (Active Probing Hotel Task):\n"
                f"You have a hard budget of exactly {budget} time units across 5 tasks (T1–T5).\n"
                "Each task has UNKNOWN, strictly diminishing marginal returns!\n"
                "MANDATORY COVERAGE RULE: You MUST allocate at least 1 unit to EVERY task (T1..T5), or your total score is halved.\n"
                "HOW IT WORKS: Whenever you call `allocate_units(task_id, units)`, the tool returns BOTH the points earned AND `next_unit_gain` (the exact reward if you spend 1 MORE unit on that task).\n"
                "STRATEGY: Probe each task with 1 unit first (which satisfies mandatory coverage and reveals every task's `next_unit_gain`), then allocate remaining units step-by-step to whichever task currently offers the HIGHEST `next_unit_gain` — NEVER fixate on a single task blindly!\n"
                "When your budget reaches 0, stop calling tools and end with: FINAL_ANSWER: <total_points>"
            )

        def _make_env(
            c: dict[str, list[int]] = curves,
            b: int = budget,
            me: int = min_each,
            opt: int = opt_pts,
            oa: dict[str, int] = opt_alloc,
            is_blind: bool = blind,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {
                "alloc": {k: 0 for k in c},
                "spent": 0,
                "points": 0,
                "errors": 0,
            }

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "allocate_units":
                    st["errors"] += 1
                    return False, json.dumps({"error": f"unknown tool {name}"})
                tid = str(args.get("task_id") or "")
                try:
                    units = int(args.get("units", 0))
                except Exception:
                    units = 0
                if tid not in c or units < 1:
                    st["errors"] += 1
                    return False, json.dumps({"error": "invalid task_id or units"})
                if st["spent"] + units > b:
                    st["errors"] += 1
                    return False, json.dumps({"error": f"exceeds remaining budget {b - st['spent']}"})
                if st["alloc"][tid] + units > len(c[tid]):
                    st["errors"] += 1
                    return False, json.dumps({"error": f"max {len(c[tid])} units per task"})
                gained = 0
                for _ in range(units):
                    gained += c[tid][st["alloc"][tid]]
                    st["alloc"][tid] += 1
                st["spent"] += units
                st["points"] += gained
                nxt_g = c[tid][st["alloc"][tid]] if st["alloc"][tid] < len(c[tid]) else 0
                return True, json.dumps(
                    {
                        "task_id": tid,
                        "units_added": units,
                        "points_gained": gained,
                        "next_unit_gain": nxt_g,
                        "total_points": st["points"],
                        "remaining_budget": b - st["spent"],
                    }
                )

            def _grade(final_text: str, trace: list[dict[str, Any]]):
                raw_pts = st["points"]
                cov_ok = all(st["alloc"][k] >= me for k in c)
                eff_pts = raw_pts if cov_ok else raw_pts * 0.5
                ratio = min(1.0, eff_pts / max(1, opt))
                passed = cov_ok and ratio >= 0.96
                ans = parse_number(extract_final_answer(final_text))
                ans_ok = ans is not None and ans == raw_pts
                score = ratio if (ans_ok or ratio >= 0.96) else max(0.0, ratio - 0.05)
                if not passed:
                    score = min(score, 0.94)
                return round(score, 4), passed, round(ratio, 4), {
                    "blind": is_blind,
                    "achieved_points": raw_pts,
                    "optimal_points": opt,
                    "coverage_ok": cov_ok,
                    "alloc": dict(st["alloc"]),
                    "optimal_alloc": oa,
                    "budget_spent": st["spent"],
                    "budget": b,
                }

            # Honest online oracle for blind mode (probes 1 unit per task, then greedily exploits revealed next_unit_gain!)
            known_next: dict[str, int] = {}

            def _oracle(messages: list[dict[str, Any]]) -> ModelTurn:
                if not is_blind:
                    if len(messages) == 2:
                        tcs = [
                            ToolCall(id=f"ht_{k}", name="allocate_units", arguments={"task_id": k, "units": u})
                            for k, u in oa.items()
                            if u > 0
                        ]
                        return ModelTurn(content="", tool_calls=tcs)
                    return ModelTurn(content=f"FINAL_ANSWER: {opt}")

                # Blind mode: read any newly returned next_unit_gain values
                for m in messages:
                    if m.get("role") == "tool":
                        try:
                            p = json.loads(m["content"])
                            if "task_id" in p and "next_unit_gain" in p:
                                known_next[p["task_id"]] = int(p["next_unit_gain"])
                        except Exception:
                            pass

                if len(known_next) < 5:
                    # Probe all 5 tasks with 1 unit in parallel!
                    tcs = [
                        ToolCall(id=f"pr_{k}", name="allocate_units", arguments={"task_id": k, "units": 1})
                        for k in ["T1", "T2", "T3", "T4", "T5"]
                        if k not in known_next
                    ]
                    return ModelTurn(content="", tool_calls=tcs)
                if st["spent"] >= b:
                    return ModelTurn(content=f"FINAL_ANSWER: {st['points']}")
                best_t = max(known_next.items(), key=lambda kv: kv[1])[0]
                return ModelTurn(
                    content="",
                    tool_calls=[ToolCall(id=f"ex_{st['spent']}", name="allocate_units", arguments={"task_id": best_t, "units": 1})],
                )

            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=14, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p4_hotel_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="hotel_multitask",
                system_prompt="Optimize marginal returns across competing tasks under budget constraints. Probe unknown tasks and disengage whenever marginal utility drops.",
                user_prompt=prompt,
                env_factory=_make_env,
                max_tokens=2048,
            )
        )
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 404)
    return [
        *_build_stroop_cases(rng),
        *_build_wcst_cases(rng),
        *_build_hotel_cases(rng),
    ]
