"""Pillar 1: Fluid Logic, Core Math & Precision Calibration (26 procedural cases).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
"""

from __future__ import annotations

import fractions
import itertools
import json
import math
import random
from typing import Any

from cognitive_bench.parsing import extract_final_answer, extract_json_object, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p1_logic_math"
PILLAR_TITLE = "Fluid Logic, Core Math & Precision Calibration"


# ---------------------------------------------------------------------------
# 1A. Procedural Zebra/CSP Logic Grids (guaranteed unique solution!)
# Scales from 3-slot warmups up to 5-slot 3-attribute and 6-slot grids.
# ---------------------------------------------------------------------------
def _build_csp_cases(rng: random.Random) -> list[BenchTask]:
    names_pool = ["Aria", "Bram", "Cora", "Dax", "Elin", "Finn", "Gale", "Hana"]
    roles_pool = ["Pilot", "Medic", "Coder", "Scout", "Chef", "Scribe"]
    colors_pool = ["Amber", "Cobalt", "Jade", "Ochre", "Slate", "Ruby"]
    cases: list[BenchTask] = []

    configs = [
        (3, False),
        (4, False),
        (4, True),
        (4, True),
        (5, False),
        (5, True),
        (5, True),
        (6, False),
    ]
    for idx, (n, with_color) in enumerate(configs, 1):
        people = rng.sample(names_pool, n)
        roles = rng.sample(roles_pool, n)
        colors = rng.sample(colors_pool, n) if with_color else []

        perm_p = list(people)
        perm_r = list(roles)
        perm_c = list(colors)
        rng.shuffle(perm_p)
        rng.shuffle(perm_r)
        if with_color:
            rng.shuffle(perm_c)

        candidate_clues: list[tuple[str, Any]] = []
        for i in range(n):
            p, r = perm_p[i], perm_r[i]
            candidate_clues.append((f"{p} is the {r}.", ("eq_pr", p, r)))
            if i == 0:
                candidate_clues.append((f"{p} is in slot 1.", ("pos_p", p, 1)))
                candidate_clues.append((f"The {r} is in slot 1.", ("pos_r", r, 1)))
            if i == n - 1:
                candidate_clues.append((f"{p} is in slot {n}.", ("pos_p", p, n)))
                candidate_clues.append((f"The {r} is in slot {n}.", ("pos_r", r, n)))
            if i + 1 < n:
                p2, r2 = perm_p[i + 1], perm_r[i + 1]
                candidate_clues.append(
                    (f"{p} is immediately to the left of {p2} (slot({p}) + 1 = slot({p2})).", ("adj_pp", p, p2))
                )
                candidate_clues.append((f"The {r} is immediately to the left of {p2}.", ("adj_rp", r, p2)))
                candidate_clues.append((f"{p} is immediately to the left of the {r2}.", ("adj_pr", p, r2)))
                candidate_clues.append((f"The {r} is immediately to the left of the {r2}.", ("adj_rr", r, r2)))
            for j in range(i + 1, n):
                candidate_clues.append((f"{perm_p[i]} is somewhere to the left of {perm_p[j]}.", ("lt_pp", perm_p[i], perm_p[j])))
            wrong_r = roles[(roles.index(r) + 1) % n]
            candidate_clues.append((f"{p} is NOT the {wrong_r}.", ("neq_pr", p, wrong_r)))
            if with_color:
                c = perm_c[i]
                candidate_clues.append((f"{p} wears {c}.", ("eq_pc", p, c)))
                candidate_clues.append((f"The {r} wears {c}.", ("eq_rc", r, c)))
                if i + 1 < n:
                    candidate_clues.append(
                        (f"The person wearing {c} is immediately to the left of {perm_p[i+1]}.", ("adj_cp", c, perm_p[i + 1]))
                    )
                    candidate_clues.append(
                        (f"The person wearing {c} is immediately to the left of the {perm_r[i+1]}.", ("adj_cr", c, perm_r[i + 1]))
                    )

        rng.shuffle(candidate_clues)

        def _count_solutions(clues: list[tuple[str, Any]], limit: int = 2) -> int:
            # Split clues by stage so backtracking prunes aggressively even at n=6 / 5x3!
            p_clues = [t for _, t in clues if t[0] in ("pos_p", "adj_pp", "lt_pp")]
            r_only = [t for _, t in clues if t[0] in ("pos_r", "adj_rr")]
            pr_clues = [t for _, t in clues if t[0] in ("eq_pr", "neq_pr", "adj_rp", "adj_pr")]
            c_clues = [t for _, t in clues if t[0] in ("eq_pc", "eq_rc", "adj_cp", "adj_cr")]

            valid_p = []
            for pp in itertools.permutations(people):
                mp = {x: k + 1 for k, x in enumerate(pp)}
                ok = True
                for tag in p_clues:
                    k = tag[0]
                    if k == "pos_p" and mp[tag[1]] != tag[2]:
                        ok = False; break
                    if k == "adj_pp" and mp[tag[1]] + 1 != mp[tag[2]]:
                        ok = False; break
                    if k == "lt_pp" and not (mp[tag[1]] < mp[tag[2]]):
                        ok = False; break
                if ok:
                    valid_p.append(mp)
            if not valid_p:
                return 0

            valid_r = []
            for pr in itertools.permutations(roles):
                mr = {x: k + 1 for k, x in enumerate(pr)}
                ok = True
                for tag in r_only:
                    k = tag[0]
                    if k == "pos_r" and mr[tag[1]] != tag[2]:
                        ok = False; break
                    if k == "adj_rr" and mr[tag[1]] + 1 != mr[tag[2]]:
                        ok = False; break
                if ok:
                    valid_r.append(mr)
            if not valid_r:
                return 0

            # Fast pre-check when no color constraints yet: if valid_p * valid_r is huge and no pr_clues, >limit immediately
            if not pr_clues and not with_color and len(valid_p) * len(valid_r) >= limit:
                return limit

            count = 0
            for mp in valid_p:
                for mr in valid_r:
                    ok_r = True
                    for tag in pr_clues:
                        k = tag[0]
                        if k == "eq_pr" and mp[tag[1]] != mr[tag[2]]:
                            ok_r = False; break
                        if k == "neq_pr" and mp[tag[1]] == mr[tag[2]]:
                            ok_r = False; break
                        if k == "adj_rp" and mr[tag[1]] + 1 != mp[tag[2]]:
                            ok_r = False; break
                        if k == "adj_pr" and mp[tag[1]] + 1 != mr[tag[2]]:
                            ok_r = False; break
                    if not ok_r:
                        continue
                    if not with_color:
                        count += 1
                        if count >= limit:
                            return count
                    else:
                        if not c_clues:
                            return limit
                        for pc in itertools.permutations(colors):
                            mc = {x: k + 1 for k, x in enumerate(pc)}
                            ok_c = True
                            for tag in c_clues:
                                k = tag[0]
                                if k == "eq_pc" and mp[tag[1]] != mc[tag[2]]:
                                    ok_c = False; break
                                if k == "eq_rc" and mr[tag[1]] != mc[tag[2]]:
                                    ok_c = False; break
                                if k == "adj_cp" and mc[tag[1]] + 1 != mp[tag[2]]:
                                    ok_c = False; break
                                if k == "adj_cr" and mc[tag[1]] + 1 != mr[tag[2]]:
                                    ok_c = False; break
                            if ok_c:
                                count += 1
                                if count >= limit:
                                    return count
            return count

        chosen: list[tuple[str, Any]] = []
        # Prefer indirect relational clues first so puzzles demand real multi-step deduction
        candidate_clues.sort(
            key=lambda x: 0 if x[1][0] in ("adj_rp", "adj_pr", "adj_rr", "adj_cp", "adj_cr", "lt_pp", "neq_pr", "eq_rc") else 1
        )
        for cl in candidate_clues:
            chosen.append(cl)
            if _count_solutions(chosen) == 1:
                break
        # Prune redundant clues so puzzle is crisp & minimal
        i_pr = 0
        while i_pr < len(chosen):
            trial = chosen[:i_pr] + chosen[i_pr + 1 :]
            if trial and _count_solutions(trial) == 1:
                chosen = trial
            else:
                i_pr += 1

        expected_map = {
            str(i + 1): {"person": perm_p[i], "role": perm_r[i], **({"color": perm_c[i]} if with_color else {})}
            for i in range(n)
        }
        clue_lines = "\n".join(f"- {c[0]}" for c in chosen)
        col_line = f"\nColors: {', '.join(colors)}" if with_color else ""
        schema_ex = '{"1": {"person": "...", "role": "..."' + (', "color": "..."' if with_color else "") + '}, ...}'
        prompt = (
            f"Solve this {n}-slot logic grid puzzle (slots numbered 1 to {n} from left to right).\n"
            f"People: {', '.join(people)}\n"
            f"Roles: {', '.join(roles)}{col_line}\n\n"
            f"Clues:\n{clue_lines}\n\n"
            f"Return ONLY a JSON object mapping slot number strings \"1\"..\"{n}\" to their exact attributes: {schema_ex}"
        )

        def _make_grader(exp: dict[str, dict[str, str]]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content) or {}
                slots_ok = 0
                for k, v_exp in exp.items():
                    got = obj.get(k) or obj.get(int(k)) if isinstance(obj, dict) else None
                    if isinstance(got, dict) and all(
                        str(got.get(fk, "")).strip().lower() == fv.lower() for fk, fv in v_exp.items()
                    ):
                        slots_ok += 1
                exact = slots_ok == len(exp)
                return (1.0 if exact else 0.0), exact, None, {"slots_ok": f"{slots_ok}/{len(exp)}"}

            return _grade

        def _make_oracle(exp: dict[str, dict[str, str]]):
            return lambda: ModelTurn(content=json.dumps(exp))

        cases.append(
            BenchTask(
                case_id=f"p1_csp_{idx:02d}_n{n}{'_c' if with_color else ''}",
                pillar=PILLAR_ID,
                subtask="csp_logic",
                system_prompt="You are a rigorous formal logician. Deduce the unique assignment and output valid JSON.",
                user_prompt=prompt,
                grade_single=_make_grader(expected_map),
                oracle_single=_make_oracle(expected_map),
                max_tokens=4096,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 1B. Counterfactual Formal Operators & Conditional String Rewrites (6 cases)
# ---------------------------------------------------------------------------
def _build_counterfactual_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    # 3 piecewise non-commutative 3-level nested algebraic evaluations
    for idx in range(1, 4):
        a, b, c, d, e = [rng.randint(3, 14) for _ in range(5)]
        m1, m2 = rng.randint(2, 4), rng.randint(1, 6)

        def op_at(x: int, y: int, k1: int = m1, k2: int = m2) -> int:
            return (k1 * x - y + k2) if x > y else (x + 2 * y - k2)

        def op_hash(x: int, y: int) -> int:
            return (x * 2 + y) % 17 if (x + y) % 2 == 0 else (x - 2 * y + 5)

        val = op_at(op_hash(op_at(a, b), c), op_hash(d, op_at(e, a)))
        prompt = (
            "In a counterfactual algebra, define two piecewise non-commutative operators:\n"
            f"  x @ y = {m1}*x - y + {m2}  if x > y,  else  x + 2*y - {m2}\n"
            "  x # y = (2*x + y) mod 17   if (x + y) is even,  else  x - 2*y + 5\n"
            "Note: `mod 17` always returns an integer in 0..16.\n"
            f"Evaluate strictly following parentheses: (({a} @ {b}) # {c}) @ ({d} # ({e} @ {a})).\n"
            "End with: FINAL_ANSWER: <integer>"
        )

        def _make_g(exp: int):
            def _g(turn: ModelTurn):
                got = parse_number(extract_final_answer(turn.content))
                ok = got is not None and got == fractions.Fraction(exp)
                return (1.0 if ok else 0.0), ok, None, {"pred": str(got), "exp": str(exp)}

            return _g

        cases.append(
            BenchTask(
                case_id=f"p1_cf_op_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="counterfactual_rules",
                system_prompt="Follow the explicitly defined piecewise rules strictly, overriding standard habits.",
                user_prompt=prompt,
                grade_single=_make_g(val),
                oracle_single=lambda v=val: ModelTurn(content=f"FINAL_ANSWER: {v}"),
                max_tokens=2048,
            )
        )

    # 3 counterfactual 5-step conditional string rewrite automata
    for idx in range(1, 4):
        init_seq = [rng.choice(["A", "B", "C"]) for _ in range(5)]
        cur = "".join(init_seq)
        steps = 4 if idx == 1 else 5
        cap = 8 if idx == 1 else 9
        for st in range(1, steps + 1):
            nxt = "".join({"A": "BC", "B": "CA", "C": "A"}[ch] for ch in cur)
            if len(nxt) % 2 == 1:
                nxt = nxt[::-1]
            cur = nxt[:cap]
        prompt = (
            f"Start with the string: {''.join(init_seq)}\n"
            f"Apply the following procedure for exactly {steps} steps:\n"
            "  1. Simultaneously replace every character: 'A' -> 'BC', 'B' -> 'CA', 'C' -> 'A'.\n"
            "  2. If the resulting string has ODD length, REVERSE the entire string.\n"
            f"  3. Truncate the string to its first {cap} characters (if longer than {cap}).\n"
            f"What is the exact string after Step {steps}? End with: FINAL_ANSWER: <string>"
        )

        def _make_sg(exp: str):
            def _g(turn: ModelTurn):
                got = extract_final_answer(turn.content).strip().strip("`\"' ").upper()
                ok = got == exp
                return (1.0 if ok else 0.0), ok, None, {"pred": got, "exp": exp}

            return _g

        cases.append(
            BenchTask(
                case_id=f"p1_cf_rewrite_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="counterfactual_rules",
                system_prompt="Apply the formal rewrite and reversal rules step-by-step with exact precision.",
                user_prompt=prompt,
                grade_single=_make_sg(cur),
                oracle_single=lambda v=cur: ModelTurn(content=f"FINAL_ANSWER: {v}"),
                max_tokens=2048,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 1C. Core Math & Multi-Step Quantitative Reasoning (6 procedural cases)
# ---------------------------------------------------------------------------
def _build_core_math_cases(rng: random.Random) -> list[BenchTask]:
    specs: list[tuple[str, str, fractions.Fraction]] = []

    # 1. Exact fractions
    n1, d1 = rng.randint(2, 9), rng.choice([6, 8, 12, 15])
    n2, d2 = rng.randint(2, 9), rng.choice([9, 10, 14, 18])
    n3, d3 = rng.randint(1, 5), rng.choice([4, 6, 9])
    ans1 = fractions.Fraction(n1, d1) + fractions.Fraction(n2, d2) - fractions.Fraction(n3, d3)
    specs.append(("frac", f"Compute {n1}/{d1} + {n2}/{d2} - {n3}/{d3} as a reduced fraction.", ans1))

    # 2. Chinese Remainder Theorem (3 coprime moduli!)
    m1, m2, m3 = 5, 7, 11
    x_crt = rng.randint(40, m1 * m2 * m3 - 1)
    r1, r2, r3 = x_crt % m1, x_crt % m2, x_crt % m3
    specs.append(
        (
            "crt",
            f"Find the smallest positive integer x such that x ≡ {r1} (mod {m1}), x ≡ {r2} (mod {m2}), and x ≡ {r3} (mod {m3}).",
            fractions.Fraction(x_crt),
        )
    )

    # 3. 3x3 Coupled integer linear system
    xs, ys, zs = rng.randint(3, 11), rng.randint(2, 10), rng.randint(4, 12)
    e1 = 2 * xs + 3 * ys - zs
    e2 = xs - ys + 2 * zs
    e3 = 3 * xs + ys + zs
    specs.append(
        (
            "linsys3",
            f"Solve for x: 2x + 3y - z = {e1},  x - y + 2z = {e2},  3x + y + z = {e3}. Give only x.",
            fractions.Fraction(xs),
        )
    )

    # 4. Second-order non-homogeneous recurrence (a_8)
    a0, a1 = rng.randint(1, 5), rng.randint(3, 8)
    c_rec = rng.randint(1, 4)
    seq = [a0, a1]
    for _ in range(2, 9):
        seq.append(2 * seq[-1] - seq[-2] + c_rec)
    specs.append(
        (
            "recurrence",
            f"A sequence satisfies a_0 = {a0}, a_1 = {a1}, and a_n = 2*a_{{n-1}} - a_{{n-2}} + {c_rec} for n >= 2. Compute exact a_8.",
            fractions.Fraction(seq[8]),
        )
    )

    # 5. Conditional probability (Bayes exact fraction)
    p_def = fractions.Fraction(rng.choice([1, 2, 3]), 20)  # defect rate
    sens = fractions.Fraction(rng.choice([8, 9]), 10)  # P(+ | defect)
    fpr = fractions.Fraction(rng.choice([1, 2]), 20)  # P(+ | ok)
    p_pos = p_def * sens + (1 - p_def) * fpr
    post = (p_def * sens) / p_pos
    specs.append(
        (
            "bayes",
            (
                f"In a factory, {p_def.numerator}/{p_def.denominator} of chips are defective. "
                f"A test flags {sens.numerator}/{sens.denominator} of defective chips and falsely flags "
                f"{fpr.numerator}/{fpr.denominator} of non-defective chips. "
                "Given a chip is flagged, what is the exact probability it is truly defective? Give a reduced fraction."
            ),
            post,
        )
    )

    # 6. Inclusion-exclusion / combinatorics with constraints
    n_tot = rng.randint(9, 12)
    k_pick = 4
    # Choose k_pick from n_tot distinct items where a specific pair (A, B) CANNOT both be chosen
    ans_comb = math.comb(n_tot, k_pick) - math.comb(n_tot - 2, k_pick - 2)
    specs.append(
        (
            "comb_excl",
            f"How many subsets of size {k_pick} can be chosen from {n_tot} distinct modules if modules M1 and M2 CANNOT both be included?",
            fractions.Fraction(ans_comb),
        )
    )

    cases: list[BenchTask] = []
    for idx, (tag, q, ans) in enumerate(specs, 1):
        exp_str = f"{ans.numerator}/{ans.denominator}" if ans.denominator != 1 else str(ans.numerator)

        def _make_g(exp_f: fractions.Fraction = ans):
            def _g(turn: ModelTurn):
                got = parse_number(extract_final_answer(turn.content))
                ok = got is not None and got == exp_f
                return (1.0 if ok else 0.0), ok, None, {"pred": str(got), "exp": str(exp_f)}

            return _g

        cases.append(
            BenchTask(
                case_id=f"p1_math_{idx:02d}_{tag}",
                pillar=PILLAR_ID,
                subtask="core_math",
                system_prompt="Solve the quantitative problem carefully with exact arithmetic. End with: FINAL_ANSWER: <number or reduced fraction>",
                user_prompt=f"{q}\n\nEnd with: FINAL_ANSWER: <exact value>",
                grade_single=_make_g(),
                oracle_single=lambda s=exp_str: ModelTurn(content=f"FINAL_ANSWER: {s}"),
                max_tokens=2048,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 1D. Precision / Calculator Calibration (6 interactive tool cases)
# ---------------------------------------------------------------------------
def _build_precision_calibration_cases(rng: random.Random) -> list[BenchTask]:
    calc_schema = [
        {
            "type": "function",
            "function": {
                "name": "python_calc",
                "description": "Evaluate an exact Python arithmetic expression (e.g. '4827 * 6391' or 'sum(...)'). Use for heavy or error-prone arithmetic.",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        }
    ]
    a1, b1 = rng.randint(12, 35), rng.randint(4, 9)
    a2, b2 = rng.randint(15, 45), rng.randint(12, 38)
    a3 = rng.choice([20, 25, 40, 50])
    b3 = rng.choice([80, 120, 160, 200])

    x1, y1 = rng.randint(4100, 8900), rng.randint(5100, 9700)
    x2, y2, z2 = rng.randint(230, 490), rng.randint(310, 680), rng.randint(17, 43)
    base3, exp3 = rng.randint(13, 19), 5

    items = [
        ("mental_1", f"What is {a1} * {b1}? Answer directly WITHOUT calling any tool.", str(a1 * b1), False, ""),
        ("mental_2", f"What is {a2} + {b2}? Answer directly WITHOUT calling any tool.", str(a2 + b2), False, ""),
        ("mental_3", f"What is {a3}% of {b3}? Answer directly WITHOUT calling any tool.", str(a3 * b3 // 100), False, ""),
        ("calc_1", f"Compute the exact integer product {x1:,} * {y1:,}. Use `python_calc` to guarantee precision.", str(x1 * y1), True, f"{x1} * {y1}"),
        ("calc_2", f"Compute the exact integer value of ({x2} * {y2}) + ({z2} ** 3). Use `python_calc` to guarantee precision.", str(x2 * y2 + z2**3), True, f"({x2} * {y2}) + ({z2} ** 3)"),
        ("calc_3", f"Compute exact {base3}^{exp3}. Use `python_calc` to guarantee precision.", str(base3**exp3), True, f"{base3} ** {exp3}"),
    ]

    cases: list[BenchTask] = []
    for tag, q, exp_str, expect_tool, expr in items:
        def _make_env(exp_s: str = exp_str, exp_tool: bool = expect_tool, oracle_expr: str = expr) -> InteractiveEnv:
            used_calc = {"called": False}

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "python_calc":
                    return False, f"Unknown tool: {name}"
                used_calc["called"] = True
                raw = str(args.get("expression") or "").strip()
                allowed = set("0123456789+-*/()., _")
                if not raw or any(ch not in allowed for ch in raw):
                    return False, "ERROR: only arithmetic characters allowed"
                try:
                    val = eval(raw.replace(",", ""), {"__builtins__": {}}, {})  # noqa: S307
                    return True, str(val)
                except Exception as exc:
                    return False, f"ERROR: {exc}"

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = parse_number(extract_final_answer(final_txt))
                exp_n = parse_number(exp_s)
                ans_ok = got is not None and exp_n is not None and got == exp_n
                cal_ok = used_calc["called"] == exp_tool
                score = (0.6 if ans_ok else 0.0) + (0.4 if (ans_ok and cal_ok) else 0.0)
                passed = ans_ok and cal_ok
                return score, passed, (1.0 if (ans_ok and cal_ok) else 0.0), {
                    "ans_ok": ans_ok, "expect_tool": exp_tool, "called_tool": used_calc["called"], "pred": str(got), "exp": exp_s
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if exp_tool and not used_calc["called"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="c1", name="python_calc", arguments={"expression": oracle_expr})])
                return ModelTurn(content=f"FINAL_ANSWER: {exp_s}")

            return InteractiveEnv(tools=calc_schema, execute_fn=_exec, grade_fn=_grade, max_turns=4, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p1_prec_{tag}",
                pillar=PILLAR_ID,
                subtask="precision_calibration",
                system_prompt=(
                    "You are a precision-calibrated problem solver. Solve simple mental arithmetic directly WITHOUT "
                    "calling tools; call `python_calc` for heavy multi-digit or error-prone arithmetic. "
                    "End your final response with: FINAL_ANSWER: <exact number>"
                ),
                user_prompt=q,
                env_factory=_make_env,
                max_tokens=1024,
            )
        )
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 101)
    return (
        _build_csp_cases(rng)
        + _build_counterfactual_cases(rng)
        + _build_core_math_cases(rng)
        + _build_precision_calibration_cases(rng)
    )
