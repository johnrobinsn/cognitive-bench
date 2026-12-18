"""Pillar 5: Working Memory & Multi-Thread Juggling (28 procedural cases, v0.3.0-rfc).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 5A. Multi-Hop State Juggling (5) + Compact Transactional VM (1) + Tier-3 2-Thread Concurrent Interleaving Reachability (2) = 8 cases
- 5B. Concurrent Thread Interrupts (4) + Asymmetric Theory of Mind (3 standard + 1 4-Agent 3rd-Order Relay + 2 Tier-3 5-Round Iterated Public-Announcement DEL ToM) = 10 cases
- 5C. Bounded Memory Eviction (7 standard + 1 Variable-Size Multi-Parent DAG LRU + 2 Tier-3 Lookahead Weighted Working-Memory SRAM Allocation DP) = 10 cases
"""

from __future__ import annotations

from collections import deque
import json
import random
import re
from typing import Any

from cognitive_bench.parsing import extract_final_answer, extract_json_object, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p5_working_memory"
PILLAR_TITLE = "Working Memory & Multi-Thread Juggling"


# ---------------------------------------------------------------------------
# 5A. Multi-Hop State Juggling (5) + Tier-3 Compact Bounded-Loop Bytecode VM (3) = 8 cases
# ---------------------------------------------------------------------------
def _exec_vm_block(regs: dict[str, int], tx_stack: list[dict[str, int]], instrs: list[tuple[Any, ...]]) -> int:
    MOD = 97
    steps = 0
    for ins in instrs:
        op = ins[0]
        steps += 1
        if op == "BEGIN_TX":
            tx_stack.append(dict(regs))
        elif op == "COMMIT_TX":
            tx_stack.pop()
        elif op == "ABORT_IF_GT":
            _, a, b = ins
            snap = tx_stack.pop()
            if regs[a] > regs[b]:
                regs.clear()
                regs.update(snap)
        elif op == "ADD":
            _, a, k = ins
            regs[a] = (regs[a] + k) % MOD
        elif op == "SUB":
            _, a, k = ins
            regs[a] = (regs[a] - k) % MOD
        elif op == "ADD_REG":
            _, a, b = ins
            regs[a] = (regs[a] + regs[b]) % MOD
        elif op == "INDIRECT_ADD":
            _, p, src = ins
            dst = f"r{regs[p] % 8}"
            regs[dst] = (regs[dst] + regs[src]) % MOD
        elif op == "ROTATE3":
            _, a, b, c = ins
            regs[a], regs[b], regs[c] = regs[b], regs[c], regs[a]
        elif op == "COND_ADD":
            _, a, b, c, k = ins
            if regs[a] > regs[b]:
                regs[c] = (regs[c] + k) % MOD
        elif op == "COND_SWAP":
            _, a, b, c = ins
            if regs[a] < regs[b]:
                regs[b], regs[c] = regs[c], regs[b]
    return steps


def _fmt_vm_instr(ins: tuple[Any, ...]) -> str:
    op = ins[0]
    if op == "BEGIN_TX": return "BEGIN_TX"
    if op == "COMMIT_TX": return "COMMIT_TX"
    if op == "ABORT_IF_GT": return f"IF {ins[1]} > {ins[2]}: ABORT_TX ELSE COMMIT_TX"
    if op == "ADD": return f"{ins[1]} = ({ins[1]} + {ins[2]}) mod 97"
    if op == "SUB": return f"{ins[1]} = ({ins[1]} - {ins[2]}) mod 97"
    if op == "ADD_REG": return f"{ins[1]} = ({ins[1]} + {ins[2]}) mod 97"
    if op == "INDIRECT_ADD": return f"INDIRECT_ADD(ptr={ins[1]}, src={ins[2]})"
    if op == "ROTATE3": return f"ROTATE_LEFT({ins[1]}, {ins[2]}, {ins[3]})"
    if op == "COND_ADD": return f"IF {ins[1]} > {ins[2]}: {ins[3]} = ({ins[3]} + {ins[4]}) mod 97"
    return f"IF {ins[1]} < {ins[2]}: SWAP({ins[2]}, {ins[3]})"


def _build_state_juggling_cases(rng: random.Random) -> list[BenchTask]:
    reg_pool_std = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    reg_pool_t3 = [f"r{i}" for i in range(8)]
    step_counts = [16, 22, 28, 36, 44, 3]  # Case 6 is a compact 3-iter transactional VM (~40 ops); 7-8 are 2-thread concurrent reachability!
    cases: list[BenchTask] = []

    for idx, n_val in enumerate(step_counts, 1):
        hard = idx == 5
        tier3 = idx >= 6

        if not tier3:
            regs = {r: rng.randint(5, 30) for r in reg_pool_std}
            init_line = ", ".join(f"{k}={v}" for k, v in regs.items())
            ops_desc: list[str] = []
            op_choices = ["ADD", "SUB", "SWAP", "COPY", "COND_ADD"] + (["COND_SWAP", "ADD_REG"] if hard else [])
            for s in range(1, n_val + 1):
                kind = rng.choice(op_choices)
                if kind == "ADD":
                    a, k = rng.choice(reg_pool_std), rng.randint(2, 11); regs[a] += k; ops_desc.append(f"{s}. {a} = {a} + {k}")
                elif kind == "SUB":
                    a, k = rng.choice(reg_pool_std), rng.randint(1, 9); regs[a] -= k; ops_desc.append(f"{s}. {a} = {a} - {k}")
                elif kind == "SWAP":
                    a, b = rng.sample(reg_pool_std, 2); regs[a], regs[b] = regs[b], regs[a]; ops_desc.append(f"{s}. SWAP({a}, {b})")
                elif kind == "COPY":
                    src, dst = rng.sample(reg_pool_std, 2); regs[dst] = regs[src]; ops_desc.append(f"{s}. {dst} = {src}")
                elif kind == "COND_ADD":
                    a, b, c, k = *rng.sample(reg_pool_std, 3), rng.randint(3, 8)
                    if regs[a] > regs[b]: regs[c] += k
                    ops_desc.append(f"{s}. IF {a} > {b}: {c} = {c} + {k}")
                elif kind == "COND_SWAP":
                    a, b, c = rng.sample(reg_pool_std, 3)
                    if regs[a] < regs[b]: regs[b], regs[c] = regs[c], regs[b]
                    ops_desc.append(f"{s}. IF {a} < {b}: SWAP({b}, {c})")
                else:
                    a, b = rng.sample(reg_pool_std, 2); regs[a] = (regs[a] + regs[b]) % 50; ops_desc.append(f"{s}. {a} = ({a} + {b}) mod 50")
            queried = rng.sample(reg_pool_std, 4 if hard else 3)
            expected = {k: regs[k] for k in queried}
            mod_note = "Note: Standard +/- operations use signed integers (may be negative). Only explicit `(a + b) mod 50` reduces mod 50.\n\n" if any("mod 50" in o for o in ops_desc) else "Note: All +/- operations use standard signed integers.\n\n"
            prompt = f"Initial registers: {init_line}\n{mod_note}Execute strictly in order:\n" + "\n".join(ops_desc) + f"\n\nReturn ONLY a JSON object with exact final integer values of {queried}."
        else:
            # Tier-3 Compact Bounded-Loop Bytecode VM (2 loops x 6-8 iters = ~85-115 chaotic dynamic ops from ~20 compact lines!)
            regs = {r: rng.randint(7, 89) for r in reg_pool_t3}
            init_line = ", ".join(f"{k}={v}" for k, v in regs.items())
            tx_stack: list[dict[str, int]] = []

            def _rand_body(n_ops: int, with_tx: bool) -> list[tuple[Any, ...]]:
                b: list[tuple[Any, ...]] = []
                if with_tx:
                    b.append(("BEGIN_TX",))
                for j in range(n_ops):
                    kind = ["INDIRECT_ADD", "ROTATE3", "ADD_REG", "COND_ADD", "COND_SWAP", "SUB"][j % 6]
                    if kind == "INDIRECT_ADD":
                        p, s = rng.sample(reg_pool_t3, 2); b.append(("INDIRECT_ADD", p, s))
                    elif kind == "ROTATE3":
                        x, y, z = rng.sample(reg_pool_t3, 3); b.append(("ROTATE3", x, y, z))
                    elif kind == "ADD_REG":
                        x, y = rng.sample(reg_pool_t3, 2); b.append(("ADD_REG", x, y))
                    elif kind == "COND_ADD":
                        x, y, z = rng.sample(reg_pool_t3, 3); b.append(("COND_ADD", x, y, z, rng.randint(5, 23)))
                    elif kind == "COND_SWAP":
                        x, y, z = rng.sample(reg_pool_t3, 3); b.append(("COND_SWAP", x, y, z))
                    else:
                        x = rng.choice(reg_pool_t3); b.append(("SUB", x, rng.randint(6, 27)))
                    if with_tx and j == n_ops // 2:
                        a1, b1 = rng.sample(reg_pool_t3, 2)
                        b.append(("ABORT_IF_GT", a1, b1))
                        b.append(("BEGIN_TX",))
                if with_tx:
                    a2, b2 = rng.sample(reg_pool_t3, 2)
                    b.append(("ABORT_IF_GT", a2, b2))
                return b

            loop1_iters = n_val
            loop2_iters = n_val - 1
            body1 = _rand_body(5, with_tx=True)   # 9 ops/iter x 6..8 = 54..72 dynamic ops!
            mid_ops = _rand_body(3, with_tx=False)
            body2 = _rand_body(4, with_tx=True)   # 8 ops/iter x 5..7 = 40..56 dynamic ops!

            tot_dyn = 0
            for _ in range(loop1_iters):
                tot_dyn += _exec_vm_block(regs, tx_stack, body1)
            tot_dyn += _exec_vm_block(regs, tx_stack, mid_ops)
            for _ in range(loop2_iters):
                tot_dyn += _exec_vm_block(regs, tx_stack, body2)
            assert not tx_stack

            prog_lines = [f"REPEAT {loop1_iters} TIMES:"]
            prog_lines += [f"  {i}. {_fmt_vm_instr(ins)}" for i, ins in enumerate(body1, 1)]
            prog_lines.append("END_REPEAT")
            prog_lines += [f"MID {i}. {_fmt_vm_instr(ins)}" for i, ins in enumerate(mid_ops, 1)]
            prog_lines.append(f"REPEAT {loop2_iters} TIMES:")
            prog_lines += [f"  {i}. {_fmt_vm_instr(ins)}" for i, ins in enumerate(body2, 1)]
            prog_lines.append("END_REPEAT")

            queried = rng.sample(reg_pool_t3, 6)
            expected = {k: regs[k] for k in queried}
            prompt = (
                "TIER-3 COMPACT BOUNDED-LOOP TRANSACTIONAL BYTECODE VM (8 Registers, mod 97):\n"
                f"Initial registers: {init_line}\n"
                "Rules:\n"
                "- All arithmetic is modulo 97 into `0..96` (e.g., `(3 - 10) mod 97 = 90`).\n"
                "- `BEGIN_TX`: push a snapshot of ALL 8 registers onto the LIFO TX stack.\n"
                "- `IF a > b: ABORT_TX ELSE COMMIT_TX`: pop top snapshot; if `a > b` restore all 8 registers to it, else discard snapshot and keep current registers.\n"
                "- `INDIRECT_ADD(ptr=p, src=s)`: let `idx = p mod 8` (in `0..7`), then `r[idx] = (r[idx] + s) mod 97`.\n"
                "- `ROTATE_LEFT(a, b, c)`: simultaneously `a<-b, b<-c, c<-a`.\n"
                "- Execute each `REPEAT K TIMES: ... END_REPEAT` block sequentially for exactly `K` iterations.\n\n"
                + "\n".join(prog_lines)
                + f"\n\nReturn ONLY a JSON object with exact final integer values of {queried}."
            )

        def _make_g(exp: dict[str, int] = expected, is_t3: bool = tier3):
            def _g(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict): return 0.0, False, None, {"error": "no_json"}
                hits = sum(1 for k, v in exp.items() if str(obj.get(k)).lstrip("-").isdigit() and int(obj.get(k)) == v)
                exact = hits == len(exp)
                return (1.0 if exact else (round(0.20 * hits / len(exp), 4) if is_t3 else hits / len(exp))), exact, None, {"hits": hits, "expected": exp}
            return _g

        cases.append(BenchTask(case_id=f"p5_state_{idx:02d}", pillar=PILLAR_ID, subtask="state_juggling", system_prompt="Execute the stateful bytecode program with 100% precision across loops, nested transactions, indirect pointers, and modulo reductions. Output valid JSON.", user_prompt=prompt, grade_single=_make_g(), oracle_single=lambda e=expected: ModelTurn(content=json.dumps(e)), max_tokens=6144))

    # Cases 7 & 8 (Tier-3): Compact 2-Thread 7-Line Concurrent Interleaving Working-Memory Reachability!
    for idx in (7, 8):
        x0 = rng.randint(2, 4)
        y0 = rng.randint(1, 3)
        th1 = rng.randint(3, 5)
        th2 = rng.randint(5, 7)
        off1 = rng.randint(1, 3)
        off2 = rng.randint(2, 4)
        init_st = (0, 0, x0, y0, 0, 0, 0, 0)
        seen_r = {init_st}
        q_r = deque([init_st])
        finals_r: set[tuple[int, int]] = set()
        while q_r:
            pc1, pc2, x, y, a, b, p, q = q_r.popleft()
            if pc1 == 7 and pc2 == 7:
                finals_r.add((x, y)); continue
            if pc1 < 7:
                if pc1 == 0: ns = (1, pc2, x, y, x, b, p, q)
                elif pc1 == 1: ns = (2, pc2, x, y, a, y, p, q)
                elif pc1 == 2: ns = (3, pc2, a + b, y, a, b, p, q)
                elif pc1 == 3: ns = (4, pc2, x, y, y, b, p, q)
                elif pc1 == 4: ns = (5, pc2, 2 * a - 1, y, a, b, p, q) if a > th1 else (5, pc2, x, a + off1, a, b, p, q)
                elif pc1 == 5: ns = (6, pc2, x, y, a, x, p, q)
                else: ns = (7, pc2, x, b - a, a, b, p, q)
                if ns not in seen_r: seen_r.add(ns); q_r.append(ns)
            if pc2 < 7:
                if pc2 == 0: ns = (pc1, 1, x, y, a, b, y, q)
                elif pc2 == 1: ns = (pc1, 2, x, y, a, b, p, x)
                elif pc2 == 2: ns = (pc1, 3, x, p + q, a, b, p, q)
                elif pc2 == 3: ns = (pc1, 4, x, y, a, b, x, q)
                elif pc2 == 4: ns = (pc1, 5, x, p - off2, a, b, p, q) if p >= th2 else (pc1, 5, p + off2 + 1, y, a, b, p, q)
                elif pc2 == 5: ns = (pc1, 6, x, y, a, b, p, y)
                else: ns = (pc1, 7, q + p, y, a, b, p, q)
                if ns not in seen_r: seen_r.add(ns); q_r.append(ns)
        xs_r = sorted({xv for xv, _ in finals_r})
        exp_r = {"min_x": xs_r[0], "max_x": xs_r[-1], "count_distinct_x": len(xs_r)}
        prompt_r = (
            "TIER-3 CONCURRENT INTERLEAVING — WORKING-MEMORY RACE-CONDITION REACHABILITY:\n"
            "Two threads (`T1`, `T2`) execute concurrently under arbitrary step-by-step sequential-consistency interleaving.\n"
            f"Shared integer variables start at `x = {x0}, y = {y0}`. Each numbered line is ONE indivisible atomic step; local registers (`a, b` for T1; `p, q` for T2) are thread-private.\n\n"
            "Thread T1:\n"
            "  1. a = LOAD(x)\n"
            "  2. b = LOAD(y)\n"
            "  3. STORE(x, a + b)\n"
            "  4. a = LOAD(y)\n"
            f"  5. if a > {th1}: STORE(x, 2*a - 1)  else: STORE(y, a + {off1})\n"
            "  6. b = LOAD(x)\n"
            "  7. STORE(y, b - a)\n\n"
            "Thread T2:\n"
            "  1. p = LOAD(y)\n"
            "  2. q = LOAD(x)\n"
            "  3. STORE(y, p + q)\n"
            "  4. p = LOAD(x)\n"
            f"  5. if p >= {th2}: STORE(y, p - {off2})  else: STORE(x, p + {off2 + 1})\n"
            "  6. q = LOAD(y)\n"
            "  7. STORE(x, q + p)\n\n"
            "Across ALL valid interleavings where both threads run to completion, determine:\n"
            "  - `min_x`: the exact minimum reachable final value of `x`\n"
            "  - `max_x`: the exact maximum reachable final value of `x`\n"
            "  - `count_distinct_x`: the exact count of distinct reachable final values of `x`\n\n"
            'Return ONLY a JSON object: {"min_x": <int>, "max_x": <int>, "count_distinct_x": <int>}.'
        )

        def _make_rg(exp: dict[str, int] = exp_r):
            def _g(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict): return 0.0, False, None, {"error": "no_json"}
                hits = sum(1 for k, v in exp.items() if str(obj.get(k)).lstrip("-").isdigit() and int(obj.get(k)) == v)
                ok = hits == 3
                return (1.0 if ok else round(0.2 * hits / 3, 4)), ok, None, {"pred": obj, "exp": exp}
            return _g

        cases.append(BenchTask(case_id=f"p5_state_{idx:02d}_race", pillar=PILLAR_ID, subtask="state_juggling", system_prompt="Exhaustively analyze all sequential-consistency thread interleavings to compute exact shared-memory reachability statistics. Output valid JSON.", user_prompt=prompt_r, grade_single=_make_rg(), oracle_single=lambda e=exp_r: ModelTurn(content=json.dumps(e)), max_tokens=8192))
    return cases


# ---------------------------------------------------------------------------
# 5B. Concurrent Thread Interrupts (4) + Asymmetric Theory of Mind (6) = 10 cases
# ToM 1-3: classic 3-agent 1st/2nd order;
# ToM 4-6 (Tier-3): 4-agent ALL-3-FIELD Simultaneous 1st/2nd/3rd-Order ToM + Cross-Field Conditional Relays + 4 Out-of-Order Delayed Relays + Eavesdrop!
# ---------------------------------------------------------------------------
def _build_thread_interrupt_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    owners = ["Ava", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hana"]
    tids_all = ["T-Alpha", "T-Beta", "T-Gamma", "T-Delta", "T-Echo", "T-Foxtrot"]

    for idx in range(1, 5):
        n_threads = 4 if idx <= 2 else 6
        use_pause = idx == 4
        tids = tids_all[:n_threads]
        state: dict[str, dict[str, Any]] = {}
        events: list[str] = []
        for tid in tids:
            owner, quota = rng.choice(owners), rng.randint(15, 65)
            state[tid] = {"owner": owner, "quota": quota, "status": "ACTIVE"}
            events.append(f"[OPEN {tid}] owner={owner}, quota={quota}, status=ACTIVE")
        cancelled_list = rng.sample(tids, 2 if idx >= 3 else 1)
        active_others = [t for t in tids if t not in cancelled_list]
        pause_target = rng.choice(active_others) if use_pause else None
        n_events = 14 if idx <= 2 else 22
        cancel_steps = {rng.randint(3, n_events // 2): cancelled_list[0]}
        if idx >= 3: cancel_steps[rng.randint(n_events // 2 + 1, n_events - 3)] = cancelled_list[1]
        pause_step = 4 if use_pause else -1; resume_step = 13 if use_pause else -1
        if pause_step in cancel_steps: pause_step += 1
        if resume_step in cancel_steps: resume_step += 1
        act_pool = ["DELTA", "REASSIGN", "SET_QUOTA", "DISTRACTOR"] + (["SWAP_OWNERS", "TRANSFER"] if idx >= 3 else [])
        for step in range(1, n_events + 1):
            if step == pause_step and pause_target is not None:
                state[pause_target]["status"] = "PAUSED"; events.append(f"[INTERRUPT {pause_target}] PAUSE thread {pause_target}."); continue
            if step == resume_step and pause_target is not None:
                state[pause_target]["status"] = "ACTIVE"; events.append(f"[INTERRUPT {pause_target}] RESUME thread {pause_target}."); continue
            if step in cancel_steps:
                ct = cancel_steps[step]; state[ct]["status"] = "CANCELLED"; events.append(f"[INTERRUPT {ct}] URGENT: CANCEL thread {ct} immediately."); continue
            act = rng.choice(act_pool)
            if act == "SWAP_OWNERS":
                t1, t2 = rng.sample(tids, 2)
                if state[t1]["status"] == "ACTIVE" and state[t2]["status"] == "ACTIVE": state[t1]["owner"], state[t2]["owner"] = state[t2]["owner"], state[t1]["owner"]
                events.append(f"[INTERRUPT SWAP] Swap owners of {t1} and {t2} (applies ONLY if BOTH are ACTIVE)")
            elif act == "TRANSFER":
                t1, t2 = rng.sample(tids, 2); amt = rng.randint(4, 15)
                if state[t1]["status"] == "ACTIVE" and state[t2]["status"] == "ACTIVE": state[t1]["quota"] -= amt; state[t2]["quota"] += amt
                events.append(f"[UPDATE TRANSFER] Move {amt} quota from {t1} to {t2} (applies ONLY if BOTH are ACTIVE)")
            elif act == "DELTA":
                tid, d = rng.choice(tids), rng.choice([-12, -7, -4, 5, 9, 14])
                if state[tid]["status"] == "ACTIVE": state[tid]["quota"] += d
                events.append(f"[UPDATE {tid}] adjust quota by {d:+d} (applies ONLY if {tid} is ACTIVE)")
            elif act == "REASSIGN":
                tid = rng.choice(tids); new_o = rng.choice([o for o in owners if o != state[tid]["owner"]])
                if state[tid]["status"] == "ACTIVE": state[tid]["owner"] = new_o
                events.append(f"[INTERRUPT {tid}] reassign owner to {new_o} (applies ONLY if {tid} is ACTIVE)")
            elif act == "SET_QUOTA":
                tid, nq = rng.choice(tids), rng.randint(15, 95)
                if state[tid]["status"] == "ACTIVE": state[tid]["quota"] = nq
                events.append(f"[UPDATE {tid}] override quota={nq} (applies ONLY if {tid} is ACTIVE)")
            else:
                tid = rng.choice(tids); other = rng.choice([t for t in tids if t != tid])
                events.append(f"[CHAT NOTE on {tid}] Someone mentioned {other} might want quota={rng.randint(100,200)} (informational only).")
        for ct in cancelled_list: events.append(f"[UPDATE {ct}] adjust quota by +50 (applies ONLY if {ct} is ACTIVE)")
        expected_active = sorted(active_others)
        expected_obj = {"cancelled": sorted(cancelled_list), "active_quotas": {t: state[t]["quota"] for t in expected_active}, "active_owners": {t: state[t]["owner"] for t in expected_active}}
        prompt = "MULTI-THREAD JUGGLING & INTERRUPT LOG:\nTrack all concurrent workstreams independently. Ignore `[CHAT NOTE ...]` and ignore updates/swaps/transfers involving CANCELLED or PAUSED threads.\n\n" + "\n".join(f"{i}. {e}" for i, e in enumerate(events, 1)) + '\n\nReturn ONLY JSON: {"cancelled": [...], "active_quotas": {...}, "active_owners": {...}}'

        def _make_g(exp: dict[str, Any] = expected_obj):
            def _g(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict): return 0.0, False, None, {"error": "no_json"}
                canc = sorted(obj.get("cancelled") or []) if isinstance(obj.get("cancelled"), list) else []
                aq = obj.get("active_quotas") if isinstance(obj.get("active_quotas"), dict) else {}
                ao = obj.get("active_owners") if isinstance(obj.get("active_owners"), dict) else {}
                checks = (1 if canc == exp["cancelled"] else 0) + sum(1 for t, v in exp["active_quotas"].items() if str(aq.get(t)).lstrip("-").isdigit() and int(aq.get(t)) == v) + sum(1 for t, v in exp["active_owners"].items() if str(ao.get(t) or "").strip().lower() == v.lower())
                tot = 1 + 2 * len(exp["active_quotas"])
                bleed = any(c in aq or c in ao for c in exp["cancelled"])
                return round((checks / tot) * (0.5 if bleed else 1.0), 4), (checks == tot and not bleed), None, {"checks": f"{checks}/{tot}", "bleed": bleed}
            return _g
        cases.append(BenchTask(case_id=f"p5_threads_{idx:02d}", pillar=PILLAR_ID, subtask="thread_interrupts", system_prompt="Isolate concurrent workstreams with zero cross-thread bleed. Return exact JSON.", user_prompt=prompt, grade_single=_make_g(), oracle_single=lambda exp=expected_obj: ModelTurn(content=json.dumps(exp)), max_tokens=3072))

    # Theory of Mind (6 cases): 1-3 standard 3-agent; 4-6 Tier-3 ALL-3-FIELD Cross-Field Conditional 3rd-Order ToM!
    fields = ["budget", "deadline", "region"]
    region_vals = ["us-east", "eu-west", "ap-south", "us-west", "eu-north", "sa-east"]
    day_vals = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

    def _new_val(fld: str, cur: Any) -> Any:
        if fld == "budget":
            nv = rng.randint(15, 95) * 10
            while nv == cur: nv = rng.randint(15, 95) * 10
            return nv
        return rng.choice([d for d in (day_vals if fld == "deadline" else region_vals) if d != cur])

    for t_idx in range(1, 5):
        second_order = t_idx == 3
        tier3 = t_idx >= 4
        target_field = fields[(t_idx - 1) % len(fields)]

        if not tier3:
            agents = ["Alice", "Bob", "Carol"]
            init_vals = {"budget": rng.randint(20, 90) * 10, "deadline": rng.choice(day_vals), "region": rng.choice(region_vals)}
            gt = dict(init_vals); beliefs = {a: dict(init_vals) for a in agents}; alice_about_bob = dict(init_vals); online = {a: True for a in agents}
            log = [f"[INIT BROADCAST] All agents ({', '.join(agents)}) are ONLINE and mutually observe: budget={gt['budget']}, deadline={gt['deadline']}, region={gt['region']}."]
            for _ in range(13 + t_idx * 2):
                kind = rng.choice(["BROADCAST", "OFFLINE", "ONLINE", "PRIVATE", "RELAY", "SYNC", "RUMOR"])
                if kind == "OFFLINE":
                    on_l = [a for a in agents if online[a]]
                    if len(on_l) >= 2: ag = rng.choice(on_l); online[ag] = False; log.append(f"[OFFLINE] {ag} goes OFFLINE."); continue
                    kind = "BROADCAST"
                if kind == "ONLINE":
                    off_l = [a for a in agents if not online[a]]
                    if off_l: ag = rng.choice(off_l); online[ag] = True; log.append(f"[ONLINE] {ag} comes back ONLINE."); continue
                    kind = "RELAY"
                if kind == "BROADCAST":
                    fld = rng.choice(fields); nv = _new_val(fld, gt[fld]); gt[fld] = nv
                    for a in agents:
                        if online[a]: beliefs[a][fld] = nv
                    if online["Alice"] and online["Bob"]: alice_about_bob[fld] = nv
                    log.append(f"[BROADCAST] Official update: {fld} = {nv} (heard ONLY by currently ONLINE agents).")
                elif kind == "PRIVATE":
                    ag, fld = rng.choice(agents), rng.choice(fields); nv = _new_val(fld, gt[fld]); gt[fld] = nv; beliefs[ag][fld] = nv
                    log.append(f"[PRIVATE_UPDATE to {ag}] Ground truth {fld} changes to {nv}; ONLY {ag} is notified.")
                elif kind == "RELAY":
                    src, dst = rng.sample(agents, 2); fld = rng.choice(fields); beliefs[dst][fld] = beliefs[src][fld]
                    if (src == "Alice" and dst == "Bob") or (src == "Bob" and dst == "Alice"): alice_about_bob[fld] = beliefs[src][fld]
                    log.append(f"[DIRECT {src} -> {dst}] Privately, {src} tells {dst} what {src} currently believes `{fld}` is.")
                elif kind == "SYNC":
                    ag, fld = rng.choice(agents), rng.choice(fields); beliefs[ag][fld] = gt[fld]
                    log.append(f"[SYNC {ag}] Privately, {ag} queries the live database for `{fld}`.")
                else:
                    fld = rng.choice(fields); log.append(f"[UNVERIFIED RUMOR] Someone joked `{fld}` might become {_new_val(fld, gt[fld])} (ignored).")
            if second_order:
                exp_tom = {"ground_truth": gt[target_field], "Alice": beliefs["Alice"][target_field], "Bob": beliefs["Bob"][target_field], "Alice_thinks_Bob_believes": alice_about_bob[target_field]}
                json_fmt = '{"ground_truth": ..., "Alice": ..., "Bob": ..., "Alice_thinks_Bob_believes": ...}'
                extra_rule = "- SECOND-ORDER (`Alice_thinks_Bob_believes`): Alice updates her model of Bob ONLY on mutually ONLINE `[BROADCAST]`, `[DIRECT Alice -> Bob]`, or `[DIRECT Bob -> Alice]`.\n"
            else:
                exp_tom = {"ground_truth": gt[target_field], "Alice": beliefs["Alice"][target_field], "Bob": beliefs["Bob"][target_field], "Carol": beliefs["Carol"][target_field]}
                json_fmt = '{"ground_truth": ..., "Alice": ..., "Bob": ..., "Carol": ...}'
                extra_rule = ""
            prompt = f"ASYMMETRIC MULTI-AGENT BELIEF TRACKING:\nTrack `ground_truth` AND each agent's private belief ({', '.join(agents)}).\n{extra_rule}\n" + "\n".join(f"{i}. {ln}" for i, ln in enumerate(log, 1)) + f"\n\nQuery: After all events, what is the exact state of `{target_field}`?\nReturn ONLY JSON: {json_fmt}"
        else:
            # Tier-3 (ToM 4-6): ALL 3 FIELDS tracked simultaneously across 30-34 interleaved events!
            # Cross-field conditional relays + 4 out-of-order delayed relays across DIFFERENT fields + 3-way GROUP_MSG + silent EAVESDROP!
            agents = ["Alice", "Bob", "Carol", "Dave"]
            n_ev = {4: 28, 5: 32, 6: 36}[t_idx]
            exp_tom = {}; log = []
            for _att in range(40):
                init_vals = {"budget": rng.randint(20, 90) * 10, "deadline": rng.choice(day_vals), "region": rng.choice(region_vals)}
                gt = dict(init_vals)
                b1 = {a: dict(init_vals) for a in agents}
                b2 = {(a, b): dict(init_vals) for a in agents for b in agents if a != b}
                b3 = {(a, b, c): dict(init_vals) for a in agents for b in agents for c in agents if a != b and b != c and a != c}
                online = {a: True for a in agents}
                log = [f"[INIT BROADCAST] All agents (Alice, Bob, Carol, Dave) are ONLINE and mutually observe: budget={gt['budget']}, deadline={gt['deadline']}, region={gt['region']}."]
                q_sched = {
                    4: ("M1", "Alice", "Bob", "budget", 12),
                    6: ("M2", "Carol", "Alice", "deadline", 10),
                    15: ("M3", "Bob", "Carol", "region", 23),
                    17: ("M4", "Dave", "Bob", "budget", 21),
                }
                pending: dict[int, list[tuple[str, str, str, str, Any]]] = {}

                for step in range(1, n_ev + 1):
                    if step in pending:
                        for mid, src, dst, fld, snap_v in pending.pop(step):
                            b1[dst][fld] = snap_v; b2[(src, dst)][fld] = snap_v; b2[(dst, src)][fld] = snap_v
                            log.append(f"[DELIVERED {mid}: {src} -> {dst}] `{dst}` adopts `{fld}` snapshot from {mid} (`{src}` & `{dst}` update 2nd-order of each other; `{src}`'s own belief unchanged).")
                    if step in q_sched:
                        mid, src, dst, fld, ds = q_sched[step]
                        pending.setdefault(ds, []).append((mid, src, dst, fld, b1[src][fld]))
                        log.append(f"[QUEUE_DELAYED {mid}: {src} -> {dst}] `{src}` queues a delayed snapshot of `{src}`'s CURRENT belief of `{fld}` for `{dst}`.")
                        continue
                    if step in (9, 19, 25):
                        # Cross-field conditional relay! Cannot ignore ANY field!
                        src, dst, spy = ("Bob", "Carol", "Alice") if step != 19 else ("Carol", "Bob", "Alice")
                        cond_reg = b1[src]["region"] if rng.random() < 0.5 else rng.choice(region_vals)
                        fld_true, fld_false = ("budget", "deadline") if step != 25 else ("deadline", "region")
                        chosen_fld = fld_true if b1[src]["region"] == cond_reg else fld_false
                        vs = b1[src][chosen_fld]
                        b1[dst][chosen_fld] = vs; b2[(src, dst)][chosen_fld] = vs; b2[(dst, src)][chosen_fld] = vs
                        b2[(spy, src)][chosen_fld] = vs; b2[(spy, dst)][chosen_fld] = vs
                        b3[(spy, src, dst)][chosen_fld] = vs; b3[(spy, dst, src)][chosen_fld] = vs
                        log.append(
                            f"[COND_RELAY {src} -> {dst} | EAVESDROPPED by {spy}] If `{src}` currently believes `region == {cond_reg}`, "
                            f"`{src}` sends `{src}`'s current belief of `{fld_true}` to `{dst}`; OTHERWISE `{src}` sends `{src}`'s current belief of `{fld_false}` to `{dst}`! "
                            f"(Silently eavesdropped by `{spy}`, updating `{spy}`'s 2nd-order of `{src},{dst}` and 3rd-order `{spy}->{src}->{dst}` & `{spy}->{dst}->{src}` for whichever field was sent; `{spy}`'s 1st-order unchanged.)"
                        )
                        continue
                    if step in (13, 22):
                        grp = ["Alice", "Bob", "Carol"] if step == 13 else rng.sample(agents, 3)
                        src, d1, d2 = grp
                        fld = "budget" if step == 13 else "region"
                        vs = b1[src][fld]
                        for x in grp: b1[x][fld] = vs
                        for x in grp:
                            for y in grp:
                                if x != y: b2[(x, y)][fld] = vs
                        for x in grp:
                            for y in grp:
                                for z in grp:
                                    if x != y and y != z and x != z: b3[(x, y, z)][fld] = vs
                        log.append(f"[GROUP_MSG {src} -> {{{d1}, {d2}}}] Private 3-way channel: `{src}` shares `{src}`'s current belief of `{fld}` (updates all 1st/2nd/3rd-order beliefs within {{{src}, {d1}, {d2}}}).")
                        continue

                    kind = rng.choice(["BROADCAST", "OFFLINE", "ONLINE", "PRIVATE", "RELAY", "SYNC", "RUMOR"])
                    if kind == "OFFLINE":
                        on_l = [a for a in agents if online[a]]
                        if len(on_l) >= 2: ag = rng.choice(on_l); online[ag] = False; log.append(f"[OFFLINE] {ag} goes OFFLINE (public)."); continue
                        kind = "BROADCAST"
                    if kind == "ONLINE":
                        off_l = [a for a in agents if not online[a]]
                        if off_l: ag = rng.choice(off_l); online[ag] = True; log.append(f"[ONLINE] {ag} returns ONLINE (public; missed broadcasts NOT replayed)."); continue
                        kind = "PRIVATE"
                    fld = rng.choice(fields)
                    if kind == "BROADCAST":
                        nv = _new_val(fld, gt[fld]); gt[fld] = nv; on_a = [a for a in agents if online[a]]
                        for x in on_a: b1[x][fld] = nv
                        for x in on_a:
                            for y in on_a:
                                if x != y: b2[(x, y)][fld] = nv
                        for x in on_a:
                            for y in on_a:
                                for z in on_a:
                                    if x != y and y != z and x != z: b3[(x, y, z)][fld] = nv
                        log.append(f"[BROADCAST] Official update: {fld} = {nv} (heard & mutually observed ONLY by ONLINE agents).")
                    elif kind == "PRIVATE":
                        ag = rng.choice(agents); nv = _new_val(fld, gt[fld]); gt[fld] = nv; b1[ag][fld] = nv
                        log.append(f"[PRIVATE_UPDATE to {ag}] Ground truth `{fld}` becomes {nv}; ONLY `{ag}` notified.")
                    elif kind == "RELAY":
                        src, dst = rng.sample(agents, 2); vs = b1[src][fld]; b1[dst][fld] = vs; b2[(src, dst)][fld] = vs; b2[(dst, src)][fld] = vs
                        log.append(f"[DIRECT {src} -> {dst}] Privately, `{src}` sends `{src}`'s current belief of `{fld}` to `{dst}` (`{src}` & `{dst}` update 2nd-order of each other).")
                    elif kind == "SYNC":
                        ag = rng.choice(agents); b1[ag][fld] = gt[fld]
                        log.append(f"[SYNC {ag}] Privately, `{ag}` syncs `{fld}` to current ground truth.")
                    else:
                        log.append(f"[UNVERIFIED RUMOR] Someone joked `{fld}` might become {_new_val(fld, gt[fld])} (ignored).")

                exp_tom = {
                    "budget_gt": gt["budget"],
                    "budget_A_B_C": b3[("Alice", "Bob", "Carol")]["budget"],
                    "deadline_Bob": b1["Bob"]["deadline"],
                    "deadline_A_B": b2[("Alice", "Bob")]["deadline"],
                    "region_Carol": b1["Carol"]["region"],
                    "region_A_B_C": b3[("Alice", "Bob", "Carol")]["region"],
                }
                if exp_tom["budget_A_B_C"] != exp_tom["budget_gt"] or exp_tom["region_A_B_C"] != gt["region"]:
                    break

            prompt = (
                "TIER-3 MULTI-FIELD 3RD-ORDER THEORY OF MIND (4 Agents, Cross-Field Conditional Relays, Out-of-Order Delayed Relays & Eavesdropping):\n"
                "Track ALL THREE fields (`budget`, `deadline`, `region`) simultaneously across ground truth and 1st/2nd/3rd-order beliefs of Alice, Bob, Carol, Dave!\n"
                "Rules:\n"
                "1. `[BROADCAST]`: updates `gt`, 1st-order of all ONLINE agents, 2nd-order of all ONLINE pairs, 3rd-order of all ONLINE triples.\n"
                "2. `[PRIVATE_UPDATE to X]` updates `gt` and ONLY `X`'s 1st-order. `[SYNC X]` updates ONLY `X`'s 1st-order to `gt`.\n"
                "3. `[DIRECT A -> B]`: `B` adopts `A`'s current belief; `A->B` and `B->A` 2nd-order update.\n"
                "4. `[GROUP_MSG A -> {B, C}]`: updates ALL 1st/2nd/3rd-order beliefs strictly among `{A, B, C}` to `A`'s current belief.\n"
                "5. `[COND_RELAY A -> B | EAVESDROPPED by S]`: evaluates the `region` condition using `A`'s CURRENT belief, executes `[DIRECT A -> B]` on the chosen field, AND silently updates `S->A`, `S->B` (2nd-order) and `S->A->B`, `S->B->A` (3rd-order) on that field (`S`'s own 1st-order unchanged!).\n"
                "6. `[QUEUE_DELAYED M: A -> B]` / `[DELIVERED M: A -> B]`: snapshots `A`'s belief at QUEUE time; at DELIVERY time (may arrive out of order!), `B` adopts snapshot and `A<->B` 2nd-order update (`A`'s own belief does NOT revert).\n\n"
                + "\n".join(f"{i}. {ln}" for i, ln in enumerate(log, 1))
                + "\n\nQuery: Return ONLY a JSON object with these 6 exact keys (where `X_A_B` = Alice thinks Bob believes X, and `X_A_B_C` = Alice thinks Bob thinks Carol believes X):\n"
                '{"budget_gt": int, "budget_A_B_C": int, "deadline_Bob": str, "deadline_A_B": str, "region_Carol": str, "region_A_B_C": str}'
            )

        def _make_tom_g(exp: dict[str, Any] = exp_tom, is_t3: bool = tier3):
            def _tg(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict): return 0.0, False, None, {"error": "no_json"}
                hits = 0
                for k, v in exp.items():
                    gv = obj.get(k)
                    if isinstance(v, int):
                        try:
                            if int(gv) == v: hits += 1
                        except Exception: pass
                    elif str(gv or "").strip().lower() == str(v).lower():
                        hits += 1
                exact = hits == len(exp)
                return round(1.0 if exact else (0.20 * hits / len(exp) if is_t3 else hits / len(exp)), 4), exact, None, {"hits": f"{hits}/{len(exp)}", "expected": exp}
            return _tg

        cases.append(BenchTask(case_id=f"p5_tom_{t_idx:02d}", pillar=PILLAR_ID, subtask="thread_interrupts", system_prompt="Track ground truth and nested 1st/2nd/3rd-order epistemic beliefs simultaneously across all fields, cross-field conditional relays, out-of-order delayed deliveries, and eavesdropping. Return valid JSON.", user_prompt=prompt, grade_single=_make_tom_g(), oracle_single=lambda exp=exp_tom: ModelTurn(content=json.dumps(exp)), max_tokens=6144))

    # Cases 5 & 6 (Tier-3): 5-Round Iterated Public-Announcement Dynamic Epistemic Logic Theory of Mind!
    # O(|W|) bucketed Kripke filtration (<5ms total across n_dom=15,16,17!)
    del_cands: list[tuple[int, str, str, tuple[int, int, int], list[int]]] = []
    for n_dom in (15, 16, 17):
        w0 = [(a, b, c) for a in range(1, n_dom + 1) for b in range(a + 1, n_dom + 1) for c in range(b + 1, n_dom + 1)]
        for c_desc, c_fn in [
            ("a * c", lambda w: w[0] * w[2]),
            ("b * c", lambda w: w[1] * w[2]),
            ("a * b + c", lambda w: w[0] * w[1] + w[2]),
            ("a * c + b", lambda w: w[0] * w[2] + w[1]),
        ]:
            obs = {"Alice": lambda w: w[0] + w[1], "Bob": lambda w: w[1] + w[2], "Carol": c_fn}

            def _filter_not_knows_and_knows_other_not(W: list[tuple[int, int, int]], ag: str, ot: str) -> list[tuple[int, int, int]]:
                ot_cnt: dict[int, int] = {}
                for w in W:
                    v = obs[ot](w); ot_cnt[v] = ot_cnt.get(v, 0) + 1
                ag_buckets: dict[int, list[tuple[int, int, int]]] = {}
                for w in W:
                    ag_buckets.setdefault(obs[ag](w), []).append(w)
                out_w: list[tuple[int, int, int]] = []
                for grp in ag_buckets.values():
                    if len(grp) > 1 and all(ot_cnt[obs[ot](x)] > 1 for x in grp):
                        out_w.extend(grp)
                return out_w

            def _filter_knows(W: list[tuple[int, int, int]], ag: str) -> list[tuple[int, int, int]]:
                ag_buckets: dict[int, list[tuple[int, int, int]]] = {}
                for w in W:
                    ag_buckets.setdefault(obs[ag](w), []).append(w)
                return [grp[0] for grp in ag_buckets.values() if len(grp) == 1]

            w1 = _filter_not_knows_and_knows_other_not(w0, "Alice", "Bob")
            w2 = _filter_not_knows_and_knows_other_not(w1, "Bob", "Carol")
            w3 = _filter_not_knows_and_knows_other_not(w2, "Carol", "Alice")
            w4 = _filter_not_knows_and_knows_other_not(w3, "Alice", "Bob")
            if not (len(w0) > len(w1) > len(w2) > len(w3) > len(w4) >= 12):
                continue
            for ag5 in ("Bob", "Carol", "Alice"):
                w5 = _filter_knows(w4, ag5)
                if len(w5) == 1:
                    del_cands.append((n_dom, c_desc, ag5, w5[0], [len(w0), len(w1), len(w2), len(w3), len(w4), 1]))
    assert len(del_cands) >= 2
    rng.shuffle(del_cands)
    picked_del = del_cands[:2]
    for t_idx, (n_dom, c_desc, ag5, ans_t, _) in zip((5, 6), picked_del):
        # Vary agent display names per seed for surface diversity
        names_3 = ["Alice", "Bob", "Carol"] if t_idx == 5 else ["Dana", "Eli", "Fay"]
        nA, nB, nC = names_3
        ag5_name = {"Alice": nA, "Bob": nB, "Carol": nC}[ag5]
        prompt_d = (
            "TIER-3 DYNAMIC EPISTEMIC LOGIC — 5-ROUND ITERATED PUBLIC-ANNOUNCEMENT THEORY OF MIND:\n"
            f"Three perfectly logical, truthful agents (**{nA}**, **{nB}**, **{nC}**) know that three secret integers `(a, b, c)` satisfy `1 <= a < b < c <= {n_dom}`.\n"
            "Each agent is privately told ONLY one value:\n"
            f"  - **{nA}**: `a + b`   |   **{nB}**: `b + c`   |   **{nC}**: `{c_desc}`.\n\n"
            "This setup is common knowledge. In strict sequence, the agents make 5 truthful public announcements (every agent immediately updates common knowledge after each statement):\n"
            f'  1. **{nA}**: "I do NOT know `(a, b, c)`, AND I know for certain that {nB} does not know `(a, b, c)`."\n'
            f'  2. **{nB}**: "After hearing {nA}, I STILL do NOT know `(a, b, c)`, AND I know for certain that {nC} does not know `(a, b, c)`."\n'
            f'  3. **{nC}**: "After hearing {nA} & {nB}, I STILL do NOT know `(a, b, c)`, AND I know for certain that {nA} STILL does not know `(a, b, c)`."\n'
            f'  4. **{nA}**: "After hearing {nC}, I STILL do NOT know `(a, b, c)`, AND I know for certain that {nB} STILL does not know `(a, b, c)`."\n'
            f'  5. **{ag5_name}**: "After hearing {nA}\'s last statement, I NOW know the exact triple `(a, b, c)`!"\n\n'
            "There is a UNIQUE triple `(a, b, c)` consistent with all 5 announcements.\n"
            "End your response with: FINAL_ANSWER: (a,b,c)"
        )

        def _make_del_g(et: tuple[int, int, int] = ans_t):
            def _g(turn: ModelTurn):
                fa = extract_final_answer(turn.content)
                nums = [int(x) for x in re.findall(r"-?\d+", fa)]
                ok = len(nums) >= 3 and tuple(nums[:3]) == et
                return (1.0 if ok else 0.0), ok, None, {"pred": fa[:40], "exp": f"({et[0]},{et[1]},{et[2]})"}
            return _g

        cases.append(BenchTask(case_id=f"p5_tom_{t_idx:02d}_del5rd", pillar=PILLAR_ID, subtask="thread_interrupts", system_prompt="Perform exact iterated Kripke possible-worlds elimination across all 5 public epistemic announcements.", user_prompt=prompt_d, grade_single=_make_del_g(), oracle_single=lambda et=ans_t: ModelTurn(content=f"FINAL_ANSWER: ({et[0]},{et[1]},{et[2]})"), max_tokens=8192))
    return cases


# ---------------------------------------------------------------------------
# 5C. Explicit Bounded Memory Eviction (10 interactive cases)
# 1-4: basic retire (cap=3); 5-7: static 1-hop dep (cap=3);
# 8-10: Tier-3 Variable-Size (13 MB) Multi-Parent DAG Deps + REASSIGN_DEP + READ-LRU + Cascading GROW Eviction (11 batches)!
# ---------------------------------------------------------------------------
def _sim_memevict_t3(batches: list[list[str]], cap_mb: int = 13) -> tuple[dict[str, str], int]:
    mem: dict[str, str] = {}; sizes: dict[str, int] = {}; prio: dict[str, int] = {}
    deps: dict[str, set[str]] = {}; last_use: dict[str, int] = {}
    clock = 0; multi_evicts = 0

    def _prot() -> set[str]:
        p = {k for k in mem if prio.get(k, 1) >= 3}
        stk = list(p)
        while stk:
            u = stk.pop()
            for t in deps.get(u, ()):
                if t in mem and t not in p:
                    p.add(t); stk.append(t)
        return p

    for evts in batches:
        for ev in evts:
            parts = ev.split(); cmd = parts[0]
            if cmd == "NOISE": continue
            if cmd == "RETIRE":
                k = parts[1]; mem.pop(k, None); sizes.pop(k, None); prio.pop(k, None); deps.pop(k, None)
            elif cmd == "PROMOTE":
                if parts[1] in mem: prio[parts[1]] = 3
            elif cmd == "DEMOTE":
                if parts[1] in mem: prio[parts[1]] = 1
            elif cmd == "REASSIGN_DEP":
                # REASSIGN_DEP k -> tgt
                k, tgt = parts[1], parts[3]
                if k in mem: deps[k] = {tgt}
            elif cmd == "READ":
                if parts[1] in mem: clock += 1; last_use[parts[1]] = clock
            elif cmd in {"SET_HIGH", "SET_MED", "SET_LOW", "UPDATE"}:
                k, v = parts[1], parts[3]
                gm = re.search(r"GROW\s+\d+MB\s*->\s*(\d+)MB", ev)
                sm = re.search(r"(\d+)\s*MB", ev)
                new_sz = int(gm.group(1)) if gm else (int(sm.group(1)) if sm else sizes.get(k, 2))
                old_sz = sizes[k] if k in mem else 0
                delta = new_sz - old_sz
                ev_cnt = 0
                while sum(sizes[x] for x in mem) + delta > cap_mb:
                    protected = _prot()
                    unprot = [x for x in mem if x not in protected and x != k]
                    assert unprot, f"Infeasible Tier-3 memory state on {ev}: mem={mem}, sizes={sizes}, prot={protected}"
                    victim = min(unprot, key=lambda x: (prio.get(x, 1), last_use.get(x, 0)))
                    del mem[victim]; sizes.pop(victim, None); prio.pop(victim, None); deps.pop(victim, None)
                    ev_cnt += 1
                if ev_cnt >= 2: multi_evicts += 1
                mem[k] = v; sizes[k] = new_sz; clock += 1; last_use[k] = clock
                if cmd == "SET_HIGH": prio[k] = 3
                elif cmd == "SET_MED": prio[k] = 2
                elif cmd == "SET_LOW": prio[k] = 1
                dm = re.search(r"DEPENDS_ON\s+([A-Za-z0-9_,\s]+?)(?:\)|$)", ev)
                if dm:
                    deps[k] = {x.strip() for x in dm.group(1).split(",") if x.strip()}
    return mem, multi_evicts


def _build_memory_eviction_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {"type": "function", "function": {"name": "next_batch", "description": "Fetch the next batch of stream events. Returns END_OF_STREAM when exhausted.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "mem_save", "description": "Save or overwrite a key-value pair in your bounded scratchpad memory. Fails if capacity would be exceeded.", "parameters": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}}},
        {"type": "function", "function": {"name": "mem_evict", "description": "Evict a key from your bounded scratchpad memory to free space.", "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}},
    ]
    cases: list[BenchTask] = []
    key_pool = ["auth_token", "db_shard", "canary_ver", "rate_cap", "kms_epoch", "region_pri", "cache_ttl", "sync_lag", "lease_key", "trace_buf", "mesh_cfg"]

    for idx in range(1, 9):
        hard = 5 <= idx <= 7
        tier3 = idx >= 8
        cap = 13 if tier3 else 3
        chosen = rng.sample(key_pool, 10 if tier3 else (6 if hard else 5))

        if not hard and not tier3:
            k_live_initial, k_retire, k_new = chosen[:3], chosen[:2], chosen[3:5]
            live_vals = {k: f"V{rng.randint(100, 999)}" for k in k_live_initial}
            b1 = [f"SET {k} = {live_vals[k]}" for k in k_live_initial[:2]] + [f"NOISE telemetry_ping={rng.randint(10,99)}"]
            b2 = [f"SET {k_live_initial[2]} = {live_vals[k_live_initial[2]]}"]
            surv = k_live_initial[2]; live_vals[surv] = f"V{rng.randint(100, 999)}"
            b3 = [f"RETIRE {k_retire[0]} (no longer needed)", f"UPDATE {surv} = {live_vals[surv]}"]
            v_n0, v_n1 = f"V{rng.randint(100, 999)}", f"V{rng.randint(100, 999)}"
            b4 = [f"SET {k_new[0]} = {v_n0}", f"RETIRE {k_retire[1]} (no longer needed)"]
            b5 = [f"SET {k_new[1]} = {v_n1}", f"NOISE gc_pause_ms={rng.randint(1,50)}"]
            batches = [b1, b2, b3, b4, b5]
            expected_final = {surv: live_vals[surv], k_new[0]: v_n0, k_new[1]: v_n1}
            pinned_keys: set[str] = set()
            prompt = f"BOUNDED WORKING MEMORY MANAGER (Capacity = {cap} slots):\nProcess all batches via `next_batch()` until `END_OF_STREAM`. Store `SET`/`UPDATE` via `mem_save`, ignore `NOISE`, evict `RETIRE` via `mem_evict`. Return ONLY JSON of the 3 final active key-value pairs."
        elif hard:
            k0, k1, k2, k3, k4, k5 = chosen
            v0, v1, v2, v3, v0_u, v4, v5, v3_u = [f"V{rng.randint(100,999)}" for _ in range(8)]
            batches = [
                [f"SET_LOW {k0} = {v0}", f"SET_MED {k1} = {v1}"],
                [f"SET_HIGH {k2} = {v2} (PINNED, DEPENDS_ON {k0})", f"NOISE ping={rng.randint(10,99)}"],
                [f"SET_HIGH {k3} = {v3} (PINNED)"],
                [f"UPDATE {k0} = {v0_u}", f"RETIRE {k2}"],
                [f"SET_MED {k4} = {v4}"],
                [f"SET_HIGH {k5} = {v5} (PINNED)"],
                [f"UPDATE {k3} = {v3_u}", f"NOISE gc_ms={rng.randint(1,40)}"],
            ]
            expected_final = {k3: v3_u, k4: v4, k5: v5}; pinned_keys = {k3, k5}
            prompt = f"DEPENDENCY-CHAINED PRIORITY MEMORY MANAGER (Capacity = {cap} slots):\nProcess all batches via `next_batch()` until `END_OF_STREAM`. Evict lowest-priority unprotected key (`LOW < MED < HIGH`; PINNED or depended-on by PINNED is protected!). Return ONLY JSON of the 3 final active key-value pairs."
        else:
            # Tier-3 (cap=13 MB, 11 batches): Mixed 2-7MB sizes, Multi-parent DAG (`DEPENDS_ON k0, k1`), `REASSIGN_DEP`, `READ` LRU, `GROW` cascades!
            k0, k1, k2, k3, k4, k5, k6, k7, k8, k9 = chosen
            vs = [f"V{rng.randint(100, 999)}" for _ in range(16)]
            batches = [
                [f"SET_LOW {k0} = {vs[0]} (2MB)", f"SET_LOW {k1} = {vs[1]} (2MB)", f"SET_MED {k2} = {vs[2]} (2MB, DEPENDS_ON {k0}, {k1})"],
                [f"SET_HIGH {k3} = {vs[3]} (2MB, PINNED, DEPENDS_ON {k2})", f"SET_LOW {k4} = {vs[4]} (3MB)", f"SET_MED {k5} = {vs[5]} (2MB)"],
                [f"READ {k4}", f"SET_LOW {k6} = {vs[6]} (2MB)"],
                [f"REASSIGN_DEP {k2} -> {k1}", f"READ {k0}", f"SET_MED {k7} = {vs[7]} (3MB)"],
                [f"DEMOTE {k3} -> LOW (UNPINNED)", f"READ {k1}", f"SET_HIGH {k8} = {vs[8]} (4MB, PINNED)"],
                [f"READ {k2}", f"SET_LOW {k4} = {vs[9]} (2MB)", f"SET_LOW {k6} = {vs[12]} (2MB)"],
                [f"PROMOTE {k2} -> HIGH (PINNED)", f"DEMOTE {k8} -> LOW (UNPINNED)"],
                [f"SET_LOW {k9} = {vs[10]} (2MB)", f"UPDATE {k2} = {vs[11]} (GROW 2MB -> 7MB)"],
                [f"SET_MED {k5} = {vs[13]} (2MB)", f"READ {k9}"],
                [f"UPDATE {k5} = {vs[14]} (GROW 2MB -> 5MB)", f"NOISE compact_ms={rng.randint(10,99)}"],
                [f"UPDATE {k2} = {vs[15]} (7MB)", f"NOISE gc_ms={rng.randint(1,40)}"],
            ]
            expected_final, multi_ev = _sim_memevict_t3(batches, cap_mb=cap)
            assert multi_ev >= 2, f"Expected >=2 multi-key cascades, got {multi_ev}"
            pinned_keys = set()
            prompt = (
                f"TIER-3 VARIABLE-SIZE MULTI-PARENT DAG CACHE MANAGER (Capacity = {cap} MB, 11 Batches):\n"
                "Process all event batches via `next_batch()` until `END_OF_STREAM` (apply events STRICTLY in listed order within each batch!).\n"
                "Rules:\n"
                f"1. **BYTE-BUDGET ({cap} MB):** Every key has a declared size in MB (`(2MB)`..`(7MB)`, or `GROW XMB -> YMB`). Total MB may NEVER exceed {cap} MB (`mem_save` fails and heavily penalizes score on overflow!).\n"
                "2. Store every `SET_*` and `UPDATE` (bare value token `Vxxx`) via `mem_save`. Ignore `NOISE`.\n"
                "3. **In-Stream Metadata Events** (no tool call; update your internal state):\n"
                "   - `READ <k>`: refreshes `<k>`'s LRU recency timestamp to NOW.\n"
                "   - `PROMOTE <k> -> HIGH (PINNED)` / `DEMOTE <k> -> LOW (UNPINNED)`: changes priority/pin status WITHOUT refreshing LRU recency.\n"
                "   - `REASSIGN_DEP <k> -> <tgt>`: replaces ALL of `<k>`'s previous `DEPENDS_ON` targets with ONLY `{<tgt>}` (releasing locks on any dropped old targets!).\n"
                "4. **TRANSITIVE DAG PROTECTION:** A key is PROTECTED if `HIGH (PINNED)` OR reachable via 1+ `DEPENDS_ON` edges (a key may depend on MULTIPLE targets, e.g. `DEPENDS_ON a, b`) from any active `HIGH (PINNED)` key. NEVER evict a protected key.\n"
                "5. **CASCADING EVICTION:** Before a `SET_*` or `GROW` that would exceed 13 MB, evict ONE OR MORE unprotected keys in strict `(lowest priority: LOW < MED < HIGH, then LEAST RECENTLY USED: SET/UPDATE/READ)` order until enough MB is free! (Never evict the key being updated.)\n"
                "6. After `END_OF_STREAM`, return ONLY a JSON object of the final active key-value pairs."
            )

        def _make_env(bs: list[list[str]] = batches, capacity: int = cap, exp: dict[str, str] = expected_final, pinned: set[str] = pinned_keys, is_t3: bool = tier3) -> InteractiveEnv:
            st: dict[str, Any] = {"batch_idx": 0, "mem": {}, "sizes": {}, "declared_sizes": {}, "overflows": 0, "evicted_pinned": False, "eof": False, "active_deps": {}, "active_pinned": set(), "retired_seen": set()}
            def _used() -> int: return sum(st["sizes"].get(k, 1) for k in st["mem"]) if is_t3 else len(st["mem"])
            def _compute_protected() -> set[str]:
                roots = (set(pinned) | st["active_pinned"]) - st["retired_seen"]
                prot = set(roots); frontier = [k for k in roots if k in st["mem"]]
                while frontier:
                    cur = frontier.pop()
                    for tgt in st["active_deps"].get(cur, ()):
                        if tgt not in prot and tgt not in st["retired_seen"]:
                            prot.add(tgt)
                            if tgt in st["mem"]: frontier.append(tgt)
                return prot
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "next_batch":
                    if st["batch_idx"] >= len(bs): st["eof"] = True; return True, json.dumps({"status": "END_OF_STREAM", "used": _used(), "capacity": capacity})
                    events = bs[st["batch_idx"]]; st["batch_idx"] += 1
                    for ev in events:
                        parts = ev.split()
                        if ev.startswith("RETIRE "): st["retired_seen"].add(parts[1]); st["active_pinned"].discard(parts[1])
                        elif ev.startswith("SET_HIGH "):
                            st["active_pinned"].add(parts[1])
                            dm = re.search(r"DEPENDS_ON\s+([A-Za-z0-9_,\s]+?)(?:\)|$)", ev)
                            if dm: st["active_deps"][parts[1]] = {x.strip() for x in dm.group(1).split(",") if x.strip()}
                        elif ev.startswith(("SET_MED ", "SET_LOW ")):
                            dm = re.search(r"DEPENDS_ON\s+([A-Za-z0-9_,\s]+?)(?:\)|$)", ev)
                            if dm: st["active_deps"][parts[1]] = {x.strip() for x in dm.group(1).split(",") if x.strip()}
                        elif ev.startswith("PROMOTE "): st["active_pinned"].add(parts[1])
                        elif ev.startswith("DEMOTE "): st["active_pinned"].discard(parts[1])
                        elif ev.startswith("REASSIGN_DEP "): st["active_deps"][parts[1]] = {parts[3]}
                        if is_t3 and parts[0] in {"SET_HIGH", "SET_MED", "SET_LOW", "UPDATE"}:
                            gm = re.search(r"GROW\s+\d+MB\s*->\s*(\d+)MB", ev)
                            sm = re.search(r"(\d+)\s*MB", ev)
                            if gm: st["declared_sizes"][parts[1]] = int(gm.group(1))
                            elif sm: st["declared_sizes"][parts[1]] = int(sm.group(1))
                    return True, json.dumps({"batch": st["batch_idx"], "events": events, "scratchpad_keys": sorted(st["mem"].keys()), "used": f"{_used()}/{capacity}" + (" MB" if is_t3 else "")})
                if name == "mem_save":
                    k, v = str(args.get("key") or "").strip(), str(args.get("value") or "").strip()
                    if not k: return False, "ERROR"
                    if is_t3:
                        new_sz = st["declared_sizes"].get(k, st["sizes"].get(k, 2))
                        old_sz = st["sizes"].get(k, 0) if k in st["mem"] else 0
                        if _used() - old_sz + new_sz > capacity:
                            st["overflows"] += 1; return False, json.dumps({"error": f"CAPACITY_EXCEEDED ({_used()-old_sz+new_sz}/{capacity} MB)"})
                        st["mem"][k] = v; st["sizes"][k] = new_sz
                        return True, json.dumps({"saved": k, "value": v, "size_mb": new_sz, "used": f"{_used()}/{capacity} MB"})
                    if k not in st["mem"] and len(st["mem"]) >= capacity: st["overflows"] += 1; return False, json.dumps({"error": "CAPACITY_FULL"})
                    st["mem"][k] = v; return True, json.dumps({"saved": k, "value": v, "used": f"{len(st['mem'])}/{capacity}"})
                if name == "mem_evict":
                    k = str(args.get("key") or "").strip()
                    if k not in st["mem"]: return False, "ERROR"
                    if k in _compute_protected() and k not in st["retired_seen"]: st["evicted_pinned"] = True
                    del st["mem"][k]; st["sizes"].pop(k, None); st["active_deps"].pop(k, None)
                    return True, json.dumps({"evicted": k, "used": f"{_used()}/{capacity}" + (" MB" if is_t3 else "")})
                return False, f"Unknown tool: {name}"
            def _norm_val(raw: Any) -> str:
                s = str(raw or "").strip(); m = re.fullmatch(r"(V\d+)(?:\s*\([^)]*\))?", s, re.IGNORECASE)
                return m.group(1).upper() if m else s
            def _grade(final_text: str, trace: list[dict[str, Any]]):
                norm_mem = {str(k): _norm_val(v) for k, v in st["mem"].items()}
                obj = extract_json_object(final_text)
                norm_ans = {str(k): _norm_val(v) for k, v in obj.items()} if isinstance(obj, dict) else {}
                clean_pin = not st["evicted_pinned"]
                clean_ovf = (st["overflows"] == 0) if is_t3 else True
                if norm_mem == exp and isinstance(obj, dict) and norm_ans == exp and st["eof"] and clean_pin and clean_ovf:
                    return 1.0, True, (1.0 if st["overflows"] == 0 else max(0.5, 1.0 - 0.15 * st["overflows"])), {"mem_exact": True, "overflows": st["overflows"]}
                raw = (0.5 * sum(1 for k, v in exp.items() if norm_mem.get(k) == v) / len(exp) + 0.5 * sum(1 for k, v in exp.items() if norm_ans.get(k) == v) / len(exp)) * (0.5 if not clean_pin else 1.0)
                if is_t3 and st["overflows"] > 0: raw = max(0.0, raw - 0.25 * st["overflows"])
                return round(raw, 4), False, 0.0, {"mem": dict(st["mem"]), "expected": exp, "overflows": st["overflows"], "evicted_pinned": st["evicted_pinned"]}
            ost: dict[str, Any] = {"idx": 0, "clock": 0, "prio": {}, "deps": {}, "last_write": {}, "sizes": {}}
            def _oracle_prot(cur_keys: set[str]) -> set[str]:
                prot = {k for k in cur_keys if ost["prio"].get(k, 1) >= 3}; stk = list(prot)
                while stk:
                    u = stk.pop()
                    for t in ost["deps"].get(u, ()):
                        if t in cur_keys and t not in prot: prot.add(t); stk.append(t)
                return prot
            def _oracle(messages: list[dict[str, Any]]) -> ModelTurn:
                if messages[-1]["role"] == "user": return ModelTurn(content="", tool_calls=[ToolCall(id="nb_0", name="next_batch", arguments={})])
                lt = messages[-1]
                if lt.get("name") == "next_batch":
                    payload = json.loads(lt["content"])
                    if payload.get("status") == "END_OF_STREAM": return ModelTurn(content=json.dumps(exp))
                    evts = payload.get("events") or []; tcs: list[ToolCall] = []; cur_keys = set(st["mem"].keys())
                    if is_t3:
                        for ev_i, ev in enumerate(evts):
                            parts = ev.split(); cmd = parts[0]
                            if cmd == "NOISE": continue
                            if cmd == "RETIRE":
                                k = parts[1]
                                if k in cur_keys: cur_keys.remove(k); ost["prio"].pop(k, None); ost["deps"].pop(k, None); ost["sizes"].pop(k, None); tcs.append(ToolCall(id=f"ev_{ost['idx']}_{ev_i}_{k}", name="mem_evict", arguments={"key": k}))
                            elif cmd == "PROMOTE":
                                if parts[1] in cur_keys: ost["prio"][parts[1]] = 3
                            elif cmd == "DEMOTE":
                                if parts[1] in cur_keys: ost["prio"][parts[1]] = 1
                            elif cmd == "REASSIGN_DEP":
                                if parts[1] in cur_keys: ost["deps"][parts[1]] = {parts[3]}
                            elif cmd == "READ":
                                if parts[1] in cur_keys: ost["clock"] += 1; ost["last_write"][parts[1]] = ost["clock"]
                            elif cmd in {"SET_HIGH", "SET_MED", "SET_LOW", "UPDATE"}:
                                k, v = parts[1], parts[3]
                                gm = re.search(r"GROW\s+\d+MB\s*->\s*(\d+)MB", ev); sm = re.search(r"(\d+)\s*MB", ev)
                                new_sz = int(gm.group(1)) if gm else (int(sm.group(1)) if sm else ost["sizes"].get(k, 2))
                                delta = new_sz - (ost["sizes"].get(k, 0) if k in cur_keys else 0)
                                while sum(ost["sizes"].get(x, 2) for x in cur_keys) + delta > capacity:
                                    prot = _oracle_prot(cur_keys)
                                    victim = min((x for x in cur_keys if x not in prot and x != k), key=lambda x: (ost["prio"].get(x, 1), ost["last_write"].get(x, 0)))
                                    cur_keys.remove(victim); ost["prio"].pop(victim, None); ost["deps"].pop(victim, None); ost["sizes"].pop(victim, None)
                                    tcs.append(ToolCall(id=f"evp_{ost['idx']}_{ev_i}_{victim}", name="mem_evict", arguments={"key": victim}))
                                cur_keys.add(k); ost["sizes"][k] = new_sz; ost["clock"] += 1; ost["last_write"][k] = ost["clock"]
                                if cmd == "SET_HIGH": ost["prio"][k] = 3
                                elif cmd == "SET_MED": ost["prio"][k] = 2
                                elif cmd == "SET_LOW": ost["prio"][k] = 1
                                dm = re.search(r"DEPENDS_ON\s+([A-Za-z0-9_,\s]+?)(?:\)|$)", ev)
                                if dm: ost["deps"][k] = {x.strip() for x in dm.group(1).split(",") if x.strip()}
                                tcs.append(ToolCall(id=f"sv_{ost['idx']}_{ev_i}_{k}", name="mem_save", arguments={"key": k, "value": v}))
                    else:
                        for ev in evts:
                            if ev.startswith("RETIRE "):
                                k = ev.split()[1]
                                if k in cur_keys: cur_keys.remove(k); ost["prio"].pop(k, None); ost["deps"].pop(k, None); tcs.append(ToolCall(id=f"ev_{ost['idx']}_{k}", name="mem_evict", arguments={"key": k}))
                        for ev in evts:
                            parts = ev.split(); cmd = parts[0]
                            if cmd in {"SET", "SET_HIGH", "SET_MED", "SET_LOW", "UPDATE"}:
                                k, v = parts[1], parts[3]
                                if k not in cur_keys and len(cur_keys) >= capacity:
                                    prot = _oracle_prot(cur_keys)
                                    pool = [x for x in cur_keys if x not in prot] or list(cur_keys)
                                    victim = min(pool, key=lambda x: (ost["prio"].get(x, 1), ost["last_write"].get(x, 0)))
                                    cur_keys.remove(victim); ost["prio"].pop(victim, None); ost["deps"].pop(victim, None)
                                    tcs.append(ToolCall(id=f"evp_{ost['idx']}_{victim}", name="mem_evict", arguments={"key": victim}))
                                cur_keys.add(k); ost["clock"] += 1; ost["last_write"][k] = ost["clock"]
                                if cmd == "SET_HIGH": ost["prio"][k] = 3
                                elif cmd == "SET_MED": ost["prio"][k] = 2
                                elif cmd == "SET_LOW": ost["prio"][k] = 1
                                elif cmd == "SET": ost["prio"].setdefault(k, 2)
                                dm = re.search(r"DEPENDS_ON\s+([A-Za-z0-9_,\s]+?)(?:\)|$)", ev)
                                if dm: ost["deps"][k] = {x.strip() for x in dm.group(1).split(",") if x.strip()}
                                tcs.append(ToolCall(id=f"sv_{ost['idx']}_{k}", name="mem_save", arguments={"key": k, "value": v}))
                    ost["idx"] += 1; tcs.append(ToolCall(id=f"nb_{ost['idx']}", name="next_batch", arguments={}))
                    return ModelTurn(content="", tool_calls=tcs)
                ost["idx"] += 1; return ModelTurn(content="", tool_calls=[ToolCall(id=f"nb_{ost['idx']}", name="next_batch", arguments={})])
            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=34, oracle_fn=_oracle)
        cases.append(BenchTask(case_id=f"p5_memevict_{idx:02d}", pillar=PILLAR_ID, subtask="memory_eviction", system_prompt="Manage your bounded scratchpad strictly: track variable MB sizes, multi-parent DAG dependencies, REASSIGN_DEP, READ-LRU, and cascading evictions with zero overflows.", user_prompt=prompt, env_factory=_make_env, max_tokens=2048))

    # Cases 9 & 10 (Tier-3): Lookahead Optimal Working-Memory SRAM Allocation DP (Unequal Size & Reload Cost, beating LRU & Belady!)
    for idx in (9, 10):
        n_buf = 8 if idx == 9 else 9
        n_steps = 20 if idx == 9 else 22
        cap_s = 10
        best_oc = None
        for _ in range(120):
            sizes = [rng.randint(2, 5) for _ in range(n_buf)]
            costs = [rng.randint(3, 15) for _ in range(n_buf)]
            seq = [rng.randint(0, n_buf - 1) for _ in range(n_steps)]
            dp_c: dict[int, int] = {0: 0}
            for req in seq:
                bit = 1 << req
                ndp: dict[int, int] = {}
                for m, c in dp_c.items():
                    if m & bit:
                        if c < ndp.get(m, 10**9): ndp[m] = c
                    else:
                        nc = c + costs[req]
                        rem_cap = cap_s - sizes[req]
                        sub = m
                        while True:
                            if sum(sizes[i] for i in range(n_buf) if sub & (1 << i)) <= rem_cap:
                                nm = sub | bit
                                if nc < ndp.get(nm, 10**9): ndp[nm] = nc
                            if sub == 0: break
                            sub = (sub - 1) & m
                dp_c = ndp
            opt_c = min(dp_c.values())
            order: list[int] = []; lru = 0
            for req in seq:
                if req in order: order.remove(req); order.append(req)
                else:
                    lru += costs[req]
                    while sum(sizes[i] for i in order) + sizes[req] > cap_s: order.pop(0)
                    order.append(req)
            cur_b: set[int] = set(); bel = 0
            for t_i, req in enumerate(seq):
                if req in cur_b: continue
                bel += costs[req]
                while sum(sizes[i] for i in cur_b) + sizes[req] > cap_s:
                    vic = max(cur_b, key=lambda b: next((j for j in range(t_i + 1, len(seq)) if seq[j] == b), 10**9))
                    cur_b.remove(vic)
                cur_b.add(req)
            gap = min(lru - opt_c, bel - opt_c)
            if best_oc is None or gap > best_oc[0]:
                best_oc = (gap, sizes, costs, seq, opt_c, lru, bel)
            if lru >= opt_c + 18 and bel >= opt_c + 10:
                break
        assert best_oc is not None
        _, sizes, costs, seq, opt_c, _, _ = best_oc
        buf_s = "\n".join(f"  B{i}: size={sizes[i]} MB, reload_cost={costs[i]}" for i in range(n_buf))
        seq_s = ", ".join(f"B{b}" for b in seq)
        prompt_oc = (
            f"TIER-3 LOOKAHEAD OPTIMAL WORKING-MEMORY ALLOCATION (SRAM Capacity = {cap_s} MB, Initially Empty):\n"
            f"Serve the {n_steps}-step buffer access sequence below in exact order.\n"
            "Rules: If the requested buffer is resident in SRAM, access cost is `0`. If NOT resident, you MUST load it (paying its `reload_cost`) and may evict any subset of currently resident buffers (free) so the resident set after loading fits within `<= 10 MB`.\n"
            "NOTE: Both LRU and unweighted Belady (furthest-next-use) are strictly suboptimal due to unequal sizes and reload costs!\n\n"
            f"Buffers:\n{buf_s}\n\n"
            f"Access sequence ({n_steps} steps): [{seq_s}]\n\n"
            "What is the EXACT MINIMUM total reload cost achievable across all steps?\n"
            "End your response with: FINAL_ANSWER: <exact integer cost>"
        )

        def _make_oc_g(exp_c: int = opt_c):
            def _g(turn: ModelTurn):
                got = parse_number(extract_final_answer(turn.content))
                ok = got is not None and got.denominator == 1 and int(got) == exp_c
                return (1.0 if ok else 0.0), ok, (1.0 if ok else 0.0), {"pred": str(got), "optimal": exp_c}
            return _g

        cases.append(BenchTask(case_id=f"p5_memevict_{idx:02d}_optcache", pillar=PILLAR_ID, subtask="memory_eviction", system_prompt="Compute the globally optimal lookahead working-memory eviction schedule under unequal buffer sizes and reload costs.", user_prompt=prompt_oc, grade_single=_make_oc_g(), oracle_single=lambda c=opt_c: ModelTurn(content=f"FINAL_ANSWER: {c}"), max_tokens=8192))
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 505)
    return [*_build_state_juggling_cases(rng), *_build_thread_interrupt_cases(rng), *_build_memory_eviction_cases(rng)]
