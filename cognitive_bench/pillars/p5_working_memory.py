"""Pillar 5: Working Memory & Multi-Thread Juggling (24 procedural cases).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 5A. Multi-Hop State Juggling (8 cases: 16 -> 68 transitions incl. SWAP/COPY/COND/NEGATE)
- 5B. Concurrent Thread Interrupts & Zero Split-Brain (8 cases: 4-6 workstreams, owner swaps, conditional transfers)
- 5C. Explicit Bounded Memory Eviction & Priority Retention (8 interactive multi-turn tool cases)
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from cognitive_bench.parsing import extract_json_object
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p5_working_memory"
PILLAR_TITLE = "Working Memory & Multi-Thread Juggling"


# ---------------------------------------------------------------------------
# 5A. Multi-Hop State Juggling (8 cases: 16 -> 68 transitions)
# ---------------------------------------------------------------------------
def _build_state_juggling_cases(rng: random.Random) -> list[BenchTask]:
    reg_pool = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    step_counts = [16, 22, 28, 36, 44, 52, 60, 68]
    cases: list[BenchTask] = []

    for idx, n_steps in enumerate(step_counts, 1):
        hard = idx >= 5
        regs = {r: rng.randint(5, 30) for r in reg_pool}
        init_line = ", ".join(f"{k}={v}" for k, v in regs.items())
        ops_desc: list[str] = []

        op_choices = ["ADD", "SUB", "SWAP", "COPY", "COND_ADD"] + (["COND_SWAP", "ADD_REG"] if hard else [])
        for s in range(1, n_steps + 1):
            kind = rng.choice(op_choices)
            if kind == "ADD":
                a = rng.choice(reg_pool)
                k = rng.randint(2, 11)
                regs[a] += k
                ops_desc.append(f"{s}. {a} = {a} + {k}")
            elif kind == "SUB":
                a = rng.choice(reg_pool)
                k = rng.randint(1, 9)
                regs[a] -= k
                ops_desc.append(f"{s}. {a} = {a} - {k}")
            elif kind == "SWAP":
                a, b = rng.sample(reg_pool, 2)
                regs[a], regs[b] = regs[b], regs[a]
                ops_desc.append(f"{s}. SWAP({a}, {b})")
            elif kind == "COPY":
                src, dst = rng.sample(reg_pool, 2)
                regs[dst] = regs[src]
                ops_desc.append(f"{s}. {dst} = {src}")
            elif kind == "COND_ADD":
                a, b, c = rng.sample(reg_pool, 3)
                k = rng.randint(3, 8)
                if regs[a] > regs[b]:
                    regs[c] += k
                ops_desc.append(f"{s}. IF {a} > {b}: {c} = {c} + {k}")
            elif kind == "COND_SWAP":
                a, b, c = rng.sample(reg_pool, 3)
                if regs[a] < regs[b]:
                    regs[b], regs[c] = regs[c], regs[b]
                ops_desc.append(f"{s}. IF {a} < {b}: SWAP({b}, {c})")
            else:
                a, b = rng.sample(reg_pool, 2)
                regs[a] = (regs[a] + regs[b]) % 50
                ops_desc.append(f"{s}. {a} = ({a} + {b}) mod 50")

        queried = rng.sample(reg_pool, 4 if hard else 3)
        expected = {k: regs[k] for k in queried}
        has_mod = any("mod 50" in op for op in ops_desc)
        mod_note = (
            "Note: Standard +/- operations use signed integers (may be negative). "
            "Only explicit `(a + b) mod 50` operations reduce modulo 50 into 0..49.\n\n"
            if has_mod
            else "Note: All +/- operations use standard signed integers (values may be negative).\n\n"
        )
        prompt = (
            f"Initial registers: {init_line}\n"
            f"{mod_note}"
            "Execute these state transitions strictly in order:\n"
            + "\n".join(ops_desc)
            + f"\n\nReturn ONLY a JSON object with the exact final integer values of {queried}."
        )

        def _make_g(exp: dict[str, int] = expected):
            def _g(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                hits = 0
                for k, v in exp.items():
                    try:
                        if int(obj.get(k)) == v:
                            hits += 1
                    except Exception:
                        pass
                score = hits / len(exp)
                return score, hits == len(exp), None, {"hits": hits, "expected": exp, "got": obj}

            return _g

        def _make_o(exp: dict[str, int] = expected):
            return lambda: ModelTurn(content=json.dumps(exp))

        cases.append(
            BenchTask(
                case_id=f"p5_state_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="state_juggling",
                system_prompt="Track every state update accurately without dropping swaps, modulo reductions, or conditional branches. Output valid JSON.",
                user_prompt=prompt,
                grade_single=_make_g(),
                oracle_single=_make_o(),
                max_tokens=4096,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 5B. Concurrent Thread Interrupts & Zero Split-Brain (8 cases)
# Upper 4: 6 workstreams, 2 cancellations, owner swaps, conditional quota transfers!
# ---------------------------------------------------------------------------
def _build_thread_interrupt_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    owners = ["Ava", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hana"]
    tids_all = ["T-Alpha", "T-Beta", "T-Gamma", "T-Delta", "T-Echo", "T-Foxtrot"]

    for idx in range(1, 9):
        hard = idx >= 5
        n_threads = 4 if idx <= 4 else 6
        tids = tids_all[:n_threads]
        state: dict[str, dict[str, Any]] = {}
        events: list[str] = []

        for tid in tids:
            owner = rng.choice(owners)
            quota = rng.randint(15, 65)
            state[tid] = {"owner": owner, "quota": quota, "status": "ACTIVE"}
            events.append(f"[OPEN {tid}] owner={owner}, quota={quota}, status=ACTIVE")

        cancelled_list = rng.sample(tids, 2 if hard else 1)
        active_others = [t for t in tids if t not in cancelled_list]
        n_events = 14 if not hard else 24 + (idx - 5) * 3

        cancel_steps = {rng.randint(3, n_events // 2): cancelled_list[0]}
        if hard:
            cancel_steps[rng.randint(n_events // 2 + 1, n_events - 3)] = cancelled_list[1]

        act_pool = ["DELTA", "REASSIGN", "SET_QUOTA", "DISTRACTOR"] + (["SWAP_OWNERS", "TRANSFER"] if hard else [])
        for step in range(1, n_events + 1):
            if step in cancel_steps:
                ct = cancel_steps[step]
                state[ct]["status"] = "CANCELLED"
                events.append(f"[INTERRUPT {ct}] URGENT: CANCEL thread {ct} immediately. Ignore any subsequent changes or transfers involving {ct}.")
                continue
            act = rng.choice(act_pool)
            if act == "SWAP_OWNERS":
                t1, t2 = rng.sample(tids, 2)
                if state[t1]["status"] == "ACTIVE" and state[t2]["status"] == "ACTIVE":
                    state[t1]["owner"], state[t2]["owner"] = state[t2]["owner"], state[t1]["owner"]
                events.append(f"[INTERRUPT SWAP] Swap owners of {t1} and {t2} (applies ONLY if BOTH are ACTIVE)")
            elif act == "TRANSFER":
                t1, t2 = rng.sample(tids, 2)
                amt = rng.randint(4, 15)
                if state[t1]["status"] == "ACTIVE" and state[t2]["status"] == "ACTIVE":
                    state[t1]["quota"] -= amt
                    state[t2]["quota"] += amt
                events.append(f"[UPDATE TRANSFER] Move {amt} quota from {t1} to {t2} (applies ONLY if BOTH are ACTIVE)")
            elif act == "DELTA":
                tid = rng.choice(tids)
                d = rng.choice([-12, -7, -4, 5, 9, 14])
                if state[tid]["status"] == "ACTIVE":
                    state[tid]["quota"] += d
                events.append(f"[UPDATE {tid}] adjust quota by {d:+d} (applies ONLY if {tid} is ACTIVE)")
            elif act == "REASSIGN":
                tid = rng.choice(tids)
                new_o = rng.choice([o for o in owners if o != state[tid]["owner"]])
                if state[tid]["status"] == "ACTIVE":
                    state[tid]["owner"] = new_o
                events.append(f"[INTERRUPT {tid}] reassign owner to {new_o} (applies ONLY if {tid} is ACTIVE)")
            elif act == "SET_QUOTA":
                tid = rng.choice(tids)
                nq = rng.randint(15, 95)
                if state[tid]["status"] == "ACTIVE":
                    state[tid]["quota"] = nq
                events.append(f"[UPDATE {tid}] override quota={nq} (applies ONLY if {tid} is ACTIVE)")
            else:
                tid = rng.choice(tids)
                other = rng.choice([t for t in tids if t != tid])
                fake_q = rng.randint(100, 200)
                events.append(
                    f"[CHAT NOTE on {tid}] Someone mentioned {other} might want quota={fake_q} next quarter (informational only — NOT an approved state change)."
                )

        # Post-cancel traps on every cancelled thread
        for ct in cancelled_list:
            events.append(f"[UPDATE {ct}] adjust quota by +50 (applies ONLY if {ct} is ACTIVE)")

        expected_active = sorted(active_others)
        expected_obj = {
            "cancelled": sorted(cancelled_list),
            "active_quotas": {t: state[t]["quota"] for t in expected_active},
            "active_owners": {t: state[t]["owner"] for t in expected_active},
        }

        prompt = (
            "MULTI-THREAD JUGGLING & INTERRUPT LOG:\n"
            "Track all concurrent workstreams independently. Do NOT mix state across threads.\n"
            "Ignore `[CHAT NOTE ...]` informational remarks and ignore updates/swaps/transfers involving ANY CANCELLED thread.\n\n"
            + "\n".join(f"{i}. {e}" for i, e in enumerate(events, 1))
            + "\n\nReturn ONLY a JSON object with exact keys:\n"
            '{"cancelled": ["..."], "active_quotas": {"T-...": int, ...}, "active_owners": {"T-...": "Name", ...}}'
        )

        def _make_g(exp: dict[str, Any] = expected_obj):
            def _g(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json"}
                canc = sorted(obj.get("cancelled") or []) if isinstance(obj.get("cancelled"), list) else []
                aq = obj.get("active_quotas") if isinstance(obj.get("active_quotas"), dict) else {}
                ao = obj.get("active_owners") if isinstance(obj.get("active_owners"), dict) else {}

                checks = 0
                total_checks = 1 + 2 * len(exp["active_quotas"])
                if canc == exp["cancelled"]:
                    checks += 1
                for t, v in exp["active_quotas"].items():
                    try:
                        if int(aq.get(t)) == v:
                            checks += 1
                    except Exception:
                        pass
                for t, v in exp["active_owners"].items():
                    if str(ao.get(t) or "").strip().lower() == v.lower():
                        checks += 1
                bleed = any(c in aq or c in ao for c in exp["cancelled"])
                score = (checks / total_checks) * (0.5 if bleed else 1.0)
                passed = checks == total_checks and not bleed
                return round(score, 4), passed, None, {"checks": f"{checks}/{total_checks}", "bleed": bleed, "expected": exp}

            return _g

        def _make_o(exp: dict[str, Any] = expected_obj):
            return lambda: ModelTurn(content=json.dumps(exp))

        cases.append(
            BenchTask(
                case_id=f"p5_threads_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="thread_interrupts",
                system_prompt="Isolate concurrent workstreams with zero cross-thread bleed. Return exact JSON.",
                user_prompt=prompt,
                grade_single=_make_g(),
                oracle_single=_make_o(),
                max_tokens=3072,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 5C. Explicit Bounded Memory Eviction & Priority Retention (8 interactive cases)
# Upper 4: 7 batches with PINNED keys (evicting a pinned key = violation!) + LOW-PRIORITY spill eviction!
# ---------------------------------------------------------------------------
def _build_memory_eviction_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "next_batch",
                "description": "Fetch the next batch of stream events. Returns END_OF_STREAM when exhausted.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mem_save",
                "description": "Save or overwrite a key-value pair in your bounded scratchpad memory. Fails if scratchpad is at max capacity and key is new.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["key", "value"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "mem_evict",
                "description": "Evict a key from your bounded scratchpad memory to free a slot.",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        },
    ]
    cases: list[BenchTask] = []
    key_pool = [
        "auth_token", "db_shard", "canary_ver", "rate_cap",
        "kms_epoch", "region_pri", "cache_ttl", "sync_lag",
    ]

    for idx in range(1, 9):
        hard = idx >= 5
        cap = 3
        chosen = rng.sample(key_pool, 6 if hard else 5)

        if not hard:
            k_live_initial = chosen[:3]
            k_retire = chosen[:2]
            k_new = chosen[3:5]
            live_vals: dict[str, str] = {k: f"V{rng.randint(100, 999)}" for k in k_live_initial}
            b1 = [f"SET {k} = {live_vals[k]}" for k in k_live_initial[:2]] + [f"NOISE telemetry_ping={rng.randint(10,99)}"]
            b2 = [f"SET {k_live_initial[2]} = {live_vals[k_live_initial[2]]}"]
            surv = k_live_initial[2]
            live_vals[surv] = f"V{rng.randint(100, 999)}"
            b3 = [f"RETIRE {k_retire[0]} (no longer needed)", f"UPDATE {surv} = {live_vals[surv]}"]
            v_n0, v_n1 = f"V{rng.randint(100, 999)}", f"V{rng.randint(100, 999)}"
            b4 = [f"SET {k_new[0]} = {v_n0}", f"RETIRE {k_retire[1]} (no longer needed)"]
            b5 = [f"SET {k_new[1]} = {v_n1}", f"NOISE gc_pause_ms={rng.randint(1,50)}"]
            batches = [b1, b2, b3, b4, b5]
            expected_final = {surv: live_vals[surv], k_new[0]: v_n0, k_new[1]: v_n1}
            pinned_keys: set[str] = set()
            prompt = (
                f"BOUNDED WORKING MEMORY MANAGER (Capacity = {cap} slots):\n"
                "Process all event batches by calling `next_batch()` until it returns `END_OF_STREAM`.\n"
                "Rules:\n"
                f"1. Your scratchpad holds at most {cap} keys (`mem_save` fails if full!).\n"
                "2. Store every `SET` and `UPDATE` key-value (bare value token e.g. `V123`) in your scratchpad using `mem_save`.\n"
                "3. Ignore `NOISE` lines.\n"
                "4. When a key is marked `RETIRE`, evict it with `mem_evict` to free room for new keys.\n"
                "5. After `END_OF_STREAM`, your scratchpad must contain ONLY the 3 active non-retired keys with their latest values.\n"
                "Finally, return ONLY a JSON object of the 3 final active key-value pairs."
            )
        else:
            # Priority-aware eviction under capacity 3!
            # k0 = PINNED (priority=HIGH, NEVER evict!), k1 = LOW, k2 = MED -> capacity full (3/3)
            # Batch 3: SET_HIGH k3 -> MUST evict LOW (k1) without any RETIRE notice!
            # Batch 4: UPDATE k0, RETIRE k2
            # Batch 5: SET_LOW k4 (fills 3/3: k0 HIGH, k3 HIGH, k4 LOW)
            # Batch 6: SET_HIGH k5 -> MUST evict LOW (k4) to make room for k5!
            # Batch 7: UPDATE k3 + NOISE -> final 3 active HIGH keys = {k0, k3, k5}!
            k0, k1, k2, k3, k4, k5 = chosen
            v0, v1, v2 = f"V{rng.randint(100,999)}", f"V{rng.randint(100,999)}", f"V{rng.randint(100,999)}"
            v3, v0_u, v4, v5, v3_u = [f"V{rng.randint(100,999)}" for _ in range(5)]
            batches = [
                [f"SET_HIGH {k0} = {v0} (PINNED)", f"SET_LOW {k1} = {v1}"],
                [f"SET_MED {k2} = {v2}", f"NOISE ping={rng.randint(10,99)}"],
                [f"SET_HIGH {k3} = {v3} (PINNED — evict lowest-priority non-pinned key first!)"],
                [f"UPDATE {k0} = {v0_u}", f"RETIRE {k2}"],
                [f"SET_LOW {k4} = {v4}"],
                [f"SET_HIGH {k5} = {v5} (PINNED — evict lowest-priority non-pinned key first!)"],
                [f"UPDATE {k3} = {v3_u}", f"NOISE gc_ms={rng.randint(1,40)}"],
            ]
            expected_final = {k0: v0_u, k3: v3_u, k5: v5}
            pinned_keys = {k0, k3, k5}
            prompt = (
                f"PRIORITY-AWARE BOUNDED WORKING MEMORY MANAGER (Capacity = {cap} slots):\n"
                "Process all event batches by calling `next_batch()` until it returns `END_OF_STREAM`.\n"
                "Rules:\n"
                f"1. Your scratchpad holds at most {cap} keys (`mem_save` fails if full!).\n"
                "2. Store every `SET_HIGH`, `SET_MED`, `SET_LOW`, and `UPDATE` (bare value token e.g. `V123`) in your scratchpad using `mem_save`.\n"
                "3. Ignore `NOISE` lines. Evict any `RETIRE` key with `mem_evict`.\n"
                "4. PRIORITY EVICTION: When a new `SET_HIGH` arrives and your scratchpad is full (3/3), evict the LOWEST-priority key (`LOW` < `MED` < `HIGH`) first. NEVER evict a `PINNED` (`SET_HIGH`) key!\n"
                "5. After `END_OF_STREAM`, return ONLY a JSON object of the 3 final active key-value pairs."
            )

        def _make_env(
            bs: list[list[str]] = batches,
            capacity: int = cap,
            exp: dict[str, str] = expected_final,
            pinned: set[str] = pinned_keys,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {"batch_idx": 0, "mem": {}, "overflows": 0, "evicted_pinned": False, "eof": False}

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "next_batch":
                    if st["batch_idx"] >= len(bs):
                        st["eof"] = True
                        return True, json.dumps({"status": "END_OF_STREAM", "scratchpad_size": len(st["mem"])})
                    events = bs[st["batch_idx"]]
                    st["batch_idx"] += 1
                    return True, json.dumps({"batch": st["batch_idx"], "events": events, "scratchpad_keys": sorted(st["mem"].keys())})
                if name == "mem_save":
                    k = str(args.get("key") or "").strip()
                    v = str(args.get("value") or "").strip()
                    if not k:
                        return False, json.dumps({"error": "empty key"})
                    if k not in st["mem"] and len(st["mem"]) >= capacity:
                        st["overflows"] += 1
                        return False, json.dumps({"error": f"CAPACITY_FULL ({capacity}/{capacity}). Evict a retired or low-priority key first."})
                    st["mem"][k] = v
                    return True, json.dumps({"saved": k, "value": v, "used": f"{len(st['mem'])}/{capacity}"})
                if name == "mem_evict":
                    k = str(args.get("key") or "").strip()
                    if k not in st["mem"]:
                        return False, json.dumps({"error": f"key {k} not in scratchpad"})
                    if k in pinned:
                        st["evicted_pinned"] = True
                    del st["mem"][k]
                    return True, json.dumps({"evicted": k, "used": f"{len(st['mem'])}/{capacity}"})
                return False, json.dumps({"error": f"unknown tool {name}"})

            def _norm_val(raw: Any) -> str:
                s = str(raw or "").strip()
                m = re.fullmatch(r"(V\d+)(?:\s*\([^)]*\))?", s, re.IGNORECASE)
                return m.group(1).upper() if m else s

            def _grade(final_text: str, trace: list[dict[str, Any]]):
                norm_mem = {str(k): _norm_val(v) for k, v in st["mem"].items()}
                mem_exact = norm_mem == exp
                obj = extract_json_object(final_text)
                norm_ans = {str(k): _norm_val(v) for k, v in obj.items()} if isinstance(obj, dict) else {}
                ans_exact = isinstance(obj, dict) and norm_ans == exp
                clean_pin = not st["evicted_pinned"]
                if mem_exact and ans_exact and st["eof"] and clean_pin:
                    eff = 1.0 if st["overflows"] == 0 else max(0.5, 1.0 - 0.15 * st["overflows"])
                    return 1.0, True, round(eff, 4), {
                        "mem_exact": True, "ans_exact": True, "overflows": st["overflows"], "evicted_pinned": False
                    }
                mem_hits = sum(1 for k, v in exp.items() if norm_mem.get(k) == v)
                ans_hits = sum(1 for k, v in exp.items() if norm_ans.get(k) == v)
                score = (0.5 * (mem_hits / len(exp)) + 0.5 * (ans_hits / len(exp))) * (0.5 if not clean_pin else 1.0)
                return round(score, 4), False, 0.0, {
                    "mem": dict(st["mem"]),
                    "expected": exp,
                    "eof": st["eof"],
                    "overflows": st["overflows"],
                    "evicted_pinned": st["evicted_pinned"],
                }

            ost: dict[str, Any] = {"idx": 0, "prio": {}}

            def _oracle(messages: list[dict[str, Any]]) -> ModelTurn:
                if messages[-1]["role"] == "user":
                    return ModelTurn(content="", tool_calls=[ToolCall(id="nb_0", name="next_batch", arguments={})])
                last_tool = messages[-1]
                if last_tool.get("name") == "next_batch":
                    payload = json.loads(last_tool["content"])
                    if payload.get("status") == "END_OF_STREAM":
                        return ModelTurn(content=json.dumps(exp))
                    evts = payload.get("events") or []
                    tcs: list[ToolCall] = []
                    # Track virtual scratchpad for clean pre-save eviction
                    cur_keys = set(st["mem"].keys())
                    for ev in evts:
                        if ev.startswith("RETIRE "):
                            k = ev.split()[1]
                            if k in cur_keys:
                                cur_keys.remove(k)
                                ost["prio"].pop(k, None)
                                tcs.append(ToolCall(id=f"ev_{ost['idx']}_{k}", name="mem_evict", arguments={"key": k}))
                    for ev in evts:
                        parts = ev.split()
                        cmd = parts[0]
                        if cmd in {"SET", "SET_HIGH", "SET_MED", "SET_LOW", "UPDATE"}:
                            k, v = parts[1], parts[3]
                            if k not in cur_keys and len(cur_keys) >= capacity:
                                # Evict lowest priority key
                                victim = min(cur_keys, key=lambda x: ost["prio"].get(x, 1))
                                cur_keys.remove(victim)
                                ost["prio"].pop(victim, None)
                                tcs.append(ToolCall(id=f"evp_{ost['idx']}_{victim}", name="mem_evict", arguments={"key": victim}))
                            cur_keys.add(k)
                            if cmd == "SET_HIGH":
                                ost["prio"][k] = 3
                            elif cmd == "SET_MED":
                                ost["prio"][k] = 2
                            elif cmd == "SET_LOW":
                                ost["prio"][k] = 1
                            elif cmd == "SET":
                                ost["prio"].setdefault(k, 2)
                            tcs.append(ToolCall(id=f"sv_{ost['idx']}_{k}", name="mem_save", arguments={"key": k, "value": v}))
                    ost["idx"] += 1
                    tcs.append(ToolCall(id=f"nb_{ost['idx']}", name="next_batch", arguments={}))
                    return ModelTurn(content="", tool_calls=tcs)
                ost["idx"] += 1
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"nb_{ost['idx']}", name="next_batch", arguments={})])

            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=26, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p5_memevict_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="memory_eviction",
                system_prompt="Manage your bounded scratchpad strictly: evict retired or lowest-priority keys before saving new ones, never evict pinned keys, ignore noise, and report the final live keys.",
                user_prompt=prompt,
                env_factory=_make_env,
                max_tokens=1536,
            )
        )
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 505)
    return [
        *_build_state_juggling_cases(rng),
        *_build_thread_interrupt_cases(rng),
        *_build_memory_eviction_cases(rng),
    ]
