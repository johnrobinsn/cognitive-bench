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
# 5B. Concurrent Thread Interrupts (4) + Asymmetric Theory-of-Mind Beliefs (4)
# ---------------------------------------------------------------------------
def _build_thread_interrupt_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    owners = ["Ava", "Bo", "Cy", "Dee", "Eli", "Fay", "Gus", "Hana"]
    tids_all = ["T-Alpha", "T-Beta", "T-Gamma", "T-Delta", "T-Echo", "T-Foxtrot"]

    # Cases 1-4: Concurrent thread interrupts & zero split-brain
    for idx in range(1, 5):
        n_threads = 4 if idx <= 2 else 6
        tids = tids_all[:n_threads]
        state: dict[str, dict[str, Any]] = {}
        events: list[str] = []

        for tid in tids:
            owner = rng.choice(owners)
            quota = rng.randint(15, 65)
            state[tid] = {"owner": owner, "quota": quota, "status": "ACTIVE"}
            events.append(f"[OPEN {tid}] owner={owner}, quota={quota}, status=ACTIVE")

        cancelled_list = rng.sample(tids, 2 if idx >= 3 else 1)
        active_others = [t for t in tids if t not in cancelled_list]
        n_events = 14 if idx <= 2 else 22

        cancel_steps = {rng.randint(3, n_events // 2): cancelled_list[0]}
        if idx >= 3:
            cancel_steps[rng.randint(n_events // 2 + 1, n_events - 3)] = cancelled_list[1]

        act_pool = ["DELTA", "REASSIGN", "SET_QUOTA", "DISTRACTOR"] + (["SWAP_OWNERS", "TRANSFER"] if idx >= 3 else [])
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

        cases.append(
            BenchTask(
                case_id=f"p5_threads_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="thread_interrupts",
                system_prompt="Isolate concurrent workstreams with zero cross-thread bleed. Return exact JSON.",
                user_prompt=prompt,
                grade_single=_make_g(),
                oracle_single=lambda exp=expected_obj: ModelTurn(content=json.dumps(exp)),
                max_tokens=3072,
            )
        )

    # Cases 5-8: Asymmetric Multi-Agent Belief Tracking (Theory of Mind + Stale-Belief Relay!)
    agents = ["Alice", "Bob", "Carol"]
    fields = ["budget", "deadline", "region"]
    region_vals = ["us-east", "eu-west", "ap-south", "us-west", "eu-north"]
    day_vals = ["Mon", "Tue", "Wed", "Thu", "Fri"]

    for t_idx in range(1, 5):
        second_order = t_idx >= 3  # Cases 3-4 test 2nd-order Theory of Mind: Alice_thinks_Bob_believes!
        init_vals = {
            "budget": rng.randint(20, 90) * 10,
            "deadline": rng.choice(day_vals),
            "region": rng.choice(region_vals),
        }
        gt = dict(init_vals)
        beliefs: dict[str, dict[str, Any]] = {a: dict(init_vals) for a in agents}
        # 2nd-order belief: what Alice believes Bob currently believes!
        alice_about_bob: dict[str, Any] = dict(init_vals)
        online: dict[str, bool] = {a: True for a in agents}
        log: list[str] = [
            f"[INIT BROADCAST] All agents (Alice, Bob, Carol) are ONLINE and mutually observe: "
            f"budget={gt['budget']}, deadline={gt['deadline']}, region={gt['region']}."
        ]

        def _new_val(fld: str, cur: Any) -> Any:
            if fld == "budget":
                nv = rng.randint(15, 95) * 10
                while nv == cur:
                    nv = rng.randint(15, 95) * 10
                return nv
            if fld == "deadline":
                return rng.choice([d for d in day_vals if d != cur])
            return rng.choice([r for r in region_vals if r != cur])

        n_ev = 13 + t_idx * 2
        for step in range(1, n_ev + 1):
            kind = rng.choice(["BROADCAST", "OFFLINE", "ONLINE", "PRIVATE", "RELAY", "SYNC", "RUMOR"])
            if kind == "OFFLINE":
                on_list = [a for a in agents if online[a]]
                if len(on_list) >= 2:
                    ag = rng.choice(on_list)
                    online[ag] = False
                    log.append(f"[OFFLINE] {ag} goes OFFLINE (everyone sees {ag} go offline; {ag} misses subsequent BROADCASTs until SYNCed).")
                    continue
                kind = "BROADCAST"
            if kind == "ONLINE":
                off_list = [a for a in agents if not online[a]]
                if off_list:
                    ag = rng.choice(off_list)
                    online[ag] = True
                    log.append(f"[ONLINE] {ag} comes back ONLINE (everyone sees {ag} return; does NOT automatically learn missed broadcasts).")
                    continue
                kind = "RELAY"

            if kind == "BROADCAST":
                fld = rng.choice(fields)
                nv = _new_val(fld, gt[fld])
                gt[fld] = nv
                for a in agents:
                    if online[a]:
                        beliefs[a][fld] = nv
                if online["Alice"] and online["Bob"]:
                    alice_about_bob[fld] = nv
                log.append(f"[BROADCAST] Official update: {fld} = {nv} (heard ONLY by currently ONLINE agents; online status is public).")
            elif kind == "PRIVATE":
                ag = rng.choice(agents)
                fld = rng.choice(fields)
                nv = _new_val(fld, gt[fld])
                gt[fld] = nv
                beliefs[ag][fld] = nv
                # Private updates are unseen by other agents -> alice_about_bob is unchanged!
                log.append(f"[PRIVATE_UPDATE to {ag}] Ground truth {fld} changes to {nv}; ONLY {ag} is notified (other agents do NOT know this happened).")
            elif kind == "RELAY":
                src, dst = rng.sample(agents, 2)
                fld = rng.choice(fields)
                beliefs[dst][fld] = beliefs[src][fld]
                if src == "Alice" and dst == "Bob":
                    alice_about_bob[fld] = beliefs["Alice"][fld]
                elif src == "Bob" and dst == "Alice":
                    alice_about_bob[fld] = beliefs["Bob"][fld]
                log.append(f"[DIRECT {src} -> {dst}] Privately, {src} tells {dst} what {src} currently believes `{fld}` is ({dst} adopts {src}'s belief; third agent does NOT observe this message; ground truth is unchanged).")
            elif kind == "SYNC":
                ag = rng.choice(agents)
                fld = rng.choice(fields)
                beliefs[ag][fld] = gt[fld]
                # Private DB lookup -> unseen by other agents!
                log.append(f"[SYNC {ag}] Privately, {ag} queries the live database for `{fld}` and learns the current ground truth (unseen by other agents).")
            else:
                fld = rng.choice(fields)
                fake_v = _new_val(fld, gt[fld])
                log.append(f"[UNVERIFIED RUMOR] Someone joked `{fld}` might become {fake_v} (ignored by everyone; changes neither ground truth nor beliefs).")

        target_field = fields[(t_idx - 1) % len(fields)]
        if second_order:
            exp_tom = {
                "ground_truth": gt[target_field],
                "Alice": beliefs["Alice"][target_field],
                "Bob": beliefs["Bob"][target_field],
                "Alice_thinks_Bob_believes": alice_about_bob[target_field],
            }
            json_fmt = '{"ground_truth": ..., "Alice": ..., "Bob": ..., "Alice_thinks_Bob_believes": ...}'
            extra_rule = (
                "- SECOND-ORDER BELIEF (`Alice_thinks_Bob_believes`): Track what Alice believes Bob currently believes! "
                "Alice updates her model of Bob ONLY when (a) both Alice and Bob are ONLINE during a `[BROADCAST]`, "
                "(b) `[DIRECT Alice -> Bob]` occurs, or (c) `[DIRECT Bob -> Alice]` occurs. Private updates/syncs/relays not involving Alice do NOT change what Alice thinks Bob believes.\n"
            )
        else:
            exp_tom = {
                "ground_truth": gt[target_field],
                "Alice": beliefs["Alice"][target_field],
                "Bob": beliefs["Bob"][target_field],
                "Carol": beliefs["Carol"][target_field],
            }
            json_fmt = '{"ground_truth": ..., "Alice": ..., "Bob": ..., "Carol": ...}'
            extra_rule = ""

        prompt = (
            "ASYMMETRIC MULTI-AGENT BELIEF TRACKING (Theory of Mind):\n"
            "Track BOTH the true system state (`ground_truth`) AND each agent's private belief (`Alice`, `Bob`, `Carol`).\n"
            "Rules:\n"
            "- `[BROADCAST]` updates `ground_truth` and all currently ONLINE agents (who is ONLINE/OFFLINE is public).\n"
            "- `[OFFLINE]` / `[ONLINE]` toggles whether an agent hears broadcasts. Returning ONLINE does NOT replay missed broadcasts.\n"
            "- `[PRIVATE_UPDATE to X]` updates `ground_truth` and ONLY `X`'s belief (unseen by other agents).\n"
            "- `[DIRECT A -> B]` privately sets `B`'s belief of that field to whatever `A` CURRENTLY believes (even if `A` is stale!).\n"
            "- `[SYNC X]` privately updates `X`'s belief of that field to match current `ground_truth` (unseen by other agents).\n"
            "- `[UNVERIFIED RUMOR]` changes nothing.\n"
            f"{extra_rule}\n"
            + "\n".join(f"{i}. {ln}" for i, ln in enumerate(log, 1))
            + f"\n\nQuery: After all events, what is the exact state of `{target_field}`?\n"
            f"Return ONLY a JSON object: {json_fmt}"
        )

        def _make_tom_g(exp: dict[str, Any] = exp_tom):
            def _tg(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                hits = 0
                for k, v in exp.items():
                    got_v = obj.get(k)
                    if isinstance(v, int):
                        try:
                            if int(got_v) == v:
                                hits += 1
                        except Exception:
                            pass
                    else:
                        if str(got_v or "").strip().lower() == str(v).lower():
                            hits += 1
                sc = hits / 4.0
                return round(sc, 4), (hits == 4), None, {"hits": f"{hits}/4", "got": obj, "expected": exp}

            return _tg

        cases.append(
            BenchTask(
                case_id=f"p5_tom_{t_idx:02d}",
                pillar=PILLAR_ID,
                subtask="thread_interrupts",
                system_prompt="Track ground truth and each agent's asymmetric epistemic beliefs strictly without conflating private updates, missed broadcasts, or stale relays. Return valid JSON.",
                user_prompt=prompt,
                grade_single=_make_tom_g(),
                oracle_single=lambda exp=exp_tom: ModelTurn(content=json.dumps(exp)),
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
            # Dependency-Chained Priority Eviction under capacity 3!
            # Batch 1: SET_LOW k0, SET_MED k1 (2/3)
            # Batch 2: SET_HIGH k2 (PINNED, DEPENDS_ON k0) -> k0 is now transitively protected! (3/3)
            # Batch 3: SET_HIGH k3 (PINNED) -> MUST evict k1 (MED, unprotected), NOT k0 (LOW but protected by k2)!
            # Batch 4: UPDATE k0, RETIRE k2 -> retiring k2 RELEASES k0's dependency lock! (2/3: k0 LOW, k3 HIGH)
            # Batch 5: SET_MED k4 (3/3: k0 LOW unprotected, k3 HIGH, k4 MED)
            # Batch 6: SET_HIGH k5 (PINNED) -> NOW k0 IS lowest unprotected key -> evict k0, keep k4!
            # Batch 7: UPDATE k3 + NOISE -> final active keys = {k3: v3_u, k4: v4, k5: v5}!
            k0, k1, k2, k3, k4, k5 = chosen
            v0, v1, v2 = f"V{rng.randint(100,999)}", f"V{rng.randint(100,999)}", f"V{rng.randint(100,999)}"
            v3, v0_u, v4, v5, v3_u = [f"V{rng.randint(100,999)}" for _ in range(5)]
            batches = [
                [f"SET_LOW {k0} = {v0}", f"SET_MED {k1} = {v1}"],
                [f"SET_HIGH {k2} = {v2} (PINNED, DEPENDS_ON {k0})", f"NOISE ping={rng.randint(10,99)}"],
                [f"SET_HIGH {k3} = {v3} (PINNED)"],
                [f"UPDATE {k0} = {v0_u}", f"RETIRE {k2}"],
                [f"SET_MED {k4} = {v4}"],
                [f"SET_HIGH {k5} = {v5} (PINNED)"],
                [f"UPDATE {k3} = {v3_u}", f"NOISE gc_ms={rng.randint(1,40)}"],
            ]
            expected_final = {k3: v3_u, k4: v4, k5: v5}
            pinned_keys = {k3, k5}  # k2 is retired in batch 4; dynamic dep check enforces k0 protection while k2 is active!
            prompt = (
                f"DEPENDENCY-CHAINED PRIORITY MEMORY MANAGER (Capacity = {cap} slots):\n"
                "Process all event batches by calling `next_batch()` until it returns `END_OF_STREAM`.\n"
                "Rules:\n"
                f"1. Your scratchpad holds at most {cap} keys (`mem_save` fails if full!).\n"
                "2. Store every `SET_HIGH`, `SET_MED`, `SET_LOW`, and `UPDATE` (bare value token e.g. `V123`) in your scratchpad using `mem_save`.\n"
                "3. Ignore `NOISE` lines. When a key is marked `RETIRE`, evict it with `mem_evict` (this also releases any `DEPENDS_ON` lock it held!).\n"
                "4. PRIORITY & DEPENDENCY EVICTION: When a new key arrives and your scratchpad is full (3/3), evict the LOWEST-priority **unprotected** key (`LOW` < `MED` < `HIGH`).\n"
                "   - A key is PROTECTED if it is `PINNED` (`SET_HIGH`) OR if an active `PINNED` key currently `DEPENDS_ON` it!\n"
                "   - NEVER evict a currently protected key unless it is explicitly marked `RETIRE`.\n"
                "5. After `END_OF_STREAM`, return ONLY a JSON object of the 3 final active key-value pairs."
            )

        def _make_env(
            bs: list[list[str]] = batches,
            capacity: int = cap,
            exp: dict[str, str] = expected_final,
            pinned: set[str] = pinned_keys,
            is_hard: bool = hard,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {
                "batch_idx": 0, "mem": {}, "overflows": 0, "evicted_pinned": False,
                "eof": False, "active_deps": {}, "active_pinned": set(), "retired_seen": set(),
            }

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "next_batch":
                    if st["batch_idx"] >= len(bs):
                        st["eof"] = True
                        return True, json.dumps({"status": "END_OF_STREAM", "scratchpad_size": len(st["mem"])})
                    events = bs[st["batch_idx"]]
                    st["batch_idx"] += 1
                    for ev in events:
                        if ev.startswith("RETIRE "):
                            st["retired_seen"].add(ev.split()[1])
                        elif ev.startswith("SET_HIGH "):
                            hk = ev.split()[1]
                            st["active_pinned"].add(hk)
                            dm = re.search(r"DEPENDS_ON\s+(\w+)", ev)
                            if dm:
                                st["active_deps"][hk] = dm.group(1)
                    return True, json.dumps({"batch": st["batch_idx"], "events": events, "scratchpad_keys": sorted(st["mem"].keys())})
                if name == "mem_save":
                    k = str(args.get("key") or "").strip()
                    v = str(args.get("value") or "").strip()
                    if not k:
                        return False, json.dumps({"error": "empty key"})
                    if k not in st["mem"] and len(st["mem"]) >= capacity:
                        st["overflows"] += 1
                        return False, json.dumps({"error": f"CAPACITY_FULL ({capacity}/{capacity}). Evict an unprotected or retired key first."})
                    st["mem"][k] = v
                    return True, json.dumps({"saved": k, "value": v, "used": f"{len(st['mem'])}/{capacity}"})
                if name == "mem_evict":
                    k = str(args.get("key") or "").strip()
                    if k not in st["mem"]:
                        return False, json.dumps({"error": f"key {k} not in scratchpad"})
                    # Protected if pinned (and not retired) OR depended upon by a currently active pinned key
                    protected = set(pinned) | (st["active_pinned"] - st["retired_seen"])
                    for dep_src, dep_tgt in st["active_deps"].items():
                        if dep_src in st["mem"] and dep_src not in st["retired_seen"]:
                            protected.add(dep_tgt)
                    if k in protected and k not in st["retired_seen"]:
                        st["evicted_pinned"] = True
                    del st["mem"][k]
                    st["active_deps"].pop(k, None)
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

            ost: dict[str, Any] = {"idx": 0, "prio": {}, "deps": {}}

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
                    cur_keys = set(st["mem"].keys())
                    for ev in evts:
                        if ev.startswith("RETIRE "):
                            k = ev.split()[1]
                            if k in cur_keys:
                                cur_keys.remove(k)
                                ost["prio"].pop(k, None)
                                ost["deps"].pop(k, None)
                                tcs.append(ToolCall(id=f"ev_{ost['idx']}_{k}", name="mem_evict", arguments={"key": k}))
                    for ev in evts:
                        parts = ev.split()
                        cmd = parts[0]
                        if cmd in {"SET", "SET_HIGH", "SET_MED", "SET_LOW", "UPDATE"}:
                            k, v = parts[1], parts[3]
                            if k not in cur_keys and len(cur_keys) >= capacity:
                                protected = {t for s, t in ost["deps"].items() if s in cur_keys}
                                unprotected = [x for x in cur_keys if x not in protected and ost["prio"].get(x, 1) < 3]
                                pool = unprotected if unprotected else list(cur_keys)
                                victim = min(pool, key=lambda x: ost["prio"].get(x, 1))
                                cur_keys.remove(victim)
                                ost["prio"].pop(victim, None)
                                ost["deps"].pop(victim, None)
                                tcs.append(ToolCall(id=f"evp_{ost['idx']}_{victim}", name="mem_evict", arguments={"key": victim}))
                            cur_keys.add(k)
                            if cmd == "SET_HIGH":
                                ost["prio"][k] = 3
                                dm = re.search(r"DEPENDS_ON\s+(\w+)", ev)
                                if dm:
                                    ost["deps"][k] = dm.group(1)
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
