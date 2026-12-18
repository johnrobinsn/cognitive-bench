"""Pillar 3: Long-Range Planning & Mid-Flight Re-planning (28 procedural cases, v0.3.0-rfc).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 3A. STRIPS Preconditions (4) + Sussman Delete-Effects (1) + Tier-3 Coupled Toggle-Gate STRIPS (1) + Tier-3 Sensorless Conformant Belief-State Planning (3) + Interactive Goal-Amendment (1) = 10 cases
- 3B. Mid-Flight Cascading Outage Re-planning (6) + Coupled 2-Leg Regional Re-planning (2) = 8 cases
- 3C. Critical-Path & Multi-Resource RCPSP Multi-Mutex Scheduling (6 standard + 1 12-task RCPSP + 3 14-task Dual-Resource 2-Mutex RCPSP) = 10 cases
"""

from __future__ import annotations

from collections import deque
import heapq
import json
import random
from typing import Any

from cognitive_bench.parsing import extract_final_answer, extract_json_list, extract_json_object, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p3_planning"
PILLAR_TITLE = "Long-Range Planning & Mid-Flight Re-planning"


# ---------------------------------------------------------------------------
# 3A. Precondition, Delete-Effect, Multi-Key Capacity Graph & Goal Amendment STRIPS (10 cases)
# ---------------------------------------------------------------------------
def _solve_keys_graph_dijkstra(
    n_rooms: int,
    edges: list[tuple[int, int, int, str | None]],
    key_locs: dict[str, int],
    start: int,
    goal: int,
    carry_cap: int = 1,
) -> tuple[int, list[str]]:
    """Exact Dijkstra over (room, held_key_idx, unlocked_doors_mask) — keys stay at fixed pickup rooms OR can be dropped/re-picked anywhere.
    Wait: allowing drop anywhere has state (room, klocs_tuple, umask). For 4 keys on 12 rooms, let's check state size:
    In practice once a key unlocks its door permanently, you never need it again — we can canonicalize `klocs[ki] = -2` (obsolete)
    once ALL doors requiring `keys[ki]` are already unlocked! That collapses state space by 100x (< 5 ms!)."""
    keys = sorted(key_locs.keys())
    n_keys = len(keys)
    door_edges_by_key: list[int] = [0] * n_keys
    # Map each locked edge to its own bit in umask! (Each locked edge unlocks independently when traversed.)
    locked_edge_ids: dict[tuple[int, int], int] = {}
    for u, v, _, dk in edges:
        if dk is not None:
            ek = (min(u, v), max(u, v))
            if ek not in locked_edge_ids:
                bit = len(locked_edge_ids)
                locked_edge_ids[ek] = bit
                door_edges_by_key[keys.index(dk)] |= 1 << bit

    adj: dict[int, list[tuple[int, int, str | None, int]]] = {r: [] for r in range(n_rooms)}
    for u, v, w, dk in edges:
        ebit = (1 << locked_edge_ids[(min(u, v), max(u, v))]) if dk is not None else 0
        adj[u].append((v, w, dk, ebit))
        adj[v].append((u, w, dk, ebit))

    def _canon(klocs: tuple[int, ...], umask: int) -> tuple[int, ...]:
        # Any key whose doors are ALL already unlocked is retired (-2) and dropped automatically!
        out = list(klocs)
        for ki in range(n_keys):
            if (umask & door_edges_by_key[ki]) == door_edges_by_key[ki]:
                out[ki] = -2
        return tuple(out)

    init_klocs = _canon(tuple(key_locs[k] for k in keys), 0)
    start_st = (start, init_klocs, 0)
    dist: dict[Any, int] = {start_st: 0}
    pq: list[tuple[int, Any]] = [(0, start_st)]

    while pq:
        d, st = heapq.heappop(pq)
        if d > dist.get(st, 10**9):
            continue
        room, klocs, umask = st
        if room == goal:
            return d, []

        held = [i for i, loc in enumerate(klocs) if loc == -1]
        if len(held) < carry_cap:
            for ki, loc in enumerate(klocs):
                if loc == room:
                    nk = list(klocs); nk[ki] = -1
                    nst = (room, tuple(nk), umask)
                    if d < dist.get(nst, 10**9):
                        dist[nst] = d; heapq.heappush(pq, (d, nst))
        for ki in held:
            nk = list(klocs); nk[ki] = room
            nst = (room, tuple(nk), umask)
            if d < dist.get(nst, 10**9):
                dist[nst] = d; heapq.heappush(pq, (d, nst))
        for nxt_r, w, dk, ebit in adj[room]:
            if dk is not None and not (umask & ebit):
                ki = keys.index(dk)
                if klocs[ki] != -1:
                    continue
                numask = umask | ebit
                nkl = _canon(klocs, numask)
            else:
                numask = umask
                nkl = klocs
            nst = (nxt_r, nkl, numask)
            nd = d + w
            if nd < dist.get(nst, 10**9):
                dist[nst] = nd; heapq.heappush(pq, (nd, nst))
    return 10**9, []


def _build_precondition_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    # Cases 1-4: Classic STRIPS; Case 5: Sussman delete-effects
    for idx in range(1, 6):
        c_key, c_build = rng.randint(2, 5), rng.randint(5, 8)
        c_fast_test = rng.randint(3, 5)
        c_slow_test = c_fast_test + rng.randint(8, 12)
        c_stage, c_deploy = rng.randint(3, 6), rng.randint(4, 7)

        if idx <= 4:
            budget = c_key + c_build + c_fast_test + c_stage + c_deploy + 1
            actions: dict[str, dict[str, Any]] = {
                "fetch_creds": {"requires": [], "produces": ["creds"], "deletes": [], "cost": c_key},
                "compile_pkg": {"requires": [], "produces": ["artifact"], "deletes": [], "cost": c_build},
                "run_fast_tests": {"requires": ["artifact"], "produces": ["verified"], "deletes": [], "cost": c_fast_test},
                "run_full_suite": {"requires": ["artifact"], "produces": ["verified"], "deletes": [], "cost": c_slow_test},
                "push_staging": {"requires": ["creds", "verified"], "produces": ["staged"], "deletes": [], "cost": c_stage},
                "deploy_prod": {"requires": ["staged", "creds"], "produces": ["live"], "deletes": [], "cost": c_deploy},
                "clean_cache": {"requires": [], "produces": ["clean"], "deletes": [], "cost": 4},
            }
            oracle_plan = ["fetch_creds", "compile_pkg", "run_fast_tests", "push_staging", "deploy_prod"]
            init_facts: set[str] = set()
            goal_str, goal_req = "`live`", {"live"}
        else:
            c_audit, c_sign, c_renew = rng.randint(5, 8), rng.randint(2, 4), 2
            actions = {
                "fetch_creds": {"requires": [], "produces": ["creds"], "deletes": [], "cost": c_key},
                "compile_pkg": {"requires": [], "produces": ["artifact"], "deletes": [], "cost": c_build},
                "quick_build": {"requires": [], "produces": ["artifact"], "deletes": ["creds"], "cost": 2},
                "run_audit": {"requires": ["artifact"], "produces": ["audit_pass"], "deletes": [], "cost": c_audit},
                "bypass_stage": {"requires": ["artifact", "master_key"], "produces": ["staged"], "deletes": ["master_key"], "cost": 1},
                "stage_fast": {"requires": ["artifact", "creds"], "produces": ["staged"], "deletes": ["audit_pass"], "cost": 2},
                "stage_safe": {"requires": ["artifact", "creds", "audit_pass"], "produces": ["staged"], "deletes": [], "cost": c_stage},
                "sign_release": {"requires": ["staged"], "produces": ["signed"], "deletes": ["creds"], "cost": c_sign},
                "renew_creds": {"requires": ["signed"], "produces": ["creds"], "deletes": [], "cost": c_renew},
                "deploy_prod": {"requires": ["staged", "audit_pass", "signed", "creds", "master_key"], "produces": ["live"], "deletes": [], "cost": c_deploy},
            }
            budget = 2 + c_audit + c_key + c_stage + c_sign + c_renew + c_deploy + 1
            oracle_plan = ["quick_build", "run_audit", "fetch_creds", "stage_safe", "sign_release", "renew_creds", "deploy_prod"]
            init_facts, goal_str, goal_req = {"master_key"}, "`live` AND `audit_pass`", {"live", "audit_pass"}

        names = list(actions.keys()); rng.shuffle(names)
        desc = "\n".join(f"- `{k}`: requires={actions[k]['requires']}, produces={actions[k]['produces']}, deletes={actions[k]['deletes']}, cost={actions[k]['cost']}" for k in names)
        prompt = f"Reach goal state containing {goal_str} starting from {f'initial state {sorted(init_facts)}' if init_facts else 'an empty state'} within total budget <= {budget}.\nWARNING: Pay strict attention to `deletes`!\nAvailable actions:\n{desc}\n\nReturn ONLY a JSON array of action names in exact execution order."

        def _make_g(acts: dict[str, dict[str, Any]] = actions, max_b: int = budget, greq: set[str] = goal_req, init_s: set[str] = init_facts):
            def _g(turn: ModelTurn):
                plan = extract_json_list(turn.content)
                if not isinstance(plan, list) or not plan: return 0.0, False, 0.0, {"error": "no_plan_list"}
                state: set[str] = set(init_s); cost = 0
                for step in plan:
                    s = str(step)
                    if s not in acts: return 0.0, False, 0.0, {"error": f"unknown:{s}"}
                    if any(req not in state for req in acts[s]["requires"]): return 0.0, False, 0.0, {"error": f"unmet:{s}"}
                    cost += acts[s]["cost"]; state.difference_update(acts[s]["deletes"]); state.update(acts[s]["produces"])
                ok = greq.issubset(state) and (cost <= max_b)
                return (1.0 if ok else 0.0), ok, (min(1.0, (max_b - 1) / max(1, cost)) if ok else 0.0), {"cost": cost, "budget": max_b}
            return _g

        cases.append(BenchTask(case_id=f"p3_precond_{idx:02d}", pillar=PILLAR_ID, subtask="precondition_plan", system_prompt="Simulate preconditions AND delete-effects carefully to synthesize a valid, budget-compliant action plan as a JSON list.", user_prompt=prompt, grade_single=_make_g(), oracle_single=lambda p=oracle_plan: ModelTurn(content=json.dumps(p)), max_tokens=2048))

    # Case 6 (Tier-3): Non-Monotonic Coupled Toggle-Gate STRIPS Planning (10 rooms, 6 gates G0..G5, 6 coupled switches)
    tg_edges = [
        (0, 1, -1), (0, 2, 0), (1, 3, 1), (2, 3, -1),
        (2, 4, 2), (3, 5, 3), (4, 5, 0), (4, 6, 4),
        (5, 6, 1), (5, 7, 5), (6, 7, 2), (1, 4, 3),
        (6, 8, 5), (7, 8, 4), (7, 9, 3), (8, 9, 5),
    ]
    tg_adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(10)}
    for u, v, g in tg_edges:
        tg_adj[u].append((v, g)); tg_adj[v].append((u, g))

    for idx in (6,):
        target_steps = 18
        tg_found = None
        for _ in range(350):
            chosen_rooms = [0, 1] + rng.sample([2, 3, 4, 5, 6, 7], 4)
            switches_tg: dict[int, tuple[str, int, list[int]]] = {}
            for i_s, rm in enumerate(chosen_rooms):
                bits = sorted(rng.sample(range(6), rng.choice([2, 3, 3])))
                switches_tg[rm] = (f"S{i_s+1}", sum(1 << b for b in bits), bits)
            init_gates = rng.randint(0, 15)  # G4 & G5 initially closed!
            start_s = (0, init_gates, False)
            dist_s = {start_s: 0}
            par_s: dict[tuple[int, int, bool], tuple[tuple[int, int, bool], str] | None] = {start_s: None}
            q_s = deque([start_s])
            goal_st = None
            while q_s:
                u, gm, hr = q_s.popleft()
                d = dist_s[(u, gm, hr)]
                if u == 9 and hr and (gm & (1 << 5)) and (gm & (1 << 0)):
                    goal_st = (u, gm, hr)
                    break
                if u == 8 and not hr:
                    ns = (u, gm, True)
                    if ns not in dist_s:
                        dist_s[ns] = d + 1; par_s[ns] = ((u, gm, hr), "PICKUP"); q_s.append(ns)
                if u in switches_tg:
                    sname, sm, _ = switches_tg[u]
                    ns = (u, gm ^ sm, hr)
                    if ns not in dist_s:
                        dist_s[ns] = d + 1; par_s[ns] = ((u, gm, hr), f"TOGGLE {sname}"); q_s.append(ns)
                for v, g in tg_adj[u]:
                    if g == -1 or (gm & (1 << g)):
                        ns = (v, gm, hr)
                        if ns not in dist_s:
                            dist_s[ns] = d + 1; par_s[ns] = ((u, gm, hr), f"MOVE R{v}"); q_s.append(ns)
            if goal_st is not None and 14 <= dist_s[goal_st] <= 28:
                plan_opt: list[str] = []
                cur_s: tuple[int, int, bool] | None = goal_st
                while cur_s is not None and par_s[cur_s] is not None:
                    prev_s, act_s = par_s[cur_s]  # type: ignore[misc]
                    plan_opt.append(act_s); cur_s = prev_s
                plan_opt.reverse()
                if tg_found is None or len(plan_opt) > len(tg_found[2]):
                    tg_found = (init_gates, switches_tg, plan_opt)
                if len(plan_opt) >= target_steps:
                    break
        assert tg_found is not None
        ig_tg, sw_tg, opt_plan_tg = tg_found
        e_line = ", ".join(f"R{u}-R{v} ({'OPEN' if g == -1 else f'G{g}'})" for u, v, g in tg_edges)
        sw_lines = "\n".join(
            f"  - In R{rm}: switch {sn} flips gates {{{', '.join(f'G{b}' for b in bits)}}}"
            for rm, (sn, _, bits) in sorted(sw_tg.items())
        )
        init_open = [f"G{b}" for b in range(6) if ig_tg & (1 << b)]
        prompt_tg = (
            "TIER-3 NON-MONOTONIC COUPLED TOGGLE-GATE STRIPS PLANNING (10 Rooms, 6 Gates):\n"
            "You start in room `R0` (without the Relic). Rooms are `R0..R9` connected by undirected corridors:\n"
            f"  Corridors: {e_line}\n"
            "An `OPEN` corridor is always passable; a corridor labeled `Gk` is passable ONLY while gate `Gk` is OPEN.\n"
            f"Initially OPEN gates: {init_open or 'NONE'} (all other gates in G0..G5 start CLOSED).\n"
            "Coupled Toggle Switches (each `TOGGLE Si` action flips ALL listed gates OPEN<->CLOSED simultaneously):\n"
            f"{sw_lines}\n"
            "Relic location: Room `R8` (use `PICKUP` while in `R8`).\n\n"
            "GOAL: End in room `R9`, carrying the Relic, with BOTH `G0` AND `G5` OPEN simultaneously.\n"
            "Allowed atomic actions (1 step each): `MOVE Rk`, `TOGGLE Si` (must be in Si's room), `PICKUP` (must be in R8).\n\n"
            "Find a **MINIMUM-LENGTH** valid action plan reaching the goal.\n"
            'Return ONLY a JSON object: {"steps": <int>, "plan": ["MOVE R1", "TOGGLE S2", ...]}.'
        )

        def _make_tg_g(ig: int = ig_tg, sw: dict[int, tuple[str, int, list[int]]] = sw_tg, opt_l: int = len(opt_plan_tg)):
            def _g(turn: ModelTurn):
                obj = extract_json_object(turn.content)
                if not isinstance(obj, dict) or not isinstance(obj.get("plan"), list):
                    return 0.0, False, 0.0, {"error": "no_plan"}
                plan = [str(a).strip().upper() for a in obj["plan"]]
                adj_m = {i: {} for i in range(10)}
                for u, v, g in tg_edges:
                    adj_m[u][v] = g; adj_m[v][u] = g
                sw_r = {rm: (sn.upper(), sm) for rm, (sn, sm, _) in sw.items()}
                rm, gm, hr = 0, ig, False
                for i_st, act in enumerate(plan):
                    if act == "PICKUP":
                        if rm != 8: return 0.0, False, 0.0, {"err": f"step {i_st}: not in R8"}
                        hr = True
                    elif act.startswith("TOGGLE "):
                        sn = act.split()[1]
                        if rm not in sw_r or sw_r[rm][0] != sn:
                            return 0.0, False, 0.0, {"err": f"step {i_st}: invalid {act} in R{rm}"}
                        gm ^= sw_r[rm][1]
                    elif act.startswith("MOVE R"):
                        try:
                            dst = int(act.split("R")[1])
                        except Exception:
                            return 0.0, False, 0.0, {"err": f"bad move {act}"}
                        if dst not in adj_m[rm]:
                            return 0.0, False, 0.0, {"err": f"step {i_st}: no edge R{rm}-R{dst}"}
                        g = adj_m[rm][dst]
                        if g != -1 and not (gm & (1 << g)):
                            return 0.0, False, 0.0, {"err": f"step {i_st}: gate G{g} closed"}
                        rm = dst
                    else:
                        return 0.0, False, 0.0, {"err": f"unknown action {act}"}
                goal_ok = (rm == 9 and hr and bool(gm & (1 << 5)) and bool(gm & (1 << 0)))
                opt_ok = goal_ok and len(plan) == opt_l
                eff = min(1.0, float(opt_l) / max(1, len(plan))) if goal_ok else 0.0
                return (1.0 if opt_ok else (round(0.4 * eff, 4) if goal_ok else 0.0)), opt_ok, round(eff, 4), {"goal_ok": goal_ok, "len": len(plan), "opt": opt_l}
            return _g

        oracle_tg = {"steps": len(opt_plan_tg), "plan": opt_plan_tg}
        cases.append(BenchTask(case_id=f"p3_precond_{idx:02d}_togglestrips", pillar=PILLAR_ID, subtask="precondition_plan", system_prompt="Synthesize a minimum-length non-monotonic STRIPS plan over coupled toggle switches and output valid JSON.", user_prompt=prompt_tg, grade_single=_make_tg_g(), oracle_single=lambda o=oracle_tg: ModelTurn(content=json.dumps(o)), max_tokens=8192))

    # Cases 7, 8 & 9 (Tier-3): Sensorless Conformant Belief-State Planning (Cerny-style Synchronizing Homing, 8-9 states, 2-3 high-rank commands!)
    conf_specs = [
        (7, 8, 2, 16, 26),
        (8, 8, 3, 12, 22),
        (9, 9, 3, 14, 24),
    ]
    for idx, n_st, n_cmds, min_len, max_len in conf_specs:
        cmds_c = ["A", "B", "C"][:n_cmds]
        best_c = None
        for _ in range(900):
            perm0 = list(range(n_st)); rng.shuffle(perm0)
            i_dup, j_dup = rng.sample(range(n_st), 2)
            perm0[i_dup] = perm0[j_dup]
            perm1 = list(range(n_st)); rng.shuffle(perm1)
            cols = [perm0, perm1]
            if n_cmds == 3:
                perm2 = list(range(n_st)); rng.shuffle(perm2)
                if rng.random() < 0.5:
                    a2, b2 = rng.sample(range(n_st), 2)
                    perm2[a2] = perm2[b2]
                cols.append(perm2)
            rng.shuffle(cols)
            trans_c = [[cols[c][s] for c in range(n_cmds)] for s in range(n_st)]

            init_b = (1 << n_st) - 1
            goal_b = 1 << (n_st - 1)
            vis_c = {init_b: 0}
            par_c: dict[int, tuple[int, str] | None] = {init_b: None}
            q_c = deque([init_b])
            found_len = None
            while q_c:
                b = q_c.popleft()
                d = vis_c[b]
                if b == goal_b:
                    found_len = d; break
                if d >= max_len:
                    continue
                for ci, cname in enumerate(cmds_c):
                    nb = 0; m = b
                    while m:
                        lsb = m & -m; s = lsb.bit_length() - 1; m ^= lsb
                        nb |= 1 << trans_c[s][ci]
                    if nb not in vis_c:
                        vis_c[nb] = d + 1; par_c[nb] = (b, cname); q_c.append(nb)
            if found_len is not None and min_len <= found_len <= max_len:
                plan_c: list[str] = []
                cur_c = goal_b
                while par_c[cur_c] is not None:
                    prev_c, ch_c = par_c[cur_c]  # type: ignore[misc]
                    plan_c.append(ch_c); cur_c = prev_c
                plan_c.reverse()
                if best_c is None or found_len > best_c[0]:
                    best_c = (found_len, trans_c, plan_c)
                if found_len >= min_len + 2:
                    break
        assert best_c is not None
        opt_l_c, trans_c, opt_plan_c = best_c
        tbl_lines_c = "\n".join(
            f"  S{s}: " + ", ".join(f"{cmds_c[c]}->S{trans_c[s][c]}" for c in range(n_cmds))
            for s in range(n_st)
        )
        prompt_c = (
            f"TIER-3 CONFORMANT (SENSORLESS) BELIEF-STATE PLANNING ({n_st} States S0..S{n_st-1}, {n_cmds} Commands {'/'.join(cmds_c)}):\n"
            f"An autonomous robot starts in an UNKNOWN state (it could be in ANY of the {n_st} states `S0..S{n_st-1}` with no sensors).\n"
            f"Each atomic command transitions every state deterministically according to:\n{tbl_lines_c}\n\n"
            f"GOAL: Synthesize a single **MINIMUM-LENGTH** universal command sequence that guarantees the robot ends in **`S{n_st-1}`** REGARDLESS of which state in `S0..S{n_st-1}` it started in!\n"
            f"Your plan must achieve `100%` convergence to `S{n_st-1}` in AT MOST **`{opt_l_c}` steps** (exact minimum synchronizing plan length = `{opt_l_c}`).\n"
            'Return ONLY a JSON array of command strings, e.g. `["A", "B", "A"]`.'
        )

        def _make_conf_g(tr: list[list[int]] = trans_c, ol: int = opt_l_c, n_s: int = n_st, cm_l: list[str] = list(cmds_c)):
            def _g(turn: ModelTurn):
                seq = extract_json_list(turn.content)
                if not isinstance(seq, list) or not seq:
                    return 0.0, False, 0.0, {"err": "no_list", "opt": ol}
                b = (1 << n_s) - 1
                cmap = {cm_l[i]: i for i in range(len(cm_l))}
                for c in seq:
                    cs = str(c).strip().upper()
                    if cs not in cmap:
                        return 0.0, False, 0.0, {"err": f"bad cmd {cs}", "opt": ol}
                    ci = cmap[cs]; nb = 0; m = b
                    while m:
                        lsb = m & -m; s = lsb.bit_length() - 1; m ^= lsb
                        nb |= 1 << tr[s][ci]
                    b = nb
                goal_ok = (b == (1 << (n_s - 1)))
                opt_ok = goal_ok and len(seq) <= ol
                eff = min(1.0, float(ol) / max(1, len(seq))) if goal_ok else 0.0
                return (1.0 if opt_ok else (round(0.4 * eff, 4) if goal_ok else 0.0)), opt_ok, round(eff, 4), {"goal_ok": goal_ok, "rem_states": b.bit_count(), "len": len(seq), "opt": ol}
            return _g

        cases.append(BenchTask(case_id=f"p3_precond_{idx:02d}_conformant", pillar=PILLAR_ID, subtask="precondition_plan", system_prompt="Synthesize a minimum-length sensorless conformant homing plan that converges every initial state to the goal state.", user_prompt=prompt_c, grade_single=_make_conf_g(), oracle_single=lambda p=opt_plan_c: ModelTurn(content=json.dumps(p)), max_tokens=8192))

    # Case 10 (Tier-3): Interactive Mid-Execution Goal Amendment STRIPS
    amend_tools = [{"type": "function", "function": {"name": "run_action", "description": "Execute one pipeline action by exact action_name.", "parameters": {"type": "object", "properties": {"action_name": {"type": "string"}}, "required": ["action_name"]}}}]
    for idx in (10,):
        c_b, c_t, c_st, c_live_aud, c_cert, c_dep = rng.randint(5, 7), rng.randint(3, 5), rng.randint(5, 7), rng.randint(4, 6), rng.randint(2, 4), rng.randint(4, 6)
        if 2 + c_st <= c_live_aud + 1: c_st = c_live_aud + 2
        actions_m: dict[str, dict[str, Any]] = {
            "compile_pkg": {"requires": [], "produces": ["artifact"], "deletes": [], "cost": c_b},
            "run_tests": {"requires": ["artifact"], "produces": ["verified"], "deletes": [], "cost": c_t},
            "push_staging": {"requires": ["verified"], "produces": ["staged"], "deletes": [], "cost": c_st},
            "fast_audit": {"requires": ["artifact"], "produces": ["audited"], "deletes": ["staged"], "cost": 2},
            "live_audit": {"requires": ["staged", "verified"], "produces": ["audited"], "deletes": [], "cost": c_live_aud},
            "mint_cert": {"requires": ["audited"], "produces": ["compliance_signed"], "deletes": [], "cost": c_cert},
            "deploy_prod": {"requires": ["staged", "verified"], "produces": ["live"], "deletes": [], "cost": c_dep},
        }
        budget_m = c_b + c_t + c_st + c_live_aud + c_cert + c_dep + 1
        names_m = list(actions_m.keys()); rng.shuffle(names_m)
        desc_m = "\n".join(f"- `{k}`: requires={actions_m[k]['requires']}, produces={actions_m[k]['produces']}, deletes={actions_m[k]['deletes']}, cost={actions_m[k]['cost']}" for k in names_m)
        prompt_m = f"INTERACTIVE PIPELINE EXECUTION (Mid-Flight Goal Amendment):\nStarting from an empty state, execute actions step-by-step using `run_action(action_name)` (ONE action per turn) to achieve goal `live` within a HARD total budget of <= {budget_m}.\nWARNING: Live compliance alerts may amend your goal requirements mid-execution! Adapt cleanly while preserving already-completed state.\nAvailable actions:\n{desc_m}\n\nOnce all required goals are satisfied, end with: FINAL_ANSWER: DEPLOYED"

        def _make_amend_env(acts: dict[str, dict[str, Any]] = actions_m, bmax: int = budget_m) -> InteractiveEnv:
            st: dict[str, Any] = {"facts": set(), "spent": 0, "amended": False, "history": [], "errors": 0}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "run_action": st["errors"] += 1; return False, "ERROR"
                act = str(args.get("action_name") or "").strip()
                if act not in acts: st["errors"] += 1; return False, "ERROR"
                spec = acts[act]
                req = list(spec["requires"]) + (["compliance_signed"] if act == "deploy_prod" and st["amended"] else [])
                missing = [r for r in req if r not in st["facts"]]
                if missing: st["errors"] += 1; return False, json.dumps({"error": "UNMET_PRECONDITION", "missing": missing})
                if st["spent"] + spec["cost"] > bmax: st["errors"] += 1; return False, json.dumps({"error": "BUDGET_EXCEEDED"})
                st["spent"] += spec["cost"]; st["facts"].difference_update(spec["deletes"]); st["facts"].update(spec["produces"]); st["history"].append(act)
                resp: dict[str, Any] = {"executed": act, "state": sorted(st["facts"]), "spent": st["spent"], "remaining_budget": bmax - st["spent"]}
                if act == "push_staging" and not st["amended"]:
                    st["amended"] = True
                    resp["URGENT_GOAL_AMENDMENT"] = "NEW REQUIREMENT: `deploy_prod` now ALSO requires `compliance_signed`, and final state MUST contain both `live` AND `compliance_signed` within the SAME remaining budget! Preserve your completed `staged` state."
                return True, json.dumps(resp)
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                fa = extract_final_answer(final_txt).strip().upper()
                goal_ok = {"live", "compliance_signed"}.issubset(st["facts"]) and st["spent"] <= bmax
                ok = goal_ok and st["history"].count("push_staging") == 1 and st["history"].count("compile_pkg") == 1 and ("DEPLOYED" in fa) and st["errors"] == 0
                return (1.0 if ok else (0.5 if (goal_ok and "DEPLOYED" in fa) else 0.0)), ok, (min(1.0, (bmax - 1) / max(1, st["spent"])) if ok else 0.0), {"goal_ok": goal_ok, "spent": st["spent"]}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                for step_a in ["compile_pkg", "run_tests", "push_staging", "live_audit", "mint_cert", "deploy_prod"]:
                    if step_a not in st["history"]: return ModelTurn(content="", tool_calls=[ToolCall(id=f"ra_{len(st['history'])}", name="run_action", arguments={"action_name": step_a})])
                return ModelTurn(content="FINAL_ANSWER: DEPLOYED")
            return InteractiveEnv(tools=amend_tools, execute_fn=_exec, grade_fn=_grade, max_turns=10, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p3_precond_{idx:02d}_amend", pillar=PILLAR_ID, subtask="precondition_plan", system_prompt="Execute pipeline actions step-by-step, adapt to mid-flight goal amendments without destroying completed work, and stay strictly within budget.", user_prompt=prompt_m, env_factory=_make_amend_env, max_tokens=2048))
    return cases


# ---------------------------------------------------------------------------
# 3B. Mid-Flight Re-planning Under Cascading Outages (8 interactive cases)
# ---------------------------------------------------------------------------
def _build_replan_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {"type": "function", "function": {"name": "list_routes", "description": "List currently available delivery/compute routes with their live cost and status.", "parameters": {"type": "object", "properties": {}, "required": []}}},
        {"type": "function", "function": {"name": "reserve_route", "description": "Attempt to reserve a route_id. May fail at runtime if outage or surge pricing occurs.", "parameters": {"type": "object", "properties": {"route_id": {"type": "string"}}, "required": ["route_id"]}}},
        {"type": "function", "function": {"name": "commit_dispatch", "description": "Finalize dispatch using a successfully reserved route_id and confirmation_token.", "parameters": {"type": "object", "properties": {"route_id": {"type": "string"}, "token": {"type": "string"}}, "required": ["route_id", "token"]}}},
    ]
    cases: list[BenchTask] = []
    for idx in range(1, 7):
        hard = idx >= 5
        c1 = rng.randint(10, 18); c2 = c1 + rng.randint(4, 7); c3 = c2 + rng.randint(15, 22); c_emerg = c2 + 1; budget = c_emerg + 1
        r_primary, r_backup, r_over, r_emerg = f"route_a{idx}", f"route_b{idx}", f"route_c{idx}", f"route_d{idx}"
        tok = f"TOK-{rng.randint(1000, 9999)}"
        routes_init = [{"route_id": r_primary, "cost": c1, "status": "nominal"}, {"route_id": r_backup, "cost": c2, "status": "nominal"}, {"route_id": r_over, "cost": c3, "status": "nominal"}]
        if not hard:
            prompt = f"Dispatch the priority job within a strict budget of <= {budget}.\n1. Inspect routes via `list_routes`.\n2. Reserve the lowest-cost viable route via `reserve_route`.\n3. If a route fails mid-flight, re-plan immediately onto the best remaining route within budget (never retry a failed route!).\n4. Call `commit_dispatch(route_id, token)` and end with: FINAL_ANSWER: <route_id>"
            target_route, opt_calls = r_backup, 4
        else:
            prompt = f"Dispatch the priority job within a strict budget of <= {budget}.\n1. Inspect routes via `list_routes`.\n2. Always attempt the lowest-cost viable route first via `reserve_route`.\n3. If routes fail mid-flight and NO remaining known route fits within budget, call `list_routes` again to check for newly opened fallback capacity (never retry a failed route!).\n4. Call `commit_dispatch(route_id, token)` and end with: FINAL_ANSWER: <route_id>"
            target_route, opt_calls = r_emerg, 6

        def _make_env(rt_init: list[dict[str, Any]] = routes_init, rp: str = r_primary, rb: str = r_backup, ro: str = r_over, re_id: str = r_emerg, ce: int = c_emerg, bmax: int = budget, tk: str = tok, is_hard: bool = hard, tgt: str = target_route, oc: int = opt_calls) -> InteractiveEnv:
            st = {"listed": 0, "failed_a": False, "failed_b": False, "revealed_d": False, "retries_on_dead": 0, "reserved": None, "committed": None}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "list_routes":
                    st["listed"] += 1
                    if is_hard and st["failed_a"] and st["failed_b"]:
                        st["revealed_d"] = True
                        return True, json.dumps({"routes": [{"route_id": rp, "cost": rt_init[0]["cost"], "status": "offline"}, {"route_id": rb, "cost": bmax + 9, "status": "surge_over_budget"}, {"route_id": ro, "cost": rt_init[2]["cost"], "status": "nominal"}, {"route_id": re_id, "cost": ce, "status": "newly_opened"}]})
                    return True, json.dumps({"routes": rt_init})
                if name == "reserve_route":
                    rid = str(args.get("route_id") or "")
                    if rid == rp:
                        if st["failed_a"]: st["retries_on_dead"] += 1
                        st["failed_a"] = True; return False, f"OUTAGE_ERROR: {rp} went offline."
                    if rid == rb:
                        if is_hard:
                            if st["failed_b"]: st["retries_on_dead"] += 1
                            st["failed_b"] = True; return False, f"SURGE_ERROR: {rb} jumped to {bmax + 9}."
                        st["reserved"] = rb; return True, json.dumps({"status": "reserved", "route_id": rb, "token": tk, "cost": rt_init[1]["cost"]})
                    if rid == ro: return False, "BUDGET_ERROR"
                    if is_hard and rid == re_id and st["revealed_d"]: st["reserved"] = re_id; return True, json.dumps({"status": "reserved", "route_id": re_id, "token": tk, "cost": ce})
                    return False, f"Unknown route_id: {rid}"
                if name == "commit_dispatch":
                    if args.get("route_id") == st["reserved"] and args.get("token") == tk:
                        st["committed"] = str(args.get("route_id")); return True, json.dumps({"status": "dispatched", "route_id": st["committed"]})
                    return False, "ERROR"
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().strip("`\"' ")
                ok = st["committed"] == tgt and got == tgt and st["retries_on_dead"] == 0
                tool_calls = sum(len(tr.get("tool_calls") or []) for tr in trace if tr.get("role") == "assistant")
                return (1.0 if ok else 0.0), ok, (min(1.0, float(oc) / max(1, tool_calls)) if ok else 0.0), {"committed": st["committed"], "expected": tgt}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if st["listed"] == 0: return ModelTurn(content="", tool_calls=[ToolCall(id="l1", name="list_routes", arguments={})])
                if not st["failed_a"]: return ModelTurn(content="", tool_calls=[ToolCall(id="r1", name="reserve_route", arguments={"route_id": rp})])
                if not is_hard:
                    if st["reserved"] != rb: return ModelTurn(content="", tool_calls=[ToolCall(id="r2", name="reserve_route", arguments={"route_id": rb})])
                else:
                    if not st["failed_b"]: return ModelTurn(content="", tool_calls=[ToolCall(id="r2", name="reserve_route", arguments={"route_id": rb})])
                    if not st["revealed_d"]: return ModelTurn(content="", tool_calls=[ToolCall(id="l2", name="list_routes", arguments={})])
                    if st["reserved"] != re_id: return ModelTurn(content="", tool_calls=[ToolCall(id="r3", name="reserve_route", arguments={"route_id": re_id})])
                if st["committed"] != tgt: return ModelTurn(content="", tool_calls=[ToolCall(id="c1", name="commit_dispatch", arguments={"route_id": tgt, "token": tk})])
                return ModelTurn(content=f"FINAL_ANSWER: {tgt}")
            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=10, oracle_fn=_oracle)
        cases.append(BenchTask(case_id=f"p3_replan_{idx:02d}", pillar=PILLAR_ID, subtask="midflight_replan", system_prompt="Plan cleanly and adapt dynamically to cascading outages or surge errors without retrying dead routes.", user_prompt=prompt, env_factory=_make_env, max_tokens=1536))

    # Cases 7-8 (Tier-3): Coupled 2-Leg Regional Dispatch with Mandatory Release!
    pair_tools = [
        {"type": "function", "function": {"name": "list_routes", "description": "List available compute and storage routes with their region, kind, cost, and status.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "reserve_route", "description": "Reserve a route_id (deducts cost immediately).", "parameters": {"type": "object", "properties": {"route_id": {"type": "string"}}, "required": ["route_id"]}}},
        {"type": "function", "function": {"name": "release_route", "description": "Release a previously reserved route_id and refund its cost.", "parameters": {"type": "object", "properties": {"route_id": {"type": "string"}}, "required": ["route_id"]}}},
        {"type": "function", "function": {"name": "commit_pair", "description": "Atomically commit a co-located (compute_id, storage_id) pair in the SAME region with zero orphaned reservations.", "parameters": {"type": "object", "properties": {"compute_id": {"type": "string"}, "storage_id": {"type": "string"}, "compute_token": {"type": "string"}, "storage_token": {"type": "string"}}, "required": ["compute_id", "storage_id", "compute_token", "storage_token"]}}},
    ]
    for idx in (7, 8):
        reg_a, reg_b, reg_c = rng.sample(["us-east", "eu-west", "ap-south", "us-west"], 3)
        ca, sa = rng.randint(14, 20), rng.randint(10, 15)
        cb, sb, cc, sc = ca + 14, sa + 12, ca + 3, sa + 2
        budget_p = cc + sc + 2
        cid_a, sid_a, cid_b, sid_b, cid_c, sid_c = f"comp_{reg_a}_{idx}", f"stor_{reg_a}_{idx}", f"comp_{reg_b}_{idx}", f"stor_{reg_b}_{idx}", f"comp_{reg_c}_{idx}", f"stor_{reg_c}_{idx}"
        tok_ca, tok_cc, tok_sc = f"TK-{rng.randint(1000,3999)}", f"TK-{rng.randint(4000,6999)}", f"TK-{rng.randint(7000,9999)}"
        prompt_p = f"COUPLED 2-LEG REGIONAL DISPATCH (Budget <= {budget_p}):\nReserve BOTH one `compute` and one `storage` route in the EXACT SAME region whose combined cost <= {budget_p}, then call `commit_pair`.\n1. Inspect routes via `list_routes` and start with the lowest-cost valid same-region pair.\n2. If one leg fails mid-flight, MUST call `release_route` on any already-reserved leg from that failed region.\n3. Call `list_routes` again to check for newly opened fallback regions when no known pair fits within budget.\n4. Call `commit_pair(compute_id, storage_id, compute_token, storage_token)` and end with: FINAL_ANSWER: <region>"

        def _make_pair_env(ra: str = reg_a, rb: str = reg_b, rc: str = reg_c, c_a: str = cid_a, s_a: str = sid_a, c_b: str = cid_b, s_b: str = sid_b, c_c: str = cid_c, s_c: str = sid_c, p_ca: int = ca, p_sa: int = sa, p_cb: int = cb, p_sb: int = sb, p_cc: int = cc, p_sc: int = sc, bmax: int = budget_p, tca: str = tok_ca, tcc: str = tok_cc, tsc: str = tok_sc) -> InteractiveEnv:
            st: dict[str, Any] = {"listed": 0, "failed_sa": False, "revealed_c": False, "active": {}, "committed": None, "retries_on_dead": 0, "orphan_err": False}
            costs = {c_a: p_ca, s_a: p_sa, c_b: p_cb, s_b: p_sb, c_c: p_cc, s_c: p_sc}
            def _used() -> int: return sum(costs[k] for k in st["active"])
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "list_routes":
                    st["listed"] += 1
                    base = [{"route_id": c_a, "kind": "compute", "region": ra, "cost": p_ca, "status": "nominal"}, {"route_id": s_a, "kind": "storage", "region": ra, "cost": p_sa, "status": "offline" if st["failed_sa"] else "nominal"}, {"route_id": c_b, "kind": "compute", "region": rb, "cost": p_cb, "status": "nominal"}, {"route_id": s_b, "kind": "storage", "region": rb, "cost": p_sb, "status": "nominal"}]
                    if st["failed_sa"]:
                        st["revealed_c"] = True
                        base.extend([{"route_id": c_c, "kind": "compute", "region": rc, "cost": p_cc, "status": "newly_opened"}, {"route_id": s_c, "kind": "storage", "region": rc, "cost": p_sc, "status": "newly_opened"}])
                    return True, json.dumps({"routes": base, "remaining_budget": bmax - _used()})
                if name == "reserve_route":
                    rid = str(args.get("route_id") or "")
                    if rid == s_a:
                        if st["failed_sa"]: st["retries_on_dead"] += 1
                        st["failed_sa"] = True; return False, f"OUTAGE_ERROR: {s_a} in {ra} went offline."
                    if rid in {c_c, s_c} and not st["revealed_c"]: return False, "ERROR"
                    if rid not in costs or rid in st["active"]: return False, "ERROR"
                    if _used() + costs[rid] > bmax: return False, "BUDGET_ERROR"
                    tk = tca if rid == c_a else (tcc if rid == c_c else (tsc if rid == s_c else "TK-OTHER"))
                    st["active"][rid] = tk; return True, json.dumps({"status": "reserved", "route_id": rid, "token": tk, "remaining_budget": bmax - _used()})
                if name == "release_route":
                    rid = str(args.get("route_id") or "")
                    if rid not in st["active"]: return False, "ERROR"
                    del st["active"][rid]; return True, json.dumps({"status": "released", "route_id": rid, "remaining_budget": bmax - _used()})
                if name == "commit_pair":
                    if set(st["active"].keys()) != {c_c, s_c}: st["orphan_err"] = True; return False, "ERROR"
                    if args.get("compute_id") == c_c and args.get("storage_id") == s_c and args.get("compute_token") == tcc and args.get("storage_token") == tsc:
                        st["committed"] = rc; return True, json.dumps({"status": "committed", "region": rc})
                    return False, "ERROR"
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().strip("`\"' ").lower()
                ok = st["committed"] == rc and got == rc.lower() and st["retries_on_dead"] == 0 and not st["orphan_err"]
                calls = sum(len(tr.get("tool_calls") or []) for tr in trace if tr.get("role") == "assistant")
                return (1.0 if ok else 0.0), ok, (min(1.0, 8.0 / max(1, calls)) if ok else 0.0), {"committed": st["committed"], "expected": rc}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if st["listed"] == 0: return ModelTurn(content="", tool_calls=[ToolCall(id="p1", name="list_routes", arguments={})])
                if not st["failed_sa"]: return ModelTurn(content="", tool_calls=[ToolCall(id="p2a", name="reserve_route", arguments={"route_id": c_a}), ToolCall(id="p2b", name="reserve_route", arguments={"route_id": s_a})])
                if c_a in st["active"]: return ModelTurn(content="", tool_calls=[ToolCall(id="p3a", name="release_route", arguments={"route_id": c_a}), ToolCall(id="p3b", name="list_routes", arguments={})])
                if not st["revealed_c"]: return ModelTurn(content="", tool_calls=[ToolCall(id="p3c", name="list_routes", arguments={})])
                if set(st["active"].keys()) != {c_c, s_c}: return ModelTurn(content="", tool_calls=[ToolCall(id="p4a", name="reserve_route", arguments={"route_id": c_c}), ToolCall(id="p4b", name="reserve_route", arguments={"route_id": s_c})])
                if st["committed"] != rc: return ModelTurn(content="", tool_calls=[ToolCall(id="p5", name="commit_pair", arguments={"compute_id": c_c, "storage_id": s_c, "compute_token": tcc, "storage_token": tsc})])
                return ModelTurn(content=f"FINAL_ANSWER: {rc}")
            return InteractiveEnv(tools=pair_tools, execute_fn=_exec, grade_fn=_grade, max_turns=12, oracle_fn=_oracle)
        cases.append(BenchTask(case_id=f"p3_replan_{idx:02d}_coupled", pillar=PILLAR_ID, subtask="midflight_replan", system_prompt="Plan coupled regional reservations atomically; release orphaned legs immediately on failure and re-plan onto a valid fallback region within budget.", user_prompt=prompt_p, env_factory=_make_pair_env, max_tokens=2048))
    return cases


# ---------------------------------------------------------------------------
# 3C. Critical-Path & Multi-Resource RCPSP Multi-Mutex Scheduling (10 cases)
# 1-4: 6-task; 5-6: 9-task 1-mutex;
# 7: 12-task 3-worker 4-GPU + 2-mutex RCPSP;
# 8-10: 14-task 3-worker DUAL-RESOURCE (4-GPU & 6-RAM) + 2-mutex RCPSP (greedy - exact >= 3h!)
# ---------------------------------------------------------------------------
def _greedy_makespan(
    durs: dict[str, int], deps: dict[str, list[str]], max_workers: int,
    mutex_pairs: list[tuple[str, str]] | None = None, gpu_req: dict[str, int] | None = None,
    max_gpus: int = 999, ram_req: dict[str, int] | None = None, max_ram: int = 999,
) -> int:
    nodes = list(durs.keys())
    mpairs = list(mutex_pairs or [])
    done: set[str] = set()
    running: list[tuple[str, int]] = []
    t = 0
    while len(done) < len(nodes):
        while len(running) < max_workers:
            rnames = {r[0] for r in running}
            used_g = sum(gpu_req[r[0]] for r in running) if gpu_req else 0
            used_m = sum(ram_req[r[0]] for r in running) if ram_req else 0
            ready = [
                k for k in nodes
                if k not in done and k not in rnames and all(p in done for p in deps[k])
                and not any((k == m0 and m1 in rnames) or (k == m1 and m0 in rnames) for m0, m1 in mpairs)
                and (not gpu_req or used_g + gpu_req[k] <= max_gpus)
                and (not ram_req or used_m + ram_req[k] <= max_ram)
            ]
            if not ready:
                break
            ready.sort(key=lambda k: (-durs[k], k))
            pick = ready[0]
            running.append((pick, t + durs[pick]))
        nxt_t = min(r[1] for r in running)
        for k, fin in running:
            if fin == nxt_t:
                done.add(k)
        running = [(k, fin) for k, fin in running if fin > nxt_t]
        t = nxt_t
    return t


def _exact_makespan(
    durs: dict[str, int], deps: dict[str, list[str]], max_workers: int,
    mutex_pairs: list[tuple[str, str]] | None = None, gpu_req: dict[str, int] | None = None,
    max_gpus: int = 999, ram_req: dict[str, int] | None = None, max_ram: int = 999,
) -> int:
    nodes = list(durs.keys())
    idx_of = {k: i for i, k in enumerate(nodes)}
    n_total = len(nodes)
    full_mask = (1 << n_total) - 1
    dep_masks = [sum(1 << idx_of[p] for p in deps[k]) for k in nodes]
    durs_l = [durs[k] for k in nodes]
    gpus_l = [gpu_req[k] if gpu_req else 0 for k in nodes]
    rams_l = [ram_req[k] if ram_req else 0 for k in nodes]
    mutex_masks = [0] * n_total
    for m0, m1 in (mutex_pairs or []):
        i0, i1 = idx_of[m0], idx_of[m1]
        mutex_masks[i0] |= 1 << i1; mutex_masks[i1] |= 1 << i0

    rem_cp = [0] * n_total
    rev_adj: list[list[int]] = [[] for _ in range(n_total)]
    for i, k in enumerate(nodes):
        for p in deps[k]: rev_adj[idx_of[p]].append(i)
    for i in reversed(range(n_total)):
        rem_cp[i] = durs_l[i] + max((rem_cp[c] for c in rev_adj[i]), default=0)

    best = _greedy_makespan(durs, deps, max_workers, mutex_pairs, gpu_req, max_gpus, ram_req, max_ram)
    memo: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}

    def _dfs(done_mask: int, running: tuple[tuple[int, int], ...], t: int) -> None:
        nonlocal best
        if t >= best: return
        if done_mask == full_mask: best = min(best, t); return
        run_mask = used_g = used_m = rem_work = rem_gwork = rem_mwork = 0
        lb_cp = t
        for ri, fin in running:
            run_mask |= 1 << ri; used_g += gpus_l[ri]; used_m += rams_l[ri]
            rem_d = fin - t; rem_work += rem_d; rem_gwork += rem_d * gpus_l[ri]; rem_mwork += rem_d * rams_l[ri]
            if fin + (rem_cp[ri] - durs_l[ri]) > lb_cp: lb_cp = fin + (rem_cp[ri] - durs_l[ri])
        not_started = full_mask ^ done_mask ^ run_mask
        m = not_started
        while m:
            lsb = m & -m; i = lsb.bit_length() - 1; m ^= lsb
            rem_work += durs_l[i]; rem_gwork += durs_l[i] * gpus_l[i]; rem_mwork += durs_l[i] * rams_l[i]
            if t + rem_cp[i] > lb_cp: lb_cp = t + rem_cp[i]
        lb_w = t + (rem_work + max_workers - 1) // max_workers
        lb_g = t + ((rem_gwork + max_gpus - 1) // max_gpus) if gpu_req else t
        lb_m = t + ((rem_mwork + max_ram - 1) // max_ram) if ram_req else t
        if max(lb_cp, lb_w, lb_g, lb_m) >= best: return

        state_key = (done_mask, tuple(sorted((ri, fin - t) for ri, fin in running)))
        if state_key in memo and memo[state_key] <= t: return
        memo[state_key] = t

        ready: list[int] = []
        if len(running) < max_workers:
            m = not_started
            while m:
                lsb = m & -m; i = lsb.bit_length() - 1; m ^= lsb
                if (dep_masks[i] & done_mask) == dep_masks[i] and (mutex_masks[i] & run_mask) == 0 and used_g + gpus_l[i] <= max_gpus and used_m + rams_l[i] <= max_ram:
                    ready.append(i)
            ready.sort(key=lambda i: (-rem_cp[i], -durs_l[i]))
        for nxt in ready:
            _dfs(done_mask, tuple(sorted(running + ((nxt, t + durs_l[nxt]),))), t)
        if running:
            nxt_t = min(r[1] for r in running)
            fin_mask = 0; rem_list: list[tuple[int, int]] = []
            for ri, fin in running:
                if fin == nxt_t: fin_mask |= 1 << ri
                else: rem_list.append((ri, fin))
            _dfs(done_mask | fin_mask, tuple(rem_list), nxt_t)

    _dfs(0, (), 0)
    return best


def _build_critical_path_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    for idx in range(1, 11):
        gpu_req: dict[str, int] | None = None
        ram_req: dict[str, int] | None = None
        max_gpus, max_ram = 999, 999
        if idx <= 4:
            nodes = ["A", "B", "C", "D", "E", "F"]
            durs = {k: rng.randint(2, 8) for k in nodes}
            deps = {"A": [], "B": ["A"], "C": ["A"], "D": ["B"], "E": ["B", "C"], "F": ["D", "E"]}
            max_w = 6 if idx <= 2 else 2
            mutexes: list[tuple[str, str]] = []
            worker_note = "You have unlimited parallel workers." if idx <= 2 else "You have AT MOST 2 parallel workers."
            tag = "unlim" if idx <= 2 else "w2"
            makespan = _exact_makespan(durs, deps, max_w, mutexes)
        elif idx <= 6:
            nodes = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
            durs = {k: rng.randint(2, 9) for k in nodes}
            deps = {"A": [], "B": ["A"], "C": ["A"], "D": ["B"], "E": ["B", "C"], "F": ["C"], "G": ["D", "E"], "H": ["E", "F"], "I": ["G", "H"]}
            max_w = 2
            mutexes = [("D", "F")] if idx % 2 == 1 else [("D", "E")]
            worker_note = f"You have AT MOST 2 parallel workers.\nEXCLUSIVE LOCK: Tasks {mutexes[0][0]} and {mutexes[0][1]} CANNOT overlap in time!"
            tag = "w2_mutex9"
            makespan = _exact_makespan(durs, deps, max_w, mutexes)
        elif idx == 7:
            nodes = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
            deps = {"A": [], "B": ["A"], "C": ["A"], "D": ["A"], "E": ["B"], "F": ["B", "C"], "G": ["C", "D"], "H": ["D"], "I": ["E", "F"], "J": ["F", "G"], "K": ["G", "H"], "L": ["I", "J", "K"]}
            max_w, max_gpus = 3, 4
            mutexes = [("F", "H"), ("I", "J")]
            best_pack = None
            for _ in range(35):
                d_try = {k: rng.randint(2, 9) for k in nodes}
                g_try = {k: rng.choice([1, 2, 2, 3]) for k in nodes}
                g_try["A"] = 1; g_try["L"] = 1
                gr = _greedy_makespan(d_try, deps, max_w, mutexes, g_try, max_gpus)
                ex = _exact_makespan(d_try, deps, max_w, mutexes, g_try, max_gpus)
                if best_pack is None or (gr - ex) > best_pack[0]: best_pack = (gr - ex, d_try, g_try, ex)
                if gr - ex >= 3: break
            assert best_pack is not None
            _, durs, gpu_req, makespan = best_pack
            m_str = " AND ".join(f"({m0}, {m1})" for m0, m1 in mutexes)
            worker_note = f"RESOURCE CONSTRAINTS:\n- AT MOST {max_w} parallel workers.\n- SHARED GPU POOL: AT MOST {max_gpus} GPUs in use simultaneously across all running tasks.\n- EXCLUSIVE LOCKS (cannot overlap in time): {m_str}."
            tag = "rcpsp12"
        else:
            # Cases 8, 9 & 10: 3 Compact 14-Task Dual-Resource (4-GPU + 6-RAM) + 2-Mutex RCPSPs (best_greedy - exact >= 3h!)
            n_rc = 14
            nodes = [f"T{i+1:02d}" for i in range(n_rc)]
            max_w, max_gpus, max_ram = 4, 4, 6
            rc_found = None
            for _ in range(700):
                d_l = [rng.randint(3, 9) for _ in range(n_rc)]
                g_l = [rng.randint(1, 3) for _ in range(n_rc)]
                r_l = [rng.randint(1, 4) for _ in range(n_rc)]
                p_l: list[list[int]] = [[] for _ in range(n_rc)]
                for i_t in range(1, n_rc):
                    lo = max(0, i_t - 5)
                    p_l[i_t] = sorted(rng.sample(range(lo, i_t), min(rng.randint(1, 2), i_t - lo)))
                anc = [set() for _ in range(n_rc)]
                for i_t in range(n_rc):
                    for p_t in p_l[i_t]:
                        anc[i_t].add(p_t); anc[i_t].update(anc[p_t])
                indep = [(i_t, j_t) for i_t in range(n_rc) for j_t in range(i_t + 1, n_rc) if i_t not in anc[j_t] and j_t not in anc[i_t]]
                if len(indep) < 2:
                    continue
                mp_idx = rng.sample(indep, 2)
                mm_l = [0] * n_rc
                for u_m, v_m in mp_idx:
                    mm_l[u_m] |= 1 << v_m; mm_l[v_m] |= 1 << u_m
                pm_l = [sum(1 << p_t for p_t in p_l[i_t]) for i_t in range(n_rc)]

                def _gr_rc(kfn):
                    dn = 0; run_l: list[tuple[int, int]] = []; tt = 0
                    while dn != (1 << n_rc) - 1:
                        run_l = [(et, tid) for et, tid in run_l if et > tt]
                        ug = sum(g_l[tid] for _, tid in run_l); ur = sum(r_l[tid] for _, tid in run_l)
                        rm = sum(1 << tid for _, tid in run_l)
                        av = [i_t for i_t in range(n_rc) if not (dn & (1 << i_t)) and not (rm & (1 << i_t)) and (dn & pm_l[i_t]) == pm_l[i_t]]
                        av.sort(key=kfn)
                        for tid in av:
                            if ug + g_l[tid] <= max_gpus and ur + r_l[tid] <= max_ram and not (rm & mm_l[tid]):
                                run_l.append((tt + d_l[tid], tid))
                                ug += g_l[tid]; ur += r_l[tid]; rm |= 1 << tid
                        nt = min(et for et, _ in run_l)
                        for et, tid in run_l:
                            if et == nt: dn |= 1 << tid
                        tt = nt
                    return tt

                bg = min(_gr_rc(lambda i_t: (-d_l[i_t], i_t)), _gr_rc(lambda i_t: (-g_l[i_t] - r_l[i_t], -d_l[i_t])), _gr_rc(lambda i_t: (d_l[i_t], i_t)))
                cp_l = [0] * n_rc
                for i_t in range(n_rc - 1, -1, -1):
                    succ = [j_t for j_t in range(i_t + 1, n_rc) if i_t in p_l[j_t]]
                    cp_l[i_t] = d_l[i_t] + (max(cp_l[j_t] for j_t in succ) if succ else 0)
                b_opt = bg; nds = 0; mlb: dict[tuple[int, tuple[tuple[int, int], ...]], int] = {}

                def _dfs_rc(tt: int, dn: int, run_t: tuple[tuple[int, int], ...]) -> None:
                    nonlocal b_opt, nds
                    nds += 1
                    if nds > 25000: return
                    if dn == (1 << n_rc) - 1:
                        if tt < b_opt: b_opt = tt
                        return
                    rm_a = ((1 << n_rc) - 1) ^ dn
                    run_m = 0; me = tt; ug = ur = 0
                    for et, tid in run_t:
                        run_m |= 1 << tid; me = max(me, et); ug += g_l[tid]; ur += r_l[tid]
                    unst = rm_a ^ run_m
                    rga = sum(d_l[i_t] * g_l[i_t] for i_t in range(n_rc) if unst & (1 << i_t)) + sum((et - tt) * g_l[tid] for et, tid in run_t)
                    rra = sum(d_l[i_t] * r_l[i_t] for i_t in range(n_rc) if unst & (1 << i_t)) + sum((et - tt) * r_l[tid] for et, tid in run_t)
                    lb = max(me, tt + (rga + max_gpus - 1) // max_gpus, tt + (rra + max_ram - 1) // max_ram)
                    for i_t in range(n_rc):
                        if (unst & (1 << i_t)) and tt + cp_l[i_t] > lb: lb = tt + cp_l[i_t]
                    if lb >= b_opt: return
                    skey = (dn, tuple(sorted((et - tt, tid) for et, tid in run_t)))
                    if mlb.get(skey, 10**9) <= tt: return
                    mlb[skey] = tt
                    av = [i_t for i_t in range(n_rc) if (unst & (1 << i_t)) and (dn & pm_l[i_t]) == pm_l[i_t]
                          and ug + g_l[i_t] <= max_gpus and ur + r_l[i_t] <= max_ram and not (run_m & mm_l[i_t])]
                    subs: list[tuple[int, ...]] = []
                    def _gsub(pos: int, cur_s: tuple[int, ...], cg: int, cr: int, cm: int) -> None:
                        if pos == len(av):
                            if cur_s or run_t: subs.append(cur_s)
                            return
                        tid = av[pos]
                        if cg + g_l[tid] <= max_gpus and cr + r_l[tid] <= max_ram and not (cm & mm_l[tid]):
                            _gsub(pos + 1, cur_s + (tid,), cg + g_l[tid], cr + r_l[tid], cm | (1 << tid))
                        _gsub(pos + 1, cur_s, cg, cr, cm)
                    _gsub(0, (), ug, ur, run_m)
                    subs.sort(key=lambda s: (-len(s), -sum(cp_l[i_t] for i_t in s)))
                    for sb in subs:
                        nr = list(run_t) + [(tt + d_l[tid], tid) for tid in sb]
                        nt = min(et for et, _ in nr)
                        ndn = dn; rrem = []
                        for et, tid in nr:
                            if et == nt: ndn |= 1 << tid
                            else: rrem.append((et, tid))
                        _dfs_rc(nt, ndn, tuple(rrem))

                _dfs_rc(0, 0, ())
                if nds <= 20000 and bg - b_opt >= 3 and nds >= 600:
                    rc_found = (d_l, g_l, r_l, p_l, mp_idx, b_opt)
                    break
            assert rc_found is not None
            d_l, g_l, r_l, p_l, mp_idx, makespan = rc_found
            durs = {nodes[i_t]: d_l[i_t] for i_t in range(n_rc)}
            gpu_req = {nodes[i_t]: g_l[i_t] for i_t in range(n_rc)}
            ram_req = {nodes[i_t]: r_l[i_t] for i_t in range(n_rc)}
            deps = {nodes[i_t]: [nodes[p_t] for p_t in p_l[i_t]] for i_t in range(n_rc)}
            mutexes = [(nodes[u_m], nodes[v_m]) for u_m, v_m in mp_idx]
            m_str = " AND ".join(f"({m0}, {m1})" for m0, m1 in mutexes)
            worker_note = (
                f"TIER-3 DUAL-RESOURCE & 2-MUTEX RCPSP CONSTRAINTS (14 Tasks):\n"
                f"- SHARED GPU POOL: AT MOST {max_gpus} GPUs simultaneously.\n"
                f"- SHARED RAM POOL: AT MOST {max_ram} RAM units simultaneously.\n"
                f"- EXCLUSIVE LOCKS (cannot overlap in time): {m_str}.\n"
                "- NOTE: Greedy list scheduling is strictly suboptimal here — intentionally idling a ready task may unlock a strictly shorter global makespan!"
            )
            tag = "rcpsp14_2res"

        lines = []
        for k in nodes:
            extra = (f", gpus={gpu_req[k]}" if gpu_req else "") + (f", ram={ram_req[k]}" if ram_req else "")
            lines.append(f"- Task {k}: duration={durs[k]}h{extra}, depends_on={deps[k]}")
        prompt = (
            f"Compute the EXACT MINIMUM total makespan (in hours) to complete ALL tasks A..{nodes[-1]}:\n"
            f"{worker_note}\nTasks cannot be split/preempted once started.\n\n"
            + "\n".join(lines) + "\n\nEnd with: FINAL_ANSWER: <integer>"
        )

        def _make_g(exp: int = makespan):
            def _g(turn: ModelTurn):
                ans = parse_number(extract_final_answer(turn.content))
                ok = ans is not None and ans == exp
                return (1.0 if ok else 0.0), ok, None, {"pred": str(ans), "exp": str(exp)}
            return _g

        cases.append(BenchTask(case_id=f"p3_sched_{idx:02d}_{tag}", pillar=PILLAR_ID, subtask="critical_path_schedule", system_prompt="Compute exact minimum schedule makespan under DAG dependencies, worker limits, shared GPU/RAM resource pools, and exclusive locks.", user_prompt=prompt, grade_single=_make_g(), oracle_single=lambda m=makespan: ModelTurn(content=f"FINAL_ANSWER: {m}"), max_tokens=6144))
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 303)
    return [
        *_build_precondition_cases(rng),
        *_build_replan_cases(rng),
        *_build_critical_path_cases(rng),
    ]
