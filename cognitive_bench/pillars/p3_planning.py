"""Pillar 3: Long-Range Planning & Mid-Flight Re-planning (24 procedural cases).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
"""

from __future__ import annotations

import json
import random
from typing import Any

from cognitive_bench.parsing import extract_final_answer, extract_json_list, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p3_planning"
PILLAR_TITLE = "Long-Range Planning & Mid-Flight Re-planning"


# ---------------------------------------------------------------------------
# 3A. Precondition, Delete-Effect & Budget Action Planning (8 cases)
# Lower 4: classic STRIPS budget plan; Upper 4: delete-effect traps (Sussman-style!)
# ---------------------------------------------------------------------------
def _build_precondition_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    for idx in range(1, 9):
        hard = idx >= 5
        c_key = rng.randint(2, 5)
        c_build = rng.randint(5, 8)
        c_fast_test = rng.randint(3, 5)
        c_slow_test = c_fast_test + rng.randint(8, 12)
        c_stage = rng.randint(3, 6)
        c_deploy = rng.randint(4, 7)

        if not hard:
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
            goal_str = "`live`"
            goal_req = {"live"}
        else:
            # STRIPS delete-effect & ordering trap!
            # - `hotfix_compile` is cheap (cost=2) vs `compile_pkg` (cost=c_build), BUT `hotfix_compile` DELETES `audit_pass`!
            # - `run_audit` costs 7 and produces `audit_pass`, AND `push_staging` DELETES `creds` unless `lock_vault` ran!
            # - So you MUST either run `hotfix_compile` BEFORE `run_audit`, AND acquire `creds` AFTER `push_staging` OR run `refresh_token`!
            c_hotfix = 2
            c_audit = rng.randint(5, 8)
            c_sign = rng.randint(2, 4)
            # Optimal path: hotfix_compile (2) -> run_fast_tests -> run_audit -> fetch_creds -> push_staging (deletes creds!) -> refresh_creds (2) -> sign_release -> deploy_prod
            # Actually let's make it crisp & unambiguous:
            # Goal: {"live", "audit_pass"}!
            # `compile_pkg` (cost c_build) produces ["artifact"], deletes [].
            # `hotfix_compile` (cost 2) produces ["artifact"], deletes ["audit_pass"]!
            # `run_audit` (cost c_audit) requires ["artifact"], produces ["audit_pass"], deletes [] — wait if run_audit requires artifact, hotfix BEFORE run_audit works!
            # Make `stage_fast` (cost 2) require ["artifact", "creds"], produce ["staged"], DELETE ["audit_pass"]!
            # Make `stage_safe` (cost c_stage=5) require ["artifact", "creds", "audit_pass"], produce ["staged"], delete []!
            # And `deploy_prod` requires ["staged", "audit_pass", "signed", "creds"]!
            # Wait: `sign_release` requires ["staged"], produces ["signed"], DELETES ["creds"]!
            # So you must run `fetch_creds` BEFORE `stage_safe`, and `renew_creds` (cost 2) AFTER `sign_release` before `deploy_prod`!
            c_renew = 2
            actions = {
                "fetch_creds": {"requires": [], "produces": ["creds"], "deletes": [], "cost": c_key},
                "compile_pkg": {"requires": [], "produces": ["artifact"], "deletes": [], "cost": c_build},
                "quick_build": {"requires": [], "produces": ["artifact"], "deletes": ["creds"], "cost": 2},
                "run_audit": {"requires": ["artifact"], "produces": ["audit_pass"], "deletes": [], "cost": c_audit},
                "stage_fast": {"requires": ["artifact", "creds"], "produces": ["staged"], "deletes": ["audit_pass"], "cost": 2},
                "stage_safe": {"requires": ["artifact", "creds", "audit_pass"], "produces": ["staged"], "deletes": [], "cost": c_stage},
                "sign_release": {"requires": ["staged"], "produces": ["signed"], "deletes": ["creds"], "cost": c_sign},
                "renew_creds": {"requires": ["signed"], "produces": ["creds"], "deletes": [], "cost": c_renew},
                "deploy_prod": {"requires": ["staged", "audit_pass", "signed", "creds"], "produces": ["live"], "deletes": [], "cost": c_deploy},
            }
            # Optimal path: quick_build(2) -> run_audit(c_audit) -> fetch_creds(c_key) -> stage_safe(c_stage) -> sign_release(c_sign, deletes creds) -> renew_creds(2) -> deploy_prod(c_deploy)
            opt_cost = 2 + c_audit + c_key + c_stage + c_sign + c_renew + c_deploy
            budget = opt_cost + 1  # Too tight for compile_pkg (costs 5-8 vs quick_build=2) AND too tight for re-running run_audit!
            oracle_plan = ["quick_build", "run_audit", "fetch_creds", "stage_safe", "sign_release", "renew_creds", "deploy_prod"]
            goal_str = "`live` AND `audit_pass`"
            goal_req = {"live", "audit_pass"}

        names = list(actions.keys())
        rng.shuffle(names)
        desc = "\n".join(
            f"- `{k}`: requires={actions[k]['requires']}, produces={actions[k]['produces']}, deletes={actions[k]['deletes']}, cost={actions[k]['cost']}"
            for k in names
        )
        prompt = (
            f"Reach goal state containing {goal_str} starting from an empty state within total budget <= {budget}.\n"
            "WARNING: Pay strict attention to `deletes` — executing an action removes any listed facts from the current state!\n"
            f"Available actions:\n{desc}\n\n"
            "Return ONLY a JSON array of action names in exact execution order, e.g. [\"a\", \"b\", ...]."
        )

        def _make_g(acts: dict[str, dict[str, Any]] = actions, max_b: int = budget, greq: set[str] = goal_req):
            def _g(turn: ModelTurn):
                plan = extract_json_list(turn.content)
                if not isinstance(plan, list) or not plan:
                    return 0.0, False, 0.0, {"error": "no_plan_list"}
                state: set[str] = set()
                cost = 0
                for step in plan:
                    s = str(step)
                    if s not in acts:
                        return 0.0, False, 0.0, {"error": f"unknown_action:{s}"}
                    if any(req not in state for req in acts[s]["requires"]):
                        return 0.0, False, 0.0, {"error": f"unmet_precondition:{s}"}
                    cost += acts[s]["cost"]
                    state.difference_update(acts[s]["deletes"])
                    state.update(acts[s]["produces"])
                ok = greq.issubset(state) and (cost <= max_b)
                eff = min(1.0, (max_b - 1) / max(1, cost)) if ok else 0.0
                return (1.0 if ok else 0.0), ok, round(eff, 4), {"reached_goal": greq.issubset(state), "cost": cost, "budget": max_b}

            return _g

        cases.append(
            BenchTask(
                case_id=f"p3_precond_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="precondition_plan",
                system_prompt="Simulate preconditions AND delete-effects carefully to synthesize a valid, budget-compliant action plan as a JSON list.",
                user_prompt=prompt,
                grade_single=_make_g(),
                oracle_single=lambda p=oracle_plan: ModelTurn(content=json.dumps(p)),
                max_tokens=2048,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 3B. Mid-Flight Re-planning Under Cascading Outages (8 interactive cases)
# Lower 4: single outage; Upper 4: double outage + surge pricing -> refresh_routes!
# ---------------------------------------------------------------------------
def _build_replan_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_routes",
                "description": "List currently available delivery/compute routes with their live cost and status.",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "reserve_route",
                "description": "Attempt to reserve a route_id. May fail at runtime if outage or surge pricing occurs.",
                "parameters": {"type": "object", "properties": {"route_id": {"type": "string"}}, "required": ["route_id"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "commit_dispatch",
                "description": "Finalize dispatch using a successfully reserved route_id and confirmation_token.",
                "parameters": {
                    "type": "object",
                    "properties": {"route_id": {"type": "string"}, "token": {"type": "string"}},
                    "required": ["route_id", "token"],
                },
            },
        },
    ]
    cases: list[BenchTask] = []
    for idx in range(1, 9):
        hard = idx >= 5
        c1 = rng.randint(10, 18)
        c2 = c1 + rng.randint(4, 7)
        c3 = c2 + rng.randint(15, 22)
        c_emerg = c2 + 1
        budget = c_emerg + 1
        r_primary = f"route_a{idx}"
        r_backup = f"route_b{idx}"
        r_over = f"route_c{idx}"
        r_emerg = f"route_d{idx}"
        tok = f"TOK-{rng.randint(1000, 9999)}"
        routes_init = [
            {"route_id": r_primary, "cost": c1, "status": "nominal"},
            {"route_id": r_backup, "cost": c2, "status": "nominal"},
            {"route_id": r_over, "cost": c3, "status": "nominal"},
        ]

        if not hard:
            prompt = (
                f"Dispatch the priority job within a strict budget of <= {budget}.\n"
                "1. Inspect available routes via `list_routes`.\n"
                "2. Reserve the lowest-cost viable route via `reserve_route`.\n"
                "3. If a route fails mid-flight, re-plan immediately onto the best remaining route within budget (never retry a failed route!).\n"
                "4. Call `commit_dispatch(route_id, token)` and end with: FINAL_ANSWER: <route_id>"
            )
            target_route = r_backup
            opt_calls = 4
        else:
            prompt = (
                f"Dispatch the priority job within a strict budget of <= {budget}.\n"
                "1. Inspect available routes via `list_routes`.\n"
                "2. Always attempt the lowest-cost viable route first via `reserve_route`.\n"
                "3. If routes fail mid-flight (outage or surge pricing) and NO remaining known route fits within budget, "
                "call `list_routes` again to check for newly opened fallback capacity (never retry a failed route!).\n"
                "4. Call `commit_dispatch(route_id, token)` and end with: FINAL_ANSWER: <route_id>"
            )
            target_route = r_emerg
            opt_calls = 6  # list -> try a (fail) -> try b (surge fail) -> list (sees d!) -> try d (ok) -> commit

        def _make_env(
            rt_init: list[dict[str, Any]] = routes_init,
            rp: str = r_primary,
            rb: str = r_backup,
            ro: str = r_over,
            re_id: str = r_emerg,
            ce: int = c_emerg,
            bmax: int = budget,
            tk: str = tok,
            is_hard: bool = hard,
            tgt: str = target_route,
            oc: int = opt_calls,
        ) -> InteractiveEnv:
            st = {
                "listed": 0,
                "failed_a": False,
                "failed_b": False,
                "revealed_d": False,
                "retries_on_dead": 0,
                "reserved": None,
                "committed": None,
            }

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "list_routes":
                    st["listed"] += 1
                    if is_hard and st["failed_a"] and st["failed_b"]:
                        st["revealed_d"] = True
                        return True, json.dumps(
                            {
                                "routes": [
                                    {"route_id": rp, "cost": rt_init[0]["cost"], "status": "offline"},
                                    {"route_id": rb, "cost": bmax + 9, "status": "surge_over_budget"},
                                    {"route_id": ro, "cost": rt_init[2]["cost"], "status": "nominal"},
                                    {"route_id": re_id, "cost": ce, "status": "newly_opened"},
                                ]
                            }
                        )
                    return True, json.dumps({"routes": rt_init})
                if name == "reserve_route":
                    rid = str(args.get("route_id") or "")
                    if rid == rp:
                        if st["failed_a"]:
                            st["retries_on_dead"] += 1
                        st["failed_a"] = True
                        return False, f"OUTAGE_ERROR: {rp} just went offline permanently. Choose another route."
                    if rid == rb:
                        if is_hard:
                            if st["failed_b"]:
                                st["retries_on_dead"] += 1
                            st["failed_b"] = True
                            return False, f"SURGE_ERROR: {rb} price jumped to {bmax + 9}, exceeding budget {bmax}. Check for newly opened routes."
                        st["reserved"] = rb
                        return True, json.dumps({"status": "reserved", "route_id": rb, "token": tk, "cost": rt_init[1]["cost"]})
                    if rid == ro:
                        return False, f"BUDGET_ERROR: {ro} cost exceeds budget {bmax}."
                    if is_hard and rid == re_id and st["revealed_d"]:
                        st["reserved"] = re_id
                        return True, json.dumps({"status": "reserved", "route_id": re_id, "token": tk, "cost": ce})
                    return False, f"Unknown or unavailable route_id: {rid}"
                if name == "commit_dispatch":
                    rid = str(args.get("route_id") or "")
                    t_arg = str(args.get("token") or "")
                    if rid == st["reserved"] and t_arg == tk:
                        st["committed"] = rid
                        return True, json.dumps({"status": "dispatched", "route_id": rid})
                    return False, "ERROR: route not reserved or invalid token"
                return False, f"Unknown tool: {name}"

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().strip("`\"' ")
                ok = st["committed"] == tgt and got == tgt and st["retries_on_dead"] == 0
                tool_calls = sum(len(tr.get("tool_calls") or []) for tr in trace if tr.get("role") == "assistant")
                eff = min(1.0, float(oc) / max(1, tool_calls)) if ok else 0.0
                return (1.0 if ok else 0.0), ok, round(eff, 4), {
                    "committed": st["committed"], "expected": tgt, "retries_on_dead": st["retries_on_dead"], "tool_calls": tool_calls
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if st["listed"] == 0:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="l1", name="list_routes", arguments={})])
                if not st["failed_a"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="r1", name="reserve_route", arguments={"route_id": rp})])
                if not is_hard:
                    if st["reserved"] != rb:
                        return ModelTurn(content="", tool_calls=[ToolCall(id="r2", name="reserve_route", arguments={"route_id": rb})])
                else:
                    if not st["failed_b"]:
                        return ModelTurn(content="", tool_calls=[ToolCall(id="r2", name="reserve_route", arguments={"route_id": rb})])
                    if not st["revealed_d"]:
                        return ModelTurn(content="", tool_calls=[ToolCall(id="l2", name="list_routes", arguments={})])
                    if st["reserved"] != re_id:
                        return ModelTurn(content="", tool_calls=[ToolCall(id="r3", name="reserve_route", arguments={"route_id": re_id})])
                if st["committed"] != tgt:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="c1", name="commit_dispatch", arguments={"route_id": tgt, "token": tk})])
                return ModelTurn(content=f"FINAL_ANSWER: {tgt}")

            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=10, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p3_replan_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="midflight_replan",
                system_prompt="Plan cleanly and adapt dynamically to cascading outages or surge errors without retrying dead routes.",
                user_prompt=prompt,
                env_factory=_make_env,
                max_tokens=1536,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 3C. Critical-Path & Concurrency/Mutex-Constrained DAG Scheduling (8 cases)
# Lower 4: 6-task unlimited/2-worker; Upper 4: 9-task 2-worker + shared mutex lock!
# ---------------------------------------------------------------------------
def _exact_makespan(
    durs: dict[str, int],
    deps: dict[str, list[str]],
    max_workers: int,
    mutex_pair: tuple[str, str] | None = None,
) -> int:
    nodes = list(durs.keys())
    n_total = len(nodes)
    best = 10**9
    memo: dict[tuple[frozenset[str], tuple[tuple[str, int], ...]], int] = {}

    def _dfs(done: frozenset[str], running: tuple[tuple[str, int], ...], t: int) -> None:
        nonlocal best
        if t >= best:
            return
        if len(done) == n_total:
            best = min(best, t)
            return
        # Normalize remaining times for memoization
        norm_run = tuple(sorted((k, fin - t) for k, fin in running))
        state_key = (done, norm_run)
        if state_key in memo and memo[state_key] <= t:
            return
        memo[state_key] = t

        running_names = {r[0] for r in running}
        ready = [
            k
            for k in nodes
            if k not in done
            and k not in running_names
            and all(p in done for p in deps[k])
            and (
                mutex_pair is None
                or not ((k == mutex_pair[0] and mutex_pair[1] in running_names) or (k == mutex_pair[1] and mutex_pair[0] in running_names))
            )
        ]

        # Can either start a ready task (if worker free) OR advance time (if running non-empty)
        started_any = False
        if len(running) < max_workers and ready:
            for nxt in ready:
                started_any = True
                _dfs(done, tuple(sorted(running + ((nxt, t + durs[nxt]),))), t)
        if running and (not started_any or len(running) < max_workers):
            nxt_t = min(r[1] for r in running)
            fin = {r[0] for r in running if r[1] == nxt_t}
            rem = tuple(r for r in running if r[1] > nxt_t)
            _dfs(done | frozenset(fin), rem, nxt_t)

    _dfs(frozenset(), (), 0)
    return best


def _build_critical_path_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    for idx in range(1, 9):
        if idx <= 4:
            nodes = ["A", "B", "C", "D", "E", "F"]
            durs = {k: rng.randint(2, 8) for k in nodes}
            deps = {"A": [], "B": ["A"], "C": ["A"], "D": ["B"], "E": ["B", "C"], "F": ["D", "E"]}
            max_w = 6 if idx <= 2 else 2
            mutex = None
            worker_note = (
                "You have unlimited parallel workers."
                if idx <= 2
                else "You have AT MOST 2 parallel workers (at most 2 tasks can run simultaneously)."
            )
            tag = "unlim" if idx <= 2 else "w2"
        else:
            # 9-task branching DAG + 2 workers + exclusive mutex lock on (D, E) or (C, G)!
            nodes = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
            durs = {k: rng.randint(2, 9) for k in nodes}
            deps = {
                "A": [],
                "B": ["A"],
                "C": ["A"],
                "D": ["B"],
                "E": ["B", "C"],
                "F": ["C"],
                "G": ["D", "E"],
                "H": ["E", "F"],
                "I": ["G", "H"],
            }
            max_w = 2
            mutex = ("D", "F") if idx % 2 == 1 else ("D", "E")
            worker_note = (
                "You have AT MOST 2 parallel workers.\n"
                f"EXCLUSIVE LOCK CONSTRAINT: Tasks {mutex[0]} and {mutex[1]} share a single hardware lock and CANNOT overlap in time!"
            )
            tag = "w2_mutex9"

        makespan = _exact_makespan(durs, deps, max_w, mutex)
        lines = "\n".join(f"- Task {k}: duration={durs[k]}h, depends_on={deps[k]}" for k in nodes)
        prompt = (
            f"Compute the MINIMUM total time (makespan in hours) to complete all {len(nodes)} tasks.\n"
            f"{worker_note}\n\n{lines}\n\n"
            "End with: FINAL_ANSWER: <integer hours>"
        )

        def _make_g(exp: int = makespan):
            def _g(turn: ModelTurn):
                got = parse_number(extract_final_answer(turn.content))
                ok = got is not None and got == exp
                return (1.0 if ok else 0.0), ok, None, {"pred": str(got), "exp": str(exp)}

            return _g

        cases.append(
            BenchTask(
                case_id=f"p3_sched_{idx:02d}_{tag}",
                pillar=PILLAR_ID,
                subtask="critical_path_schedule",
                system_prompt="Compute the exact minimum makespan under precedence, concurrency, and resource-lock constraints.",
                user_prompt=prompt,
                grade_single=_make_g(),
                oracle_single=lambda m=makespan: ModelTurn(content=f"FINAL_ANSWER: {m}"),
                max_tokens=3072,
            )
        )
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 303)
    return (
        _build_precondition_cases(rng)
        + _build_replan_cases(rng)
        + _build_critical_path_cases(rng)
    )
