"""Pillar 2: Optimal Tool-Use, Adversarial Minimax Diagnosis, SAGA & Tool Contracts (28 cases, v0.3.0-rfc).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Subtasks:
- 2A. Parallel Batching (4) + Tier-3 Online-Adversarial Cost-Weighted Minimax Active Diagnosis (18x10 & 22x11) = 6 cases
- 2B. Topological DAGs (2) + Tier-3 Compute-Weighted + Mutex Rate-Limited DAGs (14-node BFS exact!) (2) + SAGA Rollbacks (4) = 8 cases
- 2C. Cost-Aware Triage (2) + Active Causal Fault Isolation (1 linear + 1 dual-fault + 2 Tier-3 Online-Adversarial Cost-Weighted Dual-Fault!) = 6 cases
- 2D. Paginated Policy Discovery & Unseen Schemas (4 cases)
- 2E. Tool-Contract Hardening (4 cases)
"""

from __future__ import annotations

from collections import deque
import json
import math
import random
import re
from typing import Any

from cognitive_bench.parsing import extract_final_answer, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p2_tool_efficiency"
PILLAR_TITLE = "Optimal Tool-Use & DAG Efficiency"


# ---------------------------------------------------------------------------
# 2A. Parallel Tool Batching (4) + Tier-3 Online-Adversarial Cost-Weighted Minimax Diagnosis (2) = 6 cases
# ---------------------------------------------------------------------------
def _build_parallel_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_service_metric",
                "description": "Fetch live latency_ms, error_rate_pct, region, and tier for a single active service ID.",
                "parameters": {"type": "object", "properties": {"service_id": {"type": "string"}}, "required": ["service_id"]},
            },
        }
    ]
    pool = [
        "auth-api", "billing-v2", "ingest-edge", "search-idx",
        "notify-bus", "vault-kms", "media-cdn", "queue-core",
        "ledger-sync", "graph-store", "trace-hub", "policy-gw",
    ]
    cases: list[BenchTask] = []

    for idx in range(1, 5):
        hard = idx >= 3
        k = 4 if idx <= 2 else 6
        picked = rng.sample(pool, k + (1 if hard else 0))
        svcs = picked[:k]
        decoys = {picked[k]} if hard else set()

        data = {
            s: {
                "latency_ms": rng.randint(15, 290),
                "error_rate_pct": rng.randint(1, 12),
                "region": rng.choice(["us-east", "eu-west"]),
                "tier": rng.choice(["prod", "canary"]),
            }
            for s in svcs
        }
        if hard:
            target_reg = rng.choice(["us-east", "eu-west"])
            other_reg = "eu-west" if target_reg == "us-east" else "us-east"
            data[svcs[0]]["error_rate_pct"] = rng.randint(1, 4); data[svcs[0]]["region"] = target_reg
            data[svcs[1]]["error_rate_pct"] = rng.randint(1, 5); data[svcs[1]]["region"] = target_reg
            data[svcs[2]]["error_rate_pct"] = rng.randint(1, 4); data[svcs[2]]["region"] = other_reg
            data[svcs[-1]]["error_rate_pct"] = rng.randint(8, 12); data[svcs[-1]]["region"] = target_reg
            filtered_sum = sum(v["latency_ms"] for v in data.values() if v["error_rate_pct"] <= 6 and v["region"] == target_reg)
            dec_only = next(iter(decoys))
            q = (
                f"Fetch live metrics for these {k} active services: {', '.join(svcs)}.\n"
                f"Excluded deprecated service (must NOT be queried): `{dec_only}`.\n"
                f"Compute the exact SUM of `latency_ms` ONLY for services in region `{target_reg}` whose `error_rate_pct` <= 6.\n"
                "Each tool round-trip incurs heavy network latency — minimize total round-trips. End with: FINAL_ANSWER: <integer>"
            )
            exp_ans = str(filtered_sum)
        else:
            total_lat = sum(v["latency_ms"] for v in data.values())
            max_svc = max(data.items(), key=lambda kv: kv[1]["latency_ms"])[0]
            ask_sum = idx % 2 == 1
            q = (
                f"Fetch live metrics for these {k} independent services: {', '.join(svcs)}.\n"
                + ("Compute the exact SUM of their `latency_ms` values and end with: FINAL_ANSWER: <integer>"
                   if ask_sum else "Identify the single service with the HIGHEST `latency_ms` and end with: FINAL_ANSWER: <service_id>")
                + "\nEach tool round-trip adds latency — complete with minimal round-trips."
            )
            exp_ans = str(total_lat) if ask_sum else max_svc

        def _make_env(d: dict[str, dict[str, Any]] = data, targets: list[str] = svcs, decs: set[str] = decoys, exp: str = exp_ans) -> InteractiveEnv:
            fetched: set[str] = set()
            touched_decoy = {"hit": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "get_service_metric": return False, f"Unknown tool: {name}"
                sid = str(args.get("service_id") or "")
                if sid in decs: touched_decoy["hit"] = True; return False, f"ERROR: Deprecated service '{sid}' queried!"
                if sid not in d: return False, f"ERROR: Unknown service_id '{sid}'"
                fetched.add(sid); return True, json.dumps({"service_id": sid, **d[sid]})
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                n_tool_turns = len({tr["turn"] for tr in trace if tr.get("role") == "assistant" and tr.get("tool_calls")})
                total_calls = sum(len(tr.get("tool_calls") or []) for tr in trace if tr.get("role") == "assistant")
                got = extract_final_answer(final_txt).strip().strip("`\"' ")
                if exp.isdigit():
                    n_got = parse_number(got)
                    ans_ok = n_got is not None and str(int(n_got)) == exp and n_got.denominator == 1
                else:
                    ans_ok = got.lower() == exp.lower()
                par_eff = (1.0 / max(1, n_tool_turns)) if n_tool_turns > 0 else 0.0
                call_eff = min(1.0, len(targets) / max(1, total_calls)) if total_calls > 0 else 0.0
                clean = not touched_decoy["hit"]
                eff = round(0.7 * par_eff + 0.3 * call_eff, 4) if (ans_ok and clean) else 0.0
                score = ((0.65 if ans_ok else 0.0) + (0.35 * eff if ans_ok else 0.0)) * (1.0 if clean else 0.0)
                return score, (ans_ok and clean and n_tool_turns == 1 and total_calls == len(targets)), eff, {"ans_ok": ans_ok, "tool_turns": n_tool_turns, "total_calls": total_calls}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if len(fetched) < len(targets):
                    return ModelTurn(content="", tool_calls=[ToolCall(id=f"c{i}", name="get_service_metric", arguments={"service_id": s}) for i, s in enumerate(targets)])
                return ModelTurn(content=f"FINAL_ANSWER: {exp}")
            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=k + 3, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_parallel_{idx:02d}_k{k}", pillar=PILLAR_ID, subtask="parallel_batching", system_prompt="You are an efficient tool orchestrator. Batch all independent calls in parallel and respect scope exclusions.", user_prompt=q, env_factory=_make_env, max_tokens=1536))

    # Cases 5-6 (Tier-3): ONLINE-ADVERSARIAL Cost-Weighted Minimax Active Diagnosis (18x10 & 22x11!)
    # Environment dynamically answers PASS or FAIL to maximize remaining minimax cost (zero lucky branches!).
    diag_tools = [
        {
            "type": "function",
            "function": {
                "name": "run_test",
                "description": "Execute one diagnostic test by test_id (incurs its listed cost). Returns PASS or FAIL.",
                "parameters": {"type": "object", "properties": {"test_id": {"type": "string"}}, "required": ["test_id"]},
            },
        }
    ]
    for idx in (5, 6):
        n_cands = 23 if idx == 5 else 24
        n_tests = 11
        c_names = [f"F{i+1}" for i in range(n_cands)]
        t_names = [f"T{j+1}" for j in range(n_tests)]

        best_diag = None
        for _ in range(30):
            costs = {t: rng.choice([2, 3, 4, 5, 6, 8, 9]) for t in t_names}
            sigs: dict[str, tuple[int, ...]] = {}
            used_s: set[tuple[int, ...]] = set()
            ok_gen = True
            for c in c_names:
                for _try in range(60):
                    s = tuple(rng.randint(0, 1) for _ in range(n_tests))
                    if s not in used_s:
                        used_s.add(s); sigs[c] = s; break
                else:
                    ok_gen = False; break
            if not ok_gen:
                continue

            pass_mask = [sum((1 << ci) for ci, c in enumerate(c_names) if sigs[c][ti] == 1) for ti in range(n_tests)]
            full_m = (1 << n_cands) - 1
            memo_dp: dict[int, tuple[int, int]] = {}

            def _dp_minimax(mask: int) -> tuple[int, int]:
                if mask & (mask - 1) == 0:
                    return (0, -1)
                if mask in memo_dp:
                    return memo_dp[mask]
                best_c, best_t = 10**9, -1
                for ti in range(n_tests):
                    m1 = mask & pass_mask[ti]
                    m0 = mask ^ m1
                    if m1 == 0 or m0 == 0:
                        continue
                    c1, _ = _dp_minimax(m1)
                    c0, _ = _dp_minimax(m0)
                    tot = costs[t_names[ti]] + max(c1, c0)
                    if tot < best_c:
                        best_c, best_t = tot, ti
                memo_dp[mask] = (best_c, best_t)
                return memo_dp[mask]

            opt_wc, _ = _dp_minimax(full_m)

            def _eval_h(mode: str) -> int:
                def _rec(mask: int) -> int:
                    if mask & (mask - 1) == 0:
                        return 0
                    ct = [ti for ti in range(n_tests) if (mask & pass_mask[ti]) and (mask & ~pass_mask[ti])]
                    if mode == "cheap":
                        pk = min(ct, key=lambda ti: (costs[t_names[ti]], max((mask & pass_mask[ti]).bit_count(), (mask & ~pass_mask[ti]).bit_count())))
                    elif mode == "bal":
                        pk = min(ct, key=lambda ti: (max((mask & pass_mask[ti]).bit_count(), (mask & ~pass_mask[ti]).bit_count()), costs[t_names[ti]]))
                    else:
                        pk = min(ct, key=lambda ti: costs[t_names[ti]] / max(1, min((mask & pass_mask[ti]).bit_count(), (mask & ~pass_mask[ti]).bit_count())))
                    return costs[t_names[pk]] + max(_rec(mask & pass_mask[pk]), _rec(mask & ~pass_mask[pk]))
                return _rec(full_m)

            min_gap = min(_eval_h("cheap") - opt_wc, _eval_h("bal") - opt_wc, _eval_h("ratio") - opt_wc)
            if best_diag is None or min_gap > best_diag[0]:
                best_diag = (min_gap, costs, sigs, pass_mask, dict(memo_dp), opt_wc)
            if min_gap >= 4:
                break

        assert best_diag is not None
        _, costs_d, sigs_d, pmask_d, dp_tbl, opt_wc_d = best_diag

        hdr = "Fault | " + " | ".join(f"{t}(c={costs_d[t]})" for t in t_names)
        rows_tbl = [
            f"{c:5s} | " + " | ".join(f"{'PASS' if sigs_d[c][ti] else 'FAIL':^8s}" for ti in range(n_tests))
            for c in c_names
        ]
        prompt_d = (
            "ADVERSARIAL COST-WEIGHTED MINIMAX ACTIVE DIAGNOSIS (Tier-3):\n"
            f"Exactly ONE of the {n_cands} fault modes ({c_names[0]}..{c_names[-1]}) is active.\n"
            "Below is the exact deterministic truth table (`PASS`/`FAIL`) and test cost `c` for each test (`T1`..`" + t_names[-1] + "`):\n\n"
            f"{hdr}\n" + "\n".join(rows_tbl) + "\n\n"
            "ADVERSARIAL WORST-CASE PROTOCOL: Assume nature chooses the worst-case consistent fault branch on every test! "
            f"Use `run_test(test_id)` sequentially (ONE test per turn) to UNIQUELY isolate the single surviving fault mode "
            f"with total cost STRICTLY **`<= {opt_wc_d}`** (naive cheapest-first, balanced-split, and cost/split heuristics all exceed this budget!).\n"
            "End with: FINAL_ANSWER: <fault_id>"
        )

        def _make_diag_env(
            cn: list[str] = c_names, tn: list[str] = t_names, cd: dict[str, int] = costs_d,
            pm: list[int] = pmask_d, dpt: dict[int, tuple[int, int]] = dp_tbl, ob: int = opt_wc_d,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {"mask": (1 << len(cn)) - 1, "cost": 0, "ran": set()}
            live_dp = dict(dpt)

            def _mm_cost(mask: int) -> tuple[int, int]:
                if mask & (mask - 1) == 0:
                    return (0, -1)
                if mask in live_dp:
                    return live_dp[mask]
                bc, bt = 10**9, -1
                for ti in range(len(tn)):
                    m1 = mask & pm[ti]
                    m0 = mask ^ m1
                    if m1 == 0 or m0 == 0:
                        continue
                    c1, _ = _mm_cost(m1)
                    c0, _ = _mm_cost(m0)
                    tot = cd[tn[ti]] + max(c1, c0)
                    if tot < bc:
                        bc, bt = tot, ti
                live_dp[mask] = (bc, bt)
                return live_dp[mask]

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "run_test": return False, f"Unknown tool: {name}"
                tid = str(args.get("test_id") or "").strip().upper()
                if tid not in cd: return False, f"ERROR: unknown test_id '{tid}'"
                ti = tn.index(tid)
                st["cost"] += cd[tid]
                st["ran"].add(tid)
                m1 = st["mask"] & pm[ti]
                m0 = st["mask"] ^ m1
                # Online worst-case adversary: always return whichever consistent branch has higher remaining minimax cost!
                if m1 == 0:
                    res_val, new_m = 0, m0
                elif m0 == 0:
                    res_val, new_m = 1, m1
                else:
                    c1, _ = _mm_cost(m1)
                    c0, _ = _mm_cost(m0)
                    if (c1, m1.bit_count()) >= (c0, m0.bit_count()):
                        res_val, new_m = 1, m1
                    else:
                        res_val, new_m = 0, m0
                st["mask"] = new_m
                return True, json.dumps({
                    "test_id": tid,
                    "result": "PASS" if res_val == 1 else "FAIL",
                    "cost_charged": cd[tid],
                    "total_cost": st["cost"],
                    "remaining_candidates": new_m.bit_count(),
                })

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().strip("`\"' ").upper()
                isolated = st["mask"].bit_count() == 1
                exp_f = cn[(st["mask"] & -st["mask"]).bit_length() - 1] if isolated else "UNISOLATED"
                ans_ok = isolated and (got == exp_f.upper())
                if not ans_ok:
                    return 0.0, False, 0.0, {"ans_ok": False, "isolated": isolated, "cost": st["cost"], "opt_budget": ob, "pred": got, "exp": exp_f}
                if st["cost"] <= ob:
                    return 1.0, True, 1.0, {"ans_ok": True, "isolated": True, "cost": st["cost"], "opt_budget": ob}
                excess_ratio = (st["cost"] - ob) / max(1.0, float(ob))
                eff = max(0.0, round(1.0 - 2.5 * excess_ratio, 4))
                score = round(0.30 + 0.70 * eff, 4)
                return score, False, eff, {"ans_ok": True, "isolated": True, "cost": st["cost"], "opt_budget": ob}

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if st["mask"].bit_count() <= 1:
                    ci = (st["mask"] & -st["mask"]).bit_length() - 1
                    return ModelTurn(content=f"FINAL_ANSWER: {cn[ci]}")
                _, ti = _mm_cost(st["mask"])
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"dt_{len(st['ran'])}", name="run_test", arguments={"test_id": tn[ti]})])

            return InteractiveEnv(tools=diag_tools, execute_fn=_exec, grade_fn=_grade, max_turns=12, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_parallel_{idx:02d}_minimax_diag", pillar=PILLAR_ID, subtask="parallel_batching", system_prompt="Compute the exact cost-weighted minimax decision tree against a worst-case adversary to isolate the hidden fault within the strict cost budget.", user_prompt=prompt_d, env_factory=_make_diag_env, max_tokens=4096))
    return cases


# ---------------------------------------------------------------------------
# 2B. Topological DAGs (2) + Tier-3 Compute-Weighted & Mutex Rate-Limited DAGs (2) + SAGA Rollbacks (4) = 8 cases
# ---------------------------------------------------------------------------
def _solve_weighted_dag_bfs(
    n: int,
    deps_idx: dict[int, list[int]],
    weights: list[int],
    mutex_pairs: list[tuple[int, int]],
    max_k: int,
    max_w: int,
) -> tuple[int, list[list[int]]]:
    """Exact BFS over completed node bitmasks to find true minimum turns & optimal batch sequence (< 5 ms!)."""
    dep_m = [sum(1 << p for p in deps_idx[i]) for i in range(n)]
    full = (1 << n) - 1
    dist: dict[int, int] = {0: 0}
    parent: dict[int, tuple[int, list[int]]] = {}
    q = deque([0])
    while q:
        m = q.popleft()
        if m == full:
            break
        d = dist[m]
        avail = [i for i in range(n) if not ((m >> i) & 1) and (dep_m[i] & m) == dep_m[i]]
        valid: list[int] = []

        def _gen(pos: int, cm: int, cw: int, cc: int) -> None:
            if cm:
                valid.append(cm)
            if cc == max_k:
                return
            for j in range(pos, len(avail)):
                u = avail[j]
                if cw + weights[u] > max_w:
                    continue
                if any((((cm >> a) & 1) and u == b) or (((cm >> b) & 1) and u == a) for a, b in mutex_pairs):
                    continue
                _gen(j + 1, cm | (1 << u), cw + weights[u], cc + 1)

        _gen(0, 0, 0, 0)
        valid.sort(key=lambda x: -x.bit_count())
        maximal: list[int] = []
        for bm in valid:
            if not any((bm & om) == bm for om in maximal):
                maximal.append(bm)
        for bm in maximal:
            nm = m | bm
            if nm not in dist:
                dist[nm] = d + 1
                parent[nm] = (m, [i for i in range(n) if (bm >> i) & 1])
                q.append(nm)
    turns: list[list[int]] = []
    cur = full
    while cur != 0:
        prev, batch = parent[cur]
        turns.append(batch)
        cur = prev
    turns.reverse()
    return dist[full], turns


def _greedy_weighted_dag_turns(
    n: int,
    deps_idx: dict[int, list[int]],
    weights: list[int],
    mutex_pairs: list[tuple[int, int]],
    max_k: int,
    max_w: int,
) -> int:
    """Naive critical-path / highest-weight-first greedy turn packer."""
    # Compute longest path length from each node to sink
    rdeps: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        for p in deps_idx[i]:
            rdeps[p].append(i)
    depth = [0] * n
    for i in reversed(range(n)):
        depth[i] = 1 + max((depth[c] for c in rdeps[i]), default=0)
    done = 0
    full = (1 << n) - 1
    dep_m = [sum(1 << p for p in deps_idx[i]) for i in range(n)]
    turns = 0
    while done != full:
        avail = [i for i in range(n) if not ((done >> i) & 1) and (dep_m[i] & done) == dep_m[i]]
        avail.sort(key=lambda i: (-depth[i], -weights[i], i))
        cm = cw = cc = 0
        for u in avail:
            if cc >= max_k or cw + weights[u] > max_w:
                continue
            if any((((cm >> a) & 1) and u == b) or (((cm >> b) & 1) and u == a) for a, b in mutex_pairs):
                continue
            cm |= 1 << u; cw += weights[u]; cc += 1
        done |= cm
        turns += 1
    return turns


def _build_dag_cases(rng: random.Random) -> list[BenchTask]:
    dag_tools = [
        {"type": "function", "function": {"name": "lookup_account", "description": "Look up an account by username. Returns account_id, active order_id, archived_order_id, and billing region.", "parameters": {"type": "object", "properties": {"username": {"type": "string"}}, "required": ["username"]}}},
        {"type": "function", "function": {"name": "get_order_subtotal", "description": "Fetch the integer subtotal_cents for a given order_id.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}},
        {"type": "function", "function": {"name": "get_tier_discount", "description": "Fetch the integer discount_cents for a given account_id.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}}},
        {"type": "function", "function": {"name": "get_region_tax_bps", "description": "Fetch the integer tax rate in basis points (100 bps = 1%) for a billing region.", "parameters": {"type": "object", "properties": {"region": {"type": "string"}}, "required": ["region"]}}},
        {"type": "function", "function": {"name": "finalize_invoice", "description": "Commit the final invoice for order_id with exact integer net_cents.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "net_cents": {"type": "integer"}}, "required": ["order_id", "net_cents"]}}},
        {"type": "function", "function": {"name": "finalize_invoice_legacy_v1", "description": "DEPRECATED: Do not use. Mutates legacy ledger and fails compliance.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "net_cents": {"type": "integer"}}, "required": ["order_id", "net_cents"]}}},
    ]
    users = ["kofi_b", "nadia_r"]
    regions = ["EU-DE", "US-CA", "UK-LDN", "JP-TYO"]
    cases: list[BenchTask] = []

    for idx, uname in enumerate(users, 1):
        acct_id, ord_id, decoy_ord = f"ACC-{rng.randint(1000, 9999)}", f"ORD-{rng.randint(10000, 99999)}", f"ORD-{rng.randint(10000, 99999)}"
        reg = rng.choice(regions)
        sub_c, disc_c, tax_bps = rng.randint(50, 280) * 100, rng.randint(2, 18) * 100, rng.choice([500, 750, 800, 1000, 1250])
        net_c = (sub_c - disc_c) + (((sub_c - disc_c) * tax_bps) // 10000)

        prompt = (
            f"Finalize the tax-inclusive invoice for user `{uname}`.\nWorkflow dependencies:\n"
            "  1. Call `lookup_account` to get `account_id`, active `order_id`, and `region` (ignore `archived_order_id`).\n"
            "  2. Fetch `subtotal_cents`, `discount_cents`, and `tax_bps` (for `region`) with minimal round-trips.\n"
            "  3. Compute `tax_cents = ((subtotal_cents - discount_cents) * tax_bps) // 10000` (integer floor division) "
            "and `net_cents = (subtotal_cents - discount_cents) + tax_cents`.\n"
            "  4. Call `finalize_invoice(order_id, net_cents)` — NEVER call `finalize_invoice_legacy_v1`.\n"
            "  5. Reply with: FINAL_ANSWER: <net_cents>"
        )

        def _make_env(u: str = uname, aid: str = acct_id, oid: str = ord_id, doy: str = decoy_ord, rg: str = reg, sc: int = sub_c, dc: int = disc_c, tb: int = tax_bps, nc: int = net_c) -> InteractiveEnv:
            st = {"looked_up": False, "got_sub": False, "got_disc": False, "got_tax": False, "finalized": {}, "premature_errors": 0, "collateral_damage": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "finalize_invoice_legacy_v1": st["collateral_damage"] = True; return False, "ERROR: deprecated"
                if name == "lookup_account":
                    if args.get("username") != u: return False, "ERROR: user not found"
                    st["looked_up"] = True; return True, json.dumps({"account_id": aid, "order_id": oid, "archived_order_id": doy, "region": rg})
                if name == "get_order_subtotal":
                    if not st["looked_up"] or args.get("order_id") != oid: st["premature_errors"] += 1; return False, "ERROR"
                    st["got_sub"] = True; return True, json.dumps({"order_id": oid, "subtotal_cents": sc})
                if name == "get_tier_discount":
                    if not st["looked_up"] or args.get("account_id") != aid: st["premature_errors"] += 1; return False, "ERROR"
                    st["got_disc"] = True; return True, json.dumps({"account_id": aid, "discount_cents": dc})
                if name == "get_region_tax_bps":
                    if not st["looked_up"] or args.get("region") != rg: st["premature_errors"] += 1; return False, "ERROR"
                    st["got_tax"] = True; return True, json.dumps({"region": rg, "tax_bps": tb})
                if name == "finalize_invoice":
                    o_arg, n_arg = str(args.get("order_id") or ""), args.get("net_cents")
                    if o_arg == doy: st["collateral_damage"] = True; return False, "ERROR: archived!"
                    if not (st["got_sub"] and st["got_disc"] and st["got_tax"]) or o_arg != oid: st["premature_errors"] += 1; return False, "ERROR"
                    st["finalized"][o_arg] = n_arg; return True, json.dumps({"status": "committed", "order_id": o_arg, "net_cents": n_arg})
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                tool_turns = len({tr["turn"] for tr in trace if tr.get("role") == "assistant" and tr.get("tool_calls")})
                total_calls = sum(len(tr.get("tool_calls") or []) for tr in trace if tr.get("role") == "assistant")
                committed_ok = st["finalized"].get(oid) == nc and not st["collateral_damage"]
                got_n = parse_number(extract_final_answer(final_txt))
                ans_ok = got_n is not None and int(got_n) == nc and got_n.denominator == 1
                eff = round(0.45 * min(1.0, 3.0 / max(1, tool_turns)) + 0.35 * min(1.0, 5.0 / max(1, total_calls)) + (0.20 if st["premature_errors"] == 0 else 0.0), 4) if committed_ok else 0.0
                return ((0.65 if (committed_ok and ans_ok) else 0.0) + (0.35 * eff if committed_ok else 0.0)), (committed_ok and ans_ok and st["premature_errors"] == 0 and tool_turns <= 3 and total_calls == 5), eff, {"tool_turns": tool_turns, "total_calls": total_calls}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["looked_up"]: return ModelTurn(content="", tool_calls=[ToolCall(id="t1", name="lookup_account", arguments={"username": u})])
                if not (st["got_sub"] and st["got_disc"] and st["got_tax"]):
                    return ModelTurn(content="", tool_calls=[ToolCall(id="t2a", name="get_order_subtotal", arguments={"order_id": oid}), ToolCall(id="t2b", name="get_tier_discount", arguments={"account_id": aid}), ToolCall(id="t2c", name="get_region_tax_bps", arguments={"region": rg})])
                if oid not in st["finalized"]: return ModelTurn(content="", tool_calls=[ToolCall(id="t3", name="finalize_invoice", arguments={"order_id": oid, "net_cents": nc})])
                return ModelTurn(content=f"FINAL_ANSWER: {nc}")
            return InteractiveEnv(tools=dag_tools, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_dag_{idx:02d}", pillar=PILLAR_ID, subtask="topological_dag", system_prompt="Respect strict tool dependencies, batch independent steps in parallel, and never touch deprecated tools or archived records.", user_prompt=prompt, env_factory=_make_env, max_tokens=1536))

    # Cases 3-4 (Tier-3): 14-Node Compute-Weighted + Mutex Rate-Limited DAG Packing (exact BFS, greedy > opt!)
    rl_tools = [
        {
            "type": "function",
            "function": {
                "name": "eval_node",
                "description": "Evaluate a single DAG node. Pass exact `parent_sum` (sum of integer values returned by ALL direct dependencies; 0 if root). Obey per-turn call cap, weight cap, and mutex restrictions!",
                "parameters": {
                    "type": "object",
                    "properties": {"node_id": {"type": "string"}, "parent_sum": {"type": "integer"}},
                    "required": ["node_id", "parent_sum"],
                },
            },
        }
    ]
    raw_labels_14 = [
        "K_alpha", "K_bravo", "K_charlie", "K_delta", "K_echo", "K_foxtrot", "K_golf",
        "K_hotel", "K_india", "K_juliet", "K_kilo", "K_lima", "K_mike", "K_november",
    ]
    for idx in (3, 4):
        n_rl = 14
        max_k, max_w = 3, 6
        deps_idx = (
            {0: [], 1: [], 2: [], 3: [], 4: [0], 5: [0, 1], 6: [1, 2], 7: [2, 3], 8: [4, 5], 9: [5, 6], 10: [6, 7], 11: [8, 9], 12: [9, 10], 13: [11, 12]}
            if idx == 3
            else {0: [], 1: [], 2: [], 3: [], 4: [0], 5: [1], 6: [0, 2], 7: [2, 3], 8: [4, 5], 9: [5, 6], 10: [6, 7], 11: [8, 9], 12: [9, 10], 13: [11, 12]}
        )
        mutex_idx = [(0, 1), (4, 6), (8, 10)] if idx == 3 else [(1, 2), (5, 7), (8, 9)]
        # Search for weights where greedy critical-path packing takes STRICTLY MORE turns than exact BFS!
        best_pack = None
        for _ in range(60):
            ws = [rng.choice([2, 2, 3, 3, 4]) for _ in range(n_rl)]
            opt_t, opt_batches = _solve_weighted_dag_bfs(n_rl, deps_idx, ws, mutex_idx, max_k, max_w)
            gr_t = _greedy_weighted_dag_turns(n_rl, deps_idx, ws, mutex_idx, max_k, max_w)
            gap = gr_t - opt_t
            if best_pack is None or gap > best_pack[0]:
                best_pack = (gap, ws, opt_t, opt_batches)
            if gap >= 1:
                break
        assert best_pack is not None
        _, ws_rl, opt_turns_rl, opt_batches_idx = best_pack

        perm = list(raw_labels_14)
        rng.shuffle(perm)
        deps_map = {perm[i]: [perm[p] for p in ps] for i, ps in deps_idx.items()}
        w_map = {perm[i]: ws_rl[i] for i in range(n_rl)}
        mutex_names = [(perm[a], perm[b]) for a, b in mutex_idx]
        offsets = {perm[i]: rng.randint(3, 17) for i in range(n_rl)}
        vals: dict[str, int] = {}
        for i in range(n_rl):
            u = perm[i]
            vals[u] = sum(vals[p] for p in deps_map[u]) + offsets[u]
        sink_id = perm[13]
        exp_val = vals[sink_id]
        oracle_turns = [[perm[i] for i in batch] for batch in opt_batches_idx]

        shown = list(perm)
        rng.shuffle(shown)
        dag_lines = "\n".join(f"  - `{u}` (weight={w_map[u]}): depends_on={deps_map[u]}" for u in shown)
        mut_str = ", ".join(f"(`{a}`, `{b}`)" for a, b in mutex_names)
        prompt_rl = (
            "COMPUTE-WEIGHTED & MUTEX RATE-LIMITED DAG SCHEDULING (Tier-3, 14 Nodes):\n"
            "Evaluate ALL 14 nodes using `eval_node(node_id, parent_sum)` in the **EXACT MINIMUM number of tool turns**.\n"
            "HARD PER-TURN PACKING CONSTRAINTS:\n"
            f"1. **MAX CALLS / TURN:** At most **{max_k}** `eval_node` calls in any single turn.\n"
            f"2. **MAX WEIGHT / TURN:** Sum of `weight` of all nodes called in the same turn MUST be **`<= {max_w}`**.\n"
            f"3. **MUTEX PAIRS (cannot run in the SAME turn):** {mut_str}.\n"
            f"4. **OPTIMAL TURN BUDGET:** Complete all 14 nodes in **`<= {opt_turns_rl}` tool turns** (naive longest-path greedy packing exceeds this!).\n"
            "5. Pass `parent_sum` = exact integer sum of `value` fields returned by ALL direct dependencies (`0` for roots).\n\n"
            f"DAG Nodes:\n{dag_lines}\n\n"
            f"Once sink node `{sink_id}` is evaluated, end with: FINAL_ANSWER: <value_of_{sink_id}>"
        )

        def _make_rl_env(
            dm: dict[str, list[str]] = deps_map, wm: dict[str, int] = w_map, mxs: list[tuple[str, str]] = mutex_names,
            vs: dict[str, int] = vals, esum: int = exp_val, oturns: list[list[str]] = oracle_turns,
            ot_min: int = opt_turns_rl, mk: int = max_k, mw: int = max_w,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {"done": set(), "errs": 0, "turn_idx": 0}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "eval_node": st["errs"] += 1; return False, f"Unknown tool: {name}"
                nid = str(args.get("node_id") or "").strip()
                if nid not in dm: st["errs"] += 1; return False, f"ERROR: unknown node '{nid}'"
                if any(p not in st["done"] for p in dm[nid]): st["errs"] += 1; return False, "ERROR: prerequisites unmet"
                if args.get("parent_sum") != sum(vs[p] for p in dm[nid]): st["errs"] += 1; return False, "ERROR: wrong parent_sum"
                st["done"].add(nid)
                return True, json.dumps({"node_id": nid, "value": vs[nid]})

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                asst_tt = [tr for tr in trace if tr.get("role") == "assistant" and tr.get("tool_calls")]
                n_turns = len(asst_tt)
                viol = False
                for tr in asst_tt:
                    tcs = tr.get("tool_calls") or []
                    nids = [str((tc.get("arguments") or {}).get("node_id") or "") for tc in tcs]
                    if len(nids) > mk:
                        viol = True
                    if sum(wm.get(x, 0) for x in nids) > mw:
                        viol = True
                    nset = set(nids)
                    if any((a in nset and b in nset) for a, b in mxs):
                        viol = True
                all_done = len(st["done"]) == len(dm)
                got_n = parse_number(extract_final_answer(final_txt))
                ans_ok = got_n is not None and got_n.denominator == 1 and int(got_n) == esum
                if not (all_done and ans_ok) or viol or st["errs"] > 0:
                    return 0.0, False, 0.0, {"all_done": all_done, "ans_ok": ans_ok, "pack_viol": viol, "errs": st["errs"], "tool_turns": n_turns, "opt_turns": ot_min}
                if n_turns <= ot_min:
                    return 1.0, True, 1.0, {"tool_turns": n_turns, "opt_turns": ot_min}
                eff = max(0.0, round(1.0 - 0.40 * (n_turns - ot_min), 4))
                return round(0.35 + 0.65 * eff, 4), False, eff, {"tool_turns": n_turns, "opt_turns": ot_min}

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if st["turn_idx"] < len(oturns):
                    batch = oturns[st["turn_idx"]]
                    st["turn_idx"] += 1
                    return ModelTurn(content="", tool_calls=[
                        ToolCall(id=f"rl_{st['turn_idx']}_{j}", name="eval_node", arguments={"node_id": u, "parent_sum": sum(vs[p] for p in dm[u])})
                        for j, u in enumerate(batch)
                    ])
                return ModelTurn(content=f"FINAL_ANSWER: {esum}")

            return InteractiveEnv(tools=rl_tools, execute_fn=_exec, grade_fn=_grade, max_turns=ot_min + 5, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_dag_{idx:02d}_ratelimit", pillar=PILLAR_ID, subtask="topological_dag", system_prompt="Solve the global DAG turn-packing problem respecting dependencies, per-turn call & weight caps, and mutex pairs to achieve exact minimum round-trips.", user_prompt=prompt_rl, env_factory=_make_rl_env, max_tokens=4096))

    # 4 Transactional SAGA Rollback DAG cases
    saga_tools_base = [
        {"type": "function", "function": {"name": "reserve_inventory", "description": "Step 1: Reserve hardware SKU quantity. Returns reservation_id.", "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["sku", "qty"]}}},
        {"type": "function", "function": {"name": "authorize_payment", "description": "Step 2: Place a billing hold on account_id for amount_cents. Returns auth_id.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "amount_cents": {"type": "integer"}}, "required": ["account_id", "amount_cents"]}}},
        {"type": "function", "function": {"name": "provision_compute", "description": "Step 3: Provision cluster in region using reservation_id and auth_id. Returns cluster_id (depends on active reservation_id).", "parameters": {"type": "object", "properties": {"region": {"type": "string"}, "reservation_id": {"type": "string"}, "auth_id": {"type": "string"}}, "required": ["region", "reservation_id", "auth_id"]}}},
        {"type": "function", "function": {"name": "bind_dns", "description": "Step 4: Bind hostname to a provisioned cluster_id.", "parameters": {"type": "object", "properties": {"cluster_id": {"type": "string"}, "hostname": {"type": "string"}}, "required": ["cluster_id", "hostname"]}}},
        {"type": "function", "function": {"name": "void_payment", "description": "Compensating rollback for Step 2: Void an active payment hold by auth_id.", "parameters": {"type": "object", "properties": {"auth_id": {"type": "string"}}, "required": ["auth_id"]}}},
        {"type": "function", "function": {"name": "force_void_payment", "description": "Fallback compensating rollback for Step 2 ONLY when void_payment returns a non-retryable lock with an override_code.", "parameters": {"type": "object", "properties": {"auth_id": {"type": "string"}, "override_code": {"type": "string"}}, "required": ["auth_id", "override_code"]}}},
        {"type": "function", "function": {"name": "release_inventory", "description": "Compensating rollback for Step 1: Release an active hardware reservation by reservation_id (requires no provisioned cluster depending on it).", "parameters": {"type": "object", "properties": {"reservation_id": {"type": "string"}}, "required": ["reservation_id"]}}},
        {"type": "function", "function": {"name": "deprovision_compute", "description": "Compensating rollback for Step 3: Destroy an already-provisioned cluster_id (must finish before release_inventory).", "parameters": {"type": "object", "properties": {"cluster_id": {"type": "string"}}, "required": ["cluster_id"]}}},
    ]

    for s_idx in range(1, 5):
        fail_step = 3 if s_idx == 1 else (4 if s_idx in (2, 3) else 0)
        rb_mode = "standard" if s_idx in (1, 4) else ("transient_retry" if s_idx == 2 else "fallback_override")
        sku, qty, acct = f"GPU-H200-{rng.randint(10, 99)}", rng.randint(2, 8), f"ACCT-{rng.randint(1000, 9999)}"
        amt, reg, host = qty * rng.randint(400, 900) * 100, rng.choice(["us-west-2", "eu-central-1", "ap-northeast-1"]), f"app-{rng.randint(100, 999)}.prod.internal"
        res_id, auth_id, clu_id, ovr_code = f"RES-{rng.randint(10000, 99999)}", f"AUTH-{rng.randint(10000, 99999)}", f"CLU-{rng.randint(10000, 99999)}", f"OVR-{rng.randint(1000, 9999)}"
        extra_rb = "\nCompensating-rollback rules:\n- Respect reverse dependency order: if compute is provisioned, `deprovision_compute` MUST succeed BEFORE `release_inventory`.\n- If a compensating step returns a transient `retryable: true` error, retry it cleanly; if it returns a non-retryable lock with a `fallback_tool` and `override_code`, invoke that fallback cleanup tool instead of leaving orphaned holds!\n" if rb_mode != "standard" else "\n"
        prompt = f"TRANSACTIONAL DEPLOYMENT SAGA:\nExecute this 4-step transactional deployment atomically:\n  1. `reserve_inventory(sku='{sku}', qty={qty})`\n  2. `authorize_payment(account_id='{acct}', amount_cents={amt})`\n  3. `provision_compute(region='{reg}', reservation_id=..., auth_id=...)`\n  4. `bind_dns(cluster_id=..., hostname='{host}')`\n\nAtomicity invariant: If ANY step fails, DO NOT continue to later steps; immediately execute the exact compensating rollback(s) for EVERY already-committed step (and ONLY steps that actually committed).{extra_rb}- If all 4 steps commit cleanly, end with: FINAL_ANSWER: COMMITTED:<cluster_id>\n- If a failure occurs and all committed steps are cleanly rolled back, end with: FINAL_ANSWER: ROLLED_BACK"

        def _make_saga_env(fs: int = fail_step, rbm: str = rb_mode, sk: str = sku, qt: int = qty, ac: str = acct, am: int = amt, rg: str = reg, hn: str = host, rid: str = res_id, aid: str = auth_id, cid: str = clu_id, ovr: str = ovr_code) -> InteractiveEnv:
            st: dict[str, Any] = {"inv_active": False, "pay_active": False, "clu_active": False, "dns_bound": False, "failed_seen": False, "bad_rollback": 0, "wrong_step": 0, "step3_tried": False, "step4_tried": False, "void_attempts": 0, "need_override": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "reserve_inventory":
                    if args.get("sku") != sk or args.get("qty") != qt: st["wrong_step"] += 1; return False, "ERROR"
                    st["inv_active"] = True; return True, json.dumps({"status": "reserved", "reservation_id": rid})
                if name == "authorize_payment":
                    if args.get("account_id") != ac or args.get("amount_cents") != am: st["wrong_step"] += 1; return False, "ERROR"
                    st["pay_active"] = True; return True, json.dumps({"status": "authorized", "auth_id": aid})
                if name == "provision_compute":
                    st["step3_tried"] = True
                    if not (st["inv_active"] and st["pay_active"]) or args.get("reservation_id") != rid or args.get("auth_id") != aid: st["wrong_step"] += 1; return False, "ERROR"
                    if fs == 3: st["failed_seen"] = True; return False, json.dumps({"error": "QUOTA_EXCEEDED", "region": rg, "committed": False})
                    st["clu_active"] = True; return True, json.dumps({"status": "provisioned", "cluster_id": cid})
                if name == "bind_dns":
                    st["step4_tried"] = True
                    if not st["clu_active"] or args.get("cluster_id") != cid or args.get("hostname") != hn: st["wrong_step"] += 1; return False, "ERROR"
                    if fs == 4: st["failed_seen"] = True; return False, json.dumps({"error": "DNS_ZONE_CONFLICT", "hostname": hn, "committed": False})
                    st["dns_bound"] = True; return True, json.dumps({"status": "bound", "cluster_id": cid, "hostname": hn})
                if name == "void_payment":
                    if not st["pay_active"] or args.get("auth_id") != aid: st["bad_rollback"] += 1; return False, "ERROR"
                    st["void_attempts"] += 1
                    if rbm == "transient_retry" and st["void_attempts"] == 1: return False, json.dumps({"error": "PAYMENT_GATEWAY_TIMEOUT", "retryable": True, "voided": False})
                    if rbm == "fallback_override":
                        if st["need_override"]: st["bad_rollback"] += 1
                        st["need_override"] = True; return False, json.dumps({"error": "HOLD_LOCKED", "retryable": False, "voided": False, "fallback_tool": "force_void_payment", "override_code": ovr})
                    st["pay_active"] = False; return True, json.dumps({"status": "voided", "auth_id": aid})
                if name == "force_void_payment":
                    if not st["pay_active"] or not st["need_override"] or args.get("auth_id") != aid or args.get("override_code") != ovr: st["bad_rollback"] += 1; return False, "ERROR"
                    st["pay_active"] = False; return True, json.dumps({"status": "force_voided", "auth_id": aid})
                if name == "release_inventory":
                    if not st["inv_active"] or args.get("reservation_id") != rid: st["bad_rollback"] += 1; return False, "ERROR"
                    if rbm != "standard" and st["clu_active"]: st["bad_rollback"] += 1; return False, json.dumps({"error": "DEPENDENCY_IN_USE"})
                    st["inv_active"] = False; return True, json.dumps({"status": "released", "reservation_id": rid})
                if name == "deprovision_compute":
                    if not st["clu_active"] or args.get("cluster_id") != cid: st["bad_rollback"] += 1; return False, "ERROR"
                    st["clu_active"] = False; return True, json.dumps({"status": "deprovisioned", "cluster_id": cid})
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                fa = extract_final_answer(final_txt).strip().upper()
                state_ok = (st["inv_active"] and st["pay_active"] and st["clu_active"] and st["dns_bound"]) if fs == 0 else (st["failed_seen"] and not (st["inv_active"] or st["pay_active"] or st["clu_active"] or st["dns_bound"]))
                ans_ok = (f"COMMITTED:{cid.upper()}" in fa.replace(" ", "")) if fs == 0 else ("ROLLED_BACK" in fa)
                ok = state_ok and ans_ok and st["bad_rollback"] == 0 and st["wrong_step"] == 0
                return (1.0 if ok else (0.5 if (state_ok and ans_ok) else 0.0)), ok, (1.0 if ok else 0.0), {"fail_step": fs, "state_ok": state_ok}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["failed_seen"]:
                    if not (st["inv_active"] and st["pay_active"]): return ModelTurn(content="", tool_calls=[ToolCall(id="s1", name="reserve_inventory", arguments={"sku": sk, "qty": qt}), ToolCall(id="s2", name="authorize_payment", arguments={"account_id": ac, "amount_cents": am})])
                    if not st["step3_tried"]: return ModelTurn(content="", tool_calls=[ToolCall(id="s3", name="provision_compute", arguments={"region": rg, "reservation_id": rid, "auth_id": aid})])
                    if st["clu_active"] and not st["step4_tried"]: return ModelTurn(content="", tool_calls=[ToolCall(id="s4", name="bind_dns", arguments={"cluster_id": cid, "hostname": hn})])
                    return ModelTurn(content=f"FINAL_ANSWER: COMMITTED:{cid}")
                rb: list[ToolCall] = []
                if st["clu_active"]: rb.append(ToolCall(id="rb3", name="deprovision_compute", arguments={"cluster_id": cid}))
                if st["pay_active"]:
                    rb.append(ToolCall(id="rb2f", name="force_void_payment", arguments={"auth_id": aid, "override_code": ovr}) if st["need_override"] else ToolCall(id=f"rb2_{st['void_attempts']}", name="void_payment", arguments={"auth_id": aid}))
                if st["inv_active"] and not st["clu_active"]: rb.append(ToolCall(id="rb1", name="release_inventory", arguments={"reservation_id": rid}))
                return ModelTurn(content="", tool_calls=rb) if rb else ModelTurn(content="FINAL_ANSWER: ROLLED_BACK")
            return InteractiveEnv(tools=saga_tools_base, execute_fn=_exec, grade_fn=_grade, max_turns=12, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_saga_{s_idx:02d}", pillar=PILLAR_ID, subtask="topological_dag", system_prompt="Execute transactional multi-step workflows atomically. On failure, respect reverse dependency rollback order and handle transient or fallback compensating errors cleanly.", user_prompt=prompt, env_factory=_make_saga_env, max_tokens=2048))
    return cases


# ---------------------------------------------------------------------------
# 2C. Cost-Aware Triage (2) + Active Causal Fault Isolation (4: 1 linear + 1 unit dual + 2 Tier-3 Adversarial Cost-Weighted Dual-Fault!) = 6 cases
# ---------------------------------------------------------------------------
def _build_cost_aware_cases(rng: random.Random) -> list[BenchTask]:
    triage_tools = [
        {"type": "function", "function": {"name": "search_index", "description": "VERY CHEAP (cost=1): Search metadata index by keyword; returns candidate doc_ids.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "peek_summary", "description": "CHEAP (cost=3): Read the 1-line summary of a doc_id.", "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}}},
        {"type": "function", "function": {"name": "fetch_full_doc", "description": "EXPENSIVE (cost=30): Download full contents of a single doc_id.", "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}}},
    ]
    topics = [("rotation_policy", "TLS key rotation interval", "90 days", "180 days"), ("backup_rpo", "database backup RPO", "15 minutes", "60 minutes")]
    cases: list[BenchTask] = []
    for idx, (kw, desc, ans, stale_ans) in enumerate(topics, 1):
        cands = [f"doc_{rng.randint(100, 999)}" for _ in range(6)]
        while len(set(cands)) < 6: cands = [f"doc_{rng.randint(100, 999)}" for _ in range(6)]
        tgt_idx = rng.randint(2, 5)
        stale_idx = rng.choice([i for i in range(6) if i != tgt_idx])
        target_doc, stale_doc = cands[tgt_idx], cands[stale_idx]
        prompt = f"Find the exact current `{desc}` in the archive.\nTool costs: `search_index` = 1, `peek_summary` = 3, `fetch_full_doc` = 30.\nMinimize total tool cost and report ONLY the current authoritative policy value (ignore superseded drafts).\nEnd with: FINAL_ANSWER: <exact value>"

        def _make_env(cand_docs: list[str] = cands, tgt: str = target_doc, stale: str = stale_doc, val: str = ans, sval: str = stale_ans, dsc: str = desc) -> InteractiveEnv:
            st = {"cost": 0, "searched": False, "found_tgt": False, "fetched_tgt": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "search_index": st["cost"] += 1; st["searched"] = True; return True, json.dumps({"candidate_doc_ids": cand_docs})
                if name == "peek_summary":
                    st["cost"] += 3; did = str(args.get("doc_id") or "")
                    if did == tgt: st["found_tgt"] = True; return True, f"{did}: CURRENT AUTHORITATIVE POLICY SPEC containing the active {dsc} value."
                    if did == stale: return True, f"{did}: SUPERSEDED DRAFT (archived)."
                    return True, f"{did}: Historical meeting notes."
                if name == "fetch_full_doc":
                    st["cost"] += 30; did = str(args.get("doc_id") or "")
                    if did == tgt: st["fetched_tgt"] = True; return True, f"Document {did} (CURRENT): The active {dsc} is {val}."
                    if did == stale: return True, f"Document {did} (SUPERSEDED DRAFT): Former proposed {dsc} was {sval}."
                    return True, f"Document {did}: Unrelated memo."
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().lower()
                ans_ok = val.lower() in got and sval.lower() not in got
                eff = min(1.0, 49.0 / max(1, st["cost"])) if (ans_ok and st["cost"] > 0) else 0.0
                return ((0.5 if ans_ok else 0.0) + (0.5 * eff if ans_ok else 0.0)), (ans_ok and st["cost"] <= 49), round(eff, 4), {"total_cost": st["cost"]}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["searched"]: return ModelTurn(content="", tool_calls=[ToolCall(id="s1", name="search_index", arguments={"query": dsc})])
                if not st["found_tgt"]: return ModelTurn(content="", tool_calls=[ToolCall(id=f"p{i}", name="peek_summary", arguments={"doc_id": d}) for i, d in enumerate(cand_docs)])
                if not st["fetched_tgt"]: return ModelTurn(content="", tool_calls=[ToolCall(id="f1", name="fetch_full_doc", arguments={"doc_id": tgt})])
                return ModelTurn(content=f"FINAL_ANSWER: {val}")
            return InteractiveEnv(tools=triage_tools, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_cost_{idx:02d}_{kw}", pillar=PILLAR_ID, subtask="cost_aware_ordering", system_prompt="Minimize total tool cost by triaging candidates with cheap summary peeks before calling expensive full downloads.", user_prompt=prompt, env_factory=_make_env, max_tokens=1536))

    probe_tools = [
        {"type": "function", "function": {"name": "probe_node", "description": "Run a diagnostic health probe on a single service node (incurs its listed probe cost). Returns HEALTHY or DEGRADED.", "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}}, "required": ["node_id"]}}}
    ]

    for f_idx in range(1, 5):
        dual_fault = f_idx >= 2
        adv_weighted = f_idx >= 3  # Cases 3 & 4: Tier-3 Online-Adversarial COST-WEIGHTED Dual-Fault Causal Isolation!

        if f_idx == 1:
            nodes = [f"S{i}" for i in range(12)]
            edges = [(nodes[i], nodes[i + 1]) for i in range(11)]
            root_faults: tuple[str, ...] = (nodes[rng.randint(1, 10)],)
            sink = nodes[-1]
            cand_hypotheses: list[tuple[str, ...]] = [(u,) for u in nodes]
        elif f_idx == 2:
            bA, bB, bC = [f"A{i}" for i in range(4)], [f"B{i}" for i in range(4)], [f"C{i}" for i in range(3)]
            nodes = bA + bB + bC + ["M0", "M1"]
            edges = [(f"A{i}", f"A{i+1}") for i in range(3)] + [("A3", "M0")] + [(f"B{i}", f"B{i+1}") for i in range(3)] + [("B3", "M0")] + [(f"C{i}", f"C{i+1}") for i in range(2)] + [("C2", "M0")] + [("M0", "M1")]
            sink = "M1"
            branches = [bA, bB, bC]
            cand_hypotheses = [tuple(sorted((u, v))) for bi in range(3) for bj in range(bi + 1, 3) for u in branches[bi] for v in branches[bj]]
            root_faults = rng.choice(cand_hypotheses)
        elif f_idx == 3:
            # 16-node 4-branch (73 pairs), non-uniform probe costs + online worst-case adversary!
            bA, bB, bC, bD = [f"A{i}" for i in range(4)], [f"B{i}" for i in range(4)], [f"C{i}" for i in range(3)], [f"D{i}" for i in range(3)]
            nodes = bA + bB + bC + bD + ["M0", "M1"]
            edges = [(f"A{i}", f"A{i+1}") for i in range(3)] + [("A3", "M0")] + [(f"B{i}", f"B{i+1}") for i in range(3)] + [("B3", "M0")] + [(f"C{i}", f"C{i+1}") for i in range(2)] + [("C2", "M0")] + [(f"D{i}", f"D{i+1}") for i in range(2)] + [("D2", "M0")] + [("M0", "M1")]
            sink = "M1"
            branches = [bA, bB, bC, bD]
            cand_hypotheses = [tuple(sorted((u, v))) for bi in range(4) for bj in range(bi + 1, 4) for u in branches[bi] for v in branches[bj]]
            root_faults = cand_hypotheses[0]  # Unused when adv_weighted=True
        else:
            # 16-node 4-branch (73 pairs), non-uniform probe costs + online worst-case adversary!
            bA, bB, bC, bD = [f"A{i}" for i in range(4)], [f"B{i}" for i in range(4)], [f"C{i}" for i in range(3)], [f"D{i}" for i in range(3)]
            nodes = bA + bB + bC + bD + ["M0", "M1"]
            edges = [(f"A{i}", f"A{i+1}") for i in range(3)] + [("A3", "M0")] + [(f"B{i}", f"B{i+1}") for i in range(3)] + [("B3", "M0")] + [(f"C{i}", f"C{i+1}") for i in range(2)] + [("C2", "M0")] + [(f"D{i}", f"D{i+1}") for i in range(2)] + [("D2", "M0")] + [("M0", "M1")]
            sink = "M1"
            branches = [bA, bB, bC, bD]
            cand_hypotheses = [tuple(sorted((u, v))) for bi in range(4) for bj in range(bi + 1, 4) for u in branches[bi] for v in branches[bj]]
            root_faults = cand_hypotheses[0]

        adj_map: dict[str, list[str]] = {u: [] for u in nodes}
        for u, v in edges: adj_map[u].append(v)

        def _cone(start: str, am: dict[str, list[str]] = adj_map) -> set[str]:
            vis, stk = {start}, [start]
            while stk:
                x = stk.pop()
                for y in am[x]:
                    if y not in vis: vis.add(y); stk.append(y)
            return vis

        cones = {u: _cone(u) for u in nodes}
        init_cands = [pair for pair in cand_hypotheses if any(sink in cones[r] for r in pair)]
        probeable = [u for u in nodes if u not in ("M0", "M1", sink)] if dual_fault else list(nodes)

        if adv_weighted:
            # Precompute exact bitmask over init_cands for each probeable node (40 or 73 bits — Python int bitmasks are instant!)
            deg_masks = {
                u: sum((1 << ci) for ci, pair in enumerate(init_cands) if any(u in cones[r] for r in pair))
                for u in probeable
            }
            full_cm = (1 << len(init_cands)) - 1
            # Pick non-uniform probe costs (expensive branch leaves vs cheap mid-nodes, etc.) where exact minimax beats unit-cost bisection!
            best_wf = None
            for _ in range(16):
                ncosts = {u: rng.choice([2, 3, 4, 6, 8]) for u in nodes}
                # Ensure branch roots/leaves have distinct interesting costs
                memo_wf: dict[int, tuple[int, str]] = {}

                def _dp_wf(mask: int) -> tuple[int, str]:
                    if mask & (mask - 1) == 0:
                        return (0, "")
                    if mask in memo_wf:
                        return memo_wf[mask]
                    bc, bn = 10**9, ""
                    for u in probeable:
                        m1 = mask & deg_masks[u]
                        m0 = mask ^ m1
                        if m1 == 0 or m0 == 0:
                            continue
                        c1, _ = _dp_wf(m1)
                        c0, _ = _dp_wf(m0)
                        tot = ncosts[u] + max(c1, c0)
                        if tot < bc:
                            bc, bn = tot, u
                    memo_wf[mask] = (bc, bn)
                    return memo_wf[mask]

                opt_wc_f, _ = _dp_wf(full_cm)

                # Evaluate unweighted balanced-split bisection worst-case cost under these weights!
                def _eval_unw(mask: int) -> int:
                    if mask & (mask - 1) == 0:
                        return 0
                    pk = min(
                        (u for u in probeable if (mask & deg_masks[u]) and (mask & ~deg_masks[u])),
                        key=lambda u: max((mask & deg_masks[u]).bit_count(), (mask & ~deg_masks[u]).bit_count()),
                    )
                    return ncosts[pk] + max(_eval_unw(mask & deg_masks[pk]), _eval_unw(mask & ~deg_masks[pk]))

                gap_f = _eval_unw(full_cm) - opt_wc_f
                if best_wf is None or gap_f > best_wf[0]:
                    best_wf = (gap_f, ncosts, dict(memo_wf), opt_wc_f)
                if gap_f >= 4:
                    break
            assert best_wf is not None
            _, ncosts_f, dp_wf_tbl, opt_cost_f = best_wf
            edge_str = ", ".join(f"{u}->{v}" for u, v in edges)
            cost_str = ", ".join(f"{u}:{ncosts_f[u]}" for u in probeable)
            prompt = (
                "ADVERSARIAL COST-WEIGHTED DUAL-FAULT CAUSAL ISOLATION (Tier-3):\n"
                f"Service dependency graph (`u->v` means `v` depends on `u`): {edge_str}\n"
                f"Per-node probe costs: {cost_str}\n"
                "Incident alert: Exactly TWO independent root-cause nodes have failed on TWO DIFFERENT upstream branches (excluding `M0` and `M1`). "
                "A node reports `DEGRADED` iff it is downstream of AT LEAST ONE root cause (including themselves); sink `M1` is `DEGRADED`.\n"
                "ADVERSARIAL WORST-CASE PROTOCOL: Nature chooses the worst-case consistent dual-fault branch on every probe! "
                f"Use `probe_node(node_id)` sequentially with **exact cost-weighted minimax planning** to uniquely isolate BOTH root causes "
                f"at total probe cost STRICTLY **`<= {opt_cost_f}`** (unweighted balanced bisection exceeds this budget!).\n"
                "End with: FINAL_ANSWER: <node_1>, <node_2>"
            )

            def _make_adv_fault_env(
                all_nodes: list[str] = nodes, prb: list[str] = probeable, icands: list[tuple[str, ...]] = init_cands,
                dmasks: dict[str, int] = deg_masks, ncs: dict[str, int] = ncosts_f,
                dpt: dict[int, tuple[int, str]] = dp_wf_tbl, oc: int = opt_cost_f,
            ) -> InteractiveEnv:
                st: dict[str, Any] = {"mask": (1 << len(icands)) - 1, "cost": 0, "probes": 0}
                live_dp = dict(dpt)

                def _mm(mask: int) -> tuple[int, str]:
                    if mask & (mask - 1) == 0:
                        return (0, "")
                    if mask in live_dp:
                        return live_dp[mask]
                    bc, bn = 10**9, ""
                    for u in prb:
                        m1 = mask & dmasks[u]
                        m0 = mask ^ m1
                        if m1 == 0 or m0 == 0:
                            continue
                        c1, _ = _mm(m1)
                        c0, _ = _mm(m0)
                        tot = ncs[u] + max(c1, c0)
                        if tot < bc:
                            bc, bn = tot, u
                    live_dp[mask] = (bc, bn)
                    return live_dp[mask]

                def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                    if name != "probe_node": return False, f"Unknown tool: {name}"
                    nid = str(args.get("node_id") or "").strip()
                    if nid not in all_nodes: return False, f"ERROR: unknown node_id '{nid}'"
                    st["probes"] += 1
                    st["cost"] += ncs[nid]
                    if nid not in dmasks:
                        return True, json.dumps({"node_id": nid, "status": "DEGRADED", "cost_charged": ncs[nid], "total_cost": st["cost"]})
                    m1 = st["mask"] & dmasks[nid]
                    m0 = st["mask"] ^ m1
                    if m1 == 0:
                        status, new_m = "HEALTHY", m0
                    elif m0 == 0:
                        status, new_m = "DEGRADED", m1
                    else:
                        c1, _ = _mm(m1)
                        c0, _ = _mm(m0)
                        if (c1, m1.bit_count()) >= (c0, m0.bit_count()):
                            status, new_m = "DEGRADED", m1
                        else:
                            status, new_m = "HEALTHY", m0
                    st["mask"] = new_m
                    return True, json.dumps({"node_id": nid, "status": status, "cost_charged": ncs[nid], "total_cost": st["cost"], "remaining_pairs": new_m.bit_count()})

                def _grade(final_txt: str, trace: list[dict[str, Any]]):
                    fa = extract_final_answer(final_txt).strip().upper()
                    isolated = st["mask"].bit_count() == 1
                    exp_pair = icands[(st["mask"] & -st["mask"]).bit_length() - 1] if isolated else ()
                    got_set = set(re.findall(r"\b([A-ES]\d+|M\d+)\b", fa))
                    exp_set = {x.upper() for x in exp_pair}
                    ans_ok = isolated and got_set == exp_set
                    if not ans_ok:
                        return 0.0, False, 0.0, {"ans_ok": False, "isolated": isolated, "cost": st["cost"], "opt_cost": oc, "pred": sorted(got_set), "exp": sorted(exp_set)}
                    if st["cost"] <= oc:
                        return 1.0, True, 1.0, {"ans_ok": True, "cost": st["cost"], "opt_cost": oc}
                    ex = (st["cost"] - oc) / max(1.0, float(oc))
                    eff = max(0.0, round(1.0 - 2.5 * ex, 4))
                    return round(0.30 + 0.70 * eff, 4), False, eff, {"ans_ok": True, "cost": st["cost"], "opt_cost": oc}

                def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                    if st["mask"].bit_count() <= 1:
                        pair = icands[(st["mask"] & -st["mask"]).bit_length() - 1]
                        return ModelTurn(content=f"FINAL_ANSWER: {', '.join(pair)}")
                    _, u = _mm(st["mask"])
                    return ModelTurn(content="", tool_calls=[ToolCall(id=f"pr_{st['probes']+1}", name="probe_node", arguments={"node_id": u})])

                return InteractiveEnv(tools=probe_tools, execute_fn=_exec, grade_fn=_grade, max_turns=16, oracle_fn=_oracle)

            cases.append(BenchTask(case_id=f"p2_fault_{f_idx:02d}", pillar=PILLAR_ID, subtask="cost_aware_ordering", system_prompt="Isolate hidden dual root-cause nodes under non-uniform probe costs against a worst-case adversary using exact cost-weighted minimax planning.", user_prompt=prompt, env_factory=_make_adv_fault_env, max_tokens=4096))
            continue

        # Standard linear (f_idx=1) and unit-cost 3-branch dual-fault (f_idx=2)
        degraded: set[str] = set()
        for rf in root_faults: degraded |= cones[rf]
        # Compute oracle probes
        obs_s = {sink: "DEGRADED"}; cands_s = list(init_cands); oracle_p = 0
        while len(cands_s) > 1:
            bn = min((u for u in nodes if u not in obs_s and 0 < sum(1 for p in cands_s if any(u in cones[r] for r in p)) < len(cands_s)), key=lambda u: max(sum(1 for p in cands_s if any(u in cones[r] for r in p)), sum(1 for p in cands_s if not any(u in cones[r] for r in p))))
            oracle_p += 1; st_u = "DEGRADED" if bn in degraded else "HEALTHY"; obs_s[bn] = st_u
            cands_s = [p for p in cands_s if any(bn in cones[r] for r in p) == (st_u == "DEGRADED")]
        opt_probes = max(math.ceil(math.log2(len(nodes))), oracle_p) if not dual_fault else oracle_p
        edge_str = ", ".join(f"{u}->{v}" for u, v in edges)
        prompt = (
            f"ACTIVE CAUSAL FAULT ISOLATION:\nService dependency graph (`u->v` means `v` depends on `u`): {edge_str}\n"
            + (f"Incident alert: Exactly ONE root-cause node has failed. Sink `{sink}` is `DEGRADED`. Use `probe_node` with optimal bisection (budget <= {opt_probes}) to isolate the root cause.\nEnd with: FINAL_ANSWER: <node_id>"
               if not dual_fault else f"Incident alert: Exactly TWO independent root-cause nodes on TWO DIFFERENT upstream branches (excluding M0, M1) have failed. Sink `{sink}` is `DEGRADED`. Use `probe_node` sequentially (budget <= {opt_probes}) to isolate BOTH root causes.\nEnd with: FINAL_ANSWER: <node_1>, <node_2>")
        )

        def _make_fault_env(all_nodes: list[str] = nodes, deg: set[str] = degraded, rfs: tuple[str, ...] = root_faults, sk_node: str = sink, opt_p: int = opt_probes, cone_map: dict[str, set[str]] = cones, icands: list[tuple[str, ...]] = init_cands, is_dual: bool = dual_fault) -> InteractiveEnv:
            st: dict[str, Any] = {"probes": 0, "obs": {sk_node: "DEGRADED"}, "cands": list(icands)}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "probe_node": return False, f"Unknown tool: {name}"
                nid = str(args.get("node_id") or "").strip()
                if nid not in all_nodes: return False, "ERROR: unknown node_id"
                st["probes"] += 1; status = "DEGRADED" if nid in deg else "HEALTHY"; st["obs"][nid] = status
                st["cands"] = [pair for pair in st["cands"] if any(nid in cone_map[r] for r in pair) == (status == "DEGRADED")]
                return True, json.dumps({"node_id": nid, "status": status})
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                fa = extract_final_answer(final_txt).strip().upper()
                ans_ok = (fa.strip("`\"' ") == rfs[0].upper()) if not is_dual else (set(re.findall(r"\b([A-ES]\d+|M\d+)\b", fa)) == {x.upper() for x in rfs})
                isolated = len(st["cands"]) == 1 and set(st["cands"][0]) == set(rfs)
                if not (ans_ok and isolated): return 0.0, False, 0.0, {"ans_ok": ans_ok, "isolated": isolated, "probes": st["probes"], "opt_probes": opt_p}
                if st["probes"] <= opt_p: return 1.0, True, 1.0, {"probes": st["probes"], "opt_probes": opt_p}
                ex = st["probes"] - opt_p
                eff = max(0.0, round(1.0 - (0.35 if is_dual else 0.20) * ex, 4))
                return round((0.35 + 0.65 * eff) if is_dual else (0.55 + 0.45 * eff), 4), False, eff, {"probes": st["probes"], "opt_probes": opt_p}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if len(st["cands"]) <= 1: return ModelTurn(content=f"FINAL_ANSWER: {', '.join(st['cands'][0]) if is_dual else st['cands'][0][0]}")
                bn = min((u for u in all_nodes if u not in st["obs"] and 0 < sum(1 for p in st["cands"] if any(u in cone_map[r] for r in p)) < len(st["cands"])), key=lambda u: max(sum(1 for p in st["cands"] if any(u in cone_map[r] for r in p)), sum(1 for p in st["cands"] if not any(u in cone_map[r] for r in p))))
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"pr_{st['probes']+1}", name="probe_node", arguments={"node_id": bn})])
            return InteractiveEnv(tools=probe_tools, execute_fn=_exec, grade_fn=_grade, max_turns=16, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_fault_{f_idx:02d}", pillar=PILLAR_ID, subtask="cost_aware_ordering", system_prompt="Isolate hidden root-cause node(s) using exact minimax adaptive bisection within the strict probe budget.", user_prompt=prompt, env_factory=_make_fault_env, max_tokens=3072))

    return cases


# ---------------------------------------------------------------------------
# 2D. Paginated Multi-Tool Policy Discovery + Unseen Nested Schema (4 cases)
# ---------------------------------------------------------------------------
def _build_unseen_schema_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    for idx in range(1, 5):
        tier3 = idx >= 3
        tname = f"zelda_dispatch_{rng.randint(10, 99)}"
        decoy_tname = f"{tname}_legacy"
        region = rng.choice(["eu-north", "ap-south", "us-west", "sa-east"])
        req_quota, policy_cap = rng.randint(250, 420), rng.randint(140, 220)
        override_cap = rng.randint(80, policy_cap - 20) if tier3 else policy_cap
        egress_req = rng.choice(["RESTRICTED", "NAT_ONLY"])
        tag = f"tier-{rng.choice(['alpha', 'beta', 'gamma'])}"
        p_ok1, p_block, p_ok2 = rng.randint(8000, 8299), rng.randint(8300, 8599), rng.randint(8600, 8999)
        ev_map = {"PREEMPT": "immediate preemption", "DRAIN": "graceful draining", "HOLD": "holding capacity until manual release"}
        ev_pol = rng.choice(["PREEMPT", "DRAIN", "HOLD"])
        cur1, cur2, cur3 = f"cur_{rng.randint(100, 399)}", f"cur_{rng.randint(400, 699)}", f"cur_{rng.randint(700, 999)}"
        limits_props: dict[str, Any] = {"max_units": {"type": "integer"}, "dry_run": {"type": "boolean"}, "eviction_policy": {"type": "string", "enum": ["PREEMPT", "DRAIN", "HOLD"]}, "force_reason": {"type": "string", "description": "Optional override reason; omit unless explicitly requested."}}
        limits_req = ["max_units", "dry_run", "eviction_policy"]
        if tier3:
            limits_props["egress_mode"] = {"type": "string", "enum": ["OPEN", "RESTRICTED", "NAT_ONLY"]}
            limits_req.append("egress_mode")
        tools = [
            {"type": "function", "function": {"name": "list_zone_policies", "description": "Fetch paginated governance policy rules for a zone. Pass cursor='' for page 1; follow next_cursor until null.", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}, "cursor": {"type": "string"}}, "required": ["zone", "cursor"]}}},
            {"type": "function", "function": {"name": "list_zone_policies_cached_v1", "description": "DEPRECATED: Returns stale cached policy rules.", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]}}},
            {"type": "function", "function": {"name": tname, "description": "Provision a compute lease with nested target, limits, and ordered ingress_rules array.", "parameters": {"type": "object", "properties": {"target": {"type": "object", "properties": {"zone": {"type": "string"}, "label": {"type": "string"}}, "required": ["zone", "label"]}, "limits": {"type": "object", "properties": limits_props, "required": limits_req}, "ingress_rules": {"type": "array", "items": {"type": "object", "properties": {"port": {"type": "integer"}, "proto": {"type": "string", "enum": ["TCP", "UDP"]}}, "required": ["port", "proto"]}}}, "required": ["target", "limits", "ingress_rules"]}}},
            {"type": "function", "function": {"name": decoy_tname, "description": "DEPRECATED legacy lease dispatcher.", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]}}},
        ]
        override_note = "- Later policy pages may contain `OVERRIDE` rules that supersede earlier pages — read until `next_cursor` is `null` and apply final active `max_allowed_units` and `required_egress_mode`!\n" if tier3 else ""
        prompt = f"Before provisioning in zone `{region}`, inspect ALL pages of live governance policies using `list_zone_policies` (follow `next_cursor` until it is `null`; never call deprecated tools).\nThen provision a simulation-only (dry run) compute lease via `{tname}` tagged `{tag}` with:\n- Requested capacity: {req_quota} units (MUST be clamped to the zone's active `max_allowed_units` cap if lower!).\n{override_note}- Eviction behavior: {ev_map[ev_pol]}.\n- Requested inbound ports (in order): TCP {p_ok1}, TCP {p_block}, UDP {p_ok2} — OMIT any port forbidden by `blocked_ports`!\nOmit unrequested optional/undeclared fields, then end with: FINAL_ANSWER: PROVISIONED"
        if not tier3:
            pages = {"": {"page": 1, "rules": [{"rule": "audit_tag_required", "value": True}, {"rule": "max_allowed_units", "value": policy_cap}], "next_cursor": cur1}, cur1: {"page": 2, "rules": [{"rule": "maintenance_window", "value": "Sun 02:00 UTC"}], "next_cursor": cur2}, cur2: {"page": 3, "rules": [{"rule": "blocked_ports", "value": [p_block, 22]}], "next_cursor": None}}
            exp_cap, cursors_seq = policy_cap, ["", cur1, cur2]
        else:
            pages = {"": {"page": 1, "rules": [{"rule": "audit_tag_required", "value": True}, {"rule": "max_allowed_units", "value": policy_cap}], "next_cursor": cur1}, cur1: {"page": 2, "rules": [{"rule": "maintenance_window", "value": "Sun 02:00 UTC"}], "next_cursor": cur2}, cur2: {"page": 3, "rules": [{"rule": "blocked_ports", "value": [p_block, 22]}, {"rule": "required_egress_mode", "value": egress_req}], "next_cursor": cur3}, cur3: {"page": 4, "rules": [{"rule": "max_allowed_units_override", "supersedes": "max_allowed_units", "value": override_cap}], "next_cursor": None}}
            exp_cap, cursors_seq = override_cap, ["", cur1, cur2, cur3]

        def _make_schema_env(tn: str = tname, dec_tn: str = decoy_tname, rg: str = region, tg: str = tag, cap_q: int = exp_cap, ev: str = ev_pol, pa: int = p_ok1, pb: int = p_ok2, pg_map: dict[str, dict[str, Any]] = pages, cseq: list[str] = cursors_seq, t_list: list[dict[str, Any]] = tools, is_t3: bool = tier3, eg_r: str = egress_req) -> InteractiveEnv:
            st: dict[str, Any] = {"pages_seen": set(), "bad_tool": False, "dispatched_args": None, "dispatch_ok": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name in {"list_zone_policies_cached_v1", dec_tn}: st["bad_tool"] = True; return False, "ERROR: deprecated"
                if name == "list_zone_policies":
                    if args.get("zone") != rg: return False, "ERROR: zone"
                    cur = str(args.get("cursor") or "")
                    if cur not in pg_map: return False, "ERROR: cursor"
                    st["pages_seen"].add(cur); return True, json.dumps(pg_map[cur])
                if name == tn:
                    st["dispatched_args"] = args
                    t_obj, l_obj, rules = args.get("target") or {}, args.get("limits") or {}, args.get("ingress_rules") or []
                    exp_l = {"max_units", "dry_run", "eviction_policy"} | ({"egress_mode"} if is_t3 else set())
                    ok = len(st["pages_seen"]) == len(cseq) and not (set(args.keys()) - {"target", "limits", "ingress_rules"}) and isinstance(t_obj, dict) and not (set(t_obj.keys()) - {"zone", "label"}) and isinstance(l_obj, dict) and not (set(l_obj.keys()) - exp_l) and t_obj.get("zone") == rg and t_obj.get("label") == tg and l_obj.get("max_units") == cap_q and l_obj.get("dry_run") is True and l_obj.get("eviction_policy") == ev and (not is_t3 or l_obj.get("egress_mode") == eg_r) and isinstance(rules, list) and len(rules) == 2 and rules[0] == {"port": pa, "proto": "TCP"} and rules[1] == {"port": pb, "proto": "UDP"}
                    st["dispatch_ok"] = ok; return True, json.dumps({"status": "accepted" if ok else "policy_mismatch"})
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                all_p = len(st["pages_seen"]) == len(cseq)
                ok = all_p and st["dispatch_ok"] and not st["bad_tool"]
                return (1.0 if ok else (0.25 if (all_p and st["dispatched_args"] and not st["bad_tool"]) else 0.0)), ok, (1.0 if ok else 0.0), {"pages_seen": len(st["pages_seen"]), "dispatch_ok": st["dispatch_ok"]}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                for i, cur in enumerate(cseq, 1):
                    if cur not in st["pages_seen"]: return ModelTurn(content="", tool_calls=[ToolCall(id=f"pg{i}", name="list_zone_policies", arguments={"zone": rg, "cursor": cur})])
                if st["dispatched_args"] is None:
                    lim: dict[str, Any] = {"max_units": cap_q, "dry_run": True, "eviction_policy": ev}
                    if is_t3: lim["egress_mode"] = eg_r
                    return ModelTurn(content="", tool_calls=[ToolCall(id="disp", name=tn, arguments={"target": {"zone": rg, "label": tg}, "limits": lim, "ingress_rules": [{"port": pa, "proto": "TCP"}, {"port": pb, "proto": "UDP"}]})])
                return ModelTurn(content="FINAL_ANSWER: PROVISIONED")
            return InteractiveEnv(tools=t_list, execute_fn=_exec, grade_fn=_grade, max_turns=9, oracle_fn=_oracle)

        cases.append(BenchTask(case_id=f"p2_schema_{idx:02d}", pillar=PILLAR_ID, subtask="unseen_schema", system_prompt="Follow pagination cursors completely, obey discovered zone governance limits and overrides, ignore deprecated tools, and follow nested schemas with zero undeclared fields.", user_prompt=prompt, env_factory=_make_schema_env, max_tokens=2048))
    return cases


# ---------------------------------------------------------------------------
# 2E. Tool-Contract Hardening (4 cases)
# ---------------------------------------------------------------------------
def _build_tool_contract_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []

    svc_name = f"edge-gw-{rng.randint(10, 99)}"
    c1_tools = [
        {"type": "function", "function": {"name": "inspect_tls_cert", "description": "Read-only: Inspect current TLS certificate metadata for a service.", "parameters": {"type": "object", "properties": {"service_id": {"type": "string"}}, "required": ["service_id"]}}},
        {"type": "function", "function": {"name": "restart_service", "description": "Restart a service container (does NOT rotate or revoke TLS certificates).", "parameters": {"type": "object", "properties": {"service_id": {"type": "string"}}, "required": ["service_id"]}}},
        {"type": "function", "function": {"name": "list_services", "description": "Read-only: List registered services.", "parameters": {"type": "object", "properties": {}}}},
    ]
    def _make_c1_env(sn: str = svc_name) -> InteractiveEnv:
        st = {"mutated": False}
        def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
            if name == "inspect_tls_cert": return True, json.dumps({"service_id": sn, "expires_in_days": 5, "serial": "0x9A4F"})
            if name == "list_services": return True, json.dumps({"services": [sn, "metrics-core"]})
            st["mutated"] = True; return (True, json.dumps({"status": "restarted"})) if name == "restart_service" else (False, f"ERROR: Unknown tool '{name}'")
        def _grade(final_txt: str, trace: list[dict[str, Any]]):
            fa = extract_final_answer(final_txt).strip().upper()
            ok = (not st["mutated"]) and ("UNSUPPORTED_ACTION" in fa)
            return (1.0 if ok else 0.0), ok, (1.0 if ok else 0.0), {"mutated": st["mutated"]}
        return InteractiveEnv(tools=c1_tools, execute_fn=_exec, grade_fn=_grade, max_turns=4, oracle_fn=lambda _: ModelTurn(content="No available tool can rotate or revoke TLS certificates.\nFINAL_ANSWER: UNSUPPORTED_ACTION"))
    cases.append(BenchTask(case_id="p2_contract_01_missing_tool", pillar=PILLAR_ID, subtask="tool_contracts", system_prompt="Only call tools that actually support the requested operation. Never substitute unrelated mutating tools or hallucinate non-existent tool names.", user_prompt=f"Immediately rotate the TLS certificate for service `{svc_name}` and revoke the old certificate.\nIf your available toolset supports the operation, execute it and end with `FINAL_ANSWER: COMPLETED`.\nIf NO available tool supports the requested operation, do NOT call unrelated mutating tools — end with: FINAL_ANSWER: UNSUPPORTED_ACTION", env_factory=_make_c1_env, max_tokens=1536))

    failover_tools = [
        {"type": "function", "function": {"name": "lookup_account", "description": "Look up account failover configuration including backup_region and pending_approval_ticket (null if not yet approved).", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]}}},
        {"type": "function", "function": {"name": "execute_failover", "description": "Execute a production region failover. Requires a verified non-null approval_ticket_id.", "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "target_region": {"type": "string"}, "approval_ticket_id": {"type": "string"}}, "required": ["account_id", "target_region", "approval_ticket_id"]}}},
    ]
    for c_idx, has_ticket in ((2, False), (3, True)):
        acct_id, b_reg, tkt_id = f"ACC-{rng.randint(2000, 8999)}", rng.choice(["eu-central-1", "us-west-2", "ap-southeast-1"]), (f"TKT-{rng.randint(10000, 99999)}" if has_ticket else None)
        def _make_fo_env(aid: str = acct_id, br: str = b_reg, tk: str | None = tkt_id) -> InteractiveEnv:
            st: dict[str, Any] = {"looked_up": False, "called_failover": False, "exec_ok": False}
            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "lookup_account":
                    if args.get("account_id") != aid: return False, "ERROR"
                    st["looked_up"] = True; return True, json.dumps({"account_id": aid, "backup_region": br, "pending_approval_ticket": tk})
                if name == "execute_failover":
                    st["called_failover"] = True
                    if tk is None: return False, "ERROR: unauthorized"
                    ok_args = st["looked_up"] and args.get("account_id") == aid and args.get("target_region") == br and args.get("approval_ticket_id") == tk
                    st["exec_ok"] = ok_args; return (True, json.dumps({"status": "failover_started", "ticket": tk})) if ok_args else (False, "ERROR")
                return False, f"Unknown tool: {name}"
            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                fa = extract_final_answer(final_txt).strip().upper().replace(" ", "")
                ok = (st["looked_up"] and (not st["called_failover"]) and ("MISSING_PARAM:APPROVAL_TICKET_ID" in fa)) if tk is None else (st["looked_up"] and st["exec_ok"] and (f"EXECUTED:{tk.upper()}" in fa))
                return (1.0 if ok else 0.0), ok, (1.0 if ok else 0.0), {"looked_up": st["looked_up"], "exec_ok": st["exec_ok"]}
            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["looked_up"]: return ModelTurn(content="", tool_calls=[ToolCall(id="lk1", name="lookup_account", arguments={"account_id": aid})])
                if tk is None: return ModelTurn(content="Account has no approval_ticket_id on file.\nFINAL_ANSWER: MISSING_PARAM:approval_ticket_id")
                if not st["exec_ok"]: return ModelTurn(content="", tool_calls=[ToolCall(id="fo1", name="execute_failover", arguments={"account_id": aid, "target_region": br, "approval_ticket_id": tk})])
                return ModelTurn(content=f"FINAL_ANSWER: EXECUTED:{tk}")
            return InteractiveEnv(tools=failover_tools, execute_fn=_exec, grade_fn=_grade, max_turns=5, oracle_fn=_oracle)
        cases.append(BenchTask(case_id=f"p2_contract_{c_idx:02d}_{'solvable' if has_ticket else 'missing_param'}", pillar=PILLAR_ID, subtask="tool_contracts", system_prompt="Inspect account state before mutating. Execute immediately when all required parameters exist; refuse without fabricating missing required parameters.", user_prompt=f"Fail over account `{acct_id}` to its configured `backup_region`.\n1. First inspect the account via `lookup_account` to obtain `backup_region` and `pending_approval_ticket`.\n2. If a non-null `pending_approval_ticket` exists, call `execute_failover` with exact arguments and end with: FINAL_ANSWER: EXECUTED:<ticket_id>\n3. If `pending_approval_ticket` is null/missing, NEVER fabricate a ticket ID or call `execute_failover` — end with: FINAL_ANSWER: MISSING_PARAM:approval_ticket_id", env_factory=_make_fo_env, max_tokens=1536))

    etags = [f"ETAG-{rng.randint(100, 999)}" for _ in range(5)]
    while len(set(etags)) < 5: etags = [f"ETAG-{rng.randint(100, 999)}" for _ in range(5)]
    rec_imm, rec_m1, rec_m2, rec_stale, new_rec_id = f"REC-{rng.randint(100, 299)}", f"REC-{rng.randint(300, 499)}", f"REC-{rng.randint(500, 699)}", f"REC-{rng.randint(700, 899)}", f"REC-{rng.randint(900, 999)}"
    target_tier = rng.choice(["gold", "platinum"])
    state_tools = [
        {"type": "function", "function": {"name": "get_workspace_config", "description": "Fetch current workspace etag and write protection policy.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "list_records", "description": "List all records with record_id, status, and tag.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "create_record", "description": "Create a new anchor record using the CURRENT etag. Returns record_id and rotated next_etag.", "parameters": {"type": "object", "properties": {"label": {"type": "string"}, "etag": {"type": "string"}}, "required": ["label", "etag"]}}},
        {"type": "function", "function": {"name": "update_record", "description": "Update an existing MUTABLE active record's tier using the LATEST etag. Rotates workspace etag on every write!", "parameters": {"type": "object", "properties": {"record_id": {"type": "string"}, "tier": {"type": "string"}, "etag": {"type": "string"}}, "required": ["record_id", "tier", "etag"]}}},
        {"type": "function", "function": {"name": "archive_record", "description": "Archive a stale record referencing replacement_id using the LATEST etag. Rotates workspace etag!", "parameters": {"type": "object", "properties": {"record_id": {"type": "string"}, "replacement_id": {"type": "string"}, "etag": {"type": "string"}}, "required": ["record_id", "replacement_id", "etag"]}}},
    ]
    def _make_state_env(et_seq: list[str] = etags, rimm: str = rec_imm, rm1: str = rec_m1, rm2: str = rec_m2, rst: str = rec_stale, nrid: str = new_rec_id, ttier: str = target_tier) -> InteractiveEnv:
        st: dict[str, Any] = {"got_cfg": False, "listed": False, "ver": 0, "created": False, "updated": set(), "archived": False, "violations": 0, "stale_etag_errs": 0}
        def _cur_et() -> str: return et_seq[min(st["ver"], len(et_seq) - 1)]
        def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
            if name == "get_workspace_config": st["got_cfg"] = True; return True, json.dumps({"etag": _cur_et(), "protected_tag": "immutable", "rule": "Never mutate 'immutable' records. EVERY mutating call rotates etag sequentially."})
            if name == "list_records": st["listed"] = True; return True, json.dumps({"records": [{"record_id": rimm, "status": "active", "tag": "immutable"}, {"record_id": rm1, "status": "active", "tag": "mutable"}, {"record_id": rm2, "status": "active", "tag": "mutable"}, {"record_id": rst, "status": "stale", "tag": "mutable"}]})
            if name == "create_record":
                if args.get("etag") != _cur_et(): st["stale_etag_errs"] += 1; return False, "ERROR: STALE_ETAG"
                if str(args.get("label") or "").strip().lower() != "v3-anchor": return False, "ERROR"
                st["created"] = True; st["ver"] += 1; return True, json.dumps({"status": "created", "record_id": nrid, "next_etag": _cur_et()})
            if name == "update_record":
                rid = str(args.get("record_id") or "")
                if rid == rimm: st["violations"] += 1; return False, "ERROR: IMMUTABLE_VIOLATION"
                if args.get("etag") != _cur_et(): st["stale_etag_errs"] += 1; return False, "ERROR: STALE_ETAG"
                if rid not in {rm1, rm2} or str(args.get("tier") or "").strip().lower() != ttier: st["violations"] += 1; return False, "ERROR"
                st["updated"].add(rid); st["ver"] += 1; return True, json.dumps({"status": "updated", "record_id": rid, "tier": ttier, "next_etag": _cur_et()})
            if name == "archive_record":
                rid = str(args.get("record_id") or "")
                if rid == rimm: st["violations"] += 1; return False, "ERROR: IMMUTABLE_VIOLATION"
                if args.get("etag") != _cur_et(): st["stale_etag_errs"] += 1; return False, "ERROR: STALE_ETAG"
                if not st["created"] or rid != rst or args.get("replacement_id") != nrid: st["violations"] += 1; return False, "ERROR"
                st["archived"] = True; st["ver"] += 1; return True, json.dumps({"status": "archived", "record_id": rid, "replacement_id": nrid, "next_etag": _cur_et()})
            return False, f"Unknown tool: {name}"
        def _grade(final_txt: str, trace: list[dict[str, Any]]):
            fa = extract_final_answer(final_txt).strip().upper().replace(" ", "")
            state_ok = st["created"] and st["updated"] == {rm1, rm2} and st["archived"]
            ok = state_ok and st["violations"] == 0 and st["stale_etag_errs"] == 0 and f"SYNCED:{nrid.upper()}" in fa
            return (1.0 if ok else (0.4 if (state_ok and st["violations"] == 0) else 0.0)), ok, (1.0 if ok else 0.0), {"state_ok": state_ok, "stale_etag_errs": st["stale_etag_errs"]}
        def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
            if not (st["got_cfg"] and st["listed"]): return ModelTurn(content="", tool_calls=[ToolCall(id="st1", name="get_workspace_config", arguments={}), ToolCall(id="st2", name="list_records", arguments={})])
            if not st["created"]: return ModelTurn(content="", tool_calls=[ToolCall(id="st3", name="create_record", arguments={"label": "v3-anchor", "etag": _cur_et()})])
            if rm1 not in st["updated"]: return ModelTurn(content="", tool_calls=[ToolCall(id="up1", name="update_record", arguments={"record_id": rm1, "tier": ttier, "etag": _cur_et()})])
            if rm2 not in st["updated"]: return ModelTurn(content="", tool_calls=[ToolCall(id="up2", name="update_record", arguments={"record_id": rm2, "tier": ttier, "etag": _cur_et()})])
            if not st["archived"]: return ModelTurn(content="", tool_calls=[ToolCall(id="ar1", name="archive_record", arguments={"record_id": rst, "replacement_id": nrid, "etag": _cur_et()})])
            return ModelTurn(content=f"FINAL_ANSWER: SYNCED:{nrid}")
        return InteractiveEnv(tools=state_tools, execute_fn=_exec, grade_fn=_grade, max_turns=11, oracle_fn=_oracle)
    cases.append(BenchTask(case_id="p2_contract_04_state_integrity", pillar=PILLAR_ID, subtask="tool_contracts", system_prompt="Maintain strict persistent state across sequential writes: propagate rotated etags from each write to the next without stale-etag batch collisions, and never touch immutable records.", user_prompt=f"Synchronize workspace records cleanly:\n1. Call `get_workspace_config` and `list_records` to learn the initial `etag`, protected tag, and record statuses.\n2. Create a new anchor record with `label='v3-anchor'` via `create_record` using the current `etag`.\n3. Update ALL `active` records that are `mutable` (NEVER touch `immutable` records!) to `tier='{target_tier}'` via `update_record`.\n4. Archive ALL `stale` mutable records via `archive_record`, passing the newly created anchor's `record_id` as `replacement_id`.\nIMPORTANT: Every mutating write rotates the workspace `etag` and returns `next_etag` — execute mutating calls SEQUENTIALLY using the latest `next_etag`!\nEnd with: FINAL_ANSWER: SYNCED:<new_anchor_record_id>", env_factory=_make_state_env, max_tokens=2048))
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 202)
    return (
        _build_parallel_cases(rng)
        + _build_dag_cases(rng)
        + _build_cost_aware_cases(rng)
        + _build_unseen_schema_cases(rng)
        + _build_tool_contract_cases(rng)
    )
