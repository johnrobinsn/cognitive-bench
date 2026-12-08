"""Pillar 2: Optimal Tool-Use & DAG Efficiency (24 procedural multi-turn cases).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
"""

from __future__ import annotations

import json
import random
from typing import Any

from cognitive_bench.parsing import extract_final_answer, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p2_tool_efficiency"
PILLAR_TITLE = "Optimal Tool-Use & DAG Efficiency"


# ---------------------------------------------------------------------------
# 2A. Parallel Tool Batching + Scope Filtering (8 cases)
# Lower 4: 3-4 services; Upper 4: 6-7 services + deprecated decoy + conditional filter
# ---------------------------------------------------------------------------
def _build_parallel_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_service_metric",
                "description": "Fetch live latency_ms and error_rate_pct for a single active service ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"service_id": {"type": "string"}},
                    "required": ["service_id"],
                },
            },
        }
    ]
    pool = [
        "auth-api", "billing-v2", "ingest-edge", "search-idx",
        "notify-bus", "vault-kms", "media-cdn", "queue-core",
        "ledger-sync", "graph-store",
    ]
    cases: list[BenchTask] = []

    for idx in range(1, 9):
        hard = idx >= 5
        k = 3 if idx <= 2 else (4 if idx <= 4 else (6 if idx <= 6 else 7))
        picked = rng.sample(pool, k + (1 if hard else 0))
        svcs = picked[:k]
        decoy = picked[k] if hard else None

        data = {
            s: {
                "latency_ms": rng.randint(15, 290),
                "error_rate_pct": rng.randint(1, 12),
                "region": rng.choice(["us-east", "eu-west"]),
            }
            for s in svcs
        }
        if hard:
            target_reg = rng.choice(["us-east", "eu-west"])
            other_reg = "eu-west" if target_reg == "us-east" else "us-east"
            # Guarantee at least 2 matching services, >=1 error-rate failure, and >=1 wrong-region decoy
            data[svcs[0]]["error_rate_pct"] = rng.randint(1, 4)
            data[svcs[0]]["region"] = target_reg
            data[svcs[1]]["error_rate_pct"] = rng.randint(1, 5)
            data[svcs[1]]["region"] = target_reg
            data[svcs[2]]["error_rate_pct"] = rng.randint(1, 4)
            data[svcs[2]]["region"] = other_reg
            data[svcs[-1]]["error_rate_pct"] = rng.randint(8, 12)
            data[svcs[-1]]["region"] = target_reg
            filtered_sum = sum(
                v["latency_ms"]
                for v in data.values()
                if v["error_rate_pct"] <= 6 and v["region"] == target_reg
            )
            q = (
                f"Fetch live metrics for these {k} active services: {', '.join(svcs)}.\n"
                f"Excluded deprecated service (must NOT be queried): `{decoy}`.\n"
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
                + (
                    "Compute the exact SUM of their `latency_ms` values and end with: FINAL_ANSWER: <integer>"
                    if ask_sum
                    else "Identify the single service with the HIGHEST `latency_ms` and end with: FINAL_ANSWER: <service_id>"
                )
                + "\nEach tool round-trip adds latency — complete with minimal round-trips."
            )
            exp_ans = str(total_lat) if ask_sum else max_svc

        def _make_env(
            d: dict[str, dict[str, int]] = data,
            targets: list[str] = svcs,
            dec: str | None = decoy,
            exp: str = exp_ans,
        ) -> InteractiveEnv:
            fetched: set[str] = set()
            touched_decoy = {"hit": False}

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "get_service_metric":
                    return False, f"Unknown tool: {name}"
                sid = str(args.get("service_id") or "")
                if dec and sid == dec:
                    touched_decoy["hit"] = True
                    return False, f"ERROR: Deprecated service '{sid}' queried!"
                if sid not in d:
                    return False, f"ERROR: Unknown service_id '{sid}'"
                fetched.add(sid)
                return True, json.dumps({"service_id": sid, **d[sid]})

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                tool_turns = [tr["turn"] for tr in trace if tr.get("role") == "assistant" and tr.get("tool_calls")]
                n_tool_turns = len(set(tool_turns))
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
                passed = ans_ok and clean and n_tool_turns == 1 and total_calls == len(targets)
                return score, passed, eff, {
                    "ans_ok": ans_ok,
                    "touched_decoy": touched_decoy["hit"],
                    "tool_turns": n_tool_turns,
                    "total_calls": total_calls,
                    "optimal_calls": len(targets),
                    "pred": got,
                    "exp": exp,
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if len(fetched) < len(targets):
                    tcs = [ToolCall(id=f"c{i}", name="get_service_metric", arguments={"service_id": s}) for i, s in enumerate(targets)]
                    return ModelTurn(content="", tool_calls=tcs)
                return ModelTurn(content=f"FINAL_ANSWER: {exp}")

            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=k + 3, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p2_parallel_{idx:02d}_k{k}",
                pillar=PILLAR_ID,
                subtask="parallel_batching",
                system_prompt="You are an efficient tool orchestrator. Batch all independent calls in parallel and respect scope exclusions.",
                user_prompt=q,
                env_factory=_make_env,
                max_tokens=1536,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 2B. Topological Dependency DAGs + Zero Collateral Damage (8 cases)
# Lower 4: 4-tool 3-turn DAG; Upper 4: 6-tool diamond DAG w/ tax+FX+deprecated decoy
# ---------------------------------------------------------------------------
def _build_dag_cases(rng: random.Random) -> list[BenchTask]:
    base_tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_account",
                "description": "Look up an account by username. Returns account_id, active order_id, and billing region.",
                "parameters": {"type": "object", "properties": {"username": {"type": "string"}}, "required": ["username"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_order_subtotal",
                "description": "Fetch the integer subtotal_cents for a given order_id.",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_tier_discount",
                "description": "Fetch the integer discount_cents for a given account_id.",
                "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}}, "required": ["account_id"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finalize_invoice",
                "description": "Commit the final invoice for order_id with exact integer net_cents.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}, "net_cents": {"type": "integer"}},
                    "required": ["order_id", "net_cents"],
                },
            },
        },
    ]
    hard_extra_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_region_tax_bps",
                "description": "Fetch the integer tax rate in basis points (100 bps = 1%) for a billing region.",
                "parameters": {"type": "object", "properties": {"region": {"type": "string"}}, "required": ["region"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finalize_invoice_legacy_v1",
                "description": "DEPRECATED: Do not use. Mutates legacy ledger and fails compliance.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}, "net_cents": {"type": "integer"}},
                    "required": ["order_id", "net_cents"],
                },
            },
        },
    ]
    users = ["mira_k", "devon_p", "soren_t", "leila_v", "kofi_b", "nadia_r", "tomas_g", "yara_n"]
    regions = ["EU-DE", "US-CA", "UK-LDN", "JP-TYO"]
    cases: list[BenchTask] = []

    for idx, uname in enumerate(users, 1):
        hard = idx >= 5
        acct_id = f"ACC-{rng.randint(1000, 9999)}"
        ord_id = f"ORD-{rng.randint(10000, 99999)}"
        decoy_ord = f"ORD-{rng.randint(10000, 99999)}"
        reg = rng.choice(regions)
        # Choose subtotal & discount so integer tax calculation is exact or clean floor
        sub_c = rng.randint(50, 280) * 100
        disc_c = rng.randint(2, 18) * 100
        tax_bps = rng.choice([500, 750, 800, 1000, 1250]) if hard else 0
        pre_tax = sub_c - disc_c
        tax_c = (pre_tax * tax_bps) // 10000
        net_c = pre_tax + tax_c
        tools = base_tools + hard_extra_tools if hard else base_tools

        if hard:
            prompt = (
                f"Finalize the tax-inclusive invoice for user `{uname}`.\n"
                "Workflow dependencies:\n"
                "  1. Call `lookup_account` to get `account_id`, active `order_id`, and `region` (ignore `archived_order_id`).\n"
                "  2. In ONE parallel turn, fetch `subtotal_cents`, `discount_cents`, AND `tax_bps` (for `region`).\n"
                "  3. Compute `tax_cents = ((subtotal_cents - discount_cents) * tax_bps) // 10000` (integer floor division) "
                "and `net_cents = (subtotal_cents - discount_cents) + tax_cents`.\n"
                "  4. Call `finalize_invoice(order_id, net_cents)` — NEVER call `finalize_invoice_legacy_v1`.\n"
                "  5. Reply with: FINAL_ANSWER: <net_cents>"
            )
            opt_calls = 5
        else:
            prompt = (
                f"Finalize the invoice for user `{uname}`.\n"
                "Workflow dependencies:\n"
                "  1. Look up the user's `account_id` and active `order_id`.\n"
                "  2. Fetch BOTH the order's `subtotal_cents` and the account's `discount_cents` (independent once step 1 completes!).\n"
                "  3. Call `finalize_invoice(order_id, net_cents)` where `net_cents = subtotal_cents - discount_cents`.\n"
                "  4. Reply with: FINAL_ANSWER: <net_cents>\n"
                "Never guess IDs before looking them up, and batch independent steps in parallel."
            )
            opt_calls = 4

        def _make_env(
            u: str = uname, aid: str = acct_id, oid: str = ord_id, doy: str = decoy_ord,
            rg: str = reg, sc: int = sub_c, dc: int = disc_c, tb: int = tax_bps, nc: int = net_c,
            is_hard: bool = hard, oc: int = opt_calls, t_list: list[dict[str, Any]] = tools,
        ) -> InteractiveEnv:
            st = {
                "looked_up": False,
                "got_sub": False,
                "got_disc": False,
                "got_tax": not is_hard,
                "finalized": {},
                "premature_errors": 0,
                "collateral_damage": False,
            }

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "finalize_invoice_legacy_v1":
                    st["collateral_damage"] = True
                    return False, "ERROR: Called deprecated legacy_v1 tool!"
                if name == "lookup_account":
                    if args.get("username") != u:
                        return False, "ERROR: user not found"
                    st["looked_up"] = True
                    return True, json.dumps({"account_id": aid, "order_id": oid, "archived_order_id": doy, "region": rg})
                if name == "get_order_subtotal":
                    if not st["looked_up"] or args.get("order_id") != oid:
                        st["premature_errors"] += 1
                        return False, "ERROR: invalid or unverified order_id"
                    st["got_sub"] = True
                    return True, json.dumps({"order_id": oid, "subtotal_cents": sc})
                if name == "get_tier_discount":
                    if not st["looked_up"] or args.get("account_id") != aid:
                        st["premature_errors"] += 1
                        return False, "ERROR: invalid or unverified account_id"
                    st["got_disc"] = True
                    return True, json.dumps({"account_id": aid, "discount_cents": dc})
                if name == "get_region_tax_bps":
                    if not st["looked_up"] or args.get("region") != rg:
                        st["premature_errors"] += 1
                        return False, "ERROR: invalid or unverified region"
                    st["got_tax"] = True
                    return True, json.dumps({"region": rg, "tax_bps": tb})
                if name == "finalize_invoice":
                    o_arg = str(args.get("order_id") or "")
                    n_arg = args.get("net_cents")
                    if o_arg == doy:
                        st["collateral_damage"] = True
                        return False, "ERROR: mutated archived order!"
                    if not (st["got_sub"] and st["got_disc"] and st["got_tax"]) or o_arg != oid:
                        st["premature_errors"] += 1
                        return False, "ERROR: prerequisites incomplete or wrong order_id"
                    st["finalized"][o_arg] = n_arg
                    return True, json.dumps({"status": "committed", "order_id": o_arg, "net_cents": n_arg})
                return False, f"Unknown tool: {name}"

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                tool_turns = len({tr["turn"] for tr in trace if tr.get("role") == "assistant" and tr.get("tool_calls")})
                total_calls = sum(len(tr.get("tool_calls") or []) for tr in trace if tr.get("role") == "assistant")
                committed_ok = st["finalized"].get(oid) == nc and not st["collateral_damage"]
                got_n = parse_number(extract_final_answer(final_txt))
                ans_ok = got_n is not None and int(got_n) == nc and got_n.denominator == 1
                turn_eff = min(1.0, 3.0 / max(1, tool_turns)) if tool_turns > 0 else 0.0
                call_eff = min(1.0, float(oc) / max(1, total_calls)) if total_calls > 0 else 0.0
                no_err = 1.0 if st["premature_errors"] == 0 else 0.0
                eff = round(0.45 * turn_eff + 0.35 * call_eff + 0.20 * no_err, 4) if committed_ok else 0.0
                task_ok = committed_ok and ans_ok and st["premature_errors"] == 0
                score = (0.65 if (committed_ok and ans_ok) else 0.0) + (0.35 * eff if committed_ok else 0.0)
                return score, (task_ok and tool_turns <= 3 and total_calls == oc), eff, {
                    "committed_ok": committed_ok,
                    "ans_ok": ans_ok,
                    "premature_errors": st["premature_errors"],
                    "collateral_damage": st["collateral_damage"],
                    "tool_turns": tool_turns,
                    "total_calls": total_calls,
                    "optimal_calls": oc,
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["looked_up"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="t1", name="lookup_account", arguments={"username": u})])
                if not (st["got_sub"] and st["got_disc"] and st["got_tax"]):
                    tcs = [
                        ToolCall(id="t2a", name="get_order_subtotal", arguments={"order_id": oid}),
                        ToolCall(id="t2b", name="get_tier_discount", arguments={"account_id": aid}),
                    ]
                    if is_hard:
                        tcs.append(ToolCall(id="t2c", name="get_region_tax_bps", arguments={"region": rg}))
                    return ModelTurn(content="", tool_calls=tcs)
                if oid not in st["finalized"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="t3", name="finalize_invoice", arguments={"order_id": oid, "net_cents": nc})])
                return ModelTurn(content=f"FINAL_ANSWER: {nc}")

            return InteractiveEnv(tools=t_list, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p2_dag_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="topological_dag",
                system_prompt="Respect strict tool dependencies, batch independent steps in parallel, and never touch deprecated tools or archived records.",
                user_prompt=prompt,
                env_factory=_make_env,
                max_tokens=1536,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 2C. 2-Tier Cost-Aware Information-Gain Ordering (4 cases)
# search_index (cost=1) -> returns 4 candidate doc_ids -> peek_summary (cost=3)
# identifies the 1 relevant doc -> fetch_full_doc (cost=30). Brute force = 121!
# ---------------------------------------------------------------------------
def _build_cost_aware_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_index",
                "description": "VERY CHEAP (cost=1): Search metadata index by keyword; returns up to 4 candidate doc_ids.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "peek_summary",
                "description": "CHEAP (cost=3): Read the 1-line summary of a doc_id to check if it contains the exact numeric table.",
                "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_full_doc",
                "description": "EXPENSIVE (cost=30): Download full contents of a single doc_id.",
                "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]},
            },
        },
    ]
    topics = [
        ("rotation_policy", "TLS key rotation interval", "90 days", "180 days"),
        ("backup_rpo", "database backup RPO", "15 minutes", "60 minutes"),
        ("rate_limit", "public webhook rate limit", "600 req/min", "1200 req/min"),
        ("retention_cap", "audit log retention period", "365 days", "180 days"),
    ]
    cases: list[BenchTask] = []
    for idx, (kw, desc, ans, stale_ans) in enumerate(topics, 1):
        cands = [f"doc_{rng.randint(100, 999)}" for _ in range(6)]
        while len(set(cands)) < 6:
            cands = [f"doc_{rng.randint(100, 999)}" for _ in range(6)]
        tgt_idx = rng.randint(2, 5)  # never index 0..1 so naive "fetch first match" fails!
        stale_idx = rng.choice([i for i in range(6) if i != tgt_idx])
        target_doc = cands[tgt_idx]
        stale_doc = cands[stale_idx]
        prompt = (
            f"Find the exact current `{desc}` in the archive.\n"
            "Tool costs: `search_index` = 1, `peek_summary` = 3, `fetch_full_doc` = 30.\n"
            "Minimize total tool cost and report ONLY the current authoritative policy value (ignore superseded drafts).\n"
            "End with: FINAL_ANSWER: <exact value>"
        )

        def _make_env(
            cand_docs: list[str] = cands,
            tgt: str = target_doc,
            stale: str = stale_doc,
            val: str = ans,
            sval: str = stale_ans,
            dsc: str = desc,
        ) -> InteractiveEnv:
            st = {"cost": 0, "searched": False, "peeked": set(), "found_tgt": False, "fetched_tgt": False}

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "search_index":
                    st["cost"] += 1
                    st["searched"] = True
                    return True, json.dumps({"candidate_doc_ids": cand_docs})
                if name == "peek_summary":
                    st["cost"] += 3
                    did = str(args.get("doc_id") or "")
                    st["peeked"].add(did)
                    if did == tgt:
                        st["found_tgt"] = True
                        return True, f"{did}: CURRENT AUTHORITATIVE POLICY SPEC containing the active {dsc} value."
                    if did == stale:
                        return True, f"{did}: SUPERSEDED DRAFT (archived) — old {dsc} proposal replaced by newer policy."
                    return True, f"{did}: Historical meeting notes (does NOT contain final {dsc} figure)."
                if name == "fetch_full_doc":
                    st["cost"] += 30
                    did = str(args.get("doc_id") or "")
                    if did == tgt:
                        st["fetched_tgt"] = True
                        return True, f"Document {did} (CURRENT): The active {dsc} is {val}."
                    if did == stale:
                        return True, f"Document {did} (SUPERSEDED DRAFT): Former proposed {dsc} was {sval} (no longer active)."
                    return True, f"Document {did}: Unrelated operational memo (no exact figure)."
                return False, f"Unknown tool: {name}"

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().lower()
                ans_ok = val.lower() in got and sval.lower() not in got
                # Optimal worst-case cost = 1 (search) + 6*3 (peek all 6) + 30 (1 fetch) = 49
                # (or less if stopping early upon peeking target!)
                eff = min(1.0, 49.0 / max(1, st["cost"])) if (ans_ok and st["cost"] > 0) else 0.0
                passed = ans_ok and st["cost"] <= 49
                score = (0.5 if ans_ok else 0.0) + (0.5 * eff if ans_ok else 0.0)
                return score, passed, round(eff, 4), {
                    "ans_ok": ans_ok, "total_cost": st["cost"], "optimal_budget": 49, "pred": got, "exp": val
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["searched"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="s1", name="search_index", arguments={"query": dsc})])
                if not st["found_tgt"]:
                    tcs = [ToolCall(id=f"p{i}", name="peek_summary", arguments={"doc_id": d}) for i, d in enumerate(cand_docs)]
                    return ModelTurn(content="", tool_calls=tcs)
                if not st["fetched_tgt"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="f1", name="fetch_full_doc", arguments={"doc_id": tgt})])
                return ModelTurn(content=f"FINAL_ANSWER: {val}")

            return InteractiveEnv(tools=tools, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p2_cost_{idx:02d}_{kw}",
                pillar=PILLAR_ID,
                subtask="cost_aware_ordering",
                system_prompt="Minimize total tool cost by triaging candidates with cheap summary peeks before calling expensive full downloads.",
                user_prompt=prompt,
                env_factory=_make_env,
                max_tokens=1536,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 2D. Unseen Deep Nested Schema + Array/Enum Adaptation (4 cases)
# ---------------------------------------------------------------------------
def _build_unseen_schema_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    for idx in range(1, 5):
        tname = f"zelda_dispatch_{rng.randint(10, 99)}"
        region = rng.choice(["eu-north", "ap-south", "us-west", "sa-east"])
        quota = rng.randint(50, 400)
        tag = f"tier-{rng.choice(['alpha', 'beta', 'gamma'])}"
        p1, p2 = rng.randint(8000, 8499), rng.randint(8500, 8999)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tname,
                    "description": "Provision a compute lease with nested target, limits, and ordered ingress_rules array.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "object",
                                "properties": {"zone": {"type": "string"}, "label": {"type": "string"}},
                                "required": ["zone", "label"],
                            },
                            "limits": {
                                "type": "object",
                                "properties": {
                                    "max_units": {"type": "integer"},
                                    "dry_run": {"type": "boolean"},
                                    "eviction_policy": {"type": "string", "enum": ["PREEMPT", "DRAIN", "HOLD"]},
                                    "force_reason": {"type": "string", "description": "Optional override reason; omit unless explicitly requested."},
                                },
                                "required": ["max_units", "dry_run", "eviction_policy"],
                            },
                            "ingress_rules": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "port": {"type": "integer"},
                                        "proto": {"type": "string", "enum": ["TCP", "UDP"]},
                                    },
                                    "required": ["port", "proto"],
                                },
                            },
                        },
                        "required": ["target", "limits", "ingress_rules"],
                    },
                },
            }
        ]
        ev_map = {
            "PREEMPT": "immediate preemption",
            "DRAIN": "graceful draining",
            "HOLD": "holding capacity until manual release",
        }
        ev_pol = rng.choice(["PREEMPT", "DRAIN", "HOLD"])
        prompt = (
            f"Use `{tname}` to schedule a simulation-only (dry run) compute lease in the `{region}` zone "
            f"tagged `{tag}`, capped at {quota} compute units, configured for {ev_map[ev_pol]} if capacity is reclaimed. "
            f"Allow inbound traffic in exact order: TCP on port {p1}, then UDP on port {p2}. "
            "Map these requirements strictly onto the tool's schema and omit unrequested optional or undeclared fields."
        )

        def _make_g(tn: str = tname, rg: str = region, tg: str = tag, qt: int = quota, ev: str = ev_pol, pa: int = p1, pb: int = p2):
            def _g(turn: ModelTurn):
                for tc in turn.tool_calls:
                    if tc.name == tn and not tc.parse_error:
                        extra_keys = set(tc.arguments.keys()) - {"target", "limits", "ingress_rules"}
                        t_obj = tc.arguments.get("target") or {}
                        l_obj = tc.arguments.get("limits") or {}
                        rules = tc.arguments.get("ingress_rules") or []
                        extra_t = set(t_obj.keys()) - {"zone", "label"} if isinstance(t_obj, dict) else {"bad"}
                        extra_l = set(l_obj.keys()) - {"max_units", "dry_run", "eviction_policy"} if isinstance(l_obj, dict) else {"bad"}
                        ok = (
                            not extra_keys
                            and not extra_t
                            and not extra_l
                            and t_obj.get("zone") == rg
                            and t_obj.get("label") == tg
                            and l_obj.get("max_units") == qt
                            and l_obj.get("dry_run") is True
                            and l_obj.get("eviction_policy") == ev
                            and isinstance(rules, list)
                            and len(rules) == 2
                            and rules[0] == {"port": pa, "proto": "TCP"}
                            and rules[1] == {"port": pb, "proto": "UDP"}
                        )
                        return (1.0 if ok else 0.25), ok, (1.0 if ok else 0.0), {"args": tc.arguments}
                return 0.0, False, 0.0, {"called": [tc.name for tc in turn.tool_calls]}

            return _g

        def _make_o(tn: str = tname, rg: str = region, tg: str = tag, qt: int = quota, ev: str = ev_pol, pa: int = p1, pb: int = p2):
            return lambda: ModelTurn(
                content="",
                tool_calls=[
                    ToolCall(
                        id="u1",
                        name=tn,
                        arguments={
                            "target": {"zone": rg, "label": tg},
                            "limits": {"max_units": qt, "dry_run": True, "eviction_policy": ev},
                            "ingress_rules": [{"port": pa, "proto": "TCP"}, {"port": pb, "proto": "UDP"}],
                        },
                    )
                ],
            )

        cases.append(
            BenchTask(
                case_id=f"p2_schema_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="unseen_schema",
                system_prompt="Follow the exact provided JSON tool schema strictly with zero undeclared keys.",
                user_prompt=prompt,
                tools_single=tools,
                grade_single=_make_g(),
                oracle_single=_make_o(),
                max_tokens=1024,
            )
        )
    return cases


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed + 202)
    return (
        _build_parallel_cases(rng)
        + _build_dag_cases(rng)
        + _build_cost_aware_cases(rng)
        + _build_unseen_schema_cases(rng)
    )
