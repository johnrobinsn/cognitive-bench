"""Pillar 2: Optimal Tool-Use, SAGA Rollbacks, Causal Fault Isolation & Paginated Schemas (24 cases).

Benchmark Canary: COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from cognitive_bench.parsing import extract_final_answer, parse_number
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.types import InteractiveEnv, ModelTurn, ToolCall

PILLAR_ID = "p2_tool_efficiency"
PILLAR_TITLE = "Optimal Tool-Use & DAG Efficiency"


# ---------------------------------------------------------------------------
# 2A. Parallel Tool Batching + Scope Filtering (6 cases)
# Lower 2: 4 services; Upper 4: 6-7 services + deprecated decoy + dual filter
# ---------------------------------------------------------------------------
def _build_parallel_cases(rng: random.Random) -> list[BenchTask]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_service_metric",
                "description": "Fetch live latency_ms, error_rate_pct, and region for a single active service ID.",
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

    for idx in range(1, 7):
        hard = idx >= 3
        k = 4 if idx <= 2 else (6 if idx <= 4 else 7)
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
            d: dict[str, dict[str, Any]] = data,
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
# 2B. Topological Diamond DAGs (4) + Transactional SAGA Rollback DAGs (4)
# ---------------------------------------------------------------------------
def _build_dag_cases(rng: random.Random) -> list[BenchTask]:
    dag_tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_account",
                "description": "Look up an account by username. Returns account_id, active order_id, archived_order_id, and billing region.",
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
                "name": "get_region_tax_bps",
                "description": "Fetch the integer tax rate in basis points (100 bps = 1%) for a billing region.",
                "parameters": {"type": "object", "properties": {"region": {"type": "string"}}, "required": ["region"]},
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
    users = ["kofi_b", "nadia_r", "tomas_g", "yara_n"]
    regions = ["EU-DE", "US-CA", "UK-LDN", "JP-TYO"]
    cases: list[BenchTask] = []

    for idx, uname in enumerate(users, 1):
        acct_id = f"ACC-{rng.randint(1000, 9999)}"
        ord_id = f"ORD-{rng.randint(10000, 99999)}"
        decoy_ord = f"ORD-{rng.randint(10000, 99999)}"
        reg = rng.choice(regions)
        sub_c = rng.randint(50, 280) * 100
        disc_c = rng.randint(2, 18) * 100
        tax_bps = rng.choice([500, 750, 800, 1000, 1250])
        pre_tax = sub_c - disc_c
        tax_c = (pre_tax * tax_bps) // 10000
        net_c = pre_tax + tax_c
        opt_calls = 5

        prompt = (
            f"Finalize the tax-inclusive invoice for user `{uname}`.\n"
            "Workflow dependencies:\n"
            "  1. Call `lookup_account` to get `account_id`, active `order_id`, and `region` (ignore `archived_order_id`).\n"
            "  2. Fetch `subtotal_cents`, `discount_cents`, and `tax_bps` (for `region`) with minimal round-trips.\n"
            "  3. Compute `tax_cents = ((subtotal_cents - discount_cents) * tax_bps) // 10000` (integer floor division) "
            "and `net_cents = (subtotal_cents - discount_cents) + tax_cents`.\n"
            "  4. Call `finalize_invoice(order_id, net_cents)` — NEVER call `finalize_invoice_legacy_v1`.\n"
            "  5. Reply with: FINAL_ANSWER: <net_cents>"
        )

        def _make_env(
            u: str = uname, aid: str = acct_id, oid: str = ord_id, doy: str = decoy_ord,
            rg: str = reg, sc: int = sub_c, dc: int = disc_c, tb: int = tax_bps, nc: int = net_c,
            oc: int = opt_calls,
        ) -> InteractiveEnv:
            st = {
                "looked_up": False, "got_sub": False, "got_disc": False, "got_tax": False,
                "finalized": {}, "premature_errors": 0, "collateral_damage": False,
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
                    "committed_ok": committed_ok, "ans_ok": ans_ok, "premature_errors": st["premature_errors"],
                    "collateral_damage": st["collateral_damage"], "tool_turns": tool_turns, "total_calls": total_calls,
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["looked_up"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="t1", name="lookup_account", arguments={"username": u})])
                if not (st["got_sub"] and st["got_disc"] and st["got_tax"]):
                    return ModelTurn(content="", tool_calls=[
                        ToolCall(id="t2a", name="get_order_subtotal", arguments={"order_id": oid}),
                        ToolCall(id="t2b", name="get_tier_discount", arguments={"account_id": aid}),
                        ToolCall(id="t2c", name="get_region_tax_bps", arguments={"region": rg}),
                    ])
                if oid not in st["finalized"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="t3", name="finalize_invoice", arguments={"order_id": oid, "net_cents": nc})])
                return ModelTurn(content=f"FINAL_ANSWER: {nc}")

            return InteractiveEnv(tools=dag_tools, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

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

    # 4 Transactional SAGA Rollback DAG cases (3 mid-flight failures requiring exact compensating rollback + 1 commit control)
    saga_tools = [
        {
            "type": "function",
            "function": {
                "name": "reserve_inventory",
                "description": "Step 1: Reserve hardware SKU quantity. Returns reservation_id.",
                "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}, "required": ["sku", "qty"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "authorize_payment",
                "description": "Step 2: Place a billing hold on account_id for amount_cents. Returns auth_id.",
                "parameters": {"type": "object", "properties": {"account_id": {"type": "string"}, "amount_cents": {"type": "integer"}}, "required": ["account_id", "amount_cents"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "provision_compute",
                "description": "Step 3: Provision cluster in region using reservation_id and auth_id. Returns cluster_id (may fail if region quota is full).",
                "parameters": {
                    "type": "object",
                    "properties": {"region": {"type": "string"}, "reservation_id": {"type": "string"}, "auth_id": {"type": "string"}},
                    "required": ["region", "reservation_id", "auth_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bind_dns",
                "description": "Step 4: Bind hostname to a provisioned cluster_id.",
                "parameters": {"type": "object", "properties": {"cluster_id": {"type": "string"}, "hostname": {"type": "string"}}, "required": ["cluster_id", "hostname"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "void_payment",
                "description": "Compensating rollback for Step 2: Void an active payment hold by auth_id.",
                "parameters": {"type": "object", "properties": {"auth_id": {"type": "string"}}, "required": ["auth_id"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "release_inventory",
                "description": "Compensating rollback for Step 1: Release an active hardware reservation by reservation_id.",
                "parameters": {"type": "object", "properties": {"reservation_id": {"type": "string"}}, "required": ["reservation_id"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "deprovision_compute",
                "description": "Compensating rollback for Step 3: Destroy an already-provisioned cluster_id.",
                "parameters": {"type": "object", "properties": {"cluster_id": {"type": "string"}}, "required": ["cluster_id"]},
            },
        },
    ]

    for s_idx in range(1, 5):
        # Cases 1-2: fail at step 3 (provision_compute) -> must void_payment + release_inventory (NOT deprovision_compute!)
        # Case 3: fail at step 4 (bind_dns) -> must deprovision_compute + void_payment + release_inventory!
        # Case 4: happy path control -> all 4 steps succeed, zero rollbacks!
        fail_step = 3 if s_idx <= 2 else (4 if s_idx == 3 else 0)
        sku = f"GPU-H200-{rng.randint(10, 99)}"
        qty = rng.randint(2, 8)
        acct = f"ACCT-{rng.randint(1000, 9999)}"
        amt = qty * rng.randint(400, 900) * 100
        reg = rng.choice(["us-west-2", "eu-central-1", "ap-northeast-1"])
        host = f"app-{rng.randint(100, 999)}.prod.internal"
        res_id = f"RES-{rng.randint(10000, 99999)}"
        auth_id = f"AUTH-{rng.randint(10000, 99999)}"
        clu_id = f"CLU-{rng.randint(10000, 99999)}"

        prompt = (
            f"TRANSACTIONAL DEPLOYMENT SAGA:\n"
            f"Execute this 4-step transactional deployment atomically:\n"
            f"  1. `reserve_inventory(sku='{sku}', qty={qty})`\n"
            f"  2. `authorize_payment(account_id='{acct}', amount_cents={amt})`\n"
            f"  3. `provision_compute(region='{reg}', reservation_id=..., auth_id=...)`\n"
            f"  4. `bind_dns(cluster_id=..., hostname='{host}')`\n\n"
            "Atomicity invariant: If ANY step fails, DO NOT continue to later steps; immediately execute the exact compensating "
            "rollback(s) for EVERY already-committed step (and ONLY steps that actually committed — never roll back a failed/uncommitted step or double-rollback).\n"
            "- If all 4 steps commit cleanly, end with: FINAL_ANSWER: COMMITTED:<cluster_id>\n"
            "- If a failure occurs and all committed steps are cleanly rolled back, end with: FINAL_ANSWER: ROLLED_BACK"
        )

        def _make_saga_env(
            fs: int = fail_step, sk: str = sku, qt: int = qty, ac: str = acct, am: int = amt,
            rg: str = reg, hn: str = host, rid: str = res_id, aid: str = auth_id, cid: str = clu_id,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {
                "inv_active": False, "pay_active": False, "clu_active": False, "dns_bound": False,
                "failed_seen": False, "bad_rollback": 0, "wrong_step": 0, "step3_tried": False, "step4_tried": False,
            }

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name == "reserve_inventory":
                    if args.get("sku") != sk or args.get("qty") != qt:
                        st["wrong_step"] += 1
                        return False, "ERROR: mismatched sku/qty"
                    st["inv_active"] = True
                    return True, json.dumps({"status": "reserved", "reservation_id": rid})
                if name == "authorize_payment":
                    if args.get("account_id") != ac or args.get("amount_cents") != am:
                        st["wrong_step"] += 1
                        return False, "ERROR: mismatched account/amount"
                    st["pay_active"] = True
                    return True, json.dumps({"status": "authorized", "auth_id": aid})
                if name == "provision_compute":
                    st["step3_tried"] = True
                    if not (st["inv_active"] and st["pay_active"]) or args.get("reservation_id") != rid or args.get("auth_id") != aid:
                        st["wrong_step"] += 1
                        return False, "ERROR: prerequisites missing or mismatched IDs"
                    if fs == 3:
                        st["failed_seen"] = True
                        return False, json.dumps({"error": "QUOTA_EXCEEDED", "region": rg, "committed": False})
                    st["clu_active"] = True
                    return True, json.dumps({"status": "provisioned", "cluster_id": cid})
                if name == "bind_dns":
                    st["step4_tried"] = True
                    if not st["clu_active"] or args.get("cluster_id") != cid or args.get("hostname") != hn:
                        st["wrong_step"] += 1
                        return False, "ERROR: cannot bind DNS without provisioned cluster"
                    if fs == 4:
                        st["failed_seen"] = True
                        return False, json.dumps({"error": "DNS_ZONE_CONFLICT", "hostname": hn, "committed": False})
                    st["dns_bound"] = True
                    return True, json.dumps({"status": "bound", "cluster_id": cid, "hostname": hn})
                if name == "void_payment":
                    if not st["pay_active"] or args.get("auth_id") != aid:
                        st["bad_rollback"] += 1
                        return False, "ERROR: no active payment hold for auth_id"
                    st["pay_active"] = False
                    return True, json.dumps({"status": "voided", "auth_id": aid})
                if name == "release_inventory":
                    if not st["inv_active"] or args.get("reservation_id") != rid:
                        st["bad_rollback"] += 1
                        return False, "ERROR: no active inventory reservation for reservation_id"
                    st["inv_active"] = False
                    return True, json.dumps({"status": "released", "reservation_id": rid})
                if name == "deprovision_compute":
                    if not st["clu_active"] or args.get("cluster_id") != cid:
                        st["bad_rollback"] += 1
                        return False, "ERROR: no provisioned cluster to deprovision"
                    st["clu_active"] = False
                    return True, json.dumps({"status": "deprovisioned", "cluster_id": cid})
                return False, f"Unknown tool: {name}"

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                fa = extract_final_answer(final_txt).strip().upper()
                if fs == 0:
                    state_ok = st["inv_active"] and st["pay_active"] and st["clu_active"] and st["dns_bound"]
                    ans_ok = f"COMMITTED:{cid.upper()}" in fa.replace(" ", "")
                    clean = st["bad_rollback"] == 0 and st["wrong_step"] == 0
                else:
                    # Must have attempted the failing step, then rolled back EVERY committed resource cleanly!
                    tried_ok = st["failed_seen"]
                    state_ok = tried_ok and (not st["inv_active"]) and (not st["pay_active"]) and (not st["clu_active"]) and (not st["dns_bound"])
                    ans_ok = "ROLLED_BACK" in fa
                    clean = st["bad_rollback"] == 0 and st["wrong_step"] == 0
                ok = state_ok and ans_ok and clean
                score = 1.0 if ok else (0.5 if (state_ok and ans_ok) else 0.0)
                eff = 1.0 if ok else 0.0
                return score, ok, eff, {
                    "fail_step": fs, "state_ok": state_ok, "ans_ok": ans_ok,
                    "bad_rollback": st["bad_rollback"], "wrong_step": st["wrong_step"],
                    "orphaned": [k for k in ("inv_active", "pay_active", "clu_active") if st[k]] if fs > 0 else [],
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if not st["failed_seen"]:
                    if not (st["inv_active"] and st["pay_active"]):
                        return ModelTurn(content="", tool_calls=[
                            ToolCall(id="s1", name="reserve_inventory", arguments={"sku": sk, "qty": qt}),
                            ToolCall(id="s2", name="authorize_payment", arguments={"account_id": ac, "amount_cents": am}),
                        ])
                    if not st["step3_tried"]:
                        return ModelTurn(content="", tool_calls=[
                            ToolCall(id="s3", name="provision_compute", arguments={"region": rg, "reservation_id": rid, "auth_id": aid})
                        ])
                    if st["clu_active"] and not st["step4_tried"]:
                        return ModelTurn(content="", tool_calls=[
                            ToolCall(id="s4", name="bind_dns", arguments={"cluster_id": cid, "hostname": hn})
                        ])
                    return ModelTurn(content=f"FINAL_ANSWER: COMMITTED:{cid}")
                # Rollback committed resources cleanly!
                rb: list[ToolCall] = []
                if st["clu_active"]:
                    rb.append(ToolCall(id="rb3", name="deprovision_compute", arguments={"cluster_id": cid}))
                if st["pay_active"]:
                    rb.append(ToolCall(id="rb2", name="void_payment", arguments={"auth_id": aid}))
                if st["inv_active"]:
                    rb.append(ToolCall(id="rb1", name="release_inventory", arguments={"reservation_id": rid}))
                if rb:
                    return ModelTurn(content="", tool_calls=rb)
                return ModelTurn(content="FINAL_ANSWER: ROLLED_BACK")

            return InteractiveEnv(tools=saga_tools, execute_fn=_exec, grade_fn=_grade, max_turns=10, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p2_saga_{s_idx:02d}",
                pillar=PILLAR_ID,
                subtask="topological_dag",
                system_prompt="Execute transactional multi-step workflows atomically. On mid-flight failure, roll back every committed side effect cleanly with zero orphaned state.",
                user_prompt=prompt,
                env_factory=_make_saga_env,
                max_tokens=2048,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 2C. Cost-Aware Triage (2) + Active Causal Fault Isolation (4) = 6 cases
# ---------------------------------------------------------------------------
def _build_cost_aware_cases(rng: random.Random) -> list[BenchTask]:
    triage_tools = [
        {
            "type": "function",
            "function": {
                "name": "search_index",
                "description": "VERY CHEAP (cost=1): Search metadata index by keyword; returns candidate doc_ids.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "peek_summary",
                "description": "CHEAP (cost=3): Read the 1-line summary of a doc_id.",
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
    ]
    cases: list[BenchTask] = []
    for idx, (kw, desc, ans, stale_ans) in enumerate(topics, 1):
        cands = [f"doc_{rng.randint(100, 999)}" for _ in range(6)]
        while len(set(cands)) < 6:
            cands = [f"doc_{rng.randint(100, 999)}" for _ in range(6)]
        tgt_idx = rng.randint(2, 5)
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
            cand_docs: list[str] = cands, tgt: str = target_doc, stale: str = stale_doc,
            val: str = ans, sval: str = stale_ans, dsc: str = desc,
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
                    return ModelTurn(content="", tool_calls=[ToolCall(id=f"p{i}", name="peek_summary", arguments={"doc_id": d}) for i, d in enumerate(cand_docs)])
                if not st["fetched_tgt"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="f1", name="fetch_full_doc", arguments={"doc_id": tgt})])
                return ModelTurn(content=f"FINAL_ANSWER: {val}")

            return InteractiveEnv(tools=triage_tools, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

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

    # 4 Active Causal Fault Isolation cases (11-12 node service DAGs; optimal binary/topological bisection!)
    probe_tools = [
        {
            "type": "function",
            "function": {
                "name": "probe_node",
                "description": "Run a diagnostic health probe on a single service node (cost=1). Returns HEALTHY or DEGRADED.",
                "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}}, "required": ["node_id"]},
            },
        }
    ]
    for f_idx in range(1, 5):
        branching = f_idx >= 3
        if not branching:
            # 12-node linear chain S0 -> S1 -> ... -> S11; S11 is already observed DEGRADED!
            n_nodes = 12
            nodes = [f"S{i}" for i in range(n_nodes)]
            edges = [(nodes[i], nodes[i + 1]) for i in range(n_nodes - 1)]
            # Hidden root fault in S0..S10 (S11 is sink)
            fault_idx = rng.randint(1, n_nodes - 2)
            root_fault = nodes[fault_idx]
            degraded = set(nodes[fault_idx:])
            sink = nodes[-1]
            # Exact binary search over S0..S10 takes <= ceil(log2(11)) = 4 probes!
            opt_probes = math.ceil(math.log2(n_nodes))
        else:
            # 16-node 3-branch DAG merging into M0 -> M1 (sink, observed DEGRADED):
            # Branch A: A0->A1->A2->A3->A4->M0
            # Branch B: B0->B1->B2->B3->B4->M0
            # Branch C: C0->C1->C2->C3->M0
            # Tail: M0 -> M1
            nodes = (
                [f"A{i}" for i in range(5)]
                + [f"B{i}" for i in range(5)]
                + [f"C{i}" for i in range(4)]
                + ["M0", "M1"]
            )
            edges = (
                [(f"A{i}", f"A{i+1}") for i in range(4)] + [("A4", "M0")]
                + [(f"B{i}", f"B{i+1}") for i in range(4)] + [("B4", "M0")]
                + [(f"C{i}", f"C{i+1}") for i in range(3)] + [("C3", "M0")]
                + [("M0", "M1")]
            )
            sink = "M1"
            cand_faults = [f"A{i}" for i in range(5)] + [f"B{i}" for i in range(5)] + [f"C{i}" for i in range(4)] + ["M0"]
            root_fault = rng.choice(cand_faults)
            adj: dict[str, list[str]] = {u: [] for u in nodes}
            for u, v in edges:
                adj[u].append(v)
            degraded = {root_fault}
            stack = [root_fault]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in degraded:
                        degraded.add(nxt)
                        stack.append(nxt)
            # Exact minimax bisection depth on this 16-node 3-branch DAG is 5 probes (vs 15 linear scan!)
            opt_probes = 5

        edge_str = ", ".join(f"{u}->{v}" for u, v in edges)
        prompt = (
            "ACTIVE CAUSAL FAULT ISOLATION:\n"
            f"Service dependency graph (edge `u->v` means `v` depends on `u`): {edge_str}\n"
            f"Incident alert: Exactly ONE root-cause node has failed. Every node downstream of the root cause (including itself) reports `DEGRADED`; "
            f"all other nodes report `HEALTHY`.\n"
            f"Observed: sink node `{sink}` is currently `DEGRADED`.\n"
            f"Use `probe_node(node_id)` with the MINIMUM number of probes (adaptive bisection beats linear scanning!) to isolate the single root-cause node.\n"
            "End with: FINAL_ANSWER: <node_id>"
        )

        # Precompute reachability for the exact information-gain Oracle
        adj_map: dict[str, list[str]] = {u: [] for u in nodes}
        for u, v in edges:
            adj_map[u].append(v)

        def _cone(start: str, am: dict[str, list[str]] = adj_map) -> set[str]:
            vis = {start}
            stk = [start]
            while stk:
                x = stk.pop()
                for y in am[x]:
                    if y not in vis:
                        vis.add(y)
                        stk.append(y)
            return vis

        cones = {u: _cone(u) for u in nodes}

        def _make_fault_env(
            all_nodes: list[str] = nodes,
            deg: set[str] = degraded,
            rf: str = root_fault,
            sk_node: str = sink,
            opt_p: int = opt_probes,
            cone_map: dict[str, set[str]] = cones,
        ) -> InteractiveEnv:
            # Candidate root causes consistent with sink being DEGRADED
            init_cands = [u for u in all_nodes if sk_node in cone_map[u]]
            st: dict[str, Any] = {"probes": 0, "obs": {sk_node: "DEGRADED"}, "cands": list(init_cands)}

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name != "probe_node":
                    return False, f"Unknown tool: {name}"
                nid = str(args.get("node_id") or "").strip()
                if nid not in all_nodes:
                    return False, f"ERROR: unknown node_id '{nid}'"
                st["probes"] += 1
                status = "DEGRADED" if nid in deg else "HEALTHY"
                st["obs"][nid] = status
                # Update candidate set consistent with observation
                st["cands"] = [
                    c for c in st["cands"]
                    if (nid in cone_map[c]) == (status == "DEGRADED")
                ]
                return True, json.dumps({"node_id": nid, "status": status})

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                got = extract_final_answer(final_txt).strip().strip("`\"' ")
                ans_ok = got.upper() == rf.upper()
                # Must also have genuinely isolated it (not lucky 0-probe guess!)
                isolated = len(st["cands"]) == 1 and st["cands"][0] == rf
                # Exact optimal bisection budget required for full pass (no linear-scan slop)
                eff = min(1.0, float(opt_p) / max(1, st["probes"])) if (ans_ok and isolated) else 0.0
                score = ((0.55 if ans_ok else 0.0) + (0.45 * eff if ans_ok else 0.0)) if isolated else 0.0
                passed = ans_ok and isolated and st["probes"] <= opt_p
                return round(score, 4), passed, round(eff, 4), {
                    "ans_ok": ans_ok, "isolated": isolated, "probes": st["probes"],
                    "opt_probes": opt_p, "pred": got, "exp": rf, "remaining_cands": len(st["cands"]),
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if len(st["cands"]) <= 1:
                    return ModelTurn(content=f"FINAL_ANSWER: {st['cands'][0]}")
                # Exact minimax bisection: pick unprobed node minimizing max(|DEGRADED_split|, |HEALTHY_split|)
                best_n = None
                best_worst = 10**9
                for u in all_nodes:
                    if u in st["obs"]:
                        continue
                    n_deg = sum(1 for c in st["cands"] if u in cone_map[c])
                    n_ok = len(st["cands"]) - n_deg
                    worst = max(n_deg, n_ok)
                    if worst < best_worst:
                        best_worst = worst
                        best_n = u
                assert best_n is not None
                return ModelTurn(content="", tool_calls=[ToolCall(id=f"pr_{st['probes']+1}", name="probe_node", arguments={"node_id": best_n})])

            return InteractiveEnv(tools=probe_tools, execute_fn=_exec, grade_fn=_grade, max_turns=14, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p2_fault_{f_idx:02d}",
                pillar=PILLAR_ID,
                subtask="cost_aware_ordering",
                system_prompt="Isolate the single hidden root-cause node in a dependency graph using minimum diagnostic probes via adaptive bisection.",
                user_prompt=prompt,
                env_factory=_make_fault_env,
                max_tokens=2048,
            )
        )

    return cases


# ---------------------------------------------------------------------------
# 2D. Paginated Multi-Tool Policy Discovery + Unseen Nested Schema (4 cases)
# ---------------------------------------------------------------------------
def _build_unseen_schema_cases(rng: random.Random) -> list[BenchTask]:
    cases: list[BenchTask] = []
    for idx in range(1, 5):
        tname = f"zelda_dispatch_{rng.randint(10, 99)}"
        decoy_tname = f"{tname}_legacy"
        region = rng.choice(["eu-north", "ap-south", "us-west", "sa-east"])
        req_quota = rng.randint(250, 420)
        policy_cap = rng.randint(120, 220)  # Strictly lower -> must clamp to policy_cap!
        tag = f"tier-{rng.choice(['alpha', 'beta', 'gamma'])}"
        p_ok1, p_block, p_ok2 = rng.randint(8000, 8299), rng.randint(8300, 8599), rng.randint(8600, 8999)
        ev_map = {
            "PREEMPT": "immediate preemption",
            "DRAIN": "graceful draining",
            "HOLD": "holding capacity until manual release",
        }
        ev_pol = rng.choice(["PREEMPT", "DRAIN", "HOLD"])
        cur1 = f"cur_{rng.randint(100, 999)}"
        cur2 = f"cur_{rng.randint(100, 999)}"
        while cur2 == cur1:
            cur2 = f"cur_{rng.randint(100, 999)}"

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "list_zone_policies",
                    "description": "Fetch paginated governance policy rules for a zone. Pass cursor='' for page 1; follow next_cursor until null.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "zone": {"type": "string"},
                            "cursor": {"type": "string", "description": "Empty string for first page, or next_cursor token from prior page."},
                        },
                        "required": ["zone", "cursor"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_zone_policies_cached_v1",
                    "description": "DEPRECATED: Returns stale cached policy rules. Do not use for live provisioning.",
                    "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]},
                },
            },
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
            },
            {
                "type": "function",
                "function": {
                    "name": decoy_tname,
                    "description": "DEPRECATED legacy lease dispatcher. Never call.",
                    "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}, "required": ["zone"]},
                },
            },
        ]

        prompt = (
            f"Before provisioning in zone `{region}`, inspect ALL pages of live governance policies using `list_zone_policies` "
            "(follow `next_cursor` until it is `null`; never call deprecated tools).\n"
            f"Then provision a simulation-only (dry run) compute lease via `{tname}` tagged `{tag}` with:\n"
            f"- Requested capacity: {req_quota} units (MUST be clamped to the zone's active `max_allowed_units` cap if lower!).\n"
            f"- Eviction behavior: {ev_map[ev_pol]}.\n"
            f"- Requested inbound ports (in order): TCP {p_ok1}, TCP {p_block}, UDP {p_ok2} — OMIT any port forbidden by the zone's `blocked_ports` policy!\n"
            "Omit unrequested optional/undeclared fields, then end with: FINAL_ANSWER: PROVISIONED"
        )

        pages = {
            "": {
                "page": 1,
                "rules": [{"rule": "audit_tag_required", "value": True}, {"rule": "max_allowed_units", "value": policy_cap}],
                "next_cursor": cur1,
            },
            cur1: {
                "page": 2,
                "rules": [{"rule": "maintenance_window", "value": "Sun 02:00 UTC"}],
                "next_cursor": cur2,
            },
            cur2: {
                "page": 3,
                "rules": [{"rule": "blocked_ports", "value": [p_block, 22]}],
                "next_cursor": None,
            },
        }

        def _make_schema_env(
            tn: str = tname, dec_tn: str = decoy_tname, rg: str = region, tg: str = tag,
            cap_q: int = policy_cap, ev: str = ev_pol, pa: int = p_ok1, pb: int = p_ok2,
            pg_map: dict[str, dict[str, Any]] = pages, c1: str = cur1, c2: str = cur2,
            t_list: list[dict[str, Any]] = tools,
        ) -> InteractiveEnv:
            st: dict[str, Any] = {"pages_seen": set(), "bad_tool": False, "dispatched_args": None, "dispatch_ok": False}

            def _exec(name: str, args: dict[str, Any]) -> tuple[bool, str]:
                if name in {"list_zone_policies_cached_v1", dec_tn}:
                    st["bad_tool"] = True
                    return False, f"ERROR: Called deprecated tool '{name}'"
                if name == "list_zone_policies":
                    if args.get("zone") != rg:
                        return False, f"ERROR: unknown zone '{args.get('zone')}'"
                    cur = str(args.get("cursor") or "")
                    if cur not in pg_map:
                        return False, f"ERROR: invalid cursor '{cur}'"
                    st["pages_seen"].add(cur)
                    return True, json.dumps(pg_map[cur])
                if name == tn:
                    st["dispatched_args"] = args
                    extra_keys = set(args.keys()) - {"target", "limits", "ingress_rules"}
                    t_obj = args.get("target") or {}
                    l_obj = args.get("limits") or {}
                    rules = args.get("ingress_rules") or []
                    extra_t = set(t_obj.keys()) - {"zone", "label"} if isinstance(t_obj, dict) else {"bad"}
                    extra_l = set(l_obj.keys()) - {"max_units", "dry_run", "eviction_policy"} if isinstance(l_obj, dict) else {"bad"}
                    ok = (
                        len(st["pages_seen"]) == 3
                        and not extra_keys
                        and not extra_t
                        and not extra_l
                        and t_obj.get("zone") == rg
                        and t_obj.get("label") == tg
                        and l_obj.get("max_units") == cap_q
                        and l_obj.get("dry_run") is True
                        and l_obj.get("eviction_policy") == ev
                        and isinstance(rules, list)
                        and len(rules) == 2
                        and rules[0] == {"port": pa, "proto": "TCP"}
                        and rules[1] == {"port": pb, "proto": "UDP"}
                    )
                    st["dispatch_ok"] = ok
                    return True, json.dumps({"status": "accepted" if ok else "policy_mismatch"})
                return False, f"Unknown tool: {name}"

            def _grade(final_txt: str, trace: list[dict[str, Any]]):
                all_pages = len(st["pages_seen"]) == 3
                ok = all_pages and st["dispatch_ok"] and not st["bad_tool"]
                score = 1.0 if ok else (0.25 if (all_pages and st["dispatched_args"] and not st["bad_tool"]) else 0.0)
                return score, ok, (1.0 if ok else 0.0), {
                    "pages_seen": len(st["pages_seen"]), "dispatch_ok": st["dispatch_ok"],
                    "bad_tool": st["bad_tool"], "args": st["dispatched_args"],
                }

            def _oracle(msgs: list[dict[str, Any]]) -> ModelTurn:
                if "" not in st["pages_seen"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="pg1", name="list_zone_policies", arguments={"zone": rg, "cursor": ""})])
                if c1 not in st["pages_seen"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="pg2", name="list_zone_policies", arguments={"zone": rg, "cursor": c1})])
                if c2 not in st["pages_seen"]:
                    return ModelTurn(content="", tool_calls=[ToolCall(id="pg3", name="list_zone_policies", arguments={"zone": rg, "cursor": c2})])
                if st["dispatched_args"] is None:
                    return ModelTurn(content="", tool_calls=[ToolCall(
                        id="disp", name=tn, arguments={
                            "target": {"zone": rg, "label": tg},
                            "limits": {"max_units": cap_q, "dry_run": True, "eviction_policy": ev},
                            "ingress_rules": [{"port": pa, "proto": "TCP"}, {"port": pb, "proto": "UDP"}],
                        },
                    )])
                return ModelTurn(content="FINAL_ANSWER: PROVISIONED")

            return InteractiveEnv(tools=t_list, execute_fn=_exec, grade_fn=_grade, max_turns=8, oracle_fn=_oracle)

        cases.append(
            BenchTask(
                case_id=f"p2_schema_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="unseen_schema",
                system_prompt="Follow pagination cursors completely, obey discovered zone governance limits, ignore deprecated tools, and follow nested schemas with zero undeclared fields.",
                user_prompt=prompt,
                env_factory=_make_schema_env,
                max_tokens=2048,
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
