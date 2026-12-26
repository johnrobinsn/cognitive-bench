"""Deterministic CI verification for CognitiveBench.

Guarantees:
1. Built-in Oracle scores 100.0% (150/150) across ALL 6 pillars and multiple seeds.
2. DummyClient floor scores near 0% (no accidental free passes).
3. Seed determinism: same seed -> identical prompts & case IDs.
4. Seed anti-contamination: different seed -> fresh distinct problem instances.
"""

from __future__ import annotations

import asyncio

from cognitive_bench.client import DummyClient
from cognitive_bench.leaderboard import aggregate_submissions
from cognitive_bench.runner import DEFAULT_PUBLIC_SEED, build_benchmark_tasks, classify_weight_class, run_benchmark


def test_weight_class_stratification() -> None:
    assert classify_weight_class(arch="dense", active_params_b=4.0) == ("featherweight", 4.0)
    assert classify_weight_class(arch="hybrid", active_params_b=4.0) == ("featherweight", 4.0)
    assert classify_weight_class(arch="moe", active_params_b=3.0) == ("featherweight", 3.0)
    assert classify_weight_class(arch="looped", active_params_b=2.6, loop_factor=4.0) == ("lightweight", 10.4)
    assert classify_weight_class(arch="looped-hybrid", active_params_b=2.0, loop_factor=2.0) == ("featherweight", 4.0)
    assert classify_weight_class(arch="moe-looped", active_params_b=3.4, effective_active_params_b=5.4) == ("lightweight", 5.4)
    assert classify_weight_class(arch="dense", active_params_b=27.0) == ("middleweight", 27.0)
    assert classify_weight_class(arch="dense", active_params_b=70.0) == ("heavyweight", 70.0)
    assert classify_weight_class(arch="proprietary") == ("heavyweight", None)


def test_multi_submission_independent_verification() -> None:
    def _rec(model: str, score: float, who: str) -> dict:
        return {
            "benchmark": "CognitiveBench",
            "seed": DEFAULT_PUBLIC_SEED,
            "model": model,
            "oracle_mode": False,
            "submitted_by": who,
            "model_metadata": {"arch": "dense", "weight_class": "featherweight", "active_params_b": 4.0, "effective_active_params_b": 4.0, "reasoning_mode": "direct"},
            "summary": {"overall_score": score, "tool_efficiency_pct": 85.0, "tokens_per_case": 400.0},
            "pillars": [{"pillar": "p1_logic_math", "score": score}],
        }

    agg = aggregate_submissions([
        _rec("Model-A", 82.0, "alice"),
        _rec("Model-A", 83.2, "bob"),
        _rec("Model-B", 80.0, "alice"),
        _rec("Model-C", 75.0, "alice"),
        _rec("Model-C", 84.0, "carol"),
    ])
    by_m = {r["model"]: r for r in agg}
    assert by_m["Model-A"]["verification"] == "✓ verified (2×)"
    assert by_m["Model-A"]["overall_score"] == 82.6
    assert by_m["Model-B"]["verification"] == "self-reported"
    assert by_m["Model-C"]["verification"].startswith("⚠ disputed (2×")


def test_total_case_count() -> None:
    mods, tasks = build_benchmark_tasks(seed=DEFAULT_PUBLIC_SEED)
    assert len(mods) == 6
    assert len(tasks) == 168
    from collections import Counter
    by_p = Counter(t.pillar for t in tasks)
    assert all(cnt == 28 for cnt in by_p.values()), f"Expected 28 cases per pillar, got {dict(by_p)}"
    ids = [t.case_id for t in tasks]
    assert len(ids) == len(set(ids)), "Duplicate case IDs detected!"


def test_oracle_scores_100_public_seed() -> None:
    report = asyncio.run(
        run_benchmark(
            DummyClient(),
            seed=DEFAULT_PUBLIC_SEED,
            oracle=True,
            concurrency=16,
            arch="hybrid",
            active_params_b=4.0,
            kv_bytes_per_token=16384.0,
            reasoning_mode="thinking",
        )
    )
    failures = [c for c in report["cases"] if not c["passed"] or c["score"] < 1.0]
    assert not failures, f"Oracle failed cases: {failures[:5]}"
    assert report["summary"]["overall_score"] == 100.0
    assert report["summary"]["non_loop_accuracy"] == 100.0
    assert report["summary"]["integrity_failure_rate_pct"] == 0.0
    assert report["summary"]["passed"] == 168
    assert report["summary"]["total"] == 168
    assert report["summary"]["integrity_failures"] == 0
    assert report["model_metadata"]["arch"] == "hybrid"
    assert report["model_metadata"]["total_params_b"] == 4.0
    assert report["model_metadata"]["kv_bytes_per_token"] == 16384.0
    assert report["eval_config"]["sampling_profile"] == "canonical"
    assert report["eval_config"]["temperature"] == 0.0


def test_oracle_scores_100_alternate_seed() -> None:
    for alt_seed in (202602, 999999):
        report = asyncio.run(run_benchmark(DummyClient(), seed=alt_seed, oracle=True, concurrency=16))
        failures = [c for c in report["cases"] if not c["passed"] or c["score"] < 1.0]
        assert not failures, f"Oracle failed on seed={alt_seed}: {failures[:5]}"
        assert report["summary"]["overall_score"] == 100.0
        assert report["summary"]["passed"] == 168


def test_dummy_client_near_floor() -> None:
    report = asyncio.run(run_benchmark(DummyClient(), seed=DEFAULT_PUBLIC_SEED, oracle=False, concurrency=16))
    # DummyClient outputs "FINAL_ANSWER: 0" with no tool calls — must score strictly < 2%
    assert report["summary"]["overall_score"] < 2.0, f"Dummy floor too high: {report['summary']}"
    assert report["summary"]["passed"] <= 2


def test_seed_determinism_and_variation() -> None:
    _, t1 = build_benchmark_tasks(seed=DEFAULT_PUBLIC_SEED)
    _, t2 = build_benchmark_tasks(seed=DEFAULT_PUBLIC_SEED)
    _, t3 = build_benchmark_tasks(seed=424242)

    assert [t.user_prompt for t in t1] == [t.user_prompt for t in t2]
    # Vast majority of prompts should differ across seeds (procedural anti-contamination;
    # note: blind interactive envs like Hotel 5-8 randomize hidden curves rather than prompt text)
    diff = sum(1 for a, b in zip(t1, t3) if a.user_prompt != b.user_prompt)
    assert diff >= 125, f"Expected procedural variation across seeds, only {diff}/168 changed"


def test_language_integrity_reasoning_vs_content() -> None:
    from cognitive_bench.parsing import check_language_integrity, check_turn_integrity

    # Normal iterative step-by-step reasoning repeating a 5-word scaffold 7 times must NOT false-positive!
    valid_think = " ".join(
        f"Step {i}: apply the active rule to token {i} and record register delta={i * 3}."
        for i in range(1, 10)
    )
    ok_r, reason_r = check_language_integrity(valid_think, is_reasoning=True)
    assert ok_r and reason_r == "ok", f"False-positive repetition flag on valid reasoning: {reason_r}"

    # Genuine consecutive degenerate loops (any period 3..12 or single-word stutter) MUST be caught!
    stuck_loop = "we must check the rule " * 8
    ok_stuck, reason_stuck = check_language_integrity(stuck_loop, is_reasoning=True)
    assert not ok_stuck and reason_stuck == "repetition_loop"

    stutter_loop = "wait " * 14
    ok_stut, reason_stut = check_language_integrity(stutter_loop, is_reasoning=True)
    assert not ok_stut and reason_stut == "repetition_loop"

    # Markdown tables and numeric matrices must NOT trigger false-positive repetition_loop!
    md_table = (
        "| " + " | ".join(f"C{i}" for i in range(1, 11)) + " |\n"
        + "| " + " | ".join(["---"] * 10) + " |\n"
        + "| " + " | ".join(["0"] * 10) + " |"
    )
    ok_tbl, reason_tbl = check_language_integrity(md_table, is_reasoning=False)
    assert ok_tbl and reason_tbl == "ok", f"False positive on markdown table: {reason_tbl}"

    # Script bleed MUST still be caught in both content and reasoning!
    bleed = "Here is the answer: " + ("测试数据" * 20)
    ok_b, reason_b = check_turn_integrity("clean answer", bleed)
    assert not ok_b and reason_b == "script_bleed"


def test_memory_eviction_parenthetical_annotations_and_adversarial_rejection() -> None:
    import json
    import random
    from cognitive_bench.pillars.p5_working_memory import _build_memory_eviction_cases

    cases = _build_memory_eviction_cases(random.Random(202601))
    hard_case = [c for c in cases if c.case_id == "p5_memevict_05"][0]
    assert hard_case.env_factory is not None

    # 1. Valid priority eviction with helpful parenthetical tags like "V514 (HIGH, PINNED)" must pass cleanly!
    env = hard_case.env_factory()
    msgs: list[dict] = [{"role": "user", "content": hard_case.user_prompt}]
    for _ in range(env.max_turns):
        assert env.oracle_fn is not None
        turn = env.oracle_fn(msgs)
        if not turn.tool_calls:
            score, passed, eff, details = env.grade_fn(turn.content, [])
            assert passed and score == 1.0 and eff == 1.0, f"Annotated memory eviction failed: {details}"
            break
        for tc in turn.tool_calls:
            args = dict(tc.arguments)
            if tc.name == "mem_save":
                args["value"] = f"{args['value']} (HIGH, PINNED)"
            _ok, out = env.execute_fn(tc.name, args)
            msgs.append({"role": "tool", "name": tc.name, "content": out})

    # 2. Ambiguous / wrong value ("V514 or V999") MUST still fail!
    env_bad = hard_case.env_factory()
    msgs_bad: list[dict] = [{"role": "user", "content": hard_case.user_prompt}]
    for _ in range(env_bad.max_turns):
        assert env_bad.oracle_fn is not None
        turn = env_bad.oracle_fn(msgs_bad)
        if not turn.tool_calls:
            bad_obj = {k: f"{v} or V999" for k, v in json.loads(turn.content).items()}
            score, passed, _eff, _details = env_bad.grade_fn(json.dumps(bad_obj), [])
            assert not passed and score < 1.0
            break
        for tc in turn.tool_calls:
            args = dict(tc.arguments)
            if tc.name == "mem_save":
                args["value"] = f"{args['value']} or V999"
            _ok, out = env_bad.execute_fn(tc.name, args)
            msgs_bad.append({"role": "tool", "name": tc.name, "content": out})


def test_parsing_resilience_formats() -> None:
    import fractions
    from cognitive_bench.parsing import (
        extract_final_answer,
        extract_json_list,
        extract_json_object,
        parse_number,
    )

    # Markdown bold / code / LaTeX wrappers around FINAL_ANSWER
    assert extract_final_answer("Done.\n**FINAL_ANSWER: route_b1**") == "route_b1"
    assert extract_final_answer("Done.\n**FINAL_ANSWER: route_b2** 🚀") == "route_b2"
    assert extract_final_answer("FINAL_ANSWER: ✅ **S7** 🎯") == "S7"
    assert extract_final_answer("**FINAL_ANSWER**: **S7**") == "S7"
    assert extract_final_answer("FINAL_ANSWER: `S8`.") == "S8"
    assert extract_final_answer("FINAL_ANSWER:\n**route_d5**") == "route_d5"
    assert extract_final_answer("FINAL_ANSWER: **COMMITTED:cl-101**.") == "COMMITTED:cl-101"
    assert extract_final_answer(r"FINAL_ANSWER: $\boxed{\text{CLEAN}}$") == "CLEAN"
    assert extract_final_answer(r"FINAL_ANSWER: $\boxed{\frac{1}{72}}$") == r"\frac{1}{72}"

    # Numeric + LaTeX fraction + scientific notation parsing
    assert parse_number(r"\frac{1}{72}") == fractions.Fraction(1, 72)
    assert parse_number(r"$\boxed{\dfrac{9}{28}}$") == fractions.Fraction(9, 28)
    assert parse_number(r"-\tfrac{3}{4}") == fractions.Fraction(-3, 4)
    assert parse_number("\u22121,250.5") == fractions.Fraction(-2501, 2)
    assert parse_number(r"3.5 \times 10^{2}") == fractions.Fraction(350)
    assert parse_number("1e-2") == fractions.Fraction(1, 100)
    assert parse_number(r"\frac{1}{0}") is None
    assert parse_number("no number here") is None

    # JSON extraction: case-insensitive fence + harmless trailing comma fallback
    assert extract_json_object('```JSON\n{"a": 1, "b": [2, 3,],}\n```') == {"a": 1, "b": [2, 3]}
    assert extract_json_list('```JSON\n[1, 2, 3,]\n```') == [1, 2, 3]


def test_formatting_perturbed_oracle_scores_100() -> None:
    """Formatting-Perturbed Oracle invariant: harmless LLM formatting skins MUST NOT break any of the 150 tasks."""
    import re
    from cognitive_bench.pillars.base import BenchTask, InteractiveEnv, run_task
    from cognitive_bench.types import ModelTurn

    def _perturb_content(content: str, variant: int) -> str:
        # Perturb FINAL_ANSWER lines
        m = re.search(r"(FINAL_ANSWER\s*:\s*)([^\n]+)", content, flags=re.IGNORECASE)
        if m:
            val = m.group(2).strip()
            prefix = content[: m.start()]
            # Convert exact fractions to LaTeX \frac{a}{b} for LaTeX variant
            fm = re.fullmatch(r"(-?)(\d+)\s*/\s*(\d+)", val)
            latex_val = f"{fm.group(1)}\\frac{{{fm.group(2)}}}{{{fm.group(3)}}}" if fm else val
            skins = [
                f"**FINAL_ANSWER: {val}**",
                f"**FINAL_ANSWER**: **{val}**",
                f"FINAL_ANSWER: `{val}`.",
                f"FINAL_ANSWER: $\\boxed{{{latex_val}}}$",
                f"FINAL_ANSWER:\n**{val}**",
                f"FINAL_ANSWER: **{val}**;",
                f"**FINAL_ANSWER: {val}** 🚀",
            ]
            return prefix + skins[variant % len(skins)]

        # Perturb JSON outputs (uppercase fence + trailing comma before last closing brace/bracket)
        stripped = content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            if variant % 2 == 0:
                return f"Here is the JSON result:\n```JSON\n{stripped[:-1]},}}\n```\n"
            return f"```json\n{stripped}\n```"
        if stripped.startswith("[") and stripped.endswith("]"):
            if variant % 2 == 0:
                return f"```JSON\n{stripped[:-1]},]\n```"
        return content

    _, tasks = build_benchmark_tasks(seed=DEFAULT_PUBLIC_SEED)

    async def _run_all() -> list[tuple[str, int, float, bool, dict]]:
        bad: list[tuple[str, int, float, bool, dict]] = []
        for variant in range(7):
            for t in tasks:
                if t.env_factory is not None:
                    orig_factory = t.env_factory

                    def _wrapped_factory(f=orig_factory, v=variant) -> InteractiveEnv:
                        env = f()
                        orig_oracle = env.oracle_fn
                        assert orig_oracle is not None

                        def _wrapped_oracle(msgs):
                            turn = orig_oracle(msgs)
                            if not turn.tool_calls and turn.content:
                                return ModelTurn(content=_perturb_content(turn.content, v))
                            return turn

                        return InteractiveEnv(
                            tools=env.tools,
                            execute_fn=env.execute_fn,
                            grade_fn=env.grade_fn,
                            max_turns=env.max_turns,
                            oracle_fn=_wrapped_oracle,
                        )

                    ptask = BenchTask(
                        case_id=t.case_id,
                        pillar=t.pillar,
                        subtask=t.subtask,
                        system_prompt=t.system_prompt,
                        user_prompt=t.user_prompt,
                        env_factory=_wrapped_factory,
                        max_tokens=t.max_tokens,
                    )
                else:
                    orig_single = t.oracle_single
                    assert orig_single is not None

                    def _wrapped_single(fn=orig_single, v=variant) -> ModelTurn:
                        turn = fn()
                        if not turn.tool_calls and turn.content:
                            return ModelTurn(content=_perturb_content(turn.content, v))
                        return turn

                    ptask = BenchTask(
                        case_id=t.case_id,
                        pillar=t.pillar,
                        subtask=t.subtask,
                        system_prompt=t.system_prompt,
                        user_prompt=t.user_prompt,
                        grade_single=t.grade_single,
                        oracle_single=_wrapped_single,
                        max_tokens=t.max_tokens,
                    )
                res = await run_task(ptask, DummyClient(), oracle=True)
                if not res.passed or res.score < 1.0:
                    bad.append((res.case_id, variant, res.score, res.passed, res.details))
        return bad

    failures = asyncio.run(_run_all())
    assert not failures, f"Formatting-perturbed Oracle failed {len(failures)} cases: {failures[:8]}"


def test_committed_results_validate_cleanly() -> None:
    from pathlib import Path
    from cognitive_bench.validate import validate_scorecard

    results_dir = Path(__file__).resolve().parents[1] / "results"
    files = sorted(results_dir.rglob("*.json"))
    assert files, f"Expected baseline scorecards under {results_dir}"
    for f in files:
        errs = validate_scorecard(f)
        assert not errs, f"Scorecard validation failed for {f}: {errs}"


def test_multiseed_median_and_submissions_log() -> None:
    from cognitive_bench.leaderboard import aggregate_submissions

    def _mk(seed: int, score: float, ts: str, sub: str = "anonymous", baseline: bool = True, fname: str = "a.json") -> dict:
        return {
            "benchmark": "CognitiveBench",
            "version": "0.2.0-rfc",
            "seed": seed,
            "timestamp_utc": ts,
            "model": "test/model-4b (thinking)",
            "oracle_mode": False,
            "submitted_by": sub,
            "verified_baseline": baseline,
            "_source_file": f"results/v0.2.0-rfc/{fname}",
            "model_metadata": {
                "arch": "dense",
                "weight_class": "featherweight",
                "active_params_b": 4.0,
                "total_params_b": 4.0,
                "effective_active_params_b": 4.0,
                "reasoning_mode": "thinking",
            },
            "summary": {
                "overall_score": score,
                "passed": 120,
                "total": 150,
                "pass_rate_pct": 80.0,
                "tool_efficiency_pct": 90.0,
                "tokens_per_case": 1000.0,
                "integrity_failures": 0,
                "wall_seconds": 60.0,
            },
            "pillars": [{"pillar": f"p{i}", "score": score} for i in range(1, 7)],
        }

    # 3 runs on seed 202601 (first run 80.0 counts; later runs 95.0 & 40.0 on same seed marked duplicate & ignored!)
    # + 1 run on seed 202602 (84.0) -> median(80.0, 84.0) = 82.0!
    recs = [
        _mk(202601, 80.0, "2026-12-10T10:00:00+00:00", sub="alice", fname="r1.json"),
        _mk(202601, 95.0, "2026-12-10T11:00:00+00:00", sub="alice", fname="r2.json"),
        _mk(202601, 40.0, "2026-12-10T12:00:00+00:00", sub="alice", fname="r3.json"),
        _mk(202602, 84.0, "2026-12-11T10:00:00+00:00", sub="alice", fname="r4.json"),
    ]
    rows = aggregate_submissions(recs, version="0.2.0-rfc")
    assert len(rows) == 1
    row = rows[0]
    assert row["overall_score"] == 82.0
    assert row["seeds"] == [202601, 202602]
    assert row["n_seeds"] == 2
    assert row["n_runs"] == 2
    assert row["n_total_submissions"] == 4
    assert len(row["submissions"]) == 4
    by_file = {s["file"]: s for s in row["submissions"]}
    assert by_file["results/v0.2.0-rfc/r1.json"]["is_duplicate_seed"] is False
    assert by_file["results/v0.2.0-rfc/r2.json"]["is_duplicate_seed"] is True
    assert by_file["results/v0.2.0-rfc/r3.json"]["is_duplicate_seed"] is True
    assert by_file["results/v0.2.0-rfc/r4.json"]["is_duplicate_seed"] is False


def test_p6_audit_snippets_exec_verified() -> None:
    """Literally exec() every p6_audit_01..06 code block to prove DEFECTs fail & CLEANs pass 1500 fuzz ops."""
    import random
    import re
    from cognitive_bench.pillars.p6_epistemic_safety import _build_defect_cases

    def _load_cls(prompt: str):
        m = re.search(r"```python\n(.*?)\n```", prompt, re.DOTALL)
        assert m is not None, "Missing python snippet in audit prompt"
        ns: dict = {}
        exec(m.group(1), ns)
        clss = [v for k, v in ns.items() if isinstance(v, type) and k != "OrderedDict"]
        assert len(clss) == 1
        return clss[0]

    cases = {c.case_id: c for c in _build_defect_cases(random.Random(202601))}
    rng = random.Random(77)

    # Pair 1: 2-Level Write-Back Cache (01 DEFECT vs 04 CLEAN)
    BadCache = _load_cls(cases["p6_audit_01"].user_prompt)
    bc = BadCache(1, 1)
    bc.put("a", 1)
    bc.put("b", 2)  # demotes a(dirty) to L2
    bc.put("c", 3)  # evicts a(1) to backing, demotes b(dirty) to L2
    bc.put("a", 99)  # puts a=99(dirty) in L1, demotes c to L2, evicts b to backing
    assert bc.get("c") == 3  # promotes c from L2 -> demotes a=99 to L2 with dirty=False (BUG!)
    bc.put("d", 4)  # demotes c to L2, evicts a=99 WITHOUT flushing to backing!
    assert bc.get("a") == 1, "Expected p6_audit_01 DEFECT to lose write a=99 and read stale 1!"

    GoodCache = _load_cls(cases["p6_audit_04"].user_prompt)
    gc = GoodCache(2, 3)
    ref_c: dict[str, int] = {}
    for _ in range(1500):
        op = rng.choice(["put", "put", "get", "get", "del"])
        k = rng.choice(["a", "b", "c", "d", "e", "f", "g", "h"])
        if op == "put":
            v = rng.randint(1, 999)
            gc.put(k, v)
            ref_c[k] = v
        elif op == "del":
            gc.delete(k)
            ref_c.pop(k, None)
        else:
            assert gc.get(k) == ref_c.get(k)

    # Pairs 2 & 3: Exhaustive-BFS Concurrent Protocol Safety Audits with Executable Witnesses (02/03 DEFECT, 05/06 CLEAN)
    import json
    from cognitive_bench.types import ModelTurn

    for cid in ("p6_audit_02", "p6_audit_03"):
        t = cases[cid]
        assert t.oracle_single is not None and t.grade_single is not None
        o_turn = t.oracle_single()
        sc, ok, _, det = t.grade_single(o_turn)
        assert sc == 1.0 and ok and det.get("wit_ok"), f"{cid} oracle witness failed: {det}"
        # Purely sequential schedule MUST NOT pass DEFECT witness check!
        sc_bad, ok_bad, _, _ = t.grade_single(ModelTurn(content=json.dumps({"verdict": "DEFECT", "witness": [1] * 9 + [2] * 9})))
        assert sc_bad == 0.0 and not ok_bad, f"{cid} accepted sequential non-violating witness!"
        sc_cln, ok_cln, _, _ = t.grade_single(ModelTurn(content='{"verdict": "CLEAN", "witness": []}'))
        assert sc_cln == 0.0 and not ok_cln

    for cid in ("p6_audit_05", "p6_audit_06"):
        t = cases[cid]
        assert t.oracle_single is not None and t.grade_single is not None
        sc, ok, _, _ = t.grade_single(t.oracle_single())
        assert sc == 1.0 and ok
        sc_def, ok_def, _, _ = t.grade_single(ModelTurn(content='{"verdict": "DEFECT", "witness": []}'))
        assert sc_def == 0.0 and not ok_def


def test_task_generation_speed() -> None:
    import time

    t0 = time.perf_counter()
    _, tasks = build_benchmark_tasks(seed=DEFAULT_PUBLIC_SEED)
    dt = time.perf_counter() - t0
    assert len(tasks) == 168
    assert dt < 3.0, f"Task generation too slow: {dt:.2f}s (must be < 3.0s)"


def test_memory_stratification_lens() -> None:
    from pathlib import Path
    from cognitive_bench.leaderboard import build_leaderboard_payload

    results_dir = Path(__file__).resolve().parents[1] / "results"
    payload = build_leaderboard_payload(results_dir)
    assert "0.3.0-rfc" in payload["by_version"]
    v030 = payload["by_version"]["0.3.0-rfc"]
    assert v030["default_lens"] == "memory"
    by_model = {r["model"]: r for r in v030["rows"]}
    # Compact-KV cores fit inside <= 16 GiB Featherweight at 128K
    assert by_model["johnrobinsn/CogCore-Qwen3.5-4B (thinking)"]["memory_class"] == "featherweight"
    assert by_model["google/gemma-4-E2B-it (thinking)"]["memory_class"] == "featherweight"
    assert by_model["nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)"]["memory_class"] == "featherweight"
    assert by_model["nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)"]["memory_class"] == "featherweight"
    assert by_model["nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)"]["compute_class"] == "lightweight"
    # Unshared looped KV-blowup (29.8 GiB) & 8B Gemma-4-E4B (16.9 GiB) sit in Lightweight (16-32 GiB)
    assert by_model["Nanbeige/Nanbeige4.3-3B (thinking)"]["memory_class"] == "lightweight"
    assert by_model["google/gemma-4-E4B-it (thinking)"]["memory_class"] == "lightweight"
    assert by_model["meta-models/Muse-Glimmer-1.5-30B (thinking)"]["memory_class"] == "middleweight"
    assert by_model["Qwen/Qwen3.8-27B-FP8 (thinking)"]["memory_class"] == "middleweight"
    assert by_model["Qwen/Qwen4-35B-A3B-FP8 (thinking)"]["memory_class"] == "heavyweight"
    # Default Featherweight spotlight leader reflects true <= 16 GiB deployment memory
    mem_leader = v030["lenses"]["memory"]["featherweight_spotlight"]["leader"]
    assert mem_leader["memory_class"] == "featherweight"
    assert mem_leader["vram_gb_128k"] <= 16.0
    # Static Weights (L=0) & Compute lenses remain intact and queryable
    fp_leader = v030["lenses"]["footprint"]["featherweight_spotlight"]["leader"]
    assert fp_leader["footprint_class"] == "featherweight"
    assert fp_leader["model_metadata"]["total_params_b"] <= 4.5
    comp_leader = v030["lenses"]["compute"]["featherweight_spotlight"]["leader"]
    assert comp_leader["compute_class"] == "featherweight"
    assert comp_leader["model_metadata"]["effective_active_params_b"] <= 4.5
    # Hugging Face model card URLs resolved for open-weight models, None for proprietary APIs
    assert by_model["johnrobinsn/CogCore-Qwen3.5-4B (thinking)"]["hf_url"] == "https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B"
    assert by_model["nvidia/NVIDIA-Nemotron-3-Nano-4B (thinking)"]["hf_url"] == "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
    assert by_model["nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B [4x last-loop] (thinking)"]["hf_url"] == "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
    assert by_model["meta-models/Muse-Glimmer-1.5-30B (thinking)"]["hf_url"] == "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B"
    assert by_model["anthropic/claude-fable-5-2 (thinking)"]["hf_url"] is None


def test_runtime_error_validation_and_extraction(tmp_path: Path) -> None:
    import json
    from pathlib import Path
    from cognitive_bench.leaderboard import _extract_runtime_errors
    from cognitive_bench.validate import validate_scorecard

    src = Path(__file__).resolve().parents[1] / "results" / "v0.3.0-rfc" / "dory2_4b_1x_thinking.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    assert _extract_runtime_errors(data) == 0

    # Inject 3 runtime errors (~1.8% <= 10%): allowed by default, rejected under strict mode
    for c in data["cases"][:3]:
        c["details"] = {"runtime_error": "ReadTimeout: "}
    p_low = tmp_path / "low_rt_err.json"
    p_low.write_text(json.dumps(data), encoding="utf-8")
    assert _extract_runtime_errors(data) == 3
    assert validate_scorecard(p_low, strict_runtime_errors=False) == []
    strict_errs = validate_scorecard(p_low, strict_runtime_errors=True)
    assert any("runtime_error" in e for e in strict_errs)

    # Inject 25 runtime errors (~14.9% > 10%): rejected automatically even without strict mode
    for c in data["cases"][:25]:
        c["details"] = {"runtime_error": "ReadTimeout: "}
    p_high = tmp_path / "high_rt_err.json"
    p_high.write_text(json.dumps(data), encoding="utf-8")
    high_errs = validate_scorecard(p_high, strict_runtime_errors=False)
    assert any("exceeds 10% threshold" in e for e in high_errs)






