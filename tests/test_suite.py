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
    assert classify_weight_class(arch="moe", active_params_b=3.0) == ("featherweight", 3.0)
    assert classify_weight_class(arch="looped", active_params_b=2.6, loop_factor=4.0) == ("lightweight", 10.4)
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
    assert len(tasks) == 150
    ids = [t.case_id for t in tasks]
    assert len(ids) == len(set(ids)), "Duplicate case IDs detected!"


def test_oracle_scores_100_public_seed() -> None:
    report = asyncio.run(run_benchmark(DummyClient(), seed=DEFAULT_PUBLIC_SEED, oracle=True, concurrency=16))
    failures = [c for c in report["cases"] if not c["passed"] or c["score"] < 1.0]
    assert not failures, f"Oracle failed cases: {failures[:5]}"
    assert report["summary"]["overall_score"] == 100.0
    assert report["summary"]["passed"] == 150
    assert report["summary"]["total"] == 150
    assert report["summary"]["integrity_failures"] == 0


def test_oracle_scores_100_alternate_seed() -> None:
    report = asyncio.run(run_benchmark(DummyClient(), seed=999999, oracle=True, concurrency=16))
    failures = [c for c in report["cases"] if not c["passed"] or c["score"] < 1.0]
    assert not failures, f"Oracle failed on alternate seed: {failures[:5]}"
    assert report["summary"]["overall_score"] == 100.0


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
    assert diff >= 112, f"Expected procedural variation across seeds, only {diff}/150 changed"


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


def test_committed_results_validate_cleanly() -> None:
    from pathlib import Path
    from cognitive_bench.validate import validate_scorecard

    results_dir = Path(__file__).resolve().parents[1] / "results"
    files = sorted(results_dir.rglob("*.json"))
    assert files, f"Expected baseline scorecards under {results_dir}"
    for f in files:
        errs = validate_scorecard(f)
        assert not errs, f"Scorecard validation failed for {f}: {errs}"


