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
