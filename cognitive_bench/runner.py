"""Async benchmark execution engine and deterministic scorecard aggregator."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import time
from collections import defaultdict
from typing import Any

from cognitive_bench import __version__
from cognitive_bench.client import BaseClient
from cognitive_bench.pillars import ALL_PILLARS, PILLAR_ALIASES, PILLAR_MAP
from cognitive_bench.pillars.base import BenchTask, run_task
from cognitive_bench.types import CaseResult, PillarSummary

DEFAULT_PUBLIC_SEED = 202601

VALID_ARCHS = ("dense", "moe", "looped", "moe-looped", "proprietary", "unknown")
VALID_REASONING_MODES = ("direct", "thinking", "auto")


def classify_weight_class(
    *,
    arch: str = "unknown",
    active_params_b: float | None = None,
    loop_factor: float = 1.0,
    effective_active_params_b: float | None = None,
) -> tuple[str, float | None]:
    """Return (weight_class, effective_active_params_b) for leaderboard stratification."""
    if arch == "proprietary":
        return "heavyweight", None
    if effective_active_params_b is not None and effective_active_params_b > 0:
        eff_b = round(float(effective_active_params_b), 2)
    elif active_params_b is not None and active_params_b > 0:
        eff_b = round(active_params_b * max(1.0, float(loop_factor)), 2)
    else:
        return "unclassified", None
    if eff_b <= 4.5:
        return "featherweight", eff_b
    if eff_b <= 15.0:
        return "lightweight", eff_b
    if eff_b <= 40.0:
        return "middleweight", eff_b
    return "heavyweight", eff_b


def resolve_pillars(pillar_names: list[str] | None) -> list[Any]:
    if not pillar_names:
        return list(ALL_PILLARS)
    selected = []
    seen: set[str] = set()
    for raw in pillar_names:
        key = raw.strip().lower()
        pid = PILLAR_ALIASES.get(key, key)
        if pid not in PILLAR_MAP:
            valid = ", ".join(list(PILLAR_ALIASES.keys()) + list(PILLAR_MAP.keys()))
            raise ValueError(f"Unknown pillar '{raw}'. Valid options: {valid}")
        if pid not in seen:
            selected.append(PILLAR_MAP[pid])
            seen.add(pid)
    return selected


def build_benchmark_tasks(seed: int = DEFAULT_PUBLIC_SEED, pillars: list[str] | None = None) -> tuple[list[Any], list[BenchTask]]:
    mods = resolve_pillars(pillars)
    tasks: list[BenchTask] = []
    for mod in mods:
        tasks.extend(mod.build_tasks(seed))
    return mods, tasks


async def run_benchmark(
    client: BaseClient,
    *,
    seed: int = DEFAULT_PUBLIC_SEED,
    pillars: list[str] | None = None,
    concurrency: int = 8,
    oracle: bool = False,
    model_label: str | None = None,
    arch: str = "unknown",
    active_params_b: float | None = None,
    total_params_b: float | None = None,
    loop_factor: float = 1.0,
    effective_active_params_b: float | None = None,
    reasoning_mode: str = "auto",
    submitted_by: str = "",
    max_tokens: int | None = None,
    dump_traces: bool = False,
    on_case_done: Any = None,
) -> dict[str, Any]:
    resolved_max_tokens = max_tokens if max_tokens is not None else (8192 if reasoning_mode == "thinking" else 4096)
    mods, tasks = build_benchmark_tasks(seed=seed, pillars=pillars)
    title_by_id = {m.PILLAR_ID: m.PILLAR_TITLE for m in mods}
    sem = asyncio.Semaphore(max(1, concurrency))
    t0 = time.perf_counter()

    async def _run_one(task: BenchTask) -> CaseResult:
        async with sem:
            try:
                res = await run_task(task, client, oracle=oracle, min_max_tokens=resolved_max_tokens)
            except Exception as exc:
                res = CaseResult(
                    case_id=task.case_id,
                    pillar=task.pillar,
                    subtask=task.subtask,
                    score=0.0,
                    passed=False,
                    details={"runtime_error": f"{type(exc).__name__}: {exc}"},
                )
            if on_case_done is not None:
                on_case_done(res)
            return res

    results: list[CaseResult] = await asyncio.gather(*(_run_one(t) for t in tasks))
    wall_s = round(time.perf_counter() - t0, 2)

    # Group by pillar in canonical order
    by_pillar: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_pillar[r.pillar].append(r)

    pillar_summaries: list[PillarSummary] = []
    for mod in mods:
        pid = mod.PILLAR_ID
        prs = by_pillar[pid]
        sub_scores: dict[str, list[float]] = defaultdict(list)
        for r in prs:
            sub_scores[r.subtask].append(r.score)
        sub_avg = {st: round(sum(vs) / len(vs) * 100.0, 2) for st, vs in sub_scores.items()}
        effs = [r.efficiency for r in prs if r.efficiency is not None]
        pillar_summaries.append(
            PillarSummary(
                pillar=pid,
                title=title_by_id[pid],
                score=round(sum(r.score for r in prs) / max(1, len(prs)) * 100.0, 2),
                passed=sum(1 for r in prs if r.passed),
                total=len(prs),
                subtasks=sub_avg,
                avg_efficiency=round(sum(effs) / len(effs) * 100.0, 2) if effs else None,
                avg_latency_ms=round(sum(r.latency_ms for r in prs) / max(1, len(prs)), 1),
                avg_ttft_ms=round(sum(r.ttft_ms for r in prs) / max(1, len(prs)), 1),
                total_tokens=sum(r.completion_tokens for r in prs),
                integrity_failures=sum(1 for r in prs if not r.integrity_ok),
            )
        )

    # Equal-weight macro-average across pillars (0..100)
    overall_score = round(sum(ps.score for ps in pillar_summaries) / max(1, len(pillar_summaries)), 2)
    total_passed = sum(r.passed for r in results)
    total_cases = len(results)
    all_effs = [r.efficiency for r in results if r.efficiency is not None]
    overall_eff = round(sum(all_effs) / len(all_effs) * 100.0, 2) if all_effs else None
    total_tokens = sum(r.completion_tokens for r in results)
    avg_latency_ms = round(sum(r.latency_ms for r in results) / max(1, total_cases), 1)
    integrity_failures = sum(1 for r in results if not r.integrity_ok)
    weight_class, eff_active_b = classify_weight_class(
        arch=arch,
        active_params_b=active_params_b,
        loop_factor=loop_factor,
        effective_active_params_b=effective_active_params_b,
    )
    resolved_total_b = total_params_b if total_params_b is not None else (active_params_b if arch == "dense" else None)
    score_per_b = (
        round(overall_score / eff_active_b, 2)
        if eff_active_b is not None and eff_active_b > 0
        else None
    )

    case_dicts: list[dict[str, Any]] = []
    for r in results:
        d = dataclasses.asdict(r)
        if not dump_traces:
            d.pop("trace", None)
        case_dicts.append(d)

    return {
        "benchmark": "CognitiveBench",
        "version": __version__,
        "seed": seed,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": model_label or ("oracle-reference" if oracle else client.model),
        "oracle_mode": oracle,
        "submitted_by": submitted_by or "anonymous",
        "model_metadata": {
            "arch": arch,
            "weight_class": weight_class,
            "active_params_b": active_params_b,
            "total_params_b": resolved_total_b,
            "loop_factor": loop_factor,
            "effective_active_params_b": eff_active_b,
            "reasoning_mode": reasoning_mode,
        },
        "eval_config": {
            "max_tokens": resolved_max_tokens,
            "concurrency": concurrency,
        },
        "active_params_b": active_params_b,
        "summary": {
            "overall_score": overall_score,
            "passed": total_passed,
            "total": total_cases,
            "pass_rate_pct": round(total_passed / max(1, total_cases) * 100.0, 2),
            "tool_efficiency_pct": overall_eff,
            "score_per_active_b": score_per_b,
            "avg_latency_ms": avg_latency_ms,
            "total_completion_tokens": total_tokens,
            "tokens_per_case": round(total_tokens / max(1, total_cases), 1),
            "integrity_failures": integrity_failures,
            "wall_seconds": wall_s,
        },
        "pillars": [dataclasses.asdict(ps) for ps in pillar_summaries],
        "cases": case_dicts,
    }
