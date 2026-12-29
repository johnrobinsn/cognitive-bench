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

VALID_ARCHS = ("dense", "hybrid", "moe", "looped", "looped-hybrid", "moe-looped", "proprietary", "unknown")
VALID_REASONING_MODES = ("direct", "thinking", "auto")
VALID_SAMPLING_PROFILES = ("canonical", "recommended")
VALID_TRACKS = ("core", "omni", "omni-vision")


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


def build_benchmark_tasks(
    seed: int = DEFAULT_PUBLIC_SEED,
    pillars: list[str] | None = None,
    *,
    track: str = "core",
) -> tuple[list[Any], list[BenchTask]]:
    if track in ("omni", "omni-vision"):
        try:
            from cognitive_bench.tracks.omni import build_omni_superset_tasks, build_omni_vision_tasks
        except ImportError as exc:
            raise RuntimeError(
                "CognitiveBench-Omni requires Pillow. Install with: pip install -e '.[omni]'"
            ) from exc
        if track == "omni":
            return build_omni_superset_tasks(seed=seed, pillars=pillars)
        return build_omni_vision_tasks(seed=seed, pillars=pillars)
    if track != "core":
        raise ValueError(f"Unknown track '{track}'. Valid options: {', '.join(VALID_TRACKS)}")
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
    track: str = "core",
    concurrency: int = 8,
    oracle: bool = False,
    model_label: str | None = None,
    arch: str = "unknown",
    active_params_b: float | None = None,
    total_params_b: float | None = None,
    loop_factor: float = 1.0,
    effective_active_params_b: float | None = None,
    kv_bytes_per_token: float | None = None,
    reasoning_mode: str = "auto",
    sampling_profile: str = "canonical",
    temperature: float | None = None,
    submitted_by: str = "",
    max_tokens: int | None = None,
    dump_traces: bool = False,
    on_case_done: Any = None,
) -> dict[str, Any]:
    resolved_max_tokens = max_tokens if max_tokens is not None else (8192 if reasoning_mode == "thinking" else 4096)
    resolved_profile = sampling_profile if sampling_profile in VALID_SAMPLING_PROFILES else "canonical"
    resolved_temp = float(temperature) if temperature is not None else (0.6 if resolved_profile == "recommended" else 0.0)
    mods, tasks = build_benchmark_tasks(seed=seed, pillars=pillars, track=track)
    title_by_id = {m.PILLAR_ID: m.PILLAR_TITLE for m in mods}
    sem = asyncio.Semaphore(max(1, concurrency))
    t0 = time.perf_counter()

    async def _run_one(task: BenchTask) -> CaseResult:
        async with sem:
            try:
                res = await run_task(
                    task,
                    client,
                    oracle=oracle,
                    min_max_tokens=resolved_max_tokens,
                    temperature=resolved_temp,
                )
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

    # Equal-weight macro-average across pillars (0..100); Omni superset uses 70% Core + 30% Vision
    overall_score = round(sum(ps.score for ps in pillar_summaries) / max(1, len(pillar_summaries)), 2)
    omni_core_score: float | None = None
    omni_vision_score: float | None = None
    if track in ("omni", "omni-vision"):
        from cognitive_bench.tracks.omni import OMNI_VISION_PILLAR_MAP, compute_omni_overall_score

        core_ps = [ps.score for ps in pillar_summaries if ps.pillar in PILLAR_MAP]
        vis_ps = [ps.score for ps in pillar_summaries if ps.pillar in OMNI_VISION_PILLAR_MAP]
        if core_ps:
            omni_core_score = round(sum(core_ps) / len(core_ps), 2)
        if vis_ps:
            omni_vision_score = round(sum(vis_ps) / len(vis_ps), 2)
        if track == "omni" and omni_core_score is not None and omni_vision_score is not None:
            overall_score = compute_omni_overall_score(omni_core_score, omni_vision_score)

    total_passed = sum(r.passed for r in results)
    total_cases = len(results)
    all_effs = [r.efficiency for r in results if r.efficiency is not None]
    overall_eff = round(sum(all_effs) / len(all_effs) * 100.0, 2) if all_effs else None
    total_tokens = sum(r.completion_tokens for r in results)
    tokens_per_case = round(total_tokens / max(1, total_cases), 1)
    avg_latency_ms = round(sum(r.latency_ms for r in results) / max(1, total_cases), 1)
    integrity_failures = sum(1 for r in results if not r.integrity_ok)
    integrity_failure_rate_pct = round(integrity_failures / max(1, total_cases) * 100.0, 2)
    runtime_errors = sum(1 for r in results if isinstance(r.details, dict) and bool(r.details.get("runtime_error")))
    runtime_error_rate_pct = round(runtime_errors / max(1, total_cases) * 100.0, 2)
    truncations = sum(1 for r in results if isinstance(r.details, dict) and bool(r.details.get("truncated")))
    # Non-loop accuracy: macro-average across pillars conditioned on integrity_ok == True (70/30 for Omni superset)
    non_loop_by_pid: dict[str, float] = {}
    for mod in mods:
        clean_prs = [r for r in by_pillar[mod.PILLAR_ID] if r.integrity_ok]
        if clean_prs:
            non_loop_by_pid[mod.PILLAR_ID] = round(sum(r.score for r in clean_prs) / len(clean_prs) * 100.0, 2)
    if track == "omni":
        from cognitive_bench.tracks.omni import OMNI_VISION_PILLAR_MAP, compute_omni_overall_score

        nl_core = [sc for pid, sc in non_loop_by_pid.items() if pid in PILLAR_MAP]
        nl_vis = [sc for pid, sc in non_loop_by_pid.items() if pid in OMNI_VISION_PILLAR_MAP]
        if nl_core and nl_vis:
            non_loop_accuracy = compute_omni_overall_score(
                round(sum(nl_core) / len(nl_core), 2),
                round(sum(nl_vis) / len(nl_vis), 2),
            )
        else:
            non_loop_accuracy = (
                round(sum(non_loop_by_pid.values()) / len(non_loop_by_pid), 2)
                if non_loop_by_pid
                else 0.0
            )
    else:
        non_loop_accuracy = (
            round(sum(non_loop_by_pid.values()) / len(non_loop_by_pid), 2)
            if non_loop_by_pid
            else 0.0
        )
    weight_class, eff_active_b = classify_weight_class(
        arch=arch,
        active_params_b=active_params_b,
        loop_factor=loop_factor,
        effective_active_params_b=effective_active_params_b,
    )
    resolved_total_b = (
        total_params_b
        if total_params_b is not None
        else (active_params_b if arch in ("dense", "hybrid") else None)
    )
    score_per_b = (
        round(overall_score / eff_active_b, 2)
        if eff_active_b is not None and eff_active_b > 0
        else None
    )
    compute_per_case_t = (
        round((eff_active_b * (total_tokens / max(1, total_cases))) / 1000.0, 3)
        if eff_active_b is not None and eff_active_b > 0
        else None
    )

    case_dicts: list[dict[str, Any]] = []
    for r in results:
        d = dataclasses.asdict(r)
        if not dump_traces:
            d.pop("trace", None)
        case_dicts.append(d)

    report: dict[str, Any] = {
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
            "kv_bytes_per_token": kv_bytes_per_token,
            "reasoning_mode": reasoning_mode,
        },
        "eval_config": {
            "max_tokens": resolved_max_tokens,
            "concurrency": concurrency,
            "sampling_profile": resolved_profile,
            "temperature": resolved_temp,
        },
        "active_params_b": active_params_b,
        "summary": {
            "overall_score": overall_score,
            "passed": total_passed,
            "total": total_cases,
            "pass_rate_pct": round(total_passed / max(1, total_cases) * 100.0, 2),
            "tool_efficiency_pct": overall_eff,
            "score_per_active_b": score_per_b,
            "compute_per_case_t": compute_per_case_t,
            "avg_latency_ms": avg_latency_ms,
            "total_completion_tokens": total_tokens,
            "tokens_per_case": tokens_per_case,
            "integrity_failures": integrity_failures,
            "integrity_failure_rate_pct": integrity_failure_rate_pct,
            "truncations": truncations,
            "runtime_errors": runtime_errors,
            "runtime_error_rate_pct": runtime_error_rate_pct,
            "non_loop_accuracy": non_loop_accuracy,
            "wall_seconds": wall_s,
        },
        "pillars": [dataclasses.asdict(ps) for ps in pillar_summaries],
        "cases": case_dicts,
    }
    if track in ("omni", "omni-vision"):
        from cognitive_bench.tracks.omni import (
            OMNI_CORE_WEIGHT,
            OMNI_VERSION,
            OMNI_VISION_WEIGHT,
        )

        report["track"] = track
        report["modalities"] = ["text", "vision"] if track == "omni" else ["vision"]
        report["version"] = OMNI_VERSION
        if track == "omni":
            report["core_version"] = __version__
            report["weighting"] = {"core": OMNI_CORE_WEIGHT, "vision": OMNI_VISION_WEIGHT}
        if omni_core_score is not None:
            report["summary"]["core_score"] = omni_core_score
        if omni_vision_score is not None:
            report["summary"]["vision_score"] = omni_vision_score
        ious = [
            float(r.details["iou"])
            for r in results
            if r.pillar == "o2_ui_grounding" and isinstance(r.details, dict) and r.details.get("iou") is not None
        ]
        clicks = [
            bool(r.details["click_hit"])
            for r in results
            if r.pillar == "o2_ui_grounding" and isinstance(r.details, dict) and "click_hit" in r.details
        ]
        if ious:
            report["summary"]["o2_bbox_mean_iou"] = round(sum(ious) / len(ious), 4)
        if clicks:
            report["summary"]["o2_click_hit_pct"] = round(sum(1 for c in clicks if c) / len(clicks) * 100.0, 2)

        # O5 Small-Object & Micro-Target diagnostics
        o5_ious = [
            float(r.details["o5_small_iou"])
            for r in results
            if isinstance(r.details, dict) and r.details.get("o5_small_iou") is not None
        ]
        o5_maes = [
            float(r.details["o5_edge_mae_px"])
            for r in results
            if isinstance(r.details, dict) and r.details.get("o5_edge_mae_px") is not None
        ]
        o5_clicks = [
            bool(r.details["o5_click_hit"])
            for r in results
            if isinstance(r.details, dict) and "o5_click_hit" in r.details
        ]
        o5_halls = [
            bool(r.details["o5_hallucination"])
            for r in results
            if isinstance(r.details, dict) and "o5_hallucination" in r.details
        ]
        if o5_ious:
            report["summary"]["o5_small_mean_iou"] = round(sum(o5_ious) / len(o5_ious), 4)
        if o5_maes:
            report["summary"]["o5_edge_mae_px"] = round(sum(o5_maes) / len(o5_maes), 2)
        if o5_clicks:
            report["summary"]["o5_micro_click_hit_pct"] = round(
                sum(1 for c in o5_clicks if c) / len(o5_clicks) * 100.0, 2
            )
        if o5_halls:
            report["summary"]["o5_hallucination_rate_pct"] = round(
                sum(1 for h in o5_halls if h) / len(o5_halls) * 100.0, 2
            )
    return report
