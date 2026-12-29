"""CLI entrypoint for CognitiveBench (`cognitive-bench`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from cognitive_bench import __version__
from cognitive_bench.client import AnthropicClient, DummyClient, OpenAICompatClient
from cognitive_bench.runner import (
    DEFAULT_PUBLIC_SEED,
    VALID_ARCHS,
    VALID_REASONING_MODES,
    VALID_SAMPLING_PROFILES,
    VALID_TRACKS,
    build_benchmark_tasks,
    run_benchmark,
)


def _render_report(console: Console, report: dict[str, Any]) -> None:
    s = report["summary"]
    tr = str(report.get("track") or "core")
    track_tag = "" if tr == "core" else f"-{'-'.join(w.capitalize() for w in tr.split('-'))}"
    table = Table(
        title=f"CognitiveBench{track_tag} v{report['version']} — {report['model']} (seed={report['seed']})",
        show_lines=True,
    )
    table.add_column("Pillar", style="bold cyan")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Pass", justify="right")
    table.add_column("Eff%", justify="right")
    table.add_column("Avg ms", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Subtasks")

    for p in report["pillars"]:
        eff_str = f"{p['avg_efficiency']:.1f}%" if p["avg_efficiency"] is not None else "—"
        sub_str = " | ".join(f"{k}:{v:.0f}%" for k, v in p["subtasks"].items())
        table.add_row(
            f"{p['pillar']}\n[dim]{p['title']}[/dim]",
            f"{p['score']:.1f}",
            f"{p['passed']}/{p['total']}",
            eff_str,
            f"{p['avg_latency_ms']:.0f}",
            f"{p['total_tokens']:,}",
            sub_str,
        )

    console.print(table)
    meta = report.get("model_metadata") or {}
    cls_head = (
        f" | Class: {meta.get('weight_class')}/{meta.get('arch')} ({meta.get('reasoning_mode')})"
        if meta.get("weight_class") and meta.get("weight_class") != "unclassified"
        else ""
    )
    eff_head = f" | Tool Eff: {s['tool_efficiency_pct']:.1f}%" if s["tool_efficiency_pct"] is not None else ""
    spb_head = f" | Score/ActiveB: {s['score_per_active_b']:.2f}" if s["score_per_active_b"] is not None else ""
    cpc_head = f" | Compute/Case: {s['compute_per_case_t']:.2f}T" if s.get("compute_per_case_t") is not None else ""
    nl_head = (
        f" | Non-Loop Acc: {s['non_loop_accuracy']:.2f}%"
        if s.get("non_loop_accuracy") is not None
        else ""
    )
    if_rate = s.get("integrity_failure_rate_pct")
    if_str = f"{s['integrity_failures']} ({if_rate:.1f}%)" if if_rate is not None else str(s["integrity_failures"])
    rt_errs = int(s.get("runtime_errors", 0))
    rt_str = f" | [bold red]Runtime Errs: {rt_errs}[/bold red]" if rt_errs > 0 else ""
    iou_str = (
        f" | O2 BBox IoU: {s['o2_bbox_mean_iou']:.3f} (Click-Hit: {s.get('o2_click_hit_pct', 0.0):.1f}%)"
        if s.get("o2_bbox_mean_iou") is not None
        else ""
    )
    o5_str = (
        f" | O5 Small IoU: {s['o5_small_mean_iou']:.3f} (MAE: {s.get('o5_edge_mae_px', 0.0):.1f}px, Micro-Hit: {s.get('o5_micro_click_hit_pct', 0.0):.1f}%, Halluc: {s.get('o5_hallucination_rate_pct', 0.0):.1f}%)"
        if s.get("o5_small_mean_iou") is not None
        else ""
    )
    split_str = (
        f" | Core (70%): {s['core_score']:.2f} · Vision (30%): {s['vision_score']:.2f}"
        if (s.get("core_score") is not None and s.get("vision_score") is not None)
        else ""
    )
    console.print(
        f"[bold green]OVERALL: {s['overall_score']:.2f} / 100[/bold green] "
        f"({s['passed']}/{s['total']} passed, {s['pass_rate_pct']:.1f}%)"
        f"{split_str}{cls_head}{eff_head}{iou_str}{o5_str}{spb_head}{cpc_head}{nl_head} | Integrity Fails: {if_str}{rt_str} | "
        f"Tokens: {s['total_completion_tokens']:,} | Wall: {s['wall_seconds']:.1f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cognitive-bench",
        description=f"CognitiveBench v{__version__} — Deterministic, trivia-free evaluation of executive cognition & tool-use efficiency.",
    )
    parser.add_argument("--provider", choices=("openai", "anthropic"), default="openai", help="API protocol: openai (default) or anthropic (/v1/messages)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="API base URL")
    parser.add_argument("--model", default="", help="Model name/ID for the endpoint")
    parser.add_argument("--model-label", default=None, help="Display label in scorecard (defaults to --model)")
    parser.add_argument("--api-key", default="EMPTY", help="API key (default: EMPTY for local vLLM/Ollama)")
    parser.add_argument("--extra-body", default=None, help="Optional JSON dict merged into chat completion payload")
    parser.add_argument(
        "--seed",
        default=str(DEFAULT_PUBLIC_SEED),
        help=f"Procedural seed: positive integer or 'random' for a fresh logged seed (default: {DEFAULT_PUBLIC_SEED})",
    )
    parser.add_argument(
        "--track",
        choices=VALID_TRACKS,
        default="core",
        help="Evaluation track: core (168 text/tool cases), omni (228 superset: 70%% Core P1-P6 + 30%% Vision O1-O6), or omni-vision (60 vision add-on cases: O1-O6)",
    )
    parser.add_argument("--pillars", nargs="+", default=None, help="Subset of pillars to run (e.g. p1 p2 p4 or o1 o2)")
    parser.add_argument("--concurrency", type=int, default=8, help="Max concurrent requests (default: 8)")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Minimum per-turn max_tokens budget (default: 8192 for --reasoning-mode thinking, 4096 otherwise)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-request HTTP read timeout in seconds (default: 900s for --reasoning-mode thinking, 300s otherwise)",
    )
    parser.add_argument("--arch", choices=VALID_ARCHS, default="unknown", help="Architecture track: dense, hybrid, moe, looped, looped-hybrid, moe-looped, proprietary")
    parser.add_argument("--active-params-b", type=float, default=None, help="Active parameter count per token in billions (for weight class & Score/ActiveB)")
    parser.add_argument("--total-params-b", type=float, default=None, help="Total parameter count in billions (defaults to active-params-b for dense/hybrid)")
    parser.add_argument("--loop-factor", type=float, default=1.0, help="Recurrent depth multiplier for looped models (default: 1.0)")
    parser.add_argument("--effective-active-params-b", type=float, default=None, help="Explicit effective active params/token in billions (for partial-core looped models)")
    parser.add_argument("--kv-bytes-per-token", type=float, default=None, help="BF16/FP16 KV-cache bytes per token at batch=1 (optional memory-bandwidth metadata)")
    parser.add_argument("--reasoning-mode", choices=VALID_REASONING_MODES, default="auto", help="Test-time compute regime: direct, thinking, auto")
    parser.add_argument("--sampling-profile", choices=VALID_SAMPLING_PROFILES, default="canonical", help="Sampling regime: canonical (default temp=0.0) or recommended (companion diagnostic)")
    parser.add_argument("--temperature", type=float, default=None, help="Explicit sampling temperature override (defaults to 0.0 for canonical, 0.6 for recommended)")
    parser.add_argument("--submitted-by", default="", help="GitHub handle or org for multi-submission verification")
    parser.add_argument("--output", type=Path, default=None, help="Write JSON scorecard to path")
    parser.add_argument("--dump-traces", action="store_true", help="Include full message traces in JSON output")
    parser.add_argument("--oracle", action="store_true", help="Run built-in deterministic Oracle (must score 100.0)")
    parser.add_argument("--dummy", action="store_true", help="Run DummyClient floor verification")
    args = parser.parse_args(argv)

    if str(args.seed).strip().lower() == "random":
        resolved_seed = random.SystemRandom().randint(100000, 999999)
    else:
        try:
            resolved_seed = int(args.seed)
            if resolved_seed <= 0:
                raise ValueError
        except ValueError:
            parser.error("--seed must be a positive integer or 'random'.")

    extra_body: dict[str, Any] = {}
    if args.extra_body:
        extra_body = json.loads(args.extra_body)

    resolved_timeout = float(args.timeout) if args.timeout is not None else (900.0 if args.reasoning_mode == "thinking" else 300.0)

    if args.oracle or args.dummy:
        client = DummyClient()
    else:
        if not args.model:
            parser.error("--model is required unless --oracle or --dummy is specified.")
        use_anthropic = args.provider == "anthropic" or "anthropic.com" in args.base_url.lower()
        if use_anthropic:
            base = args.base_url if "anthropic.com" in args.base_url.lower() else "https://api.anthropic.com"
            api_key = args.api_key if args.api_key != "EMPTY" else os.environ.get("ANTHROPIC_API_KEY", "EMPTY")
            client = AnthropicClient(
                args.model,
                api_key=api_key,
                base_url=base,
                extra_body=extra_body,
                timeout_s=resolved_timeout,
            )
        else:
            client = OpenAICompatClient(
                args.base_url,
                args.model,
                api_key=args.api_key,
                extra_body=extra_body,
                timeout_s=resolved_timeout,
            )

    console = Console()
    _, tasks = build_benchmark_tasks(seed=resolved_seed, pillars=args.pillars, track=args.track)

    async def _go() -> dict[str, Any]:
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                track_label = (
                    "CognitiveBench"
                    if args.track == "core"
                    else f"CognitiveBench-{'-'.join(w.capitalize() for w in args.track.split('-'))}"
                )
                tid = progress.add_task(
                    f"Running {track_label} ({args.model_label or ('oracle' if args.oracle else client.model)})",
                    total=len(tasks),
                )
                return await run_benchmark(
                    client,
                    seed=resolved_seed,
                    pillars=args.pillars,
                    track=args.track,
                    concurrency=args.concurrency,
                    oracle=args.oracle,
                    model_label=args.model_label,
                    arch=args.arch,
                    active_params_b=args.active_params_b,
                    total_params_b=args.total_params_b,
                    loop_factor=args.loop_factor,
                    effective_active_params_b=args.effective_active_params_b,
                    kv_bytes_per_token=args.kv_bytes_per_token,
                    reasoning_mode=args.reasoning_mode,
                    sampling_profile=args.sampling_profile,
                    temperature=args.temperature,
                    submitted_by=args.submitted_by,
                    max_tokens=args.max_tokens,
                    dump_traces=args.dump_traces,
                    on_case_done=lambda _: progress.advance(tid, 1),
                )
        finally:
            await client.aclose()

    report = asyncio.run(_go())
    _render_report(console, report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        console.print(f"[dim]Saved JSON scorecard -> {args.output}[/dim]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
