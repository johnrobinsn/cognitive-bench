"""Deterministic PR scorecard validator for CognitiveBench submissions.

Checks every JSON scorecard in results/ for:
- Valid benchmark header & non-oracle execution
- Exact expected case IDs (all current-suite cases present, no duplicates)
- Exact mathematical consistency between per-case scores, pillar averages, and headline overall score
- Valid model_metadata (arch, reasoning_mode, weight_class)
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from collections import defaultdict
from pathlib import Path

from cognitive_bench import __version__
from cognitive_bench.runner import (
    DEFAULT_PUBLIC_SEED,
    VALID_ARCHS,
    VALID_REASONING_MODES,
    VALID_SAMPLING_PROFILES,
    build_benchmark_tasks,
    classify_weight_class,
)

ARCHIVED_VERSION_CASE_COUNTS = {
    "0.1.0-rfc": 150,
    "0.1.1-rfc": 150,
    "0.2.0-rfc": 150,
}


@functools.lru_cache(maxsize=16)
def _expected_case_ids(seed: int, track: str = "core") -> frozenset[str]:
    _, expected_tasks = build_benchmark_tasks(seed=seed, track=track)
    return frozenset(t.case_id for t in expected_tasks)


MAX_RUNTIME_ERROR_RATE_PCT = 10.0


def count_runtime_errors(cases: list[dict]) -> int:
    return sum(
        1
        for c in cases
        if isinstance(c, dict) and isinstance(c.get("details"), dict) and bool(c["details"].get("runtime_error"))
    )


def validate_scorecard(path: Path, *, strict_runtime_errors: bool = False) -> list[str]:
    errors: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{path}: invalid JSON ({exc})"]

    if data.get("benchmark") != "CognitiveBench":
        errors.append(f"{path}: benchmark != 'CognitiveBench'")
    if data.get("oracle_mode") is not False:
        errors.append(f"{path}: oracle_mode must be false for submissions")

    seed = data.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed <= 0:
        errors.append(f"{path}: seed={seed!r} must be a positive integer")
        seed_for_check = DEFAULT_PUBLIC_SEED
    else:
        seed_for_check = seed

    meta = data.get("model_metadata")
    if not isinstance(meta, dict):
        errors.append(f"{path}: missing model_metadata object")
    else:
        arch = meta.get("arch")
        if arch not in VALID_ARCHS:
            errors.append(f"{path}: invalid arch '{arch}'")
        rm = meta.get("reasoning_mode")
        if rm not in VALID_REASONING_MODES:
            errors.append(f"{path}: invalid reasoning_mode '{rm}'")
        exp_wc, _ = classify_weight_class(
            arch=str(arch or "unknown"),
            active_params_b=meta.get("active_params_b"),
            loop_factor=float(meta.get("loop_factor") or 1.0),
            effective_active_params_b=meta.get("effective_active_params_b"),
        )
        if meta.get("weight_class") != exp_wc:
            errors.append(f"{path}: weight_class '{meta.get('weight_class')}' != expected '{exp_wc}'")
        kv_b = meta.get("kv_bytes_per_token")
        if kv_b is not None and (not isinstance(kv_b, (int, float)) or isinstance(kv_b, bool) or float(kv_b) < 0):
            errors.append(f"{path}: invalid kv_bytes_per_token '{kv_b}'")

    ecfg = data.get("eval_config") or {}
    sp = ecfg.get("sampling_profile")
    if sp is not None and sp not in VALID_SAMPLING_PROFILES:
        errors.append(f"{path}: invalid sampling_profile '{sp}'")

    cases = data.get("cases")
    if not isinstance(cases, list):
        return errors + [f"{path}: missing cases list"]

    got_ids = [c.get("case_id") for c in cases]
    if len(got_ids) != len(set(got_ids)):
        errors.append(f"{path}: duplicate case_ids found")
    track = str(data.get("track") or "core")
    sc_ver = str(data.get("version") or "")
    if track in ("omni", "omni-vision"):
        from cognitive_bench.tracks.omni import OMNI_VERSION

        if sc_ver == OMNI_VERSION:
            expected_ids = _expected_case_ids(seed_for_check, track)
            missing = expected_ids - set(got_ids)
            extra = set(got_ids) - expected_ids
            if missing:
                errors.append(f"{path}: missing {len(missing)} {track} case_ids (e.g. {sorted(missing)[:3]})")
            if extra:
                errors.append(f"{path}: unexpected {len(extra)} {track} case_ids (e.g. {sorted(extra)[:3]})")
        else:
            errors.append(f"{path}: unknown {track} track version '{sc_ver}' (expected '{OMNI_VERSION}')")
    elif sc_ver == __version__:
        expected_ids = _expected_case_ids(seed_for_check, "core")
        missing = expected_ids - set(got_ids)
        extra = set(got_ids) - expected_ids
        if missing:
            errors.append(f"{path}: missing {len(missing)} case_ids (e.g. {sorted(missing)[:3]})")
        if extra:
            errors.append(f"{path}: unexpected {len(extra)} case_ids (e.g. {sorted(extra)[:3]})")
    else:
        exp_archived_n = ARCHIVED_VERSION_CASE_COUNTS.get(sc_ver)
        if exp_archived_n is None:
            exp_archived_n = len(_expected_case_ids(seed_for_check, "core"))
        if len(got_ids) != exp_archived_n:
            errors.append(f"{path}: archived version '{sc_ver}' has {len(got_ids)} cases, expected {exp_archived_n}")

    # Recompute pillar & overall scores from per-case records
    by_pillar: dict[str, list[float]] = defaultdict(list)
    for c in cases:
        sc = c.get("score")
        if not isinstance(sc, (int, float)) or not (0.0 <= float(sc) <= 1.0):
            errors.append(f"{path}: invalid case score {sc} on {c.get('case_id')}")
            continue
        by_pillar[str(c.get("pillar"))].append(float(sc))

    recomputed_pillar_scores: dict[str, float] = {}
    for p in data.get("pillars") or []:
        pid = p.get("pillar")
        vals = by_pillar.get(pid, [])
        exp_p = round(sum(vals) / max(1, len(vals)) * 100.0, 2)
        recomputed_pillar_scores[pid] = exp_p
        if abs(float(p.get("score", -1)) - exp_p) > 0.05:
            errors.append(f"{path}: pillar {pid} score {p.get('score')} != recomputed {exp_p}")

    if recomputed_pillar_scores:
        if track == "omni":
            from cognitive_bench.pillars import PILLAR_MAP
            from cognitive_bench.tracks.omni import OMNI_VISION_PILLAR_MAP, compute_omni_overall_score

            core_vals = [sc for pid, sc in recomputed_pillar_scores.items() if pid in PILLAR_MAP]
            vis_vals = [sc for pid, sc in recomputed_pillar_scores.items() if pid in OMNI_VISION_PILLAR_MAP]
            if core_vals and vis_vals:
                exp_core = round(sum(core_vals) / len(core_vals), 2)
                exp_vis = round(sum(vis_vals) / len(vis_vals), 2)
                exp_overall = compute_omni_overall_score(exp_core, exp_vis)
                got_core = (data.get("summary") or {}).get("core_score")
                got_vis = (data.get("summary") or {}).get("vision_score")
                if got_core is not None and abs(float(got_core) - exp_core) > 0.05:
                    errors.append(f"{path}: core_score {got_core} != recomputed {exp_core}")
                if got_vis is not None and abs(float(got_vis) - exp_vis) > 0.05:
                    errors.append(f"{path}: vision_score {got_vis} != recomputed {exp_vis}")
            else:
                exp_overall = round(sum(recomputed_pillar_scores.values()) / len(recomputed_pillar_scores), 2)
        else:
            exp_overall = round(sum(recomputed_pillar_scores.values()) / len(recomputed_pillar_scores), 2)
        got_overall = float((data.get("summary") or {}).get("overall_score", -1))
        if abs(got_overall - exp_overall) > 0.05:
            errors.append(f"{path}: overall_score {got_overall} != recomputed {exp_overall}")

    rt_errs = count_runtime_errors(cases)
    rt_rate_pct = round(rt_errs / max(1, len(cases)) * 100.0, 2)
    if strict_runtime_errors and rt_errs > 0:
        errors.append(f"{path}: {rt_errs}/{len(cases)} ({rt_rate_pct:.1f}%) runtime_error cases (strict mode)")
    elif rt_rate_pct > MAX_RUNTIME_ERROR_RATE_PCT:
        errors.append(
            f"{path}: {rt_errs}/{len(cases)} ({rt_rate_pct:.1f}%) runtime_error cases exceeds {MAX_RUNTIME_ERROR_RATE_PCT:.0f}% threshold"
        )

    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cognitive-bench-validate", description="Validate submitted JSON scorecards.")
    ap.add_argument("results_dir", type=Path, nargs="?", default=Path("results"), help="Directory containing JSON scorecards")
    ap.add_argument(
        "--strict-runtime-errors",
        action="store_true",
        help="Fail validation on any scorecard with >= 1 runtime_error (default fails only above 10% and warns otherwise)",
    )
    args = ap.parse_args(argv)

    files = sorted(args.results_dir.rglob("*.json"))
    if not files:
        print(f"No JSON scorecards found under {args.results_dir}")
        return 0

    all_errors: list[str] = []
    for f in files:
        errs = validate_scorecard(f, strict_runtime_errors=args.strict_runtime_errors)
        if errs:
            all_errors.extend(errs)
        else:
            rt_n = 0
            try:
                rt_n = count_runtime_errors(json.loads(f.read_text(encoding="utf-8")).get("cases") or [])
            except Exception:
                pass
            if rt_n > 0:
                print(f"OK (WARN: {rt_n} runtime_error case(s)): {f}")
            else:
                print(f"OK: {f}")

    if all_errors:
        print("\nValidation FAILED:", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"\nAll {len(files)} scorecard(s) passed deterministic validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
