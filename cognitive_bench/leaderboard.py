"""Render multi-version, Weight-Class × Architecture stratified leaderboards (Markdown + Web JSON).

Features:
- Multi-version support: automatically groups results by benchmark `version` (e.g., `0.1.0-rfc`, `1.0.0`).
- Headline Featherweight Spotlight: highlights the `<= 4.5B` class and tracks the gap to the Middleweight leader.
- Multi-submission independent verification:
  - >= 2 independent `submitted_by` handles agreeing within ±2.5 overall points -> `✓ verified (N×)`.
  - >= 2 independent handles diverging by > 2.5 points -> `⚠ disputed (N×, Δ...)`.
  - Single submission -> `self-reported` (or `baseline` for initial reference runs).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

CLASS_ORDER = ["featherweight", "lightweight", "middleweight", "heavyweight", "unclassified"]
CLASS_LABELS_BY_LENS = {
    "memory": {
        "featherweight": "Featherweight (≤ 16 GiB VRAM @128K)",
        "lightweight": "Lightweight (> 16 – 32 GiB VRAM @128K)",
        "middleweight": "Middleweight (> 32 – 80 GiB VRAM @128K)",
        "heavyweight": "Heavyweight (> 80 GiB / Proprietary)",
        "unclassified": "Unclassified",
    },
    "footprint": {
        "featherweight": "Featherweight (≤ 4.5B total weights)",
        "lightweight": "Lightweight (> 4.5B – 15B total weights)",
        "middleweight": "Middleweight (> 15B – 40B total weights)",
        "heavyweight": "Heavyweight (> 40B / Proprietary)",
        "unclassified": "Unclassified",
    },
    "compute": {
        "featherweight": "Featherweight (≤ 4.5B eff. active)",
        "lightweight": "Lightweight (> 4.5B – 15B eff. active)",
        "middleweight": "Middleweight (> 15B – 40B eff. active)",
        "heavyweight": "Heavyweight (> 40B / Proprietary)",
        "unclassified": "Unclassified",
    },
}
CLASS_LABELS = CLASS_LABELS_BY_LENS["memory"]
VERIFY_TOLERANCE_PTS = 2.5

# Architecture-verified asymptotic O(L) BF16 KV-cache growth per token (batch=1)
# Formula: 2 (K,V) * unique_unbounded_global_kv_layers * num_kv_heads * head_dim * 2 bytes (BF16).
# Constant-size O(1) buffers (SSM/Mamba/Gated DeltaNet states & fixed sliding-window attention) do not grow with L.
# Looped transformers without KV sharing across passes (e.g. Nanbeige4.3-3B, basil-1b, Inkling-2-Mini) multiply by loop passes.
KNOWN_KV_SPECS: dict[str, tuple[int, str]] = {
    "google/gemma-4-e2b-it": (6144, "3 unique global layers (28 SWA-512 + 20 KV-shared, 1×512) · 6 KiB/tok"),
    "meta-models/muse-glimmer-1.5-30b": (13312, "13 global GQA layers (39 SWA-2048, 2×128) · 13 KiB/tok"),
    "google/gemma-4-e4b-it": (16384, "4 unique global layers (35 SWA-512 + 18 KV-shared, 2×512) · 16 KiB/tok"),
    "nvidia/nvidia-nemotron-3-nano-4b": (16384, "4 global GQA layers (38 Mamba-2/MLP, 8×128) · 16 KiB/tok"),
    "qwen/qwen4-35b-a3b-fp8": (20480, "10 global GQA layers (30 linear DeltaNet, 2×256) · 20 KiB/tok"),
    "openai/gpt-oss-20b": (24576, "12 global GQA layers (12 SWA-128, 8×64) · 24 KiB/tok"),
    "nvidia/nvidia-nemotron-labs-dory2.0-4b [1x]": (24576, "6 global GQA layers (23 GDP + 23 MLP, 1× depth, 8×128) · 24 KiB/tok"),
    "nvidia/nvidia-nemotron-labs-dory2.0-4b [2x last-loop]": (24576, "6 global GQA layers (23 GDP + 23 MLP, 2× loop, last-loop KV sharing, 8×128) · 24 KiB/tok"),
    "nvidia/nvidia-nemotron-labs-dory2.0-4b [4x last-loop]": (24576, "6 global GQA layers (23 GDP + 23 MLP, 4× loop, last-loop KV sharing, 8×128) · 24 KiB/tok"),
    "johnrobinsn/cogcore-gemma4-e2b": (6144, "3 unique global layers (28 SWA-512 + 20 KV-shared, 1×512) · 6 KiB/tok"),
    "johnrobinsn/cogcore-qwen3.5-4b": (32768, "8 global GQA layers (24 linear DeltaNet, 4×256) · 32 KiB/tok"),
    "qwen/qwen3.5-4b": (32768, "8 global GQA layers (24 linear DeltaNet, 4×256) · 32 KiB/tok"),
    "thinkingmachines/inkling-2-mini": (32768, "8 eff. global layers (20 SWA-1024; 2 global in 3× loop core, 8×128) · 32 KiB/tok"),
    "qwen/qwen3.8-27b-fp8": (65536, "16 global GQA layers (48 linear DeltaNet, 4×256) · 64 KiB/tok"),
    "huggingfacetb/smollm3-3b": (73728, "36 global GQA layers (4×128) · 72 KiB/tok"),
    "microsoft/phi-4-mini-instruct": (131072, "32 global GQA layers (8×128) · 128 KiB/tok — high KV growth"),
    "microsoft/phi-4-mini-reasoning": (131072, "32 global GQA layers (8×128) · 128 KiB/tok — high KV growth"),
    "allenai/olmo-2-0425-1b-instruct": (131072, "16 global MHA layers (16×128) · 128 KiB/tok — high KV growth"),
    "nanbeige/nanbeige4.3-3b": (180224, "44 eff. full-attn layers (22×2 looped, distinct KV per pass, 8×128) · 176 KiB/tok — very high KV overhead"),
    "rhine-ai/basil-1b": (237568, "29 eff. full-MHA steps (9 + 5×4 looped, 32×64) · 232 KiB/tok — very high KV overhead"),
}


KNOWN_HF_REPOS: dict[str, str] = {
    "nvidia/nvidia-nemotron-3-nano-4b": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    "nvidia/nvidia-nemotron-labs-dory2.0-4b": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
}


def _resolve_hf_url(model_name: str, meta: dict[str, Any]) -> str | None:
    """Resolve the Hugging Face model card URL for open-weight models (None for proprietary APIs)."""
    explicit = meta.get("hf_url") or meta.get("model_card_url")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    if str(meta.get("arch", "")).lower() == "proprietary":
        return None
    base = model_name.split(" (")[0].split(" [")[0].strip()
    low = base.lower()
    if low in KNOWN_HF_REPOS:
        return f"https://huggingface.co/{KNOWN_HF_REPOS[low]}"
    if "/" in base and not low.startswith(("anthropic/", "google/gemini")):
        return f"https://huggingface.co/{base}"
    return None


def _resolve_kv_metrics(model_name: str, meta: dict[str, Any]) -> tuple[int | None, float | None, float | None, str | None, str | None]:
    base = model_name.split(" (")[0].strip().lower()
    raw = meta.get("kv_bytes_per_token")
    note = None
    if base in KNOWN_KV_SPECS:
        k_bytes, note = KNOWN_KV_SPECS[base]
        if raw is None:
            raw = k_bytes
    if raw is None or float(raw) <= 0:
        return None, None, None, None, None
    kv_b = int(round(float(raw)))
    kv_kib = round(kv_b / 1024.0, 1)
    kv_gb_128k = round((kv_b * 131072) / (1024 ** 3), 2)
    if kv_kib <= 48.0:
        tier = "low"
    elif kv_kib <= 96.0:
        tier = "moderate"
    elif kv_kib <= 144.0:
        tier = "high"
    else:
        tier = "very_high"
    return kv_b, kv_kib, kv_gb_128k, tier, note


def _classify_params_b(val_b: float | None, arch: str) -> str:
    if arch == "proprietary":
        return "heavyweight"
    if val_b is None or val_b <= 0:
        return "unclassified"
    if val_b <= 4.5:
        return "featherweight"
    if val_b <= 15.0:
        return "lightweight"
    if val_b <= 40.0:
        return "middleweight"
    return "heavyweight"


def _classify_vram_gb(vram_gb: float | None, arch: str) -> str:
    """Stratify by total BF16 deployment VRAM at 128K context (Weights + KV, batch=1)."""
    if arch == "proprietary":
        return "heavyweight"
    if vram_gb is None or vram_gb <= 0:
        return "unclassified"
    if vram_gb <= 16.0:
        return "featherweight"
    if vram_gb <= 32.0:
        return "lightweight"
    if vram_gb <= 80.0:
        return "middleweight"
    return "heavyweight"


def _fmt_vram_memory(vram_gb: float | None, tot_b: float | None, arch: str) -> str:
    if arch == "proprietary":
        return "closed"
    if vram_gb is None:
        return f"{tot_b:g}B" if tot_b is not None else "—"
    v_str = f"{vram_gb:.1f}G"
    if tot_b is not None:
        return f"{v_str} · {tot_b:g}B"
    return v_str


def _fmt_params(meta: dict[str, Any], *, primary: str = "compute") -> str:
    eff = meta.get("effective_active_params_b")
    act = meta.get("active_params_b")
    tot = meta.get("total_params_b")
    arch = meta.get("arch", "unknown")
    if arch == "proprietary":
        return "closed"
    if eff is None and act is None and tot is None:
        return "—"
    a_val = eff if eff is not None else (act if act is not None else tot)
    t_val = tot if tot is not None else a_val
    if t_val is not None and a_val is not None and abs(float(t_val) - float(a_val)) > 0.15:
        if primary == "footprint":
            return f"{t_val:g}B tot / {a_val:g}B eff"
        return f"{a_val:g}B eff / {t_val:g}B tot"
    return f"{t_val:g}B"


def _median_of_seed_medians(grp: list[dict[str, Any]], extractor: Any) -> float | None:
    """Compute per-seed median first, then median across seeds (equal weight per seed; exact mean for 2 seeds)."""
    by_seed: dict[int, list[float]] = defaultdict(list)
    for x in grp:
        val = extractor(x)
        if val is not None:
            by_seed[int(x.get("seed", 0))].append(float(val))
    if not by_seed:
        return None
    seed_meds = [float(statistics.median(vals)) for _, vals in sorted(by_seed.items())]
    return float(statistics.median(seed_meds))


def _extract_non_loop_accuracy(rec: dict[str, Any]) -> float | None:
    s = rec.get("summary") or {}
    if s.get("non_loop_accuracy") is not None:
        return float(s["non_loop_accuracy"])
    cases = rec.get("cases")
    if isinstance(cases, list) and cases:
        by_p: dict[str, list[float]] = defaultdict(list)
        for c in cases:
            if c.get("integrity_ok", True):
                by_p[str(c.get("pillar", ""))].append(float(c.get("score", 0.0)))
        if not by_p:
            return 0.0
        p_scores = [round(sum(vs) / len(vs) * 100.0, 2) for vs in by_p.values() if vs]
        return round(sum(p_scores) / len(p_scores), 2) if p_scores else 0.0
    if int(s.get("integrity_failures", 0)) == 0 and s.get("overall_score") is not None:
        return float(s["overall_score"])
    return None


def _extract_int_fail_rate(rec: dict[str, Any]) -> float:
    s = rec.get("summary") or {}
    if s.get("integrity_failure_rate_pct") is not None:
        return float(s["integrity_failure_rate_pct"])
    tot = int(s.get("total") or len(rec.get("cases") or []) or 150)
    fails = int(s.get("integrity_failures", 0))
    return round(fails / max(1, tot) * 100.0, 2)


def _extract_runtime_errors(rec: dict[str, Any]) -> int:
    s = rec.get("summary") or {}
    if s.get("runtime_errors") is not None:
        return int(s["runtime_errors"])
    cases = rec.get("cases")
    if isinstance(cases, list):
        return sum(
            1
            for c in cases
            if isinstance(c, dict) and isinstance(c.get("details"), dict) and bool(c["details"].get("runtime_error"))
        )
    return 0


def _extract_compute_per_case_t(rec: dict[str, Any]) -> float | None:
    s = rec.get("summary") or {}
    if s.get("compute_per_case_t") is not None:
        return float(s["compute_per_case_t"])
    meta = rec.get("model_metadata") or {}
    eff_b = meta.get("effective_active_params_b") or meta.get("active_params_b")
    tok = s.get("tokens_per_case")
    if eff_b is not None and float(eff_b) > 0 and tok is not None and float(tok) > 0:
        return round((float(eff_b) * float(tok)) / 1000.0, 3)
    return None


def aggregate_submissions(
    records: list[dict[str, Any]],
    *,
    version: str | None = None,
    track: str = "core",
) -> list[dict[str, Any]]:
    """Group multi-seed runs by (model, reasoning_mode, version, sampling_profile).

    Anti-gaming & independent-verification consensus rule:
      1. Submissions are ordered chronologically (oldest first).
      2. Deduplicate by `(submitted_by, seed)`: each submitter gets at most ONE counted
         run per seed (their first chronological run). Repeat runs by the same submitter
         on an already-submitted seed are kept in `submissions` marked `is_duplicate_seed=True`
         (`duplicate (ignored)` in the UI log) and excluded from scoring.
      3. Independent submitters reproducing the same seed (`bob` verifying `alice` on `202601`)
         both count toward that seed's per-seed median (and drive `✓ verified` / `⚠ disputed`).
      4. Final displayed score = median of per-seed medians (exact mean for 2 seeds, equal
         weight per unique seed regardless of how many people reproduced any single seed).
    """
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("benchmark") != "CognitiveBench" or r.get("oracle_mode"):
            continue
        if str(r.get("track") or "core") != track:
            continue
        ver = str(r.get("version") or "0.1.0-rfc")
        if version is not None and ver != version:
            continue
        meta = r.get("model_metadata") or {}
        ecfg = r.get("eval_config") or {}
        sprof = str(ecfg.get("sampling_profile") or "canonical")
        key = (str(r["model"]), str(meta.get("reasoning_mode", "auto")), ver, sprof)
        groups[key].append(r)

    aggregated: list[dict[str, Any]] = []
    for (_, _, ver, sprof), grp in groups.items():
        # Chronological order (oldest first) so each submitter's FIRST run per seed wins
        chrono = sorted(
            grp,
            key=lambda x: (str(x.get("timestamp_utc") or ""), str(x.get("_source_file") or "")),
        )
        seen_sub_seed: set[tuple[str, int]] = set()
        counted: list[dict[str, Any]] = []
        dup_flags: list[tuple[dict[str, Any], bool]] = []
        for x in chrono:
            sub_k = str(x.get("submitted_by") or "anonymous").strip().lower()
            sd = int(x.get("seed", 0))
            is_dup = (sub_k, sd) in seen_sub_seed
            if not is_dup:
                seen_sub_seed.add((sub_k, sd))
                counted.append(x)
            dup_flags.append((x, is_dup))

        counted_sorted = sorted(counted, key=lambda x: x["summary"]["overall_score"])
        rep = counted_sorted[len(counted_sorted) // 2]
        scores = [float(x["summary"]["overall_score"]) for x in counted]
        spread = round(max(scores) - min(scores), 2)
        seeds = sorted({int(x.get("seed", 0)) for x in counted})
        n_seeds = len(seeds)
        n_runs = len(counted)
        n_total_submissions = len(grp)
        submitters = sorted({str(x.get("submitted_by") or "anonymous").strip().lower() for x in counted})
        n_indep = len(submitters)

        # Same-seed independent reproduction check across counted submissions
        by_seed_runs: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for x in counted:
            by_seed_runs[int(x.get("seed", 0))].append(x)
        same_seed_disputed = False
        max_same_seed_spread = 0.0
        for s_grp in by_seed_runs.values():
            s_subs = {str(x.get("submitted_by") or "anonymous").strip().lower() for x in s_grp}
            if len(s_subs) >= 2:
                s_scores = [float(x["summary"]["overall_score"]) for x in s_grp]
                s_sp = round(max(s_scores) - min(s_scores), 2)
                max_same_seed_spread = max(max_same_seed_spread, s_sp)
                if s_sp > VERIFY_TOLERANCE_PTS:
                    same_seed_disputed = True

        seed_sfx = f" · {n_seeds} seeds" if n_seeds >= 2 else ""
        if n_indep >= 2:
            if not same_seed_disputed:
                status = f"✓ verified ({n_indep}×{seed_sfx})"
                status_kind = "verified"
            else:
                status = f"⚠ disputed ({n_indep}×, Δ{max_same_seed_spread:.1f})"
                status_kind = "disputed"
        elif any(x.get("verified_baseline") for x in counted):
            status = f"baseline ({n_seeds} seeds)" if n_seeds >= 2 else "baseline"
            status_kind = "baseline"
        else:
            status = f"self-reported ({n_seeds} seeds)" if n_seeds >= 2 else "self-reported"
            status_kind = "self-reported"

        med_overall = round(float(_median_of_seed_medians(counted, lambda x: x["summary"]["overall_score"]) or 0.0), 2)
        all_pids = sorted({p["pillar"] for x in counted for p in x["pillars"]})
        med_pillars: dict[str, float] = {}
        for pid in all_pids:
            val = _median_of_seed_medians(
                counted,
                lambda x, _pid=pid: next((p["score"] for p in x["pillars"] if p["pillar"] == _pid), None),
            )
            if val is not None:
                med_pillars[pid] = round(val, 1)

        med_eff = _median_of_seed_medians(counted, lambda x: x["summary"].get("tool_efficiency_pct"))
        med_tok = _median_of_seed_medians(counted, lambda x: x["summary"].get("tokens_per_case")) or 0.0
        med_pass = _median_of_seed_medians(counted, lambda x: x["summary"].get("passed", 0)) or 0.0
        med_total = _median_of_seed_medians(counted, lambda x: x["summary"].get("total", 0)) or 0.0
        med_int_fails = _median_of_seed_medians(counted, lambda x: x["summary"].get("integrity_failures", 0)) or 0.0
        med_int_rate = _median_of_seed_medians(counted, _extract_int_fail_rate) or 0.0
        med_non_loop = _median_of_seed_medians(counted, _extract_non_loop_accuracy)
        med_cpc_t = _median_of_seed_medians(counted, _extract_compute_per_case_t)
        med_core_score = _median_of_seed_medians(counted, lambda x: x["summary"].get("core_score"))
        med_vision_score = _median_of_seed_medians(counted, lambda x: x["summary"].get("vision_score"))
        med_bbox_iou = _median_of_seed_medians(counted, lambda x: x["summary"].get("o2_bbox_mean_iou"))
        med_click_hit = _median_of_seed_medians(counted, lambda x: x["summary"].get("o2_click_hit_pct"))
        med_o5_iou = _median_of_seed_medians(counted, lambda x: x["summary"].get("o5_small_mean_iou"))
        med_o5_mae = _median_of_seed_medians(counted, lambda x: x["summary"].get("o5_edge_mae_px"))
        med_o5_click = _median_of_seed_medians(counted, lambda x: x["summary"].get("o5_micro_click_hit_pct"))
        med_o5_hall = _median_of_seed_medians(counted, lambda x: x["summary"].get("o5_hallucination_rate_pct"))

        meta = rep.get("model_metadata") or {}
        arch = str(meta.get("arch", "unknown"))
        eff_b = meta.get("effective_active_params_b") or meta.get("active_params_b")
        tot_b = meta.get("total_params_b") or eff_b
        spb_eff = round(med_overall / eff_b, 2) if eff_b and eff_b > 0 else None
        spb_tot = round(med_overall / tot_b, 2) if tot_b and tot_b > 0 else None
        if med_cpc_t is None and eff_b and eff_b > 0 and med_tok > 0:
            med_cpc_t = round((float(eff_b) * float(med_tok)) / 1000.0, 3)
        compute_cls = meta.get("weight_class") or _classify_params_b(eff_b, arch)
        footprint_cls = _classify_params_b(tot_b, arch)

        submissions_log = []
        for x, is_dup in sorted(
            dup_flags,
            key=lambda pair: (str(pair[0].get("timestamp_utc") or ""), int(pair[0].get("seed", 0))),
            reverse=True,
        ):
            xs = x["summary"]
            submissions_log.append(
                {
                    "file": str(x.get("_source_file") or ""),
                    "seed": int(x.get("seed", 0)),
                    "timestamp_utc": str(x.get("timestamp_utc") or ""),
                    "submitted_by": str(x.get("submitted_by") or "anonymous"),
                    "verified_baseline": bool(x.get("verified_baseline", False)),
                    "is_duplicate_seed": is_dup,
                    "counted": not is_dup,
                    "overall_score": round(float(xs["overall_score"]), 2),
                    "core_score": round(float(xs["core_score"]), 2) if xs.get("core_score") is not None else None,
                    "vision_score": round(float(xs["vision_score"]), 2) if xs.get("vision_score") is not None else None,
                    "o2_bbox_mean_iou": round(float(xs["o2_bbox_mean_iou"]), 4) if xs.get("o2_bbox_mean_iou") is not None else None,
                    "o5_small_mean_iou": round(float(xs["o5_small_mean_iou"]), 4) if xs.get("o5_small_mean_iou") is not None else None,
                    "o5_edge_mae_px": round(float(xs["o5_edge_mae_px"]), 2) if xs.get("o5_edge_mae_px") is not None else None,
                    "o5_hallucination_rate_pct": round(float(xs["o5_hallucination_rate_pct"]), 1) if xs.get("o5_hallucination_rate_pct") is not None else None,
                    "passed": int(xs.get("passed", 0)),
                    "total": int(xs.get("total", 0)),
                    "pass_rate_pct": round(float(xs.get("pass_rate_pct", 0.0)), 1),
                    "pillars": {p["pillar"]: round(float(p["score"]), 1) for p in x.get("pillars", [])},
                    "tool_efficiency_pct": round(float(xs["tool_efficiency_pct"]), 1)
                    if xs.get("tool_efficiency_pct") is not None
                    else None,
                    "tokens_per_case": round(float(xs.get("tokens_per_case", 0.0)), 0),
                    "compute_per_case_t": _extract_compute_per_case_t(x),
                    "integrity_failures": int(xs.get("integrity_failures", 0)),
                    "integrity_failure_rate_pct": _extract_int_fail_rate(x),
                    "runtime_errors": _extract_runtime_errors(x),
                    "non_loop_accuracy": _extract_non_loop_accuracy(x),
                    "wall_seconds": round(float(xs.get("wall_seconds", 0.0)), 1),
                    "eval_config": x.get("eval_config") or {},
                }
            )

        kv_b, kv_kib, kv_gb_128k, kv_tier, kv_note = _resolve_kv_metrics(str(rep["model"]), meta)
        weights_gb_bf16 = (
            round((float(tot_b) * 2.0 * 1e9) / (1024 ** 3), 2)
            if (arch != "proprietary" and tot_b is not None and float(tot_b) > 0)
            else None
        )
        if weights_gb_bf16 is not None and kv_gb_128k is not None:
            vram_gb_128k: float | None = round(weights_gb_bf16 + kv_gb_128k, 2)
        elif weights_gb_bf16 is not None:
            vram_gb_128k = weights_gb_bf16
        else:
            vram_gb_128k = None
        memory_cls = _classify_vram_gb(vram_gb_128k, arch)
        sp_vram = round(med_overall / vram_gb_128k, 2) if (vram_gb_128k is not None and vram_gb_128k > 0) else None
        hf_url = _resolve_hf_url(str(rep["model"]), meta)
        entry_dict: dict[str, Any] = {
            "model": rep["model"],
            "hf_url": hf_url,
            "version": ver,
            "sampling_profile": sprof,
            "seed": seeds[0] if seeds else 202601,
            "seeds": seeds,
            "n_seeds": n_seeds,
            "n_runs": n_runs,
            "n_total_submissions": n_total_submissions,
            "model_metadata": meta,
            "memory_class": memory_cls,
            "footprint_class": footprint_cls,
            "compute_class": compute_cls,
            "params_display": _fmt_params(meta, primary="compute"),
            "params_display_footprint": _fmt_params(meta, primary="footprint"),
            "params_display_memory": _fmt_vram_memory(vram_gb_128k, tot_b, arch),
            "overall_score": med_overall,
            "score_min": round(min(scores), 2),
            "score_max": round(max(scores), 2),
            "passed": int(round(med_pass)),
            "total": int(round(med_total)),
            "pillars": med_pillars,
            "tool_efficiency_pct": round(med_eff, 1) if med_eff is not None else None,
            "tokens_per_case": round(med_tok, 0),
            "compute_per_case_t": round(med_cpc_t, 3) if med_cpc_t is not None else None,
            "integrity_failures": round(med_int_fails, 1),
            "integrity_failure_rate_pct": round(med_int_rate, 2),
            "max_runtime_errors": max((_extract_runtime_errors(x) for x in counted), default=0),
            "non_loop_accuracy": round(med_non_loop, 2) if med_non_loop is not None else None,
            "weights_gb_bf16": weights_gb_bf16,
            "kv_bytes_per_token": kv_b,
            "kv_kb_per_token": kv_kib,
            "kv_gb_128k": kv_gb_128k,
            "vram_gb_128k": vram_gb_128k,
            "kv_tier": kv_tier,
            "kv_note": kv_note,
            "score_per_active_b": spb_eff,
            "score_per_total_b": spb_tot,
            "score_per_vram_gb": sp_vram,
            "verification": status,
            "verification_kind": status_kind,
            "n_independent_runs": n_indep,
            "submitters": submitters,
            "score_spread": spread,
            "submissions": submissions_log,
        }
        if track != "core":
            entry_dict["track"] = track
            if med_core_score is not None:
                entry_dict["core_score"] = round(med_core_score, 2)
            if med_vision_score is not None:
                entry_dict["vision_score"] = round(med_vision_score, 2)
            if med_bbox_iou is not None:
                entry_dict["o2_bbox_mean_iou"] = round(med_bbox_iou, 4)
            if med_click_hit is not None:
                entry_dict["o2_click_hit_pct"] = round(med_click_hit, 1)
            if med_o5_iou is not None:
                entry_dict["o5_small_mean_iou"] = round(med_o5_iou, 4)
            if med_o5_mae is not None:
                entry_dict["o5_edge_mae_px"] = round(med_o5_mae, 2)
            if med_o5_click is not None:
                entry_dict["o5_micro_click_hit_pct"] = round(med_o5_click, 1)
            if med_o5_hall is not None:
                entry_dict["o5_hallucination_rate_pct"] = round(med_o5_hall, 1)
        aggregated.append(entry_dict)

    aggregated.sort(key=lambda r: r["overall_score"], reverse=True)
    return aggregated


def compose_omni_record(core_rec: dict[str, Any], vision_rec: dict[str, Any]) -> dict[str, Any]:
    """Compose a matching Core (P1-P6) + Omni-Vision (O1-O5) scorecard pair into a 70/30 Omni superset record."""
    from cognitive_bench.tracks.omni import (
        OMNI_CORE_WEIGHT,
        OMNI_VISION_WEIGHT,
        compute_omni_overall_score,
    )

    core_pillars = list(core_rec.get("pillars") or [])
    vis_pillars = list(vision_rec.get("pillars") or [])
    all_pillars = core_pillars + vis_pillars

    cs = core_rec.get("summary") or {}
    vs = vision_rec.get("summary") or {}
    core_score = (
        round(sum(float(p["score"]) for p in core_pillars) / len(core_pillars), 2)
        if core_pillars
        else round(float(cs.get("overall_score", 0.0)), 2)
    )
    vision_score = (
        round(sum(float(p["score"]) for p in vis_pillars) / len(vis_pillars), 2)
        if vis_pillars
        else round(float(vs.get("overall_score", 0.0)), 2)
    )
    overall = compute_omni_overall_score(core_score, vision_score)

    passed = int(cs.get("passed", 0)) + int(vs.get("passed", 0))
    total = int(cs.get("total", 0)) + int(vs.get("total", 0))
    total_tok = int(cs.get("total_completion_tokens", 0)) + int(vs.get("total_completion_tokens", 0))
    tok_per_case = round(total_tok / max(1, total), 1)
    int_fails = int(cs.get("integrity_failures", 0)) + int(vs.get("integrity_failures", 0))
    rt_errs = _extract_runtime_errors(core_rec) + _extract_runtime_errors(vision_rec)
    all_cases = list(core_rec.get("cases") or []) + list(vision_rec.get("cases") or [])

    meta = dict(core_rec.get("model_metadata") or vision_rec.get("model_metadata") or {})
    eff_b = meta.get("effective_active_params_b") or meta.get("active_params_b")
    cpc_t = round((float(eff_b) * tok_per_case) / 1000.0, 3) if (eff_b and float(eff_b) > 0) else None

    return {
        "benchmark": "CognitiveBench",
        "track": "omni",
        "modalities": ["text", "vision"],
        "version": str(vision_rec.get("version") or "0.1.0-rfc"),
        "core_version": str(core_rec.get("version") or ""),
        "weighting": {"core": OMNI_CORE_WEIGHT, "vision": OMNI_VISION_WEIGHT},
        "seed": int(vision_rec.get("seed", core_rec.get("seed", 202601))),
        "timestamp_utc": max(str(core_rec.get("timestamp_utc") or ""), str(vision_rec.get("timestamp_utc") or "")),
        "model": str(vision_rec.get("model") or core_rec.get("model")),
        "oracle_mode": False,
        "submitted_by": str(vision_rec.get("submitted_by") or core_rec.get("submitted_by") or "anonymous"),
        "verified_baseline": bool(core_rec.get("verified_baseline") and vision_rec.get("verified_baseline")),
        "model_metadata": meta,
        "eval_config": dict(vision_rec.get("eval_config") or core_rec.get("eval_config") or {}),
        "_source_file": f"{core_rec.get('_source_file', 'core')} + {vision_rec.get('_source_file', 'omni-vision')}",
        "summary": {
            "overall_score": overall,
            "core_score": core_score,
            "vision_score": vision_score,
            "o2_bbox_mean_iou": vs.get("o2_bbox_mean_iou"),
            "o2_click_hit_pct": vs.get("o2_click_hit_pct"),
            "o5_small_mean_iou": vs.get("o5_small_mean_iou"),
            "o5_edge_mae_px": vs.get("o5_edge_mae_px"),
            "o5_micro_click_hit_pct": vs.get("o5_micro_click_hit_pct"),
            "o5_hallucination_rate_pct": vs.get("o5_hallucination_rate_pct"),
            "passed": passed,
            "total": total,
            "pass_rate_pct": round(passed / max(1, total) * 100.0, 2),
            "tool_efficiency_pct": cs.get("tool_efficiency_pct"),
            "compute_per_case_t": cpc_t,
            "total_completion_tokens": total_tok,
            "tokens_per_case": tok_per_case,
            "integrity_failures": int_fails,
            "integrity_failure_rate_pct": round(int_fails / max(1, total) * 100.0, 2),
            "runtime_errors": rt_errs,
            "wall_seconds": round(float(cs.get("wall_seconds", 0.0)) + float(vs.get("wall_seconds", 0.0)), 2),
        },
        "pillars": all_pillars,
        "cases": all_cases,
    }


def aggregate_omni_submissions(
    records: list[dict[str, Any]],
    *,
    omni_version: str | None = None,
    core_version: str | None = None,
) -> list[dict[str, Any]]:
    """Aggregate CognitiveBench-Omni superset entries (direct 218-case runs + composed Core + Omni-Vision pairs).

    Eligibility: requires both Core (P1-P6) and Vision (O1-O5), and excludes models with vision_score <= 0.0.
    """
    direct_omni: list[dict[str, Any]] = []
    direct_keys: set[tuple[str, str, str, int, str]] = set()
    core_by_key: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    vision_runs: list[dict[str, Any]] = []

    def _base_key(rec: dict[str, Any]) -> tuple[str, str, str, int]:
        meta = rec.get("model_metadata") or {}
        ecfg = rec.get("eval_config") or {}
        return (
            str(rec.get("model", "")),
            str(meta.get("reasoning_mode", "auto")),
            str(ecfg.get("sampling_profile") or "canonical"),
            int(rec.get("seed", 0)),
        )

    for r in records:
        if r.get("benchmark") != "CognitiveBench" or r.get("oracle_mode"):
            continue
        tr = str(r.get("track") or "core")
        ver = str(r.get("version") or "")
        sub = str(r.get("submitted_by") or "anonymous").strip().lower()
        if tr == "omni":
            if omni_version is not None and ver != omni_version:
                continue
            direct_omni.append(r)
            direct_keys.add((*_base_key(r), sub))
        elif tr == "core":
            if core_version is not None and ver != core_version:
                continue
            core_by_key[_base_key(r)].append(r)
        elif tr == "omni-vision":
            if omni_version is not None and ver != omni_version:
                continue
            vision_runs.append(r)

    composed: list[dict[str, Any]] = []
    for vr in vision_runs:
        bk = _base_key(vr)
        sub = str(vr.get("submitted_by") or "anonymous").strip().lower()
        if (*bk, sub) in direct_keys:
            continue
        core_cands = core_by_key.get(bk) or []
        if not core_cands:
            continue
        same_sub = [c for c in core_cands if str(c.get("submitted_by") or "anonymous").strip().lower() == sub]
        chosen_core = (
            sorted(same_sub, key=lambda c: str(c.get("version") or ""), reverse=True)[0]
            if same_sub
            else sorted(core_cands, key=lambda c: (str(c.get("version") or ""), str(c.get("timestamp_utc") or "")), reverse=True)[0]
        )
        composed.append(compose_omni_record(chosen_core, vr))

    entries = aggregate_submissions(direct_omni + composed, version=omni_version, track="omni")
    # Exclude any model that scores 0.0 on Vision (prevents text-only / broken-vision models from ranking on Core alone)
    return [e for e in entries if (e.get("vision_score") or 0.0) > 0.0]


def _build_lens_view(rows: list[dict[str, Any]], lens: str) -> dict[str, Any]:
    cls_key = "memory_class" if lens == "memory" else ("footprint_class" if lens == "footprint" else "compute_class")
    labels = CLASS_LABELS_BY_LENS[lens]
    # Keep canonical temp=0.0 entries as authoritative spotlight & class leaders
    canonical_rows = [r for r in rows if r.get("sampling_profile", "canonical") == "canonical"]
    feather = [r for r in canonical_rows if r.get(cls_key) == "featherweight"]
    middle = [r for r in canonical_rows if r.get(cls_key) == "middleweight"]
    f_top = feather[0] if feather else None
    m_top = middle[0] if middle else None
    gap = round(m_top["overall_score"] - f_top["overall_score"], 2) if (f_top and m_top) else None

    leaders: dict[tuple[str, str], dict[str, Any]] = {}
    for r in canonical_rows:
        m = r["model_metadata"]
        k = (r.get(cls_key, "unclassified"), m.get("arch", "unknown"))
        if k not in leaders or r["overall_score"] > leaders[k]["overall_score"]:
            leaders[k] = r

    return {
        "lens": lens,
        "featherweight_spotlight": {
            "leader": f_top,
            "middleweight_reference": m_top,
            "gap_to_middleweight_pts": gap,
            "entries": feather,
        },
        "class_leaders": [
            {
                "weight_class": wc,
                "weight_class_label": labels.get(wc, wc),
                "arch": arch,
                **rec,
            }
            for wc in CLASS_ORDER
            for (c_wc, arch), rec in sorted(
                [(k, v) for k, v in leaders.items() if k[0] == wc],
                key=lambda kv: kv[1]["overall_score"],
                reverse=True,
            )
        ],
    }


def build_leaderboard_payload(results_dir: Path) -> dict[str, Any]:
    raw_records: list[dict[str, Any]] = []
    repo_root = results_dir.resolve().parent if results_dir.name == "results" else results_dir.resolve()
    for p in sorted(results_dir.rglob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        try:
            rel = p.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            rel = p.name
        if not rel.startswith("results/") and results_dir.name.startswith("v"):
            rel = f"results/{results_dir.name}/{p.name}"
        rec["_source_file"] = rel
        raw_records.append(rec)
    versions = sorted(
        {
            str(r.get("version") or "0.1.0-rfc")
            for r in raw_records
            if r.get("benchmark") == "CognitiveBench"
            and not r.get("oracle_mode")
            and str(r.get("track") or "core") == "core"
        },
        reverse=True,
    )
    by_version: dict[str, Any] = {}
    for ver in versions:
        rows = aggregate_submissions(raw_records, version=ver)
        mem_view = _build_lens_view(rows, "memory")
        fp_view = _build_lens_view(rows, "footprint")
        cp_view = _build_lens_view(rows, "compute")
        all_seeds = sorted({s for r in rows for s in (r.get("seeds") or [r.get("seed", 202601)])})
        by_version[ver] = {
            "version": ver,
            "seed": all_seeds[0] if all_seeds else 202601,
            "seeds": all_seeds,
            "aggregation": "median_of_seed_medians",
            "default_lens": "memory",
            "lenses": {
                "memory": mem_view,
                "footprint": fp_view,
                "compute": cp_view,
            },
            "featherweight_spotlight": mem_view["featherweight_spotlight"],
            "class_leaders": mem_view["class_leaders"],
            "rows": rows,
        }
    payload: dict[str, Any] = {"benchmark": "CognitiveBench", "versions": versions, "by_version": by_version}
    omni_versions = sorted(
        {
            str(r.get("version") or "0.1.0-rfc")
            for r in raw_records
            if r.get("benchmark") == "CognitiveBench"
            and not r.get("oracle_mode")
            and str(r.get("track") or "core") in ("omni", "omni-vision")
        },
        reverse=True,
    )
    if omni_versions:
        omni_by_ver: dict[str, Any] = {}
        for over in omni_versions:
            orows = aggregate_omni_submissions(raw_records, omni_version=over)
            if not orows:
                continue
            omem = _build_lens_view(orows, "memory")
            ofp = _build_lens_view(orows, "footprint")
            ocp = _build_lens_view(orows, "compute")
            oseeds = sorted({s for r in orows for s in (r.get("seeds") or [r.get("seed", 202601)])})
            omni_by_ver[over] = {
                "version": over,
                "track": "omni",
                "seed": oseeds[0] if oseeds else 202601,
                "seeds": oseeds,
                "aggregation": "median_of_seed_medians",
                "default_lens": "memory",
                "lenses": {"memory": omem, "footprint": ofp, "compute": ocp},
                "featherweight_spotlight": omem["featherweight_spotlight"],
                "class_leaders": omem["class_leaders"],
                "rows": orows,
            }
        if omni_by_ver:
            payload["tracks"] = {
                "omni": {
                    "versions": list(omni_by_ver.keys()),
                    "by_version": omni_by_ver,
                }
            }
    return payload


def render_markdown_leaderboard(results_dir: Path, *, version: str | None = None, stratify: str = "memory") -> str:
    payload = build_leaderboard_payload(results_dir)
    if not payload["versions"]:
        return "_No submissions found yet._\n"
    target_ver = version if (version and version in payload["by_version"]) else payload["versions"][0]
    vdata = payload["by_version"][target_ver]
    rows = vdata["rows"]
    lens = stratify if stratify in ("memory", "footprint", "compute") else "memory"
    view = vdata["lenses"][lens]
    spot = view["featherweight_spotlight"]
    is_mem = lens == "memory"
    is_fp = lens == "footprint"
    cls_key = "memory_class" if is_mem else ("footprint_class" if is_fp else "compute_class")
    spb_key = "score_per_vram_gb" if is_mem else ("score_per_total_b" if is_fp else "score_per_active_b")
    spb_hdr = "Score/GiB" if is_mem else ("Score/TotB" if is_fp else "Score/EffB")
    params_key = "params_display_memory" if is_mem else ("params_display_footprint" if is_fp else "params_display")
    params_hdr = "VRAM @128K" if is_mem else ("Params (Tot/Eff)" if is_fp else "Params (Eff/Tot)")
    unit_lbl = "Deployment VRAM @128K" if is_mem else ("Total Weights (L=0)" if is_fp else "Effective Active")
    thresh_lbl = "≤ 16 GiB" if is_mem else "≤ 4.5B"
    unit_noun = "BF16 working VRAM @128K" if is_mem else ("total parameters" if is_fp else "effective active parameters")
    param_meta_key = "total_params_b" if is_fp else "effective_active_params_b"
    seeds_str = ",".join(str(s) for s in (vdata.get("seeds") or [vdata["seed"]]))
    seed_tag = f"seeds={seeds_str}" if len(vdata.get("seeds") or []) > 1 else f"seed={vdata['seed']}"
    lines: list[str] = []

    # 1. Featherweight Spotlight (Headline Challenge!)
    if spot["entries"]:
        lines.append(f"### Featherweight Spotlight — `{thresh_lbl}` {unit_lbl} (`v{target_ver}`, `{seed_tag}`)\n")
        if spot["leader"] and spot["middleweight_reference"]:
            fl, ml, gap = spot["leader"], spot["middleweight_reference"], spot["gap_to_middleweight_pts"]
            if is_mem:
                f_p = fl.get("vram_gb_128k") or 12.0
                m_p = ml.get("vram_gb_128k") or 58.0
                ratio_phrase = f"**{m_p / max(0.1, f_p):.1f}× less {unit_noun}**"
            else:
                f_p = fl["model_metadata"].get(param_meta_key) or fl["model_metadata"].get("effective_active_params_b") or 4.0
                m_p = ml["model_metadata"].get(param_meta_key) or ml["model_metadata"].get("effective_active_params_b") or 27.0
                ratio_phrase = f"**{m_p / max(0.1, f_p):.1f}× fewer {unit_noun}**"
            lines.append(
                f"> **Cognitive Core Challenge:** Current Featherweight leader **{fl['model']}** (**{fl['overall_score']:.2f}**) "
                f"{'trails' if gap > 0 else 'leads'} Middleweight reference **{ml['model']}** (**{ml['overall_score']:.2f}**) by **{abs(gap):.2f} pts** "
                f"at {ratio_phrase}.\n"
            )
        lines.append(f"| Rank | Model | Arch | {params_hdr} | Mode | Overall | Non-Loop | IntF% | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Comp (T) | KV @128K | {spb_hdr} | Status |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for i, r in enumerate(spot["entries"], 1):
            m, pm = r["model_metadata"], r["pillars"]
            spb = f"{r[spb_key]:.2f}" if r[spb_key] is not None else "—"
            eff = f"{r['tool_efficiency_pct']:.1f}%" if r["tool_efficiency_pct"] is not None else "—"
            nl = f"{r['non_loop_accuracy']:.1f}" if r.get("non_loop_accuracy") is not None else "—"
            ifr = f"{r.get('integrity_failure_rate_pct', 0.0):.1f}%"
            cpc = f"{r['compute_per_case_t']:.2f}T" if r.get("compute_per_case_t") is not None else "—"
            kv_g = r.get("kv_gb_128k")
            kv_str = (f"⚠️ {kv_g:.1f}G" if r.get("kv_tier") == "very_high" else f"{kv_g:.2g}G") if kv_g is not None else "—"
            lines.append(
                f"| #{i} | **{r['model']}** | `{m.get('arch', '—')}` | {r[params_key]} | "
                f"`{m.get('reasoning_mode', 'auto')}` | **{r['overall_score']:.2f}** | {nl} | {ifr} | "
                f"{pm.get('p1_logic_math', 0):.1f} | {pm.get('p2_tool_efficiency', 0):.1f} | "
                f"{pm.get('p3_planning', 0):.1f} | {pm.get('p4_executive', 0):.1f} | "
                f"{pm.get('p5_working_memory', 0):.1f} | {pm.get('p6_epistemic_safety', 0):.1f} | "
                f"{eff} | {r['tokens_per_case']:.0f} | {cpc} | {kv_str} | {spb} | {r['verification']} |"
            )
        lines.append("")

    # 2. Overall Open Board
    lines.append(f"### Overall Open Board — by {unit_lbl} (`v{target_ver}`, `{seed_tag}`)\n")
    lines.append(
        f"| Model | Class | Arch | {params_hdr} | Mode | Overall | Non-Loop | IntF% | P1 | P2 | P3 | P4 | P5 | P6 | Tool Eff | Tok/Case | Comp (T) | KV @128K | {spb_hdr} | Status |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        m, pm = r["model_metadata"], r["pillars"]
        spb = f"{r[spb_key]:.2f}" if r[spb_key] is not None else "—"
        eff = f"{r['tool_efficiency_pct']:.1f}%" if r["tool_efficiency_pct"] is not None else "—"
        nl = f"{r['non_loop_accuracy']:.1f}" if r.get("non_loop_accuracy") is not None else "—"
        ifr = f"{r.get('integrity_failure_rate_pct', 0.0):.1f}%"
        cpc = f"{r['compute_per_case_t']:.2f}T" if r.get("compute_per_case_t") is not None else "—"
        kv_g = r.get("kv_gb_128k")
        kv_str = (f"⚠️ {kv_g:.1f}G" if r.get("kv_tier") == "very_high" else f"{kv_g:.2g}G") if kv_g is not None else "—"
        prof_tag = " *(rec)*" if r.get("sampling_profile") == "recommended" else ""
        lines.append(
            f"| **{r['model']}**{prof_tag} | {r.get(cls_key, '—')} | `{m.get('arch', '—')}` | {r[params_key]} | "
            f"`{m.get('reasoning_mode', 'auto')}` | **{r['overall_score']:.2f}** | {nl} | {ifr} | "
            f"{pm.get('p1_logic_math', 0):.1f} | {pm.get('p2_tool_efficiency', 0):.1f} | "
            f"{pm.get('p3_planning', 0):.1f} | {pm.get('p4_executive', 0):.1f} | "
            f"{pm.get('p5_working_memory', 0):.1f} | {pm.get('p6_epistemic_safety', 0):.1f} | "
            f"{eff} | {r['tokens_per_case']:.0f} | {cpc} | {kv_str} | {spb} | {r['verification']} |"
        )

    # 3. Weight-Class × Architecture Leaders
    lines.append(f"\n### Weight-Class × Architecture Leaders (by {unit_lbl})\n")
    lines.append(f"| Weight Class | Architecture Track | Class Leader | Overall | Mode | {params_hdr} | {spb_hdr} | Tok/Case | Status |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cl in view["class_leaders"]:
        m = cl["model_metadata"]
        spb = f"{cl[spb_key]:.2f}" if cl[spb_key] is not None else "—"
        lines.append(
            f"| {cl['weight_class_label']} | `{cl['arch']}` | **{cl['model']}** | **{cl['overall_score']:.2f}** | "
            f"`{m.get('reasoning_mode', 'auto')}` | {cl[params_key]} | {spb} | {cl['tokens_per_case']:.0f} | {cl['verification']} |"
        )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cognitive-bench-board", description="Render stratified CognitiveBench leaderboard.")
    ap.add_argument("results_dir", type=Path, nargs="?", default=Path("results"), help="Directory containing JSON scorecards")
    ap.add_argument("--version", default=None, help="Filter Markdown output to a specific benchmark version")
    ap.add_argument("--stratify", choices=("memory", "footprint", "compute"), default="memory", help="Stratification lens for Markdown output (default: memory)")
    ap.add_argument("--export-json", type=Path, default=None, help="Export multi-version web leaderboard JSON (e.g. docs/data/leaderboard.json)")
    args = ap.parse_args(argv)
    if args.export_json:
        payload = build_leaderboard_payload(args.results_dir)
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Exported multi-version leaderboard JSON -> {args.export_json}")
    else:
        print(render_markdown_leaderboard(args.results_dir, version=args.version, stratify=args.stratify))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
