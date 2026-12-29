"""Verification tests for CognitiveBench-Omni (70/30 proper composable superset: P1-P6 + O1-O5)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from cognitive_bench.client import AnthropicClient, DummyClient
from cognitive_bench.leaderboard import aggregate_omni_submissions, aggregate_submissions
from cognitive_bench.runner import build_benchmark_tasks, run_benchmark
from cognitive_bench.tracks.omni import OMNI_VERSION, compute_omni_overall_score
from cognitive_bench.tracks.omni.render import (
    bbox_edge_mae_px,
    center_in_box,
    compute_iou,
    normalize_point,
    point_in_px_box,
)
from cognitive_bench.types import ModelTurn
from cognitive_bench.validate import validate_scorecard


def test_omni_vision_and_superset_shape_and_determinism() -> None:
    vis_mods_a, vis_tasks_a = build_benchmark_tasks(seed=202601, track="omni-vision")
    vis_mods_b, vis_tasks_b = build_benchmark_tasks(seed=202601, track="omni-vision")

    assert len(vis_mods_a) == 6
    assert len(vis_tasks_a) == 60
    assert [t.case_id for t in vis_tasks_a] == [t.case_id for t in vis_tasks_b]

    # Exact 10 cases per vision pillar and byte-identical PNG rendering
    counts: dict[str, int] = {}
    for ta, tb in zip(vis_tasks_a, vis_tasks_b):
        counts[ta.pillar] = counts.get(ta.pillar, 0) + 1
        assert len(ta.user_images) >= 1
        assert len(ta.user_images) == len(tb.user_images)
        for (ma, ba), (mb, bb) in zip(ta.user_images, tb.user_images):
            assert ma == "image/png" and mb == "image/png"
            assert ba.startswith(b"\x89PNG\r\n\x1a\n")
            assert ba == bb, f"Non-deterministic PNG bytes on {ta.case_id}"
    assert counts == {
        "o1_visual_logic": 10,
        "o2_ui_grounding": 10,
        "o3_diagrams": 10,
        "o4_visual_diff": 10,
        "o5_small_objects": 10,
        "o6_ocr_spatial": 10,
    }

    # Full `omni` track is the exact 12-pillar / 228-case proper superset (Core 168 + Vision 60)
    sup_mods, sup_tasks = build_benchmark_tasks(seed=202601, track="omni")
    _, core_tasks = build_benchmark_tasks(seed=202601, track="core")
    assert len(sup_mods) == 12
    assert len(sup_tasks) == 228
    assert [t.case_id for t in sup_tasks] == [t.case_id for t in core_tasks] + [t.case_id for t in vis_tasks_a]


def test_omni_vision_oracle_100_across_seeds() -> None:
    for seed in (202601, 202602):
        report = asyncio.run(run_benchmark(DummyClient(), seed=seed, track="omni-vision", oracle=True))
        assert report["track"] == "omni-vision"
        assert report["modalities"] == ["vision"]
        assert report["version"] == OMNI_VERSION
        assert report["summary"]["overall_score"] == 100.0
        assert report["summary"]["vision_score"] == 100.0
        assert "core_score" not in report["summary"]
        assert report["summary"]["passed"] == 60
        assert report["summary"]["total"] == 60
        assert report["summary"]["o2_bbox_mean_iou"] == 1.0
        assert report["summary"]["o2_click_hit_pct"] == 100.0
        assert report["summary"]["o5_small_mean_iou"] == 1.0
        assert report["summary"]["o5_edge_mae_px"] <= 1.0
        assert report["summary"]["o5_micro_click_hit_pct"] == 100.0
        assert report["summary"]["o5_hallucination_rate_pct"] == 0.0
        for p in report["pillars"]:
            assert p["score"] == 100.0, f"Oracle failed on {p['pillar']} (seed={seed})"


def test_omni_superset_oracle_100() -> None:
    report = asyncio.run(run_benchmark(DummyClient(), seed=202601, track="omni", oracle=True))
    assert report["track"] == "omni"
    assert report["modalities"] == ["text", "vision"]
    assert report["version"] == OMNI_VERSION
    assert report["weighting"] == {"core": 0.70, "vision": 0.30}
    assert report["summary"]["overall_score"] == 100.0
    assert report["summary"]["core_score"] == 100.0
    assert report["summary"]["vision_score"] == 100.0
    assert report["summary"]["passed"] == 228
    assert report["summary"]["total"] == 228
    assert len(report["pillars"]) == 12
    assert report["summary"]["o2_bbox_mean_iou"] == 1.0
    assert report["summary"]["o2_click_hit_pct"] == 100.0
    assert report["summary"]["o5_small_mean_iou"] == 1.0
    assert report["summary"]["o5_hallucination_rate_pct"] == 0.0


def test_omni_vision_dummy_floor_0() -> None:
    report = asyncio.run(run_benchmark(DummyClient(), seed=202601, track="omni-vision", oracle=False))
    assert report["summary"]["overall_score"] == 0.0
    assert report["summary"]["passed"] == 0


def test_o5_absent_hallucination_detection() -> None:
    _, tasks = build_benchmark_tasks(seed=202601, pillars=["o5"], track="omni-vision")
    absent_tasks = [t for t in tasks if t.subtask == "visual_abstention"]
    assert len(absent_tasks) == 2

    # Absent UI micro-click: hallucinating a point must score 0 and flag o5_hallucination=True
    t_ui = next(t for t in absent_tasks if t.case_id == "o5_absent_01")
    sc, passed, _, det = t_ui.grade_single(ModelTurn(content='{"status": "FOUND", "point": [500, 100]}'))
    assert sc == 0.0 and not passed and det.get("o5_hallucination") is True
    sc2, passed2, _, det2 = t_ui.grade_single(ModelTurn(content='{"status": "NOT_FOUND", "point": null}'))
    assert sc2 == 1.0 and passed2 and det2.get("o5_hallucination") is False

    # Absent schematic small bbox: hallucinating a bbox must score 0 and flag o5_hallucination=True
    t_sc = next(t for t in absent_tasks if t.case_id == "o5_absent_02")
    sc3, passed3, _, det3 = t_sc.grade_single(ModelTurn(content='{"status": "FOUND", "bbox": [700, 600, 720, 620]}'))
    assert sc3 == 0.0 and not passed3 and det3.get("o5_hallucination") is True
    sc4, passed4, _, det4 = t_sc.grade_single(ModelTurn(content='{"status": "NOT_FOUND", "bbox": null}'))
    assert sc4 == 1.0 and passed4 and det4.get("o5_hallucination") is False

    # O6 redacted OCR control: guessing a serial must fail and flag o6_ocr_hallucination=True
    _, o6_tasks = build_benchmark_tasks(seed=202601, pillars=["o6"], track="omni-vision")
    t_red = next(t for t in o6_tasks if t.case_id == "o6_ocr_redacted_01")
    sc5, p5, _, d5 = t_red.grade_single(ModelTurn(content='{"status": "FOUND", "serial": "AB-1234-CD", "total_cents": 9999}'))
    assert sc5 == 0.0 and not p5 and d5.get("o6_ocr_hallucination") is True
    sc6, p6, _, d6 = t_red.grade_single(ModelTurn(content='{"status": "NOT_FOUND", "serial": null, "total_cents": null}'))
    assert sc6 == 1.0 and p6 and d6.get("o6_ocr_hallucination") is False


def test_omni_validator_70_30_and_zero_vision_exclusion(tmp_path: Path) -> None:
    vis_report = asyncio.run(
        run_benchmark(
            DummyClient(),
            seed=202601,
            track="omni-vision",
            oracle=False,
            model_label="test-vlm",
            arch="dense",
            active_params_b=4.0,
            reasoning_mode="direct",
            submitted_by="tester",
        )
    )
    core_report = asyncio.run(
        run_benchmark(
            DummyClient(),
            seed=202601,
            track="core",
            oracle=False,
            model_label="test-vlm",
            arch="dense",
            active_params_b=4.0,
            reasoning_mode="direct",
            submitted_by="tester",
        )
    )
    zero_vis_omni = asyncio.run(
        run_benchmark(
            DummyClient(),
            seed=202601,
            track="omni",
            oracle=False,
            model_label="text-only-vlm",
            arch="dense",
            active_params_b=4.0,
            reasoning_mode="direct",
            submitted_by="tester",
        )
    )

    for name, rec in (("vis.json", vis_report), ("omni.json", zero_vis_omni)):
        p = tmp_path / name
        p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        assert validate_scorecard(p) == []

    # 1. Core leaderboard ignores omni & omni-vision scorecards
    core_entries = aggregate_submissions([core_report, vis_report, zero_vis_omni])
    assert [e["model"] for e in core_entries] == ["test-vlm"]

    # 2. Omni leaderboard excludes Core-only, Vision-only, AND any model with vision_score == 0.0!
    assert aggregate_omni_submissions([core_report]) == []
    assert aggregate_omni_submissions([vis_report]) == []
    assert aggregate_omni_submissions([zero_vis_omni]) == []

    # Even if a model has high Core (80.0) but 0.0 Vision, it MUST be excluded from the Omni leaderboard
    core_high = json.loads(json.dumps(core_report))
    for p in core_high["pillars"]:
        p["score"] = 80.0
    core_high["summary"]["overall_score"] = 80.0
    assert aggregate_omni_submissions([core_high, vis_report]) == []

    # 3. Verify exact 70% Core + 30% Vision weighting on both composed and direct Omni runs
    vis_scored = json.loads(json.dumps(vis_report))
    for p in vis_scored["pillars"]:
        p["score"] = 50.0
    vis_scored["summary"]["overall_score"] = 50.0
    vis_scored["summary"]["vision_score"] = 50.0
    vis_scored["summary"]["o2_bbox_mean_iou"] = 0.82
    vis_scored["summary"]["o2_click_hit_pct"] = 90.0
    vis_scored["summary"]["o5_small_mean_iou"] = 0.74
    vis_scored["summary"]["o5_edge_mae_px"] = 2.8
    vis_scored["summary"]["o5_micro_click_hit_pct"] = 66.7
    vis_scored["summary"]["o5_hallucination_rate_pct"] = 0.0

    direct_scored = json.loads(json.dumps(zero_vis_omni))
    direct_scored["model"] = "direct-vlm"
    for p in direct_scored["pillars"]:
        p["score"] = 60.0 if p["pillar"].startswith("p") else 90.0
    direct_scored["summary"]["core_score"] = 60.0
    direct_scored["summary"]["vision_score"] = 90.0
    direct_scored["summary"]["overall_score"] = compute_omni_overall_score(60.0, 90.0)

    # Validate the 70/30 direct scorecard with validate_scorecard too!
    for c in direct_scored["cases"]:
        c["score"] = 0.6 if c["pillar"].startswith("p") else 0.9
    p_dir = tmp_path / "direct_scored.json"
    p_dir.write_text(json.dumps(direct_scored, indent=2), encoding="utf-8")
    assert validate_scorecard(p_dir) == []

    omni_entries = aggregate_omni_submissions([core_high, vis_scored, direct_scored, zero_vis_omni])
    by_model = {e["model"]: e for e in omni_entries}
    assert set(by_model.keys()) == {"test-vlm", "direct-vlm"}
    # Composed: 0.70 * 80.0 + 0.30 * 50.0 = 56.0 + 15.0 = 71.0
    assert by_model["test-vlm"]["overall_score"] == 71.0
    assert by_model["test-vlm"]["core_score"] == 80.0
    assert by_model["test-vlm"]["vision_score"] == 50.0
    assert by_model["test-vlm"]["o2_bbox_mean_iou"] == 0.82
    assert by_model["test-vlm"]["o5_small_mean_iou"] == 0.74
    assert by_model["test-vlm"]["o5_edge_mae_px"] == 2.8
    assert by_model["test-vlm"]["o5_hallucination_rate_pct"] == 0.0
    assert len(by_model["test-vlm"]["pillars"]) == 12
    # Direct: 0.70 * 60.0 + 0.30 * 90.0 = 42.0 + 27.0 = 69.0
    assert by_model["direct-vlm"]["overall_score"] == 69.0
    assert len(by_model["direct-vlm"]["pillars"]) == 12


def test_anthropic_image_block_conversion() -> None:
    msgs = [
        {"role": "system", "content": "Be brief."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this UI."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
    ]
    client = AnthropicClient("claude-test", api_key="EMPTY")
    try:
        sys_txt, converted = client._convert_messages(msgs)
    finally:
        asyncio.run(client.aclose())
    assert sys_txt == "Be brief."
    assert len(converted) == 1
    blocks = converted[0]["content"]
    assert blocks[0] == {"type": "text", "text": "Inspect this UI."}
    assert blocks[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
    }


def test_bbox_and_micro_point_geometry_helpers() -> None:
    assert compute_iou([100, 100, 200, 200], [100, 100, 200, 200]) == 1.0
    assert compute_iou([0, 0, 100, 100], [200, 200, 300, 300]) == 0.0
    assert center_in_box([140, 140, 160, 160], [100, 100, 200, 200]) is True
    assert center_in_box([250, 250, 270, 270], [100, 100, 200, 200]) is False
    pt = normalize_point(640, 400, 1280, 800)
    assert pt == [500, 500]
    hit, err = point_in_px_box(pt, (631, 391, 649, 409), 1280, 800)
    assert hit is True and err == 0.0
    miss, err_m = point_in_px_box([520, 500], (631, 391, 649, 409), 1280, 800)
    assert miss is False and err_m > 20.0
    assert bbox_edge_mae_px([500, 500, 525, 525], (640, 400, 672, 420), 1280, 800) == 0.0
