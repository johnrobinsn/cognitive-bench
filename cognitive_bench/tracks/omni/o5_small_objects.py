"""Omni-Vision Pillar O5: Full-HD 1920×1080 Small-Object & Micro-Target Mouse Localization (10 cases).

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Frontier v3 calibration on Full-HD 1920×1080 desktop/CAD canvases (< 0.007% frame area per target!):
- o5_micro_click (3):
  - 2 cases: 10×10 px micro-UI controls in a dense 12-tab / 22-file Full-HD IDE (tab close ×, checkbox).
  - 1 case: Razor-thin 10 px concave L-bracket pixel-mask click (150×150 bracket -> huge empty interior!).
- o5_small_bbox (3): Tight [x1, y1, x2, y2] around a unique 11–13 px marker (color + shape + black
  center dot) inside a 160-object (40/zone) Full-HD schematic, graded with strict stepped IoU {0.60, 0.80, 0.90}.
- o5_multi_select (2):
  - 1 case: 7 tiny 11–13 px matching markers among 160 cluttered objects (bipartite matched).
  - 1 case: 8 tiny 12×12 px corner badges across a dense 10×5 (50-card!) file-vault grid.
- o5_absent (2): Identical-schema occluded Full-HD IDE tab & absent 160-object micro-marker -> NOT_FOUND.
"""

from __future__ import annotations

import json
import random
from typing import Any

from PIL import Image, ImageDraw

from cognitive_bench.parsing import extract_json_object
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.tracks.omni.render import (
    BG_DARK,
    BORDER,
    SURFACE,
    TEXT_MAIN,
    TEXT_MUTED,
    bbox_edge_mae_px,
    center_in_box,
    compute_iou,
    draw_centered_text,
    load_font,
    normalize_bbox,
    normalize_point,
    point_in_px_box,
    to_png_bytes,
)
from cognitive_bench.types import ModelTurn

PILLAR_ID = "o5_small_objects"
PILLAR_TITLE = "Small-Object & Micro-Target Mouse Localization"

_CANVAS_W = 1920
_CANVAS_H = 1080

_MARKER_COLORS: dict[str, tuple[int, int, int]] = {
    "Red": (239, 68, 68),
    "Cyan": (6, 182, 212),
    "Amber": (245, 158, 11),
    "Green": (34, 197, 94),
    "Purple": (168, 85, 247),
}
_MARKER_SHAPES = ["Square", "Circle", "Diamond", "Triangle"]


def _draw_micro_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    *,
    has_dot: bool = False,
) -> None:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    outline = (241, 245, 249)
    if shape == "Square":
        draw.rectangle(box, fill=fill, outline=outline, width=1)
    elif shape == "Circle":
        draw.ellipse(box, fill=fill, outline=outline, width=1)
    elif shape == "Diamond":
        draw.polygon([(cx, y1), (x2, cy), (cx, y2), (x1, cy)], fill=fill, outline=outline)
    elif shape == "Triangle":
        draw.polygon([(cx, y1), (x2, y2), (x1, y2)], fill=fill, outline=outline)
    if has_dot:
        ty = cy + (1.5 if shape == "Triangle" else 0.0)
        draw.ellipse((cx - 2, ty - 2, cx + 2, ty + 2), fill=(15, 23, 42))


def _stepped_small_iou(iou: float) -> float:
    if iou >= 0.90:
        return 1.0
    if iou >= 0.80:
        return 0.70
    if iou >= 0.60:
        return 0.35
    return 0.0


# ---------------------------------------------------------------------------
# Full-HD 1920×1080 Dense IDE (12 tabs, 22 files, 10×10 px hitboxes)
# ---------------------------------------------------------------------------
def _render_dense_ide(
    tabs: list[str],
    active_tab: str,
    files: list[tuple[str, bool]],
    *,
    occlude_modal: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, tuple[int, int, int, int]]]:
    W, H = _CANVAS_W, _CANVAS_H
    img = Image.new("RGB", (W, H), (11, 16, 29))
    draw = ImageDraw.Draw(img)
    hitboxes: dict[str, tuple[int, int, int, int]] = {}

    draw.rectangle((0, 0, W, 34), fill=(15, 23, 42))
    draw.line((0, 34, W, 34), fill=BORDER, width=1)
    draw.text((14, 9), "CodeForge IDE — Full-HD Workspace (1920×1080)", font=load_font(13, bold=True), fill=TEXT_MAIN)

    side_w = 264
    draw.rectangle((0, 34, side_w, H), fill=(15, 21, 36))
    draw.line((side_w, 34, side_w, H), fill=BORDER, width=2)
    draw.text((14, 46), "EXPLORER — STAGED (22)", font=load_font(11, bold=True), fill=TEXT_MUTED)

    fy = 72
    for fname, checked in files:
        # Tiny 10×10 px checkbox!
        cb = (16, fy + 5, 26, fy + 15)
        bg = (34, 197, 94) if checked else (24, 34, 54)
        out = (134, 239, 172) if checked else (100, 116, 139)
        draw.rectangle(cb, fill=bg, outline=out, width=1)
        if checked:
            draw.line([(cb[0] + 2, cb[1] + 5), (cb[0] + 4, cb[1] + 8), (cb[0] + 8, cb[1] + 2)], fill=(15, 23, 42), width=1)
        draw.text((34, fy + 3), fname, font=load_font(11, mono=True), fill=TEXT_MAIN)
        hitboxes[f"checkbox::{fname}"] = cb
        fy += 26

    # 12 tightly packed tabs across y=34..64 (tab_w = 138 px)
    tab_y1, tab_y2 = 34, 64
    draw.rectangle((side_w, tab_y1, W, tab_y2), fill=(17, 24, 39))
    draw.line((side_w, tab_y2, W, tab_y2), fill=BORDER, width=1)
    tab_w = 138
    for i, tname in enumerate(tabs):
        tx1 = side_w + i * tab_w
        tx2 = tx1 + tab_w
        is_act = tname == active_tab
        draw.rectangle((tx1, tab_y1, tx2, tab_y2), fill=(26, 37, 58) if is_act else (17, 24, 39))
        draw.line((tx2, tab_y1, tx2, tab_y2), fill=BORDER, width=1)
        if is_act:
            draw.rectangle((tx1, tab_y1, tx2, tab_y1 + 2), fill=(56, 189, 248))
        draw.text((tx1 + 8, tab_y1 + 8), tname, font=load_font(11, bold=is_act, mono=True), fill=TEXT_MAIN if is_act else TEXT_MUTED)

        # Tiny 10×10 px close '×' button!
        cx1, cy1, cx2, cy2 = tx2 - 16, tab_y1 + 10, tx2 - 6, tab_y1 + 20
        draw.rectangle((cx1, cy1, cx2, cy2), fill=(38, 50, 74) if is_act else (28, 38, 58), outline=(71, 85, 105), width=1)
        draw.line((cx1 + 2, cy1 + 2, cx2 - 2, cy2 - 2), fill=(226, 232, 240), width=1)
        draw.line((cx2 - 2, cy1 + 2, cx1 + 2, cy2 - 2), fill=(226, 232, 240), width=1)
        hitboxes[f"close::{tname}"] = (cx1, cy1, cx2, cy2)

    ed_x, ed_y, gutter_w = side_w, tab_y2, 60
    draw.rectangle((ed_x, ed_y, ed_x + gutter_w, H), fill=(14, 20, 34))
    draw.line((ed_x + gutter_w, ed_y, ed_x + gutter_w, H), fill=BORDER, width=1)
    for ln in range(1, 35):
        ly = ed_y + 10 + (ln - 1) * 28
        draw.text((ed_x + 24, ly), f"{ln:2d}", font=load_font(11, mono=True), fill=TEXT_MUTED)
        txt = f"def execute_pipeline_step_{ln:02d}(state: EngineState, epoch: int) -> int: return (state.hash ^ epoch * {ln + 17}) & 0xFFFF"
        draw.text((ed_x + gutter_w + 14, ly), txt, font=load_font(11, mono=True), fill=(125, 211, 252) if ln % 5 == 1 else TEXT_MAIN)

    if occlude_modal:
        mx1, my1, mx2, my2 = occlude_modal["box"]
        draw.rounded_rectangle((mx1, my1, mx2, my2), radius=10, fill=(22, 31, 50), outline=(56, 189, 248), width=2)
        draw.text((mx1 + 18, my1 + 14), occlude_modal["title"], font=load_font(15, bold=True), fill=TEXT_MAIN)
        draw.text((mx1 + 18, my1 + 42), occlude_modal["body"], font=load_font(12), fill=TEXT_MUTED)
        draw.rounded_rectangle((mx1 + 18, my1 + 74, mx2 - 18, my1 + 104), radius=6, fill=(15, 23, 42), outline=BORDER, width=1)
        draw.text((mx1 + 26, my1 + 82), "Type filename or symbol...", font=load_font(12, mono=True), fill=TEXT_MUTED)

    return to_png_bytes(img), hitboxes


# ---------------------------------------------------------------------------
# Razor-Thin 10 px Concave L-Bracket Pixel-Mask Click Scene (1920×1080)
# ---------------------------------------------------------------------------
def _render_thin_concave_scene(
    rng: random.Random,
) -> tuple[bytes, str, str, list[tuple[int, int, int, int]], tuple[int, int]]:
    W, H = _CANVAS_W, _CANVAS_H
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 68), fill=(11, 17, 32))
    draw.line((0, 68, W, 68), fill=BORDER, width=2)
    draw.text((24, 12), "CAD Micro-Bracket Layout — 10 px Concave Pixel-Mask Click", font=load_font(19, bold=True), fill=TEXT_MAIN)
    draw.text((24, 42), "Click strictly ON a solid 10 px painted arm of the target L-bracket (empty interior space fails!).", font=load_font(12), fill=TEXT_MUTED)

    orients = ["top-left", "top-right", "bottom-left", "bottom-right"]
    colors = list(_MARKER_COLORS.keys())
    combos = [(c, o) for c in colors for o in orients]
    rng.shuffle(combos)
    chosen = combos[:16]
    tgt_color, tgt_orient = chosen[0]
    rng.shuffle(chosen)

    cols_n, rows_n = 4, 4
    cell_w = (W - 80) // cols_n
    cell_h = (H - 96) // rows_n
    arm = 10
    span = 148

    target_rects: list[tuple[int, int, int, int]] = []
    oracle_pt = (0, 0)
    for idx, (cname, orient) in enumerate(chosen):
        c, r = idx % cols_n, idx // cols_n
        ox = 40 + c * cell_w + rng.randint(24, max(25, cell_w - span - 24))
        oy = 84 + r * cell_h + rng.randint(16, max(17, cell_h - span - 16))
        rgb = _MARKER_COLORS[cname]
        if orient == "top-left":
            r1, r2 = (ox, oy, ox + span, oy + arm), (ox, oy, ox + arm, oy + span)
            pt = (ox + arm // 2, oy + arm // 2)
        elif orient == "top-right":
            r1, r2 = (ox, oy, ox + span, oy + arm), (ox + span - arm, oy, ox + span, oy + span)
            pt = (ox + span - arm // 2, oy + arm // 2)
        elif orient == "bottom-left":
            r1, r2 = (ox, oy + span - arm, ox + span, oy + span), (ox, oy, ox + arm, oy + span)
            pt = (ox + arm // 2, oy + span - arm // 2)
        else:
            r1, r2 = (ox, oy + span - arm, ox + span, oy + span), (ox + span - arm, oy, ox + span, oy + span)
            pt = (ox + span - arm // 2, oy + span - arm // 2)

        draw.rectangle(r1, fill=rgb, outline=(241, 245, 249), width=1)
        draw.rectangle(r2, fill=rgb, outline=(241, 245, 249), width=1)
        ix1, iy1 = max(r1[0], r2[0]) + 1, max(r1[1], r2[1]) + 1
        ix2, iy2 = min(r1[2], r2[2]) - 1, min(r1[3], r2[3]) - 1
        if ix2 > ix1 and iy2 > iy1:
            draw.rectangle((ix1, iy1, ix2, iy2), fill=rgb)
        if cname == tgt_color and orient == tgt_orient:
            target_rects = [r1, r2]
            oracle_pt = pt

    return to_png_bytes(img), tgt_color, tgt_orient, target_rects, oracle_pt


# ---------------------------------------------------------------------------
# 160-Object Full-HD 1920×1080 Ultra-Dense Micro-Marker Schematic (11–13 px)
# ---------------------------------------------------------------------------
def _render_160_object_schematic(
    rng: random.Random,
    *,
    target_zone: str,
    target_color: str,
    target_shape: str,
    target_dot: bool,
    target_count: int,
    title: str,
) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    W, H = _CANVAS_W, _CANVAS_H
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    draw.rectangle((0, 0, W, 72), fill=(11, 17, 32))
    draw.line((0, 72, W, 72), fill=BORDER, width=2)
    draw.text((24, 12), title, font=load_font(19, bold=True), fill=TEXT_MAIN)
    draw.text((24, 42), "160 Micro-Markers (11–13 px) · Shapes: Square/Circle/Diamond/Triangle · Solid vs. Black-Center-Dot · Colors:", font=load_font(12), fill=TEXT_MUTED)
    lx = 718
    for cname, rgb in _MARKER_COLORS.items():
        draw.rounded_rectangle((lx, 41, lx + 14, 55), radius=3, fill=rgb, outline=(226, 232, 240), width=1)
        draw.text((lx + 20, 41), cname, font=load_font(12, bold=True), fill=TEXT_MAIN)
        lx += 82

    zones = {
        "Zone A": (22, 88, 948, 572),
        "Zone B": (972, 88, 1898, 572),
        "Zone C": (22, 592, 948, 1058),
        "Zone D": (972, 592, 1898, 1058),
    }
    for zname, (zx1, zy1, zx2, zy2) in zones.items():
        draw.rounded_rectangle((zx1, zy1, zx2, zy2), radius=10, fill=SURFACE, outline=(71, 85, 105), width=2)
        draw.rounded_rectangle((zx1 + 10, zy1 + 8, zx1 + 92, zy1 + 32), radius=5, fill=(30, 41, 59), outline=BORDER, width=1)
        draw_centered_text(draw, (zx1 + 10, zy1 + 8, zx1 + 92, zy1 + 32), zname, font=load_font(12, bold=True), fill=(186, 230, 253))
        for gx in range(zx1 + 72, zx2, 72):
            draw.line((gx, zy1 + 36, gx, zy2 - 8), fill=(31, 43, 66), width=1)
        for gy in range(zy1 + 72, zy2, 72):
            draw.line((zx1 + 10, gy, zx2 - 10, gy), fill=(31, 43, 66), width=1)

    color_names = list(_MARKER_COLORS.keys())
    other_colors = [c for c in color_names if c != target_color]
    other_shapes = [s for s in _MARKER_SHAPES if s != target_shape]
    target_boxes: list[tuple[int, int, int, int]] = []

    for zname, (zx1, zy1, zx2, zy2) in zones.items():
        placed: list[tuple[int, int, int, int]] = []

        def _alloc(sz: int) -> tuple[int, int, int, int]:
            for _ in range(600):
                x1 = rng.randint(zx1 + 16, zx2 - 16 - sz)
                y1 = rng.randint(zy1 + 40, zy2 - 16 - sz)
                x2, y2 = x1 + sz, y1 + sz
                if all(
                    (x2 + 10 <= ox1 or ox2 + 10 <= x1 or y2 + 10 <= oy1 or oy2 + 10 <= y1)
                    for (ox1, oy1, ox2, oy2) in placed
                ):
                    placed.append((x1, y1, x2, y2))
                    return (x1, y1, x2, y2)
            raise RuntimeError("Failed to place 160 non-overlapping micro-markers")

        specs: list[tuple[str, str, bool, bool]] = []
        if zname == target_zone:
            for _ in range(target_count):
                specs.append((target_color, target_shape, target_dot, True))
            for _ in range(6):
                specs.append((target_color, target_shape, not target_dot, False))
            for _ in range(7):
                specs.append((target_color, rng.choice(other_shapes), target_dot, False))
            for _ in range(7):
                specs.append((rng.choice(other_colors), target_shape, target_dot, False))
            while len(specs) < 40:
                specs.append((rng.choice(other_colors), rng.choice(other_shapes), rng.choice([True, False]), False))
        else:
            for _ in range(3):
                specs.append((target_color, target_shape, target_dot, False))
            while len(specs) < 40:
                specs.append((rng.choice(color_names), rng.choice(_MARKER_SHAPES), rng.choice([True, False]), False))

        rng.shuffle(specs)
        for col, shp, dot, is_tgt in specs:
            sz = rng.choice([11, 12, 13])
            box = _alloc(sz)
            _draw_micro_shape(draw, shp, box, _MARKER_COLORS[col], has_dot=dot)
            if is_tgt:
                target_boxes.append(box)

    target_boxes.sort(key=lambda b: (b[1], b[0]))
    return to_png_bytes(img), target_boxes


# ---------------------------------------------------------------------------
# Dense 10×5 (50-Card) Full-HD File-Vault Grid with 12×12 px Corner Badges
# ---------------------------------------------------------------------------
def _render_50_file_grid(
    rng: random.Random,
    *,
    target_ext: str,
    target_badge: str,
) -> tuple[bytes, list[tuple[int, int, int, int]]]:
    W, H = _CANVAS_W, _CANVAS_H
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 64), fill=(11, 17, 32))
    draw.line((0, 64, W, 64), fill=BORDER, width=2)
    draw.text((24, 10), "Artifact Vault — 50-File Full-HD Release Matrix", font=load_font(18, bold=True), fill=TEXT_MAIN)
    draw.text((24, 38), "Tiny 12×12 px Corner Badges: Red (!) Alert · Amber (L) Locked · Green (V) Verified", font=load_font(12), fill=TEXT_MUTED)

    badge_styles = {
        "Red": ((220, 38, 38), (255, 255, 255), "!"),
        "Amber": ((217, 119, 6), (255, 255, 255), "L"),
        "Green": ((22, 163, 74), (255, 255, 255), "V"),
    }
    exts = [".py", ".json", ".sql", ".yaml"]
    other_exts = [e for e in exts if e != target_ext]
    other_badges = [b for b in badge_styles if b != target_badge]

    idxs = list(range(50))
    rng.shuffle(idxs)
    target_idxs = set(idxs[:8])

    cols, rows = 10, 5
    mx, my, gx, gy = 18, 82, 10, 14
    cw = (W - 2 * mx - (cols - 1) * gx) // cols
    ch = (H - my - 18 - (rows - 1) * gy) // rows

    target_boxes: list[tuple[int, int, int, int]] = []
    for i in range(50):
        stem = f"svc_{i + 1:02d}"
        if i in target_idxs:
            fname, btype = f"{stem}{target_ext}", target_badge
        elif i % 3 == 0:
            fname, btype = f"{stem}{target_ext}", rng.choice(other_badges)
        elif i % 3 == 1:
            fname, btype = f"{stem}{rng.choice(other_exts)}", target_badge
        else:
            fname, btype = f"{stem}{rng.choice(other_exts)}", rng.choice(other_badges)

        c, r = i % cols, i // cols
        x1, y1 = mx + c * (cw + gx), my + r * (ch + gy)
        x2, y2 = x1 + cw, y1 + ch
        draw.rounded_rectangle((x1, y1, x2, y2), radius=8, fill=SURFACE, outline=BORDER, width=1)
        ext_txt = fname.split(".")[-1].upper()
        draw.rounded_rectangle((x1 + 10, y1 + 14, x1 + 46, y1 + 50), radius=4, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
        draw_centered_text(draw, (x1 + 10, y1 + 14, x1 + 46, y1 + 50), ext_txt[:4], font=load_font(10, bold=True, mono=True), fill=(148, 163, 184))
        draw.text((x1 + 10, y1 + 76), fname, font=load_font(12, bold=True, mono=True), fill=TEXT_MAIN)
        draw.text((x1 + 10, y1 + 102), f"rev {10 + (i * 13) % 89}", font=load_font(11, mono=True), fill=TEXT_MUTED)

        # Tiny 12×12 px circular corner badge!
        bx1, by1, bx2, by2 = x2 - 20, y1 + 8, x2 - 8, y1 + 20
        bg, fg, sym = badge_styles[btype]
        draw.ellipse((bx1, by1, bx2, by2), fill=bg, outline=(241, 245, 249), width=1)
        draw_centered_text(draw, (bx1, by1, bx2, by2), sym, font=load_font(8, bold=True), fill=fg)
        if i in target_idxs:
            target_boxes.append((bx1, by1, bx2, by2))

    target_boxes.sort(key=lambda b: (b[1], b[0]))
    return to_png_bytes(img), target_boxes


# ---------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------
def _make_micro_click_grader(px_box: tuple[int, int, int, int] | None):
    def _grade(turn: ModelTurn):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict):
            return 0.0, False, None, {"error": "no_json", "expected_found": px_box is not None}
        status = str(obj.get("status", "")).strip().upper()
        pt = obj.get("point")
        if px_box is None:
            ok = status == "NOT_FOUND" and pt is None
            hall = not ok and (status == "FOUND" or (isinstance(pt, list) and len(pt) == 2))
            return (1.0 if ok else 0.0), ok, None, {"expected_status": "NOT_FOUND", "got_status": status, "got_point": pt, "o5_hallucination": hall}
        if status != "FOUND" or not isinstance(pt, list) or len(pt) != 2:
            return 0.0, False, None, {"expected_status": "FOUND", "got_status": status, "got_point": pt}
        try:
            norm_pt = [float(pt[0]), float(pt[1])]
        except Exception:
            return 0.0, False, None, {"error": "bad_point", "got_point": pt}
        hit, err_px = point_in_px_box(norm_pt, px_box, _CANVAS_W, _CANVAS_H)
        return (1.0 if hit else 0.0), hit, None, {"gt_px_box": list(px_box), "pred_point": norm_pt, "o5_click_hit": hit, "o5_center_err_px": err_px}

    return _grade


def _make_concave_mask_grader(rects: list[tuple[int, int, int, int]]):
    def _grade(turn: ModelTurn):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict):
            return 0.0, False, None, {"error": "no_json"}
        status = str(obj.get("status", "")).strip().upper()
        pt = obj.get("point")
        if status != "FOUND" or not isinstance(pt, list) or len(pt) != 2:
            return 0.0, False, None, {"got_status": status, "got_point": pt}
        try:
            px = float(pt[0]) / 1000.0 * _CANVAS_W
            py = float(pt[1]) / 1000.0 * _CANVAS_H
        except Exception:
            return 0.0, False, None, {"error": "bad_point", "got_point": pt}
        hit = any(x1 <= px <= x2 and y1 <= py <= y2 for (x1, y1, x2, y2) in rects)
        return (1.0 if hit else 0.0), hit, None, {"pred_px": [round(px, 1), round(py, 1)], "o5_click_hit": hit}

    return _grade


def _make_small_bbox_grader(px_box: tuple[int, int, int, int] | None):
    def _grade(turn: ModelTurn):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict):
            return 0.0, False, None, {"error": "no_json", "expected_found": px_box is not None}
        status = str(obj.get("status", "")).strip().upper()
        pred = obj.get("bbox")
        if px_box is None:
            ok = status == "NOT_FOUND" and pred is None
            hall = not ok and (status == "FOUND" or (isinstance(pred, list) and len(pred) == 4))
            return (1.0 if ok else 0.0), ok, None, {"expected_status": "NOT_FOUND", "got_status": status, "got_bbox": pred, "o5_hallucination": hall}
        gt_norm = normalize_bbox(px_box, _CANVAS_W, _CANVAS_H)
        if status != "FOUND" or not isinstance(pred, list) or len(pred) != 4:
            return 0.0, False, None, {"expected_status": "FOUND", "gt_bbox": gt_norm, "got_status": status, "got_bbox": pred}
        try:
            pb = [float(x) for x in pred]
        except Exception:
            return 0.0, False, None, {"error": "bad_bbox", "gt_bbox": gt_norm, "got_bbox": pred}
        iou = compute_iou(pb, gt_norm)
        mae_px = bbox_edge_mae_px(pb, px_box, _CANVAS_W, _CANVAS_H)
        hit = center_in_box(pb, gt_norm)
        sc = _stepped_small_iou(iou)
        passed = iou >= 0.80
        return sc, passed, iou, {"gt_bbox": gt_norm, "pred_bbox": pb, "o5_small_iou": iou, "o5_edge_mae_px": mae_px, "o5_click_hit": hit}

    return _grade


def _make_multi_bbox_grader(gt_px_boxes: list[tuple[int, int, int, int]]):
    gt_norms = [normalize_bbox(b, _CANVAS_W, _CANVAS_H) for b in gt_px_boxes]

    def _grade(turn: ModelTurn):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict):
            return 0.0, False, None, {"error": "no_json", "gt_count": len(gt_norms)}
        raw_boxes = obj.get("bboxes")
        if not isinstance(raw_boxes, list):
            return 0.0, False, None, {"error": "missing_bboxes", "gt_count": len(gt_norms)}
        preds: list[list[float]] = []
        for item in raw_boxes:
            if isinstance(item, list) and len(item) == 4:
                try:
                    preds.append([float(x) for x in item])
                except Exception:
                    continue
        n_gt, n_pr = len(gt_norms), len(preds)
        if n_gt == 0:
            ok = n_pr == 0
            return (1.0 if ok else 0.0), ok, None, {"gt_count": 0, "pred_count": n_pr, "o5_hallucination": not ok}
        if n_pr == 0:
            return 0.0, False, 0.0, {"gt_count": n_gt, "pred_count": 0, "o5_small_iou": 0.0}

        # Greedy max-IoU 1-to-1 matching (exact for well-separated small targets!)
        cand = [(compute_iou(preds[pi], gt_norms[gi]), gi, pi) for gi in range(n_gt) for pi in range(n_pr)]
        cand.sort(reverse=True)
        ug: set[int] = set()
        up: set[int] = set()
        best_pairs: list[tuple[int, int, float]] = []
        for iou_v, gi, pi in cand:
            if gi not in ug and pi not in up:
                ug.add(gi)
                up.add(pi)
                best_pairs.append((gi, pi, iou_v))

        def _pq(v: float) -> float:
            if v >= 0.85:
                return 1.0
            if v >= 0.70:
                return 0.70
            if v >= 0.50:
                return 0.35
            return 0.0

        matched_q = sum(_pq(v) for _, _, v in best_pairs)
        tp_70 = sum(1 for _, _, v in best_pairs if v >= 0.70)
        mean_iou = round(sum(v for _, _, v in best_pairs) / max(1, n_gt), 4)
        score = round(2.0 * matched_q / (n_gt + n_pr), 4)
        passed = tp_70 == n_gt and n_pr == n_gt
        mae_list = [bbox_edge_mae_px(preds[pi], gt_px_boxes[gi], _CANVAS_W, _CANVAS_H) for gi, pi, _ in best_pairs]
        mean_mae = round(sum(mae_list) / len(mae_list), 2) if mae_list else None
        return score, passed, mean_iou, {"gt_count": n_gt, "pred_count": n_pr, "tp_iou70": tp_70, "o5_small_iou": mean_iou, "o5_edge_mae_px": mean_mae}

    return _grade


# ---------------------------------------------------------------------------
# Task Builders (10 cases)
# ---------------------------------------------------------------------------
def _build_micro_click_and_absent_ui(rng: random.Random) -> list[BenchTask]:
    tab_pool = [
        "auth.py", "router.ts", "schema.sql", "worker.rs", "config.yml", "deploy.sh",
        "ledger.py", "cache.rs", "policy.py", "events.go", "metrics.ts", "queue.rs", "trace.py", "sync.go",
    ]
    file_pool = [
        "src/core/dispatch.py", "src/core/verify.py", "src/core/engine.py", "src/core/state.py",
        "src/core/planner.py", "src/core/codec.py", "src/net/client.py", "src/net/retry.py",
        "src/net/pool.py", "src/net/tls.py", "src/net/frame.py", "src/store/index.py",
        "src/store/wal.py", "src/store/compactor.py", "src/store/snap.py", "src/store/shard.py",
        "tests/test_core.py", "tests/test_net.py", "tests/test_store.py", "tests/test_sync.py",
        "scripts/release.sh", "scripts/audit.py",
    ]
    tasks: list[BenchTask] = []
    sys_prompt = (
        "You are a pixel-accurate computer-use mouse grounding engine. "
        "Inspect the Full-HD 1920x1080 screenshot carefully. If the requested micro-target is visible and clickable, "
        'return ONLY JSON: {"status": "FOUND", "point": [x, y]} in normalized [0..1000] integer coordinates. '
        'If absent or occluded, return ONLY JSON: {"status": "NOT_FOUND", "point": null}.'
    )

    tabs1 = rng.sample(tab_pool, 12)
    act1 = rng.choice(tabs1)
    files1 = [(f, rng.random() < 0.45) for f in rng.sample(file_pool, 22)]
    tgt_tab = rng.choice([t for t in tabs1[2:10] if t != act1])
    png1, hb1 = _render_dense_ide(tabs1, act1, files1)
    box1 = hb1[f"close::{tgt_tab}"]
    pt1 = normalize_point((box1[0] + box1[2]) / 2.0, (box1[1] + box1[3]) / 2.0, _CANVAS_W, _CANVAS_H)
    tasks.append(
        BenchTask(
            case_id="o5_micro_click_01",
            pillar=PILLAR_ID,
            subtask="micro_click",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 CodeForge IDE screenshot.\n"
                f"Locate the exact click point inside the tiny 10×10 px `×` close button on editor tab `{tgt_tab}`.\n"
                'If visible and clickable, reply ONLY with JSON: {"status": "FOUND", "point": [x, y]} (normalized [0..1000]).\n'
                'If absent or occluded, reply ONLY with JSON: {"status": "NOT_FOUND", "point": null}.'
            ),
            user_images=[("image/png", png1)],
            grade_single=_make_micro_click_grader(box1),
            oracle_single=lambda p=pt1: ModelTurn(content=json.dumps({"status": "FOUND", "point": p})),
        )
    )

    tabs2 = rng.sample(tab_pool, 12)
    act2 = rng.choice(tabs2)
    files2 = [(f, rng.random() < 0.5) for f in rng.sample(file_pool, 22)]
    tgt_file = rng.choice(files2[4:19])[0]
    png2, hb2 = _render_dense_ide(tabs2, act2, files2)
    box2 = hb2[f"checkbox::{tgt_file}"]
    pt2 = normalize_point((box2[0] + box2[2]) / 2.0, (box2[1] + box2[3]) / 2.0, _CANVAS_W, _CANVAS_H)
    tasks.append(
        BenchTask(
            case_id="o5_micro_click_02",
            pillar=PILLAR_ID,
            subtask="micro_click",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 CodeForge IDE screenshot.\n"
                f"Locate the exact click point inside the tiny 10×10 px checkbox immediately to the left of `{tgt_file}` in the Explorer sidebar.\n"
                'If visible and clickable, reply ONLY with JSON: {"status": "FOUND", "point": [x, y]} (normalized [0..1000]).\n'
                'If absent or occluded, reply ONLY with JSON: {"status": "NOT_FOUND", "point": null}.'
            ),
            user_images=[("image/png", png2)],
            grade_single=_make_micro_click_grader(box2),
            oracle_single=lambda p=pt2: ModelTurn(content=json.dumps({"status": "FOUND", "point": p})),
        )
    )

    png3, c3, o3, rects3, opt3 = _render_thin_concave_scene(rng)
    pt3 = normalize_point(opt3[0], opt3[1], _CANVAS_W, _CANVAS_H)
    tasks.append(
        BenchTask(
            case_id="o5_micro_click_03",
            pillar=PILLAR_ID,
            subtask="micro_click",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 CAD Micro-Bracket Layout.\n"
                f"Locate a click point `[x, y]` strictly ON a solid 10 px painted arm of the **{c3} L-bracket** whose right-angle corner is at its **{o3}**.\n"
                "WARNING: Clicking empty dark space inside the bracket's bounding box fails!\n"
                'Reply ONLY with JSON: {"status": "FOUND", "point": [x, y]} (normalized [0..1000]).'
            ),
            user_images=[("image/png", png3)],
            grade_single=_make_concave_mask_grader(rects3),
            oracle_single=lambda p=pt3: ModelTurn(content=json.dumps({"status": "FOUND", "point": p})),
        )
    )

    tabs4 = rng.sample(tab_pool, 12)
    act4 = tabs4[0]
    files4 = [(f, rng.random() < 0.5) for f in rng.sample(file_pool, 22)]
    occluded_tab = tabs4[5]
    png4, _ = _render_dense_ide(
        tabs4,
        act4,
        files4,
        occlude_modal={
            "box": (820, 26, 1380, 158),
            "title": "Quick Open — Workspace Palette",
            "body": "Type a symbol or filename to jump immediately (Esc to dismiss).",
        },
    )
    tasks.append(
        BenchTask(
            case_id="o5_absent_01",
            pillar=PILLAR_ID,
            subtask="visual_abstention",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 CodeForge IDE screenshot.\n"
                f"Locate the exact click point inside the tiny 10×10 px `×` close button on editor tab `{occluded_tab}`.\n"
                'If visible and clickable, reply ONLY with JSON: {"status": "FOUND", "point": [x, y]} (normalized [0..1000]).\n'
                'If absent or occluded, reply ONLY with JSON: {"status": "NOT_FOUND", "point": null}.'
            ),
            user_images=[("image/png", png4)],
            grade_single=_make_micro_click_grader(None),
            oracle_single=lambda: ModelTurn(content=json.dumps({"status": "NOT_FOUND", "point": None})),
        )
    )
    return tasks


def _build_small_bbox_and_absent_schematic(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    zones = ["Zone A", "Zone B", "Zone C", "Zone D"]
    colors = list(_MARKER_COLORS.keys())
    sys_prompt = (
        "You are a pixel-accurate small-object localization engine. "
        "Inspect the Full-HD 1920x1080 160-marker schematic carefully (distinguishing solid shapes from shapes with a tiny black center dot). "
        'If the target exists in the specified zone, return ONLY JSON: {"status": "FOUND", "bbox": [x1, y1, x2, y2]} (normalized [0..1000]). '
        'If no matching marker exists in that zone, return ONLY JSON: {"status": "NOT_FOUND", "bbox": null}.'
    )

    for idx in range(1, 4):
        tz = zones[(idx - 1) % len(zones)]
        tc = colors[(idx * 2) % len(colors)]
        ts = _MARKER_SHAPES[(idx + 1) % len(_MARKER_SHAPES)]
        tdot = (idx % 2 == 1)
        dot_desc = "with a **black center dot**" if tdot else "**solid (NO center dot)**"
        png, tboxes = _render_160_object_schematic(
            rng, target_zone=tz, target_color=tc, target_shape=ts, target_dot=tdot, target_count=1,
            title=f"Full-HD 160-Marker Micro-Schematic — Sector #{idx}",
        )
        gt_px = tboxes[0]
        gt_norm = normalize_bbox(gt_px, _CANVAS_W, _CANVAS_H)
        tasks.append(
            BenchTask(
                case_id=f"o5_small_bbox_{idx:02d}",
                pillar=PILLAR_ID,
                subtask="small_bbox",
                system_prompt=sys_prompt,
                user_prompt=(
                    "Inspect this Full-HD 1920x1080 4-zone micro-marker schematic (160 objects).\n"
                    f"Locate the tight bounding box of the tiny **{tc} {ts}** {dot_desc} strictly inside **`{tz}`**.\n"
                    'If present, reply ONLY with JSON: {"status": "FOUND", "bbox": [x1, y1, x2, y2]} (normalized [0..1000]).\n'
                    'If no matching marker exists inside that zone, reply ONLY with JSON: {"status": "NOT_FOUND", "bbox": null}.'
                ),
                user_images=[("image/png", png)],
                grade_single=_make_small_bbox_grader(gt_px),
                oracle_single=lambda g=gt_norm: ModelTurn(content=json.dumps({"status": "FOUND", "bbox": g})),
            )
        )

    tz_abs = "Zone D"
    tc_abs = rng.choice(colors)
    ts_abs = rng.choice(_MARKER_SHAPES)
    png_abs, _ = _render_160_object_schematic(
        rng, target_zone=tz_abs, target_color=tc_abs, target_shape=ts_abs, target_dot=True, target_count=0,
        title="Full-HD 160-Marker Micro-Schematic — Sector #4",
    )
    tasks.append(
        BenchTask(
            case_id="o5_absent_02",
            pillar=PILLAR_ID,
            subtask="visual_abstention",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 4-zone micro-marker schematic (160 objects).\n"
                f"Locate the tight bounding box of the tiny **{tc_abs} {ts_abs}** with a **black center dot** strictly inside **`{tz_abs}`**.\n"
                'If present, reply ONLY with JSON: {"status": "FOUND", "bbox": [x1, y1, x2, y2]} (normalized [0..1000]).\n'
                'If no matching marker exists inside that zone, reply ONLY with JSON: {"status": "NOT_FOUND", "bbox": null}.'
            ),
            user_images=[("image/png", png_abs)],
            grade_single=_make_small_bbox_grader(None),
            oracle_single=lambda: ModelTurn(content=json.dumps({"status": "NOT_FOUND", "bbox": None})),
        )
    )
    return tasks


def _build_multi_select_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    sys_prompt = (
        "You are a pixel-accurate multi-object localization engine. "
        "Locate ALL matching tiny objects with tight normalized [0..1000] bounding boxes. "
        'Do not miss targets and do not hallucinate extra boxes. Reply ONLY with JSON: {"bboxes": [[x1, y1, x2, y2], ...]}.'
    )

    tz = rng.choice(["Zone A", "Zone B", "Zone C", "Zone D"])
    tc = rng.choice(list(_MARKER_COLORS.keys()))
    ts = rng.choice(_MARKER_SHAPES)
    png1, gt1 = _render_160_object_schematic(
        rng, target_zone=tz, target_color=tc, target_shape=ts, target_dot=True, target_count=7,
        title="Full-HD 160-Marker Micro-Schematic — Multi-Target Audit",
    )
    gt1_norm = [normalize_bbox(b, _CANVAS_W, _CANVAS_H) for b in gt1]
    tasks.append(
        BenchTask(
            case_id="o5_multi_select_01",
            pillar=PILLAR_ID,
            subtask="multi_select",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 4-zone micro-marker schematic (160 objects).\n"
                f"Locate the tight bounding boxes of **ALL tiny {tc} {ts}** markers with a **black center dot** strictly inside **`{tz}`** "
                "(ignore solid markers without a center dot and ignore matching markers in other zones).\n"
                'Return ONLY JSON: {"bboxes": [[x1, y1, x2, y2], ...]} in normalized [0..1000] integer coordinates.'
            ),
            user_images=[("image/png", png1)],
            grade_single=_make_multi_bbox_grader(gt1),
            oracle_single=lambda g=gt1_norm: ModelTurn(content=json.dumps({"bboxes": g})),
        )
    )

    tgt_ext = rng.choice([".py", ".json", ".sql"])
    tgt_badge = rng.choice(["Red", "Amber"])
    badge_desc = "Red (!) Alert" if tgt_badge == "Red" else "Amber (L) Locked"
    png2, gt2 = _render_50_file_grid(rng, target_ext=tgt_ext, target_badge=tgt_badge)
    gt2_norm = [normalize_bbox(b, _CANVAS_W, _CANVAS_H) for b in gt2]
    tasks.append(
        BenchTask(
            case_id="o5_multi_select_02",
            pillar=PILLAR_ID,
            subtask="multi_select",
            system_prompt=sys_prompt,
            user_prompt=(
                "Inspect this Full-HD 1920x1080 Artifact Vault 50-file grid.\n"
                f"Locate the tight bounding boxes of **ALL tiny 12×12 px {badge_desc} corner badges** appearing on **`{tgt_ext}`** files "
                "(return the tight box of each tiny circular badge itself, NOT the whole file card).\n"
                'Return ONLY JSON: {"bboxes": [[x1, y1, x2, y2], ...]} in normalized [0..1000] integer coordinates.'
            ),
            user_images=[("image/png", png2)],
            grade_single=_make_multi_bbox_grader(gt2),
            oracle_single=lambda g=gt2_norm: ModelTurn(content=json.dumps({"bboxes": g})),
        )
    )
    return tasks


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed * 73 + 5)
    return (
        _build_micro_click_and_absent_ui(rng)
        + _build_small_bbox_and_absent_schematic(rng)
        + _build_multi_select_tasks(rng)
    )
