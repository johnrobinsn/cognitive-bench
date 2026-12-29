"""Omni-Vision Pillar O3: Frontier Tangled Visual FSMs & Crossing Multi-Line / Stacked Charts (10 cases).

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Frontier v3 calibration:
- o3_fsm (5): 10-node dense 3-event guarded directed state machines (X=Cyan, Y=Amber, Z+=Purple solid
  when score >= 0, Z-=Pink dashed when score < 0) traced over 14–16 visual steps!
- o3_chart (5):
  - 3 Crossing Multi-Line Spaghetti Charts (5 brightly colored crossing polylines across T1..T8 with
    swapped legend, NO vertical gridlines, asking exact crossing counts between two lines + peak crossover!).
  - 2 6-Quarter Stacked + Dual-Axis Charts with tight 5-unit minor gridlines and segment subtraction.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from PIL import Image, ImageDraw

from cognitive_bench.parsing import extract_json_object
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.tracks.omni.render import (
    BG_DARK,
    BORDER,
    SURFACE,
    SURFACE_ALT,
    TEXT_MAIN,
    TEXT_MUTED,
    draw_arrow,
    draw_centered_text,
    draw_pill,
    load_font,
    to_png_bytes,
)
from cognitive_bench.types import ModelTurn

PILLAR_ID = "o3_diagrams"
PILLAR_TITLE = "Visual State Machines & Adversarial Charts"

_STATE_SETS = [
    [f"S{i}" for i in range(12)],
    [f"Q{i}" for i in range(12)],
    ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M"],
    [f"N{i}" for i in range(1, 13)],
    [f"P{i}" for i in range(1, 13)],
]

_EVENT_PALETTE = {
    "X": ((56, 189, 248), (12, 74, 110)),
    "Y": ((251, 191, 36), (113, 63, 18)),
    "Z+": ((192, 132, 252), (88, 28, 135)),
    "Z-": ((244, 114, 182), (131, 24, 67)),
}


def _bezier_point(p1: tuple[float, float], p2: tuple[float, float], curve_offset: float, t: float) -> tuple[float, float]:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / dist, dx / dist
    mx = (x1 + x2) / 2.0 + nx * curve_offset
    my = (y1 + y2) / 2.0 + ny * curve_offset
    px = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * mx + t**2 * x2
    py = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * my + t**2 * y2
    return (px, py)


def _draw_dashed_arrow(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: tuple[int, int, int],
    width: int = 2,
    head_len: float = 10.0,
    curve_offset: float = 0.0,
) -> None:
    steps = 36
    pts = [_bezier_point(p1, p2, curve_offset, i / steps) for i in range(steps + 1)]
    for i in range(0, steps - 2, 3):
        draw.line([pts[i], pts[i + 1], pts[min(i + 2, steps)]], fill=color, width=width)
    tx, ty = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
    td = math.hypot(tx, ty) or 1.0
    ux, uy = tx / td, ty / td
    ang = 0.45
    ca, sa = math.cos(ang), math.sin(ang)
    left = (p2[0] - head_len * (ux * ca - uy * sa), p2[1] - head_len * (ux * sa + uy * ca))
    right = (p2[0] - head_len * (ux * ca + uy * sa), p2[1] - head_len * (-ux * sa + uy * ca))
    draw.polygon([p2, left, right], fill=color)


def _generate_10_fsm(rng: random.Random, states: list[str]) -> dict[str, dict[str, tuple[str, int]]]:
    n = len(states)
    trans: dict[str, dict[str, tuple[str, int]]] = {}
    for i, s in enumerate(states):
        cands = [
            states[(i + 1) % n],
            states[(i - 1) % n],
            states[(i + 2) % n],
            states[(i - 2) % n],
            states[(i + 3) % n],
            states[(i - 3) % n],
        ]
        rng.shuffle(cands)
        trans[s] = {
            "X": (cands[0], rng.choice([-3, -2, -1, 1, 2, 3])),
            "Y": (cands[1], rng.choice([-3, -2, -1, 1, 2, 3])),
            "Z+": (cands[2], rng.choice([-4, -3, -2, 1, 2])),
            "Z-": (cands[3], rng.choice([1, 2, 3, 4, -1])),
        }
    return trans


def _render_10_fsm(
    states: list[str],
    start_state: str,
    trans: dict[str, dict[str, tuple[str, int]]],
    case_title: str,
) -> bytes:
    W, H = 1440, 980
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    draw.text((28, 16), f"{len(states)}-State Guarded Transition Graph — {case_title}", font=load_font(20, bold=True), fill=TEXT_MAIN)
    draw.text((28, 46), "X (Cyan) · Y (Amber) · Z if score>=0 (Purple solid Z+) · Z if score<0 (Pink dashed Z-).", font=load_font(13), fill=TEXT_MUTED)

    draw.rounded_rectangle((900, 14, W - 24, 64), radius=10, fill=SURFACE, outline=BORDER, width=1)
    draw_pill(draw, (914, 24, 986, 52), "X", bg=(12, 74, 110), fg=(186, 230, 253), outline=(56, 189, 248), font_size=12)
    draw_pill(draw, (998, 24, 1070, 52), "Y", bg=(113, 63, 18), fg=(254, 240, 138), outline=(251, 191, 36), font_size=12)
    draw_pill(draw, (1082, 24, 1230, 52), "Z+ (sc>=0)", bg=(88, 28, 135), fg=(233, 213, 255), outline=(192, 132, 252), font_size=12)
    draw_pill(draw, (1242, 24, 1396, 52), "Z- (sc<0)", bg=(131, 24, 67), fg=(251, 207, 232), outline=(244, 114, 182), font_size=12)

    cx, cy = 720.0, 532.0
    rx, ry = 535.0, 365.0
    node_r = 30.0
    pos: dict[str, tuple[float, float]] = {}
    for i, s in enumerate(states):
        ang = -math.pi / 2 + i * (2 * math.pi / len(states))
        pos[s] = (cx + rx * math.cos(ang), cy + ry * math.sin(ang))

    edges: list[tuple[str, str, str, int]] = []
    pair_counts: dict[tuple[str, str], int] = {}
    for u in states:
        for ev in ("X", "Y", "Z+", "Z-"):
            v, delta = trans[u][ev]
            edges.append((u, v, ev, delta))
            pair_counts[(u, v)] = pair_counts.get((u, v), 0) + 1

    placed_centers: list[tuple[float, float]] = []
    label_specs: list[tuple[tuple[float, float], str, str]] = []
    pair_seen: dict[tuple[str, str], int] = {}

    for u, v, ev, delta in edges:
        ux, uy = pos[u]
        vx, vy = pos[v]
        dx, dy = vx - ux, vy - uy
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / dist, dx / dist

        is_bi = (v, u) in pair_counts
        sub_i = pair_seen.get((u, v), 0)
        pair_seen[(u, v)] = sub_i + 1
        if is_bi:
            curve = 34.0 + sub_i * 20.0
        else:
            mx, my = (ux + vx) / 2.0, (uy + vy) / 2.0
            dot_out = nx * (mx - cx) + ny * (my - cy)
            base_c = 20.0 if dot_out >= 0 else -20.0
            curve = base_c + sub_i * (20.0 if base_c >= 0 else -20.0)

        ctrl_x = (ux + vx) / 2.0 + nx * curve
        ctrl_y = (uy + vy) / 2.0 + ny * curve
        s_dx, s_dy = ctrl_x - ux, ctrl_y - uy
        s_d = math.hypot(s_dx, s_dy) or 1.0
        e_dx, e_dy = vx - ctrl_x, vy - ctrl_y
        e_d = math.hypot(e_dx, e_dy) or 1.0
        p1 = (ux + (node_r + 3) * s_dx / s_d, uy + (node_r + 3) * s_dy / s_d)
        p2 = (vx - (node_r + 5) * e_dx / e_d, vy - (node_r + 5) * e_dy / e_d)

        arrow_col, _ = _EVENT_PALETTE[ev]
        if ev == "Z-":
            _draw_dashed_arrow(draw, p1, p2, color=arrow_col, width=2, head_len=10.0, curve_offset=curve * 0.72)
        else:
            draw_arrow(draw, p1, p2, color=arrow_col, width=2, head_len=10.0, curve_offset=curve * 0.72)

        best_pt = _bezier_point(p1, p2, curve * 0.72, 0.42)
        best_sc = -1e9
        for ct in (0.30, 0.42, 0.56, 0.68, 0.24, 0.76, 0.36, 0.62, 0.50):
            pt = _bezier_point(p1, p2, curve * 0.72, ct)
            min_nd = min(math.hypot(pt[0] - px, pt[1] - py) for px, py in pos.values())
            if min_nd < node_r + 20:
                continue
            pen = 0.0
            min_ld = 999.0
            for lx, ly in placed_centers:
                ddx, ddy = abs(pt[0] - lx), abs(pt[1] - ly)
                min_ld = min(min_ld, math.hypot(ddx, ddy))
                if ddx < 58 and ddy < 20:
                    pen += 600.0
            sc = min(min_ld, min_nd * 0.9) - pen
            if sc > best_sc:
                best_sc = sc
                best_pt = pt
        placed_centers.append(best_pt)
        sign = f"+{delta}" if delta >= 0 else str(delta)
        # Pure visual event binding: badge shows ONLY the signed numeric delta (color + solid/dashed encodes X/Y/Z+/Z-!)
        label_specs.append((best_pt, sign, ev))

    for (lx, ly), lbl, ev in label_specs:
        arrow_col, badge_bg = _EVENT_PALETTE[ev]
        pw, ph = 32, 18
        draw_pill(draw, (int(lx - pw / 2), int(ly - ph / 2), int(lx + pw / 2), int(ly + ph / 2)), lbl, bg=badge_bg, fg=(255, 255, 255), outline=arrow_col, font_size=10)

    for s in states:
        sx, sy = pos[s]
        is_start = s == start_state
        if is_start:
            draw.ellipse((sx - node_r - 5, sy - node_r - 5, sx + node_r + 5, sy + node_r + 5), outline=(34, 197, 94), width=3)
            ox, oy = sx - cx, sy - cy
            od = math.hypot(ox, oy) or 1.0
            bx = sx + (node_r + 34) * ox / od
            by = sy + (node_r + 22) * oy / od
            draw_pill(draw, (int(bx - 28), int(by - 10), int(bx + 28), int(by + 10)), "START", bg=(20, 83, 45), fg=(134, 239, 172), outline=(34, 197, 94), font_size=10)
        draw.ellipse((sx - node_r, sy - node_r, sx + node_r, sy + node_r), fill=(30, 58, 95) if is_start else SURFACE_ALT, outline=(134, 239, 172) if is_start else (148, 163, 184), width=3)
        draw_centered_text(draw, (sx - node_r, sy - node_r, sx + node_r, sy + node_r), s, font=load_font(16, bold=True), fill=TEXT_MAIN)

    return to_png_bytes(img)


def _build_fsm_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    for idx in range(5):
        states = list(_STATE_SETS[idx % len(_STATE_SETS)])
        while True:
            trans = _generate_10_fsm(rng, states)
            start = rng.choice(states)
            seq_len = 20 if idx < 3 else 22
            seq = [rng.choice(["X", "Y", "Z"]) for _ in range(seq_len)]
            cur = start
            total = 0
            used_zp = False
            used_zm = False
            for ev in seq:
                if ev == "Z":
                    key = "Z+" if total >= 0 else "Z-"
                    used_zp = used_zp or (key == "Z+")
                    used_zm = used_zm or (key == "Z-")
                else:
                    key = ev
                cur, delta = trans[cur][key]
                total += delta
            if used_zp and used_zm:
                break

        img_bytes = _render_10_fsm(states, start, trans, f"Machine #{idx + 1}")
        gt = {"final_state": cur, "total_score": total}
        seq_str = " -> ".join(seq)

        prompt = (
            "Trace the **12-state guarded finite-state machine** shown in the image.\n"
            f"- Start at START (`{start}`) with initial `total_score = 0`.\n"
            f"- Apply these {seq_len} events in exact order: **{seq_str}**\n"
            "- **Pure Visual Arrow Key** (edge badges show ONLY the signed delta `+k`/`-k`, NOT the event letter!):\n"
            "  • `X` = **Cyan solid** arrow & badge\n"
            "  • `Y` = **Amber solid** arrow & badge\n"
            "  • `Z` = **Purple solid** (`Z+`) if current `total_score >= 0` BEFORE the step, OR **Pink dashed** (`Z-`) if current `total_score < 0` BEFORE the step.\n"
            "- Add each traversed edge's signed delta to `total_score`.\n"
            'Return ONLY JSON: {"final_state": "<state>", "total_score": <int>}.'
        )

        def _make_g(exp: dict[str, Any]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                gs = str(obj.get("final_state", "")).strip()
                try:
                    gv = int(obj.get("total_score"))
                except Exception:
                    gv = None
                ok = (gs.upper() == str(exp["final_state"]).upper()) and (gv == exp["total_score"])
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "got": {"final_state": gs, "total_score": gv}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o3_fsm_{idx + 1:02d}",
                pillar=PILLAR_ID,
                subtask="o3_fsm",
                system_prompt="You are a precise visual diagram tracer. Follow directed arrows and signed guards carefully over long sequences. Output ONLY valid JSON.",
                user_prompt=prompt,
                user_images=[("image/png", img_bytes)],
                grade_single=_make_g(gt),
                oracle_single=lambda g=gt: ModelTurn(content=json.dumps(g)),
                max_tokens=6144,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Crossing 5-Line Spaghetti Charts (3) & Dual-Axis Stacked Charts (2)
# ---------------------------------------------------------------------------
def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 3,
    dash: float = 10.0,
    gap: float = 7.0,
) -> None:
    for i in range(len(pts) - 1):
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1e-3:
            continue
        ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            draw.line((x1 + ux * pos, y1 + uy * pos, x1 + ux * end, y1 + uy * end), fill=color, width=width)
            pos += dash + gap


def _render_crossing_line_chart(
    title: str,
    x_labels: list[str],
    series_names: list[str],
    legend_order: list[str],
    colors: dict[str, tuple[int, int, int]],
    dashed_set: set[str],
    data: dict[str, list[int]],
) -> bytes:
    W, H = 1400, 820
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    draw.text((34, 18), title, font=load_font(20, bold=True), fill=TEXT_MAIN)
    draw.text((34, 48), "8 Crossing Lines (Solid vs Dashed pairs · T1–T12 · Major 10-unit gridlines only).", font=load_font(12), fill=TEXT_MUTED)

    # Legend top-right (8 series fit cleanly with zero title overlap!)
    leg_x1 = 494
    draw.rounded_rectangle((leg_x1, 14, W - 18, 68), radius=10, fill=SURFACE, outline=BORDER, width=1)
    lx = leg_x1 + 12
    for s in legend_order:
        if s in dashed_set:
            draw.line((lx, 41, lx + 6, 41), fill=colors[s], width=3)
            draw.line((lx + 10, 41, lx + 16, 41), fill=colors[s], width=3)
        else:
            draw.line((lx, 41, lx + 16, 41), fill=colors[s], width=3)
        draw.text((lx + 21, 33), s, font=load_font(11, bold=True), fill=TEXT_MAIN)
        lx += 109

    px1, py1, px2, py2 = 90, 102, W - 40, 736
    draw.rectangle((px1, py1, px2, py2), fill=SURFACE, outline=BORDER, width=2)

    max_y = 100
    for tick in range(0, max_y + 1, 10):
        ty = py2 - int(round((tick / max_y) * (py2 - py1)))
        draw.line((px1, ty, px2, ty), fill=(58, 76, 108), width=1)
        draw.text((px1 - 42, ty - 8), f"{tick:3d}", font=load_font(12, mono=True), fill=TEXT_MUTED)

    n_x = len(x_labels)
    xs = [px1 + 48 + i * ((px2 - px1 - 96) / (n_x - 1)) for i in range(n_x)]
    for x, xl in zip(xs, x_labels):
        draw.line((x, py2, x, py2 + 6), fill=TEXT_MUTED, width=2)
        draw_centered_text(draw, (x - 24, py2 + 12, x + 24, py2 + 42), xl, font=load_font(13, bold=True), fill=TEXT_MAIN)

    for s in series_names:
        pts = [(xs[i], py2 - (data[s][i] / max_y) * (py2 - py1)) for i in range(n_x)]
        if s in dashed_set:
            _draw_dashed_polyline(draw, pts, colors[s], width=3)
        else:
            draw.line(pts, fill=colors[s], width=3)

    draw.text((34, 778), "Y-Axis: 0–100 (major gridlines every 10; vertices lie on exact multiples of 5, no vertex dots)", font=load_font(12, bold=True), fill=TEXT_MUTED)
    return to_png_bytes(img)


def _render_stacked_bar_chart(
    title: str,
    categories: list[str],
    stack_order: list[str],
    legend_order: list[str],
    series_colors: dict[str, tuple[int, int, int]],
    values: dict[str, dict[str, int]],
) -> bytes:
    W, H = 1160, 740
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.text((34, 20), title, font=load_font(20, bold=True), fill=TEXT_MAIN)
    draw.text((34, 48), "Stacked segments aligned to 5-unit gridlines — no numeric bar overlays.", font=load_font(13), fill=TEXT_MUTED)

    leg_x1, leg_y1, leg_x2, leg_y2 = 640, 16, W - 28, 72
    draw.rounded_rectangle((leg_x1, leg_y1, leg_x2, leg_y2), radius=10, fill=SURFACE, outline=BORDER, width=1)
    lx = leg_x1 + 16
    for s in legend_order:
        draw.rounded_rectangle((lx, leg_y1 + 17, lx + 18, leg_y1 + 35), radius=4, fill=series_colors[s], outline=(241, 245, 249), width=1)
        draw.text((lx + 24, leg_y1 + 18), s, font=load_font(13, bold=True), fill=TEXT_MAIN)
        lx += 116

    px1, py1, px2, py2 = 96, 108, W - 44, 658
    draw.rectangle((px1, py1, px2, py2), fill=SURFACE, outline=BORDER, width=2)
    max_y = 120
    for tick in range(0, max_y + 1, 5):
        ty = py2 - int(round((tick / max_y) * (py2 - py1)))
        is_maj = (tick % 10 == 0)
        draw.line((px1, ty, px2, ty), fill=(58, 76, 108) if is_maj else (36, 49, 74), width=1)
        if is_maj:
            draw.text((px1 - 44, ty - 8), f"{tick:3d}", font=load_font(12, mono=True), fill=TEXT_MUTED)

    n_cat = len(categories)
    group_w = (px2 - px1) / n_cat
    bar_w = 72
    for ci, cat in enumerate(categories):
        gx = px1 + (ci + 0.5) * group_w
        bx1, bx2 = int(round(gx - bar_w / 2)), int(round(gx + bar_w / 2))
        cum = 0
        for sname in stack_order:
            h_val = values[cat][sname]
            y_bot = py2 - int(round((cum / max_y) * (py2 - py1)))
            cum += h_val
            y_top = py2 - int(round((cum / max_y) * (py2 - py1)))
            draw.rectangle((bx1, y_top, bx2, y_bot), fill=series_colors[sname], outline=(15, 23, 42), width=2)
        draw_centered_text(draw, (gx - group_w / 2, py2 + 12, gx + group_w / 2, py2 + 44), cat, font=load_font(15, bold=True), fill=TEXT_MAIN)

    draw.text((34, 696), "Y-Axis: Cumulative Units (major = 10, minor = 5)", font=load_font(12, bold=True), fill=TEXT_MUTED)
    return to_png_bytes(img)


def _build_chart_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []

    # 3 Crossing 8-Line Solid/Dashed Paired Spaghetti Charts (T1..T12) — trace crossings + exact (sum A - sum B)!
    x_lbls = [f"T{i}" for i in range(1, 13)]
    # 4 colors × (solid, dashed) = 8 series! Forces binding BOTH color AND solid/dashed line style!
    line_sets = [
        (
            ["Alpha", "AlphaD", "Beta", "BetaD", "Gamma", "GammaD", "Delta", "DeltaD"],
            [(239, 68, 68), (239, 68, 68), (56, 189, 248), (56, 189, 248), (34, 197, 94), (34, 197, 94), (245, 158, 11), (245, 158, 11)],
            {"AlphaD", "BetaD", "GammaD", "DeltaD"},
        ),
        (
            ["CoreA", "CoreAD", "CoreB", "CoreBD", "CoreC", "CoreCD", "CoreE", "CoreED"],
            [(245, 158, 11), (245, 158, 11), (168, 85, 247), (168, 85, 247), (239, 68, 68), (239, 68, 68), (34, 197, 94), (34, 197, 94)],
            {"CoreAD", "CoreBD", "CoreCD", "CoreED"},
        ),
        (
            ["Net1", "Net1D", "Net2", "Net2D", "Net3", "Net3D", "Net4", "Net4D"],
            [(34, 197, 94), (34, 197, 94), (239, 68, 68), (239, 68, 68), (56, 189, 248), (56, 189, 248), (168, 85, 247), (168, 85, 247)],
            {"Net1D", "Net2D", "Net3D", "Net4D"},
        ),
    ]
    for idx in range(3):
        s_names, cols, dashed_set = line_sets[idx]
        s_cols = {s: c for s, c in zip(s_names, cols)}
        leg_order = list(s_names)
        rng.shuffle(leg_order)
        # Compare a SOLID line against a DASHED line (one of them shares color with a decoy!)
        s_a, s_b = s_names[0], s_names[3]

        y_pool = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
        while True:
            data: dict[str, list[int]] = {s: [] for s in s_names}
            for _t in range(12):
                picked = rng.sample(y_pool, len(s_names))
                for s, v in zip(s_names, picked):
                    data[s].append(v)
            crossings = sum(
                1
                for i in range(11)
                if (data[s_a][i] - data[s_b][i]) * (data[s_a][i + 1] - data[s_b][i + 1]) < 0
            )
            if 6 <= crossings <= 9:
                diff_ab = sum(data[s_a]) - sum(data[s_b])
                break

        png = _render_crossing_line_chart(f"8-Line Telemetry — Panel #{idx + 1}", x_lbls, s_names, leg_order, s_cols, dashed_set, data)
        gt = {"crossings": crossings, "sum_diff_a_minus_b": diff_ab}
        prompt = (
            "Inspect this 8-line crossing telemetry chart (`T1`–`T12`) and its color + line-style legend (4 colors, each with a SOLID and a DASHED line).\n"
            "Every line vertex at `T1`–`T12` lies on an exact multiple of 5 (horizontal gridlines shown every 10; midpoints = odd multiples of 5).\n"
            f"1. `crossings`: Count the exact number of consecutive intervals where **`{s_a}`** and **`{s_b}`** strictly **cross each other**.\n"
            f"2. `sum_diff_a_minus_b`: Compute exact **`sum({s_a}) - sum({s_b})`** across all 12 ticks (`T1` through `T12`).\n"
            'Return ONLY JSON: {"crossings": <int>, "sum_diff_a_minus_b": <int>}.'
        )

        def _make_lg(exp: dict[str, int]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                try:
                    gc = int(obj.get("crossings"))
                    gd = int(obj.get("sum_diff_a_minus_b"))
                except Exception:
                    return 0.0, False, None, {"expected": exp, "got": obj}
                ok = gc == exp["crossings"] and gd == exp["sum_diff_a_minus_b"]
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "got": {"crossings": gc, "sum_diff_a_minus_b": gd}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o3_chart_{idx + 1:02d}",
                pillar=PILLAR_ID,
                subtask="o3_chart",
                system_prompt="You are a precise visual chart analyzer. Follow each colored line through crossings accurately and read exact 5-unit heights. Output ONLY valid JSON.",
                user_prompt=prompt,
                user_images=[("image/png", png)],
                grade_single=_make_lg(gt),
                oracle_single=lambda g=gt: ModelTurn(content=json.dumps(g)),
                max_tokens=3072,
            )
        )

    # 2 6-Quarter Stacked Bar Charts (middle segment subtraction)
    cats = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
    st_sets = [
        (["Healthy", "Warning", "Critical", "Blocked"], [(239, 68, 68), (59, 130, 246), (34, 197, 94), (245, 158, 11)]),
        (["Success", "Retry", "Timeout", "Dropped"], [(239, 68, 68), (250, 204, 21), (34, 197, 94), (59, 130, 246)]),
    ]
    for s_idx, (s_names, cols) in enumerate(st_sets, start=4):
        s_cols = {s: c for s, c in zip(s_names, cols)}
        stack_order = list(s_names)
        rng.shuffle(stack_order)
        legend_order = list(s_names)
        rng.shuffle(legend_order)
        if legend_order == stack_order:
            legend_order = legend_order[1:] + legend_order[:1]
        mid_s = stack_order[2]
        oth_s = stack_order[1]
        while True:
            values = {c: {s: rng.choice([10, 15, 20, 25, 30, 35]) for s in s_names} for c in cats}
            if any(sum(values[c].values()) > 115 for c in cats):
                continue
            m_vals = {c: values[c][mid_s] for c in cats}
            mx = max(m_vals.values())
            w_qs = [c for c, v in m_vals.items() if v == mx]
            gt_qs = [c for c in cats if values[c][mid_s] > values[c][oth_s]]
            if len(w_qs) == 1 and 2 <= len(gt_qs) <= 4:
                tot_mid = sum(values[c][mid_s] for c in gt_qs)
                break
        png = _render_stacked_bar_chart(f"6-Quarter Stacked Breakdown — Panel #{s_idx}", cats, stack_order, legend_order, s_cols, values)
        gt = {"peak_quarter": w_qs[0], "peak_height": mx, "filtered_sum": tot_mid}
        prompt = (
            "Inspect this 6-quarter stacked bar chart and its color legend carefully.\n"
            "Every individual segment height is a multiple of 5 (read `top - bottom`, NOT cumulative height).\n"
            f"1. Quarter with strictly largest individual **`{mid_s}`** height (`peak_quarter`, `peak_height`).\n"
            f"2. Sum of **`{mid_s}`** heights across quarters where **`{mid_s}` > `{oth_s}`** (`filtered_sum`).\n"
            'Return ONLY JSON: {"peak_quarter": "<Q1..Q6>", "peak_height": <int>, "filtered_sum": <int>}.'
        )

        def _make_sg(exp: dict[str, Any]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                pq = str(obj.get("peak_quarter", "")).strip().upper()
                try:
                    ph = int(obj.get("peak_height"))
                    fs = int(obj.get("filtered_sum"))
                except Exception:
                    return 0.0, False, None, {"expected": exp, "got": obj}
                ok = pq == exp["peak_quarter"] and ph == exp["peak_height"] and fs == exp["filtered_sum"]
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "got": {"peak_quarter": pq, "peak_height": ph, "filtered_sum": fs}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o3_chart_{s_idx:02d}",
                pillar=PILLAR_ID,
                subtask="o3_chart",
                system_prompt="You are a precise visual chart verifier. Bind series strictly by legend color and subtract bottom from top. Output ONLY valid JSON.",
                user_prompt=prompt,
                user_images=[("image/png", png)],
                grade_single=_make_sg(gt),
                oracle_single=lambda g=gt: ModelTurn(content=json.dumps(g)),
                max_tokens=2048,
            )
        )

    return tasks


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed * 41 + 3)
    return _build_fsm_tasks(rng) + _build_chart_tasks(rng)
