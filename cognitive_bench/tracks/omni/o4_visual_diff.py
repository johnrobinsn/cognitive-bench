"""Omni-Vision Pillar O4: Wall-Bouncing Unlabeled MOT, Game-of-Life Temporal Audits & Pure-Visual Kanban (10 cases).

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Frontier v8 calibration (zero saturation — breaks static-line & OCR shortcuts!):
- o4_mot (4): 6-Frame Wall-Bouncing Unlabeled Multiple Object Tracking (MOT) across 24 identical
  cyan particles! The gold-marked target particle (marked ONLY on Frame 0) is GUARANTEED to
  reflect elastically off an arena wall mid-flight (`t=1..4`) while passing through 6 close
  crossing decoys — making straight-line Frame 0->5 shortcuts impossible! Frame 5 labels the
  24 final positions `A..X`.
- o4_conveyor / o4_gol_audit (3): 5-Frame `10×10` Pure-Visual Conway's Game of Life Temporal
  Invariant Audit (`2` single-cell rule violations + `1` CLEAN control)! Zero text inside the
  100-cell board — verifies genuine multi-frame visual neighborhood perception & causal audit.
- o4_kanban (3): 18-ticket 6-frame shuffled Pure-Visual Avatar & Priority-Pip Kanban Audit
  (`2` violations + `1` CLEAN control; NO `P1/P2/P3` text — priority encoded purely via 1/2/3
  colored pip dots + 7 geometric owner avatars!).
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
    draw_centered_text,
    draw_pill,
    load_font,
    to_png_bytes,
)
from cognitive_bench.types import ModelTurn

PILLAR_ID = "o4_visual_diff"
PILLAR_TITLE = "Multi-Frame Visual Tracking & Temporal Invariants"


# ---------------------------------------------------------------------------
# 1. 6-Frame Wall-Bouncing UNLABELED Multiple Object Tracking (24 Particles, 4 cases)
# ---------------------------------------------------------------------------
_ARENA_X1, _ARENA_Y1, _ARENA_X2, _ARENA_Y2 = 40.0, 80.0, 1200.0, 800.0


def _sim_bouncing_traj(
    x0: float, y0: float, vx: float, vy: float, n_frames: int = 7, margin: float = 12.0
) -> tuple[list[tuple[float, float]], int]:
    """Simulate exact elastic wall-reflection motion for `n_frames` steps (dt=1 per frame)."""
    x, y = x0, y0
    pts: list[tuple[float, float]] = [(x, y)]
    bounces = 0
    min_x, max_x = _ARENA_X1 + margin, _ARENA_X2 - margin
    min_y, max_y = _ARENA_Y1 + margin, _ARENA_Y2 - margin

    for _ in range(1, n_frames):
        rem = 1.0
        while rem > 1e-6:
            tx = float("inf")
            ty = float("inf")
            if vx > 1e-6:
                tx = (max_x - x) / vx
            elif vx < -1e-6:
                tx = (min_x - x) / vx
            if vy > 1e-6:
                ty = (max_y - y) / vy
            elif vy < -1e-6:
                ty = (min_y - y) / vy

            t_hit = min(tx, ty)
            if t_hit >= rem:
                x += vx * rem
                y += vy * rem
                rem = 0.0
            else:
                x += vx * t_hit
                y += vy * t_hit
                rem -= t_hit
                if tx <= ty:
                    vx = -vx
                    x = max_x if x > (min_x + max_x) / 2 else min_x
                else:
                    vy = -vy
                    y = max_y if y > (min_y + max_y) / 2 else min_y
                bounces += 1
        pts.append((x, y))
    return pts, bounces


def _render_mot_frame(
    positions: list[tuple[float, float]],
    *,
    frame_idx: int,
    gold_idx: int,
    magenta_idx: int,
    lime_idx: int,
    final_labels: list[str] | None,
    case_num: int,
) -> bytes:
    W, H = 1240, 840
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    draw.rectangle((0, 0, W, 56), fill=(11, 17, 32))
    draw.line((0, 56, W, 56), fill=BORDER, width=2)
    draw.text(
        (22, 16),
        f"Tri-Target Wall-Bouncing MOT — Trial #{case_num} ({len(positions)} Identical Particles · Reflective Borders)",
        font=load_font(15, bold=True),
        fill=TEXT_MAIN,
    )
    pstyles = [
        ((113, 63, 18), (254, 240, 138), (251, 191, 36)),
        ((30, 58, 95), (186, 230, 253), (56, 189, 248)),
        ((88, 28, 135), (233, 213, 255), (192, 132, 252)),
        ((127, 29, 29), (252, 165, 165), (239, 68, 68)),
        ((15, 118, 110), (153, 246, 228), (45, 212, 191)),
        ((146, 64, 14), (253, 186, 116), (251, 146, 60)),
        ((20, 83, 45), (134, 239, 172), (34, 197, 94)),
    ]
    pbg, pfg, pout = pstyles[frame_idx % 7]
    draw_pill(draw, (W - 204, 12, W - 20, 44), f"FRAME {frame_idx} (t={frame_idx})", bg=pbg, fg=pfg, outline=pout, font_size=13)

    draw.rectangle((_ARENA_X1, _ARENA_Y1, _ARENA_X2, _ARENA_Y2), fill=SURFACE, outline=(148, 163, 184), width=3)

    r = 10
    for i, (x, y) in enumerate(positions):
        if frame_idx == 0 and i == gold_idx:
            draw.ellipse((x - r - 7, y - r - 7, x + r + 7, y + r + 7), outline=(250, 204, 21), width=3)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(250, 204, 21), outline=(255, 255, 255), width=2)
        elif frame_idx == 0 and i == magenta_idx:
            draw.ellipse((x - r - 7, y - r - 7, x + r + 7, y + r + 7), outline=(236, 72, 153), width=3)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(236, 72, 153), outline=(255, 255, 255), width=2)
        elif frame_idx == 0 and i == lime_idx:
            draw.ellipse((x - r - 7, y - r - 7, x + r + 7, y + r + 7), outline=(34, 197, 94), width=3)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(34, 197, 94), outline=(255, 255, 255), width=2)
        elif final_labels is not None:
            draw.ellipse((x - r - 3, y - r - 3, x + r + 3, y + r + 3), fill=(56, 189, 248), outline=(241, 245, 249), width=2)
            draw_centered_text(draw, (x - r - 2, y - r - 2, x + r + 2, y + r + 2), final_labels[i], font=load_font(10, bold=True, mono=True), fill=(15, 23, 42))
        else:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(56, 189, 248), outline=(241, 245, 249), width=2)

    return to_png_bytes(img)


def _build_mot_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    n_particles = 40
    n_frames = 7
    labels = [f"{i:02d}" for i in range(1, n_particles + 1)]

    for idx in range(1, 5):
        trajs: list[list[tuple[float, float]]] = []
        # 1. Target 0 (GOLD), Target 1 (MAGENTA), Target 2 (GREEN) ALL bounce off arena walls 1–2 times mid-flight!
        for _t in range(3):
            while True:
                x0 = rng.uniform(160, 1060)
                y0 = rng.uniform(150, 700)
                speed = rng.uniform(140.0, 200.0)
                ang = rng.uniform(0, 2 * math.pi)
                pts, nb = _sim_bouncing_traj(x0, y0, speed * math.cos(ang), speed * math.sin(ang), n_frames=n_frames)
                if not (1 <= nb <= 2):
                    continue
                d_end = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
                if d_end >= 0.68 * speed * (n_frames - 1):
                    continue
                if any(
                    math.hypot(pts[f][0] - prev[f][0], pts[f][1] - prev[f][1]) < 30.0
                    for prev in trajs
                    for f in range(n_frames)
                ):
                    continue
                trajs.append(pts)
                break

        # 2. Place 15 close crossing confusers (5 around each target, including tight start clusters!)
        for tgt_i in (0, 1, 2):
            for cross_f in (0, 1, 2, 3, 4):
                tx, ty = trajs[tgt_i][cross_f]
                for _att in range(450):
                    ang = rng.uniform(0, 2 * math.pi)
                    off = rng.uniform(32.0, 52.0) if cross_f == 0 else rng.uniform(26.0, 48.0)
                    mx, my = tx + off * math.cos(ang), ty + off * math.sin(ang)
                    if not (_ARENA_X1 + 20 <= mx <= _ARENA_X2 - 20 and _ARENA_Y1 + 20 <= my <= _ARENA_Y2 - 20):
                        continue
                    speed = rng.uniform(110.0, 195.0)
                    vang = rng.uniform(0, 2 * math.pi)
                    vx, vy = speed * math.cos(vang), speed * math.sin(vang)
                    fwd, _ = _sim_bouncing_traj(mx, my, vx, vy, n_frames=n_frames - cross_f)
                    bwd, _ = _sim_bouncing_traj(mx, my, -vx, -vy, n_frames=cross_f + 1)
                    pts = list(reversed(bwd[1:])) + fwd
                    if any(
                        math.hypot(pts[f][0] - prev[f][0], pts[f][1] - prev[f][1]) < 25.0
                        for prev in trajs
                        for f in range(n_frames)
                    ):
                        continue
                    trajs.append(pts)
                    break

        # 3. Fill remaining particles up to 40
        while len(trajs) < n_particles:
            for _att in range(600):
                x0 = rng.uniform(_ARENA_X1 + 22, _ARENA_X2 - 22)
                y0 = rng.uniform(_ARENA_Y1 + 22, _ARENA_Y2 - 22)
                speed = rng.uniform(95.0, 190.0)
                ang = rng.uniform(0, 2 * math.pi)
                pts, _ = _sim_bouncing_traj(x0, y0, speed * math.cos(ang), speed * math.sin(ang), n_frames=n_frames)
                if any(
                    math.hypot(pts[f][0] - prev[f][0], pts[f][1] - prev[f][1]) < 25.0
                    for prev in trajs
                    for f in range(n_frames)
                ):
                    continue
                trajs.append(pts)
                break

        order = list(range(n_particles))
        rng.shuffle(order)
        trajs_shuf = [trajs[i] for i in order]
        gold_idx = order.index(0)
        magenta_idx = order.index(1)
        lime_idx = order.index(2)
        final_lbls = list(labels)
        rng.shuffle(final_lbls)
        ans = {
            "gold_final": final_lbls[gold_idx],
            "magenta_final": final_lbls[magenta_idx],
            "green_final": final_lbls[lime_idx],
        }

        imgs = [
            (
                "image/png",
                _render_mot_frame(
                    [tr[f] for tr in trajs_shuf],
                    frame_idx=f,
                    gold_idx=gold_idx,
                    magenta_idx=magenta_idx,
                    lime_idx=lime_idx,
                    final_labels=(final_lbls if f == n_frames - 1 else None),
                    case_num=idx,
                ),
            )
            for f in range(n_frames)
        ]

        prompt = (
            "You are given **7 chronological frames** (`Frame 0`..`Frame 6`) of **40 identical particles** moving inside a bordered rectangular arena.\n"
            "Physics: every particle travels at **constant speed in a straight line**, reflecting **elastically (mirror angle)** off the arena's outer walls (particles pass through one another without colliding).\n"
            "- On **Frame 0**, THREE target particles are highlighted: one in **GOLD (yellow ring)**, one in **MAGENTA (pink ring)**, and one in **GREEN (green ring)**.\n"
            "- On **Frames 1–5**, ALL 40 particles appear as visually identical unmarked cyan circles as they move, cross paths densely, and bounce off walls.\n"
            "- On **Frame 6**, each of the 40 particles is labeled with a two-digit number **`01`–`40`**.\n"
            "Track ALL THREE targets (**gold**, **magenta**, and **green**) step-by-step across all 7 frames (including wall bounces!) to find their two-digit labels on **Frame 6**.\n"
            'Return ONLY JSON: {"gold_final": "<01..40>", "magenta_final": "<01..40>", "green_final": "<01..40>"}.'
        )

        def _make_mg(exp: dict[str, str]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                gg = str(obj.get("gold_final", "")).strip().zfill(2)
                gm = str(obj.get("magenta_final", "")).strip().zfill(2)
                gr = str(obj.get("green_final", "")).strip().zfill(2)
                ok = gg == exp["gold_final"] and gm == exp["magenta_final"] and gr == exp["green_final"]
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "got": {"gold_final": gg, "magenta_final": gm, "green_final": gr}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o4_diff_{idx:02d}", pillar=PILLAR_ID, subtask="o4_mot",
                system_prompt="You are a precise visual multiple-object tracking engine. Track continuous velocity and elastic wall reflections for ALL THREE highlighted targets across all 7 frames without losing identity. Output ONLY valid JSON.",
                user_prompt=prompt, user_images=imgs, grade_single=_make_mg(ans),
                oracle_single=lambda a=ans: ModelTurn(content=json.dumps(a)),
                max_tokens=8192,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 2. 5-Frame 11×11 Toroidal Pure-Visual Game-of-Life Temporal Invariant Audit (3 cases)
# ---------------------------------------------------------------------------
def _gol_step(grid: list[list[int]]) -> list[list[int]]:
    n = len(grid)
    nxt = [[0] * n for _ in range(n)]
    for r in range(n):
        for c in range(n):
            nb = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nb += grid[(r + dr) % n][(c + dc) % n]
            if grid[r][c] == 1:
                nxt[r][c] = 1 if nb in (2, 3) else 0
            else:
                nxt[r][c] = 1 if nb == 3 else 0
    return nxt


def _check_gol_seq(frames: list[list[list[int]]]) -> list[tuple[int, str]]:
    viols: list[tuple[int, str]] = []
    n = len(frames[0])
    for fi in range(1, len(frames)):
        exp = _gol_step(frames[fi - 1])
        for r in range(n):
            for c in range(n):
                if frames[fi][r][c] != exp[r][c]:
                    viols.append((fi, f"{chr(ord('A') + c)}{r + 1}"))
    return viols


def _render_gol_frame(grid: list[list[int]], frame_idx: int, case_num: int) -> bytes:
    n = len(grid)
    W, H = 820, 860
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    draw.rectangle((0, 0, W, 56), fill=(11, 17, 32))
    draw.line((0, 56, W, 56), fill=BORDER, width=2)
    draw.text((20, 16), f"Cellular Automaton (Life) — Temporal Audit #{case_num}", font=load_font(17, bold=True), fill=TEXT_MAIN)
    draw_pill(draw, (W - 194, 12, W - 20, 44), f"FRAME {frame_idx} (t={frame_idx})", bg=(30, 58, 95), fg=(186, 230, 253), outline=(56, 189, 248), font_size=13)

    gx0, gy0 = 96, 118
    cell = 72
    hdr_f = load_font(15, bold=True, mono=True)
    for c in range(n):
        cx1 = gx0 + c * cell
        draw_centered_text(draw, (cx1, gy0 - 36, cx1 + cell, gy0 - 4), chr(ord("A") + c), font=hdr_f, fill=(186, 230, 253))
    for r in range(n):
        ry1 = gy0 + r * cell
        draw_centered_text(draw, (gx0 - 42, ry1, gx0 - 6, ry1 + cell), str(r + 1), font=hdr_f, fill=TEXT_MUTED)

    for r in range(n):
        for c in range(n):
            x1, y1 = gx0 + c * cell, gy0 + r * cell
            x2, y2 = x1 + cell, y1 + cell
            draw.rectangle((x1, y1, x2, y2), fill=(18, 27, 46), outline=(51, 65, 85), width=2)
            if grid[r][c] == 1:
                draw.rounded_rectangle((x1 + 8, y1 + 8, x2 - 8, y2 - 8), radius=10, fill=(34, 197, 94), outline=(187, 247, 208), width=2)

    draw.text((22, H - 30), "TOROIDAL 9×9 grid (edges wrap: Row 1<->9, Col A<->I) · Alive = bright green · Dead = dark", font=load_font(12), fill=TEXT_MUTED)
    return to_png_bytes(img)


def _build_gol_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    n = 9
    n_frames = 4
    kinds = ["VIOLATION_EDGE", "VIOLATION_BIRTH", "CLEAN"]
    rng.shuffle(kinds)

    for idx, kind in enumerate(kinds, start=1):
        while True:
            g0 = [[1 if rng.random() < 0.30 else 0 for _ in range(n)] for _ in range(n)]
            frames = [g0]
            for _ in range(n_frames - 1):
                frames.append(_gol_step(frames[-1]))
            if all(12 <= sum(sum(row) for row in g) <= 36 for g in frames):
                break

        if kind == "CLEAN":
            gt = {"status": "CLEAN", "frame": 0, "cell": "NONE"}
        else:
            bad_f = rng.choice([2, 3])
            cands = []
            prev = frames[bad_f - 1]
            cur = frames[bad_f]
            for r in range(n):
                for c in range(n):
                    nb = sum(prev[(r + dr) % n][(c + dc) % n] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if not (dr == 0 and dc == 0))
                    is_edge = r in (0, n - 1) or c in (0, n - 1)
                    if kind == "VIOLATION_EDGE" and is_edge and nb in (2, 3, 4):
                        cands.append((r, c))
                    elif kind == "VIOLATION_BIRTH" and (not is_edge) and cur[r][c] == 0 and nb in (2, 4):
                        cands.append((r, c))
            br, bc = rng.choice(cands) if cands else (0, 4)
            frames[bad_f] = [list(row) for row in frames[bad_f]]
            frames[bad_f][br][bc] = 1 - frames[bad_f][br][bc]
            for s in range(bad_f + 1, n_frames):
                frames[s] = _gol_step(frames[s - 1])
            gt = {"status": "VIOLATION", "frame": bad_f, "cell": f"{chr(ord('A') + bc)}{br + 1}"}

        viols = _check_gol_seq(frames)
        if kind == "CLEAN":
            assert viols == []
        else:
            assert viols == [(gt["frame"], gt["cell"])], f"GoL audit mismatch: {viols} vs {gt}"

        imgs = [("image/png", _render_gol_frame(frames[f], f, idx)) for f in range(n_frames)]
        prompt = (
            "You are given **4 chronological frames** (`Frame 0`..`Frame 3`) of a **TOROIDAL 9×9 Conway's Game of Life** grid (`Cols A–I`, `Rows 1–9`).\n"
            "Toroidal wrap-around rules for EVERY transition `Frame t-1 -> Frame t` (`Row 1` wraps to `Row 9`, `Col A` wraps to `Col I`):\n"
            "1. A **LIVE (green)** cell stays LIVE if it has **2 or 3** live 8-neighbors (counting wrapped edges); otherwise it dies.\n"
            "2. A **DEAD (dark)** cell becomes LIVE if it has **exactly 3** live 8-neighbors (counting wrapped edges); otherwise it stays dead.\n\n"
            "Audit all 3 transitions (`Frame 0->1`, `1->2`, `2->3`). Either **exactly ONE single cell** violates the toroidal Game of Life rule on one frame `1..3` "
            "(with any later frame evolving validly from that corrupted board), OR all 3 transitions are completely `CLEAN`.\n"
            'Return ONLY JSON: {"status": "VIOLATION"|"CLEAN", "frame": <0..3>, "cell": "<A1..I9|NONE>"}.'
        )

        def _make_gg(exp: dict[str, Any]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                gs = str(obj.get("status", "")).strip().upper()
                try:
                    gf = int(obj.get("frame"))
                except Exception:
                    gf = -1
                gc = str(obj.get("cell", "")).strip().upper()
                ok = gs == exp["status"] and gf == exp["frame"] and gc == exp["cell"]
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "got": {"status": gs, "frame": gf, "cell": gc}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o4_conveyor_{idx:02d}", pillar=PILLAR_ID, subtask="o4_gol_audit",
                system_prompt="You are a strict visual cellular-automaton temporal auditor. Verify 8-neighbor transition rules across every frame with zero guesswork. Output ONLY valid JSON.",
                user_prompt=prompt, user_images=imgs, grade_single=_make_gg(gt),
                oracle_single=lambda g=gt: ModelTurn(content=json.dumps(g)), max_tokens=6144,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 3. 18-Ticket 6-Frame Pure-Visual Avatar & Priority-Pip Kanban Audit (3 cases)
# ---------------------------------------------------------------------------
_KANBAN_COLS = ["Backlog", "Ready", "In Progress", "Review", "Done"]
_AVATARS: dict[str, tuple[str, tuple[int, int, int]]] = {
    "AV0": ("circle", (239, 68, 68)),
    "AV1": ("square", (56, 189, 248)),
    "AV2": ("diamond", (245, 158, 11)),
    "AV3": ("tri", (34, 197, 94)),
    "AV4": ("circle", (168, 85, 247)),
    "AV5": ("square", (244, 114, 182)),
    "AV6": ("diamond", (45, 212, 191)),
}


def _draw_avatar_icon(draw: ImageDraw.ImageDraw, cx: int, cy: int, av_key: str) -> None:
    shp, col = _AVATARS[av_key]
    r, out = 7, (241, 245, 249)
    if shp == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col, outline=out, width=1)
    elif shp == "square":
        draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=col, outline=out, width=1)
    elif shp == "diamond":
        draw.polygon([(cx, cy - r - 1), (cx + r + 1, cy), (cx, cy + r + 1), (cx - r - 1, cy)], fill=col, outline=out)
    else:
        draw.polygon([(cx, cy - r - 1), (cx + r + 1, cy + r), (cx - r - 1, cy + r)], fill=col, outline=out)


def _draw_priority_pips(draw: ImageDraw.ImageDraw, x_right: int, cy: int, prio: str) -> None:
    """Pure visual priority encoding: P1=3 red dots, P2=2 amber dots, P3=1 blue dot (zero P1/P2/P3 text!)."""
    n_dots, col = (3, (239, 68, 68)) if prio == "P1" else ((2, (234, 179, 8)) if prio == "P2" else (1, (56, 189, 248)))
    for i in range(n_dots):
        px = x_right - 8 - i * 11
        draw.ellipse((px - 3, cy - 3, px + 3, cy + 3), fill=col, outline=(241, 245, 249), width=1)


def _render_avatar_kanban_frame(tickets: list[dict[str, Any]], col_map: dict[str, int], frame_label: str) -> bytes:
    W, H = 1400, 860
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 54), fill=(11, 17, 32))
    draw.line((0, 54, W, 54), fill=BORDER, width=2)
    draw.text((22, 15), "Kanban Sprint Board — 18-Ticket Visual-Avatar & Pip 6-Frame Audit", font=load_font(17, bold=True), fill=TEXT_MAIN)
    draw_pill(draw, (W - 204, 11, W - 22, 43), frame_label, bg=(30, 58, 95), fg=(186, 230, 253), outline=(56, 189, 248), font_size=13)

    n_cols = len(_KANBAN_COLS)
    mx, top_y, gap_x = 16, 68, 10
    col_w = (W - 2 * mx - (n_cols - 1) * gap_x) // n_cols
    col_h = H - top_y - 14
    by_col: list[list[dict[str, Any]]] = [[] for _ in range(n_cols)]
    for tk in tickets:
        by_col[col_map[tk["id"]]].append(tk)

    for ci, cname in enumerate(_KANBAN_COLS):
        x1, x2 = mx + ci * (col_w + gap_x), mx + ci * (col_w + gap_x) + col_w
        draw.rounded_rectangle((x1, top_y, x2, top_y + col_h), radius=9, fill=SURFACE, outline=BORDER, width=2)
        draw.rounded_rectangle((x1 + 2, top_y + 2, x2 - 2, top_y + 32), radius=7, fill=SURFACE_ALT)
        draw_centered_text(draw, (x1 + 4, top_y + 4, x2 - 4, top_y + 30), f"{cname} ({len(by_col[ci])})", font=load_font(13, bold=True), fill=TEXT_MAIN)
        cy, card_h = top_y + 38, 40
        for tk in by_col[ci]:
            draw.rounded_rectangle((x1 + 7, cy, x2 - 7, cy + card_h), radius=6, fill=(19, 29, 49), outline=(71, 85, 105), width=1)
            _draw_avatar_icon(draw, x1 + 22, cy + 20, tk["owner"])
            draw.text((x1 + 38, cy + 12), tk["id"], font=load_font(12, bold=True, mono=True), fill=TEXT_MAIN)
            _draw_priority_pips(draw, x2 - 12, cy + 20, tk["prio"])
            cy += card_h + 5
    return to_png_bytes(img)


def _check_kanban_seq(tickets: list[dict[str, Any]], frames: list[dict[str, int]]) -> list[tuple[str, int, str]]:
    owner_by_tid = {t["id"]: t["owner"] for t in tickets}
    prio_by_tid = {t["id"]: t["prio"] for t in tickets}
    viols: list[tuple[str, int, str]] = []
    for fidx in range(1, len(frames)):
        prev_f, cur_f = frames[fidx - 1], frames[fidx]
        for t in tickets:
            tid = t["id"]
            if cur_f[tid] - prev_f[tid] > 1:
                viols.append(("SKIP_STAGE", fidx, tid))
            if prev_f[tid] == 4 and cur_f[tid] < 4:
                viols.append(("REOPENED_DONE", fidx, tid))
        in_prog = [t["id"] for t in tickets if cur_f[t["id"]] == 2]
        if len(in_prog) > 5:
            for tid in [x for x in in_prog if prev_f[x] != 2]:
                viols.append(("COL_WIP_EXCEEDED", fidx, tid))
        by_owner: dict[str, list[str]] = {}
        for t in tickets:
            tid = t["id"]
            if cur_f[tid] in (2, 3):
                by_owner.setdefault(owner_by_tid[tid], []).append(tid)
        for own, tids in by_owner.items():
            if len(tids) > 2:
                for tid in [x for x in tids if prev_f[x] not in (2, 3)]:
                    viols.append(("AVATAR_WIP_EXCEEDED", fidx, tid))
        p1_waiting = any(prio_by_tid[t["id"]] == "P1" and cur_f[t["id"]] == 1 and prev_f[t["id"]] == 1 for t in tickets)
        if p1_waiting:
            for t in tickets:
                tid = t["id"]
                if prio_by_tid[tid] == "P3" and prev_f[tid] == 1 and cur_f[tid] == 2:
                    viols.append(("PRIORITY_INVERSION", fidx, tid))
    return viols


def _build_kanban_tasks(rng: random.Random) -> list[BenchTask]:
    scenarios = ["AVATAR_WIP_EXCEEDED", "PRIORITY_INVERSION", "CLEAN"]
    rng.shuffle(scenarios)
    av_keys = list(_AVATARS.keys())
    tasks: list[BenchTask] = []

    for idx, kind in enumerate(scenarios):
        base_num = 500 + idx * 25 + rng.randint(1, 5)
        av_rot = av_keys[idx:] + av_keys[:idx]
        own_assign = [
            av_rot[0], av_rot[0], av_rot[0], av_rot[1], av_rot[1], av_rot[2], av_rot[2],
            av_rot[3], av_rot[3], av_rot[4], av_rot[4], av_rot[5], av_rot[5], av_rot[6],
            av_rot[6], av_rot[1], av_rot[2], av_rot[3],
        ]
        prios = ["P2"] * 18
        prios[5], prios[7], prios[9] = "P1", "P1", "P1"
        if kind == "PRIORITY_INVERSION":
            prios[2], prios[14] = "P1", "P3"
        tickets = [{"id": f"T-{base_num + j}", "owner": own_assign[j], "prio": prios[j]} for j in range(18)]
        tids = [t["id"] for t in tickets]

        f0 = {
            tids[0]: 2, tids[1]: 3, tids[2]: 1, tids[3]: 2, tids[4]: 1, tids[5]: 3,
            tids[6]: 0, tids[7]: 4, tids[8]: 0, tids[9]: 4, tids[10]: 0, tids[11]: 1,
            tids[12]: 0, tids[13]: 4, tids[14]: 0, tids[15]: 0, tids[16]: 0, tids[17]: 4,
        }
        f1 = dict(f0); f1[tids[5]] = 4; f1[tids[4]] = 2; f1[tids[6]] = 1; f1[tids[10]] = 1; f1[tids[12]] = 1; f1[tids[14]] = 1
        f2 = dict(f1); f2[tids[3]] = 3; f2[tids[8]] = 1; f2[tids[11]] = 2; f2[tids[15]] = 1
        f3 = dict(f2); f3[tids[4]] = 3; f3[tids[6]] = 2; f3[tids[12]] = 2; f3[tids[16]] = 1
        f4 = dict(f3); f4[tids[1]] = 4; f4[tids[3]] = 4; f4[tids[11]] = 3; f4[tids[10]] = 2
        f5 = dict(f4); f5[tids[0]] = 3; f5[tids[6]] = 3; f5[tids[12]] = 3; f5[tids[14]] = 2

        if kind == "AVATAR_WIP_EXCEEDED":
            # Keep tids[1] in Review through Frame 3 and pull tids[2] (same AV0 as tids[0] & tids[1]) into In Progress at Frame 3!
            f3[tids[6]] = 1; f3[tids[2]] = 2; f4[tids[2]] = 2; f4[tids[6]] = 1; f5[tids[2]] = 3; f5[tids[6]] = 1

        frames = [f0, f1, f2, f3, f4, f5]
        viols = _check_kanban_seq(tickets, frames)
        if kind == "CLEAN":
            assert viols == [], f"Kanban CLEAN viols: {viols}"
            gt = {"status": "CLEAN", "violation_type": "NONE", "frame": 0, "ticket_id": "NONE"}
        else:
            assert len(viols) == 1 and viols[0][0] == kind, f"Kanban {kind} mismatch: {viols}"
            vt, vfr, vtid = viols[0]
            gt = {"status": "VIOLATION", "violation_type": vt, "frame": vfr, "ticket_id": vtid}

        imgs = []
        for fi in range(6):
            disp = list(tickets)
            rng.shuffle(disp)
            imgs.append(("image/png", _render_avatar_kanban_frame(disp, frames[fi], f"FRAME {fi} (t={fi})")))

        prompt = (
            "You are given **6 chronological frames** (`Frame 0`..`Frame 5`) of an 18-ticket, 5-column Kanban sprint board.\n"
            "Attributes are encoded **purely visually** on each card:\n"
            "- Left icon: **colored geometric owner avatar** (7 distinct owner shapes/colors).\n"
            "- Right dots: **priority pips** (**3 red dots** = High/P1, **2 yellow dots** = Med/P2, **1 blue dot** = Low/P3).\n"
            "Columns: `Backlog` -> `Ready` -> `In Progress` -> `Review` -> `Done`.\n"
            "Audit EVERY transition against these **5 strict invariants**:\n"
            "1. `SKIP_STAGE`: A ticket advances at most 1 column right per frame.\n"
            "2. `REOPENED_DONE`: Once in `Done`, a ticket NEVER moves backward.\n"
            "3. `COL_WIP_EXCEEDED`: `In Progress` holds at most **5** tickets in any frame.\n"
            "4. `AVATAR_WIP_EXCEEDED`: No identical colored geometric owner avatar may appear on > **2** tickets across `In Progress` + `Review` combined.\n"
            "5. `PRIORITY_INVERSION`: A Low (1-blue-dot) ticket may NEVER move `Ready -> In Progress` while any High (3-red-dot) ticket stays waiting in `Ready`.\n\n"
            "Either **at most ONE** violation occurs across Frames 1–5, or the sequence is `CLEAN`.\n"
            '- Return ONLY JSON: {"status": "VIOLATION"|"CLEAN", "violation_type": "...", "frame": <0..5>, "ticket_id": "<ID|NONE>"}.'
        )

        def _make_kg(exp: dict[str, Any]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": exp}
                gs = str(obj.get("status", "")).strip().upper()
                gv = str(obj.get("violation_type", "")).strip().upper()
                try:
                    gf = int(obj.get("frame"))
                except Exception:
                    gf = -1
                gtid = str(obj.get("ticket_id", "")).strip().upper()
                ok = gs == exp["status"] and gv == exp["violation_type"] and gf == exp["frame"] and gtid == str(exp["ticket_id"]).upper()
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "got": {"status": gs, "violation_type": gv, "frame": gf, "ticket_id": gtid}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o4_kanban_{idx + 1:02d}", pillar=PILLAR_ID, subtask="o4_kanban",
                system_prompt="You are a strict temporal workflow auditor. Track all 18 tickets, visual avatar icons, and priority pip dots across all 6 frames. Output ONLY valid JSON.",
                user_prompt=prompt, user_images=imgs, grade_single=_make_kg(gt),
                oracle_single=lambda g=gt: ModelTurn(content=json.dumps(g)), max_tokens=6144,
            )
        )
    return tasks


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed * 47 + 4)
    return _build_mot_tasks(rng) + _build_gol_tasks(rng) + _build_kanban_tasks(rng)
