"""Omni-Vision Pillar O1: Frontier Visual Spatial Logic & Rendered Grids (10 procedural cases).

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Frontier v3 calibration:
- o1_visual_arc (4): 7×7–8×8 3-step compositional visual ARC transforms (gravity+swap+halo,
  same-color bridge+rot90+swap, hollow-bbox+interior-inversion+flip, multi-ray projection+rot270).
- o1_visual_maze (3): 12×12–13×13 TWO-KEY Sliding-Ice Visual Mazes (collect BOTH K1 and K2 while
  gliding until stopped by rocks/borders, then STOP on G; 12–16 optimal slides via exact BFS).
- o1_visual_regions (3): 8×8 and 9×9 Colored-Region Star-Battle with ZERO fixed stars (exact
  unique-solution constraint propagation sculpted constructively).
"""

from __future__ import annotations

import functools
import json
import random
from collections import deque
from typing import Any

from PIL import Image, ImageDraw

from cognitive_bench.parsing import extract_json_object
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.tracks.omni.render import (
    BG_DARK,
    BORDER,
    GRID_COLOR_NAMES,
    GRID_PALETTE,
    SURFACE,
    TEXT_MAIN,
    TEXT_MUTED,
    draw_arrow,
    draw_centered_text,
    load_font,
    to_png_bytes,
)
from cognitive_bench.types import ModelTurn

PILLAR_ID = "o1_visual_logic"
PILLAR_TITLE = "Visual Spatial Logic & Rendered Grids"


def _draw_color_grid(
    draw: ImageDraw.ImageDraw,
    grid: list[list[str]],
    ox: int,
    oy: int,
    cell: int,
    *,
    show_coords: bool = False,
) -> None:
    n_rows = len(grid)
    n_cols = len(grid[0])
    font_c = load_font(12, mono=True)
    if show_coords:
        for c in range(n_cols):
            draw_centered_text(draw, (ox + c * cell, oy - 18, ox + (c + 1) * cell, oy - 2), str(c), font=font_c, fill=TEXT_MUTED)
        for r in range(n_rows):
            draw_centered_text(draw, (ox - 20, oy + r * cell, ox - 2, oy + (r + 1) * cell), str(r), font=font_c, fill=TEXT_MUTED)
    for r in range(n_rows):
        for c in range(n_cols):
            code = grid[r][c]
            x1, y1 = ox + c * cell, oy + r * cell
            x2, y2 = x1 + cell - 2, y1 + cell - 2
            col = GRID_PALETTE.get(code, GRID_PALETTE["K"])
            draw.rounded_rectangle((x1, y1, x2, y2), radius=4, fill=col, outline=(51, 65, 85), width=1)


def _render_arc_panel(
    demos: list[tuple[list[list[str]], list[list[str]]]],
    test_in: list[list[str]],
    used_codes: list[str],
) -> bytes:
    n = len(test_in)
    cell = 30 if n <= 7 else 26
    gsize = n * cell
    W = 1160
    H = 780
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)

    title_f = load_font(20, bold=True)
    sub_f = load_font(14, bold=True)
    leg_f = load_font(13, bold=True)
    draw.text((28, 18), f"Compositional Visual Rule Induction ({n}×{n})", font=title_f, fill=TEXT_MAIN)

    lx, ly = 28, 52
    draw.text((lx, ly + 4), "Color Codes:", font=leg_f, fill=TEXT_MUTED)
    lx += 112
    for code in used_codes:
        draw.rounded_rectangle((lx, ly, lx + 22, ly + 22), radius=4, fill=GRID_PALETTE[code], outline=(203, 213, 225), width=1)
        label = f"{code}={GRID_COLOR_NAMES[code]}"
        draw.text((lx + 28, ly + 3), label, font=leg_f, fill=TEXT_MAIN)
        tb = draw.textbbox((0, 0), label, font=leg_f)
        lx += 28 + (tb[2] - tb[0]) + 18

    pair_y = [98, 98 + gsize + 62]
    for idx, (inp, out) in enumerate(demos):
        py = pair_y[idx]
        draw.rounded_rectangle((28, py, 680, py + gsize + 46), radius=12, fill=SURFACE, outline=BORDER, width=2)
        draw.text((46, py + 10), f"Example {idx + 1} — Input", font=sub_f, fill=TEXT_MUTED)
        draw.text((406, py + 10), f"Example {idx + 1} — Output", font=sub_f, fill=TEXT_MUTED)
        _draw_color_grid(draw, inp, 46, py + 34, cell)
        draw_arrow(draw, (46 + gsize + 18, py + 34 + gsize / 2), (406 - 18, py + 34 + gsize / 2), color=(56, 189, 248), width=4)
        _draw_color_grid(draw, out, 406, py + 34, cell)

    tx, ty = 714, 154
    draw.rounded_rectangle((tx, ty, W - 28, ty + gsize + 160), radius=14, fill=SURFACE, outline=(56, 189, 248), width=2)
    draw.text((tx + 24, ty + 18), "TEST INPUT  →  Output Grid", font=sub_f, fill=(56, 189, 248))
    _draw_color_grid(draw, test_in, tx + 64, ty + 68, cell, show_coords=True)
    draw.text((tx + 24, ty + gsize + 94), f"Output {n}×{n} JSON array of color letters", font=load_font(13), fill=TEXT_MUTED)
    draw.text((tx + 24, ty + gsize + 116), "Row 0 = top row, Col 0 = left column", font=load_font(13), fill=TEXT_MUTED)
    return to_png_bytes(img)


def _apply_arc_rule(grid: list[list[str]], rule: str, swap: tuple[str, str], accent: str) -> list[list[str]]:
    n = len(grid)
    c1, c2 = swap

    if rule == "gravity_left_swap_halo_rot90":
        # 3-step: Gravity LEFT -> swap (c1,c2) -> paint accent halo around new c1 -> rotate 90° CW!
        g1 = [["K"] * n for _ in range(n)]
        for r in range(n):
            vals = [grid[r][c] for c in range(n) if grid[r][c] != "K"]
            for i, v in enumerate(vals):
                g1[r][i] = c2 if v == c1 else (c1 if v == c2 else v)
        g2 = [row[:] for row in g1]
        for r in range(n):
            for c in range(n):
                if g1[r][c] == c1:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < n and 0 <= nc < n and g1[nr][nc] == "K":
                            g2[nr][nc] = accent
        return [[g2[n - 1 - c][r] for c in range(n)] for r in range(n)]

    if rule == "bridge_swap_rot90":
        # 3-step: Bridge same-row/col c1 pairs with accent (stopping at c2 blockers!) -> swap c1/c2 -> rotate 90° CW
        mid = [row[:] for row in grid]
        for r in range(n):
            cs = [c for c in range(n) if grid[r][c] == c1]
            for a, b in zip(cs, cs[1:]):
                if all(grid[r][k] == "K" for k in range(a + 1, b)):
                    for k in range(a + 1, b):
                        mid[r][k] = accent
        for c in range(n):
            rs = [r for r in range(n) if grid[r][c] == c1]
            for a, b in zip(rs, rs[1:]):
                if all(grid[k][c] == "K" for k in range(a + 1, b)):
                    for k in range(a + 1, b):
                        mid[k][c] = accent
        sw = [[c2 if v == c1 else (c1 if v == c2 else v) for v in row] for row in mid]
        return [[sw[n - 1 - c][r] for c in range(n)] for r in range(n)]

    if rule == "bbox_frame_interior_flip":
        # 3-step: Bounding box of c1 cells -> paint empty perimeter with accent AND convert any c2 strictly INSIDE bbox to accent -> flip H & V (180°)!
        pts = [(r, c) for r in range(n) for c in range(n) if grid[r][c] == c1]
        mid = [row[:] for row in grid]
        if pts:
            r0, r1 = min(r for r, _ in pts), max(r for r, _ in pts)
            c0, c1_max = min(c for _, c in pts), max(c for _, c in pts)
            for r in range(r0, r1 + 1):
                for c in range(c0, c1_max + 1):
                    if r in (r0, r1) or c in (c0, c1_max):
                        if mid[r][c] == "K":
                            mid[r][c] = accent
                    elif mid[r][c] == c2:
                        mid[r][c] = accent
        return [list(reversed(row)) for row in reversed(mid)]

    # rule == "gravity_down_diag_ray_swap":
    # 3-step: Gravity DOWN -> each c2 projects accent diagonally UP-RIGHT until hitting non-K -> flip horizontally
    g1 = [["K"] * n for _ in range(n)]
    for c in range(n):
        col_vals = [grid[r][c] for r in range(n) if grid[r][c] != "K"]
        for i, val in enumerate(reversed(col_vals)):
            g1[n - 1 - i][c] = val
    out = [row[:] for row in g1]
    for r in range(n):
        for c in range(n):
            if g1[r][c] == c2:
                nr, nc = r - 1, c + 1
                while 0 <= nr < n and 0 <= nc < n and g1[nr][nc] == "K":
                    out[nr][nc] = accent
                    nr -= 1
                    nc += 1
    return [list(reversed(row)) for row in out]


def _build_arc_cases(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    specs = [
        ("gravity_left_swap_halo_rot90", 7, ("R", "B"), "Y"),
        ("bridge_swap_rot90", 7, ("G", "P"), "C"),
        ("bbox_frame_interior_flip", 7, ("R", "C"), "O"),
        ("gravity_down_diag_ray_swap", 8, ("B", "Y"), "P"),
    ]
    for idx, (rule, n, swap, accent) in enumerate(specs, start=1):
        c1, c2 = swap
        used_codes = ["K", c1, c2, accent]

        def _gen_grid() -> list[list[str]]:
            g = [["K"] * n for _ in range(n)]
            cells = [(r, c) for r in range(n) for c in range(n)]
            rng.shuffle(cells)
            if rule == "bridge_swap_rot90":
                r_sh = rng.randint(1, n - 2)
                c_a, c_b = sorted(rng.sample(range(n), 2))
                while c_b - c_a < 2:
                    c_a, c_b = sorted(rng.sample(range(n), 2))
                g[r_sh][c_a] = c1
                g[r_sh][c_b] = c1
                c_sh = rng.randint(0, n - 1)
                r_a, r_b = sorted(rng.sample(range(n), 2))
                while r_b - r_a < 2:
                    r_a, r_b = sorted(rng.sample(range(n), 2))
                g[r_a][c_sh] = c1
                g[r_b][c_sh] = c1
                rem = [(r, c) for r in range(n) for c in range(n) if g[r][c] == "K"]
                rng.shuffle(rem)
                for r, c in rem[:5]:
                    g[r][c] = c2
                return g
            for r, c in cells[: n + 1]:
                g[r][c] = c1
            for r, c in cells[n + 1 : n + 7]:
                g[r][c] = c2
            return g

        demos = []
        for _ in range(2):
            gi = _gen_grid()
            demos.append((gi, _apply_arc_rule(gi, rule, swap, accent)))
        test_in = _gen_grid()
        expected = _apply_arc_rule(test_in, rule, swap, accent)

        png = _render_arc_panel(demos, test_in, used_codes)
        cid = f"o1_visual_arc_{idx:02d}"

        def _make_grader(exp: list[list[str]], sz: int):
            def _grade(turn: ModelTurn) -> tuple[float, bool, float | None, dict[str, Any]]:
                obj = extract_json_object(turn.content)
                pred = obj.get("grid") if isinstance(obj, dict) else None
                if not isinstance(pred, list) or len(pred) != sz:
                    return 0.0, False, None, {"expected": exp, "pred": pred}
                norm = [[str(x).strip().upper()[:1] for x in row] for row in pred if isinstance(row, list)]
                if len(norm) != sz or any(len(r) != sz for r in norm):
                    return 0.0, False, None, {"expected": exp, "pred": norm}
                ok = norm == exp
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "pred": norm}

            return _grade

        tasks.append(
            BenchTask(
                case_id=cid,
                pillar=PILLAR_ID,
                subtask="visual_arc",
                system_prompt="You are a precise visual reasoning engine. Deduce the exact compositional multi-step transformation rule from the examples and output ONLY strict JSON.",
                user_prompt=(
                    f"Examine the two Input -> Output visual examples in the image, deduce the exact compositional spatial/color rule, "
                    f"and apply it to the TEST INPUT ({n}×{n} grid).\n"
                    f"Use the exact single-letter color codes shown in the legend ({', '.join(used_codes)}).\n"
                    f'Reply ONLY with JSON: {{"grid": [[...], ...]}} ({n} rows of {n} single-letter strings).'
                ),
                user_images=[("image/png", png)],
                grade_single=_make_grader(expected, n),
                oracle_single=lambda exp=expected: ModelTurn(content=json.dumps({"grid": exp})),
                max_tokens=4096,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 12×12 / 13×13 TWO-KEY Sliding-Ice Visual Mazes (3 cases)
# ---------------------------------------------------------------------------
def _slide_step_2k(
    n: int,
    walls: set[tuple[int, int]],
    r: int,
    c: int,
    dr: int,
    dc: int,
    k1: tuple[int, int],
    k2: tuple[int, int],
    mask: int,
) -> tuple[int, int, int]:
    cr, cc, nm = r, c, mask
    while True:
        nr, nc = cr + dr, cc + dc
        if not (0 <= nr < n and 0 <= nc < n) or (nr, nc) in walls:
            break
        cr, cc = nr, nc
        if (cr, cc) == k1:
            nm |= 1
        if (cr, cc) == k2:
            nm |= 2
    return cr, cc, nm


def _solve_ice_maze_2k(
    n: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    k1: tuple[int, int],
    k2: tuple[int, int],
    goal: tuple[int, int],
    max_depth: int = 18,
) -> list[str] | None:
    q: deque[tuple[int, int, int, list[str]]] = deque([(start[0], start[1], 0, [])])
    seen: set[tuple[int, int, int]] = {(start[0], start[1], 0)}
    dirs = [("U", -1, 0), ("D", 1, 0), ("L", 0, -1), ("R", 0, 1)]
    while q:
        r, c, mask, path = q.popleft()
        if mask == 3 and (r, c) == goal:
            return path
        if len(path) >= max_depth:
            continue
        for dname, dr, dc in dirs:
            nr, nc, nm = _slide_step_2k(n, walls, r, c, dr, dc, k1, k2, mask)
            if (nr, nc, nm) == (r, c, mask):
                continue
            st = (nr, nc, nm)
            if st not in seen:
                seen.add(st)
                q.append((nr, nc, nm, path + [dname]))
    return None


def _render_ice_maze_2k(
    n: int,
    walls: set[tuple[int, int]],
    start: tuple[int, int],
    k1: tuple[int, int],
    k2: tuple[int, int],
    goal: tuple[int, int],
) -> bytes:
    cell = 50 if n <= 12 else 46
    W = max(860, 100 + n * cell + 60)
    pad_l = (W - n * cell) // 2 + 12
    pad_t = 100
    H = pad_t + n * cell + 50
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.text((28, 16), f"Two-Key Sliding-Ice Maze ({n}×{n}) — Collect K1 & K2, Stop on G", font=load_font(18, bold=True), fill=TEXT_MAIN)
    draw.text(
        (28, 44),
        "Every move (U/D/L/R) glides straight until hitting a dark rock (X) or edge. Pass over BOTH K1 & K2; STOP on G.",
        font=load_font(12),
        fill=TEXT_MUTED,
    )

    cf = load_font(12, mono=True)
    bf = load_font(17, bold=True)
    for c in range(n):
        draw_centered_text(draw, (pad_l + c * cell, pad_t - 22, pad_l + (c + 1) * cell, pad_t - 4), str(c), font=cf, fill=TEXT_MUTED)
    for r in range(n):
        draw_centered_text(draw, (pad_l - 28, pad_t + r * cell, pad_l - 6, pad_t + (r + 1) * cell), str(r), font=cf, fill=TEXT_MUTED)

    for r in range(n):
        for c in range(n):
            x1, y1 = pad_l + c * cell, pad_t + r * cell
            box = (x1 + 2, y1 + 2, x1 + cell - 2, y1 + cell - 2)
            pos = (r, c)
            if pos in walls:
                draw.rounded_rectangle(box, radius=5, fill=(10, 14, 24), outline=(71, 85, 105), width=2)
                draw.line((box[0] + 8, box[1] + 8, box[2] - 8, box[3] - 8), fill=(51, 65, 85), width=2)
                draw.line((box[2] - 8, box[1] + 8, box[0] + 8, box[3] - 8), fill=(51, 65, 85), width=2)
            else:
                fill = (30, 52, 78)
                label = ""
                txt_col = TEXT_MAIN
                if pos == start:
                    fill, label = (37, 99, 235), "S"
                elif pos == k1:
                    fill, label, txt_col = (234, 179, 8), "K1", (15, 23, 42)
                elif pos == k2:
                    fill, label, txt_col = (249, 115, 22), "K2", (15, 23, 42)
                elif pos == goal:
                    fill, label, txt_col = (22, 163, 74), "G", (255, 255, 255)
                draw.rounded_rectangle(box, radius=5, fill=fill, outline=(71, 105, 145), width=1)
                if label:
                    draw_centered_text(draw, box, label, font=bf, fill=txt_col)
    return to_png_bytes(img)


def _build_maze_cases(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    configs = [(12, 12), (12, 13), (13, 14)]  # (grid_size, min_optimal_slides)
    for idx, (n, min_len) in enumerate(configs, start=1):
        while True:
            start = (rng.randint(0, 2), rng.randint(0, 2))
            goal = (rng.randint(n - 3, n - 1), rng.randint(n - 3, n - 1))
            k1 = (rng.randint(1, n // 2), rng.randint(n // 2, n - 2))
            k2 = (rng.randint(n // 2, n - 2), rng.randint(1, n // 2))
            if len({start, k1, k2, goal}) < 4:
                continue
            cands = [(r, c) for r in range(n) for c in range(n) if (r, c) not in {start, k1, k2, goal}]
            rng.shuffle(cands)
            walls = set(cands[: int(n * n * rng.uniform(0.18, 0.22))])
            sol = _solve_ice_maze_2k(n, walls, start, k1, k2, goal, max_depth=min_len + 4)
            if sol is not None and min_len <= len(sol) <= min_len + 4:
                break

        png = _render_ice_maze_2k(n, walls, start, k1, k2, goal)
        cid = f"o1_visual_maze_{idx:02d}"
        opt_len = len(sol)

        def _make_grader(
            gn: int = n,
            gw: set[tuple[int, int]] = walls,
            gs: tuple[int, int] = start,
            gk1: tuple[int, int] = k1,
            gk2: tuple[int, int] = k2,
            gg: tuple[int, int] = goal,
            olen: int = opt_len,
        ):
            dmap = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

            def _grade(turn: ModelTurn) -> tuple[float, bool, float | None, dict[str, Any]]:
                obj = extract_json_object(turn.content)
                moves = obj.get("moves") if isinstance(obj, dict) else None
                if not isinstance(moves, list) or not moves:
                    return 0.0, False, None, {"error": "missing_moves", "optimal_len": olen}
                r, c, mask = gs[0], gs[1], 0
                for mv in moves:
                    m = str(mv).strip().upper()[:1]
                    if m not in dmap:
                        return 0.0, False, None, {"error": f"bad_move_{mv}"}
                    dr, dc = dmap[m]
                    r, c, mask = _slide_step_2k(gn, gw, r, c, dr, dc, gk1, gk2, mask)
                if not (mask == 3 and (r, c) == gg):
                    return 0.0, False, None, {"error": "did_not_stop_on_goal_with_both_keys", "end": [r, c], "key_mask": mask}
                eff = min(1.0, olen / max(1, len(moves)))
                ok = len(moves) == olen
                return (1.0 if ok else round(0.5 * eff, 4)), ok, eff, {"moves": len(moves), "optimal_len": olen}

            return _grade

        tasks.append(
            BenchTask(
                case_id=cid,
                pillar=PILLAR_ID,
                subtask="visual_maze",
                system_prompt="You are a precise spatial planning engine. Inspect the two-key sliding-ice maze PNG carefully and output ONLY strict JSON.",
                user_prompt=(
                    f"Inspect this {n}×{n} two-key sliding-ice maze.\n"
                    "Mechanics:\n"
                    "- Start at blue `S`. Each move (`U`, `D`, `L`, `R`) glides straight until immediately before a dark rock (`X`) or board edge.\n"
                    "- You collect yellow `K1` and orange `K2` (in either order) whenever your slide passes over OR stops on them.\n"
                    "- To win, you MUST collect **BOTH `K1` and `K2`** and **come to a full stop** on green `G`.\n"
                    'Find a **shortest** sequence of slides. Reply ONLY with JSON: {"moves": ["R", "D", ...]}.'
                ),
                user_images=[("image/png", png)],
                grade_single=_make_grader(),
                oracle_single=lambda s=sol: ModelTurn(content=json.dumps({"moves": s})),
                max_tokens=6144,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# 8×8 and 9×9 Colored-Region Star-Battle (ZERO fixed stars — exact unique solver)
# ---------------------------------------------------------------------------
def _solve_region_stars_bt(n: int, regions: list[list[int]], limit: int = 2) -> list[list[tuple[int, int]]]:
    """Exact MRV backtracking solver for n×n 1-star-per-row/col/region with no king-adjacency."""
    reg_cells: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for r in range(n):
        for c in range(n):
            reg_cells[regions[r][c]].append((r, c))

    sols: list[list[tuple[int, int]]] = []
    used_r = 0
    used_c = 0
    placed: list[tuple[int, int]] = []
    used_reg = [False] * n

    def _bt(depth: int) -> None:
        nonlocal used_r, used_c
        if len(sols) >= limit:
            return
        if depth == n:
            sols.append(sorted(placed))
            return
        # Pick unassigned region with fewest valid cells (MRV!)
        best_rid = -1
        best_cands: list[tuple[int, int]] | None = None
        for rid in range(n):
            if used_reg[rid]:
                continue
            cands = []
            for r, c in reg_cells[rid]:
                if (used_r & (1 << r)) or (used_c & (1 << c)):
                    continue
                if any(abs(r - pr) <= 1 and abs(c - pc) <= 1 for pr, pc in placed):
                    continue
                cands.append((r, c))
            if not cands:
                return
            if best_cands is None or len(cands) < len(best_cands):
                best_cands = cands
                best_rid = rid
                if len(best_cands) == 1:
                    break
        assert best_cands is not None
        used_reg[best_rid] = True
        for r, c in best_cands:
            used_r |= 1 << r
            used_c |= 1 << c
            placed.append((r, c))
            _bt(depth + 1)
            placed.pop()
            used_r ^= 1 << r
            used_c ^= 1 << c
            if len(sols) >= limit:
                break
        used_reg[best_rid] = False

    _bt(0)
    return sols


def _is_region_connected(n: int, regions: list[list[int]], rid: int) -> bool:
    cells = [(r, c) for r in range(n) for c in range(n) if regions[r][c] == rid]
    if not cells:
        return False
    seen = {cells[0]}
    q = deque([cells[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and regions[nr][nc] == rid and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return len(seen) == len(cells)


def _sample_king_perm(rng: random.Random, n: int) -> list[int]:
    while True:
        cols = list(range(n))
        rng.shuffle(cols)
        if all(abs(cols[i] - cols[i + 1]) >= 2 for i in range(n - 1)):
            return cols


def _render_region_board(n: int, regions: list[list[int]]) -> bytes:
    cell = 64 if n <= 8 else 58
    W = max(760, 120 + n * cell + 60)
    pad_l = (W - n * cell) // 2 + 12
    pad_t = 98
    H = pad_t + n * cell + 50
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.text((28, 16), f"Colored-Region Star Puzzle ({n}×{n} · Zero Fixed Stars)", font=load_font(19, bold=True), fill=TEXT_MAIN)
    draw.text(
        (28, 46),
        f"Place 1 star per row, 1 per column, and 1 per colored region ({n} stars). No two stars may touch (including diagonally).",
        font=load_font(12),
        fill=TEXT_MUTED,
    )

    reg_fills = [
        (59, 130, 246),   # Blue
        (239, 68, 68),    # Red
        (34, 197, 94),    # Green
        (168, 85, 247),   # Purple
        (245, 158, 11),   # Amber
        (6, 182, 212),    # Cyan
        (236, 72, 153),   # Pink
        (132, 204, 22),   # Lime
        (249, 115, 22),   # Orange
    ]
    cf = load_font(13, mono=True)
    for c in range(n):
        draw_centered_text(draw, (pad_l + c * cell, pad_t - 22, pad_l + (c + 1) * cell, pad_t - 4), f"c{c}", font=cf, fill=TEXT_MUTED)
    for r in range(n):
        draw_centered_text(draw, (pad_l - 34, pad_t + r * cell, pad_l - 6, pad_t + (r + 1) * cell), f"r{r}", font=cf, fill=TEXT_MUTED)

    for r in range(n):
        for c in range(n):
            x1, y1 = pad_l + c * cell, pad_t + r * cell
            x2, y2 = x1 + cell, y1 + cell
            draw.rectangle((x1, y1, x2, y2), fill=reg_fills[regions[r][c] % len(reg_fills)], outline=(30, 41, 59), width=1)

    for r in range(n):
        for c in range(n):
            x1, y1 = pad_l + c * cell, pad_t + r * cell
            x2, y2 = x1 + cell, y1 + cell
            if r == 0 or regions[r - 1][c] != regions[r][c]:
                draw.line((x1, y1, x2, y1), fill=(15, 23, 42), width=5)
            if r == n - 1 or regions[r + 1][c] != regions[r][c]:
                draw.line((x1, y2, x2, y2), fill=(15, 23, 42), width=5)
            if c == 0 or regions[r][c - 1] != regions[r][c]:
                draw.line((x1, y1, x1, y2), fill=(15, 23, 42), width=5)
            if c == n - 1 or regions[r][c + 1] != regions[r][c]:
                draw.line((x2, y1, x2, y2), fill=(15, 23, 42), width=5)
    return to_png_bytes(img)


def _build_region_cases(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    sizes = [8, 8, 9]
    for idx, n in enumerate(sizes, start=1):
        sol_sorted: list[tuple[int, int]] = []
        regions: list[list[int]] = []
        while True:
            sol_perm = _sample_king_perm(rng, n)
            sol_pts = [(r, sol_perm[r]) for r in range(n)]
            sol_set = set(sol_pts)
            regions = [[-1] * n for _ in range(n)]
            frontiers: list[list[tuple[int, int]]] = []
            for rid, (sr, sc) in enumerate(sol_pts):
                regions[sr][sc] = rid
                frontiers.append([(sr, sc)])

            unassigned = n * n - n
            order0 = list(range(n))
            rng.shuffle(order0)
            for rid in order0:
                sr, sc = sol_pts[rid]
                nbs = [
                    (sr + dr, sc + dc)
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 0 <= sr + dr < n and 0 <= sc + dc < n and regions[sr + dr][sc + dc] == -1
                ]
                if nbs:
                    nr, nc = rng.choice(nbs)
                    regions[nr][nc] = rid
                    frontiers[rid].append((nr, nc))
                    unassigned -= 1

            weights = [1 if i < 3 else (3 if i < 6 else 9) for i in range(n)]
            rng.shuffle(weights)
            while unassigned > 0:
                rids = list(range(n))
                rid = rng.choices(rids, weights=weights, k=1)[0]
                cands = []
                for fr, fc in frontiers[rid]:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = fr + dr, fc + dc
                        if 0 <= nr < n and 0 <= nc < n and regions[nr][nc] == -1:
                            cands.append((nr, nc))
                if not cands:
                    for alt in rids:
                        for fr, fc in frontiers[alt]:
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                nr, nc = fr + dr, fc + dc
                                if 0 <= nr < n and 0 <= nc < n and regions[nr][nc] == -1:
                                    cands.append((nr, nc))
                        if cands:
                            rid = alt
                            break
                if not cands:
                    break
                nr, nc = rng.choice(cands)
                regions[nr][nc] = rid
                frontiers[rid].append((nr, nc))
                unassigned -= 1

            if unassigned != 0:
                continue

            found_unique = False
            for _step in range(100):
                all_sols = _solve_region_stars_bt(n, regions, limit=2)
                if len(all_sols) == 1:
                    sizes_r = [sum(1 for r in range(n) for c in range(n) if regions[r][c] == rid) for rid in range(n)]
                    if min(sizes_r) >= 2:
                        sol_sorted = sorted(all_sols[0])
                        found_unique = True
                    break
                if len(all_sols) == 0:
                    break
                alt_sol = all_sols[1] if set(all_sols[0]) == sol_set else all_sols[0]
                diff_cells = [pt for pt in alt_sol if pt not in sol_set]
                rng.shuffle(diff_cells)
                flipped = False
                for r, c in diff_cells:
                    old_rid = regions[r][c]
                    adj_rids = list({
                        regions[r + dr][c + dc]
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < n and 0 <= c + dc < n and regions[r + dr][c + dc] != old_rid
                    })
                    rng.shuffle(adj_rids)
                    for new_rid in adj_rids:
                        regions[r][c] = new_rid
                        old_cnt = sum(1 for rr in range(n) for cc in range(n) if regions[rr][cc] == old_rid)
                        if old_cnt >= 2 and _is_region_connected(n, regions, old_rid):
                            flipped = True
                            break
                        regions[r][c] = old_rid
                    if flipped:
                        break
                if not flipped:
                    break
            if found_unique:
                break

        png = _render_region_board(n, regions)
        cid = f"o1_visual_regions_{idx:02d}"
        exp_list = [[r, c] for r, c in sol_sorted]

        def _make_grader(exp: list[list[int]]):
            def _grade(turn: ModelTurn) -> tuple[float, bool, float | None, dict[str, Any]]:
                obj = extract_json_object(turn.content)
                pred = obj.get("stars") if isinstance(obj, dict) else None
                if not isinstance(pred, list):
                    return 0.0, False, None, {"expected": exp, "pred": pred}
                try:
                    norm = sorted([[int(p[0]), int(p[1])] for p in pred if isinstance(p, list) and len(p) == 2])
                except Exception:
                    return 0.0, False, None, {"expected": exp, "pred": pred}
                ok = norm == exp
                return (1.0 if ok else 0.0), ok, None, {"expected": exp, "pred": norm}

            return _grade

        tasks.append(
            BenchTask(
                case_id=cid,
                pillar=PILLAR_ID,
                subtask="visual_regions",
                system_prompt="You are a precise visual constraint solver. Inspect the colored-region board PNG carefully and reply with strict JSON only.",
                user_prompt=(
                    f"Inspect this {n}×{n} colored-region grid (rows r0..r{n-1}, cols c0..c{n-1}).\n"
                    f"Rules: Place exactly 1 star per row, 1 per column, and 1 per colored region ({n} stars total). "
                    "No two stars may touch orthogonally or diagonally (king's move). The puzzle has a UNIQUE solution.\n"
                    f"Find the exact [row, col] coordinates of ALL {n} stars.\n"
                    'Reply ONLY with JSON: {"stars": [[r, c], ...]} sorted by row.'
                ),
                user_images=[("image/png", png)],
                grade_single=_make_grader(exp_list),
                oracle_single=lambda e=exp_list: ModelTurn(content=json.dumps({"stars": e})),
                max_tokens=6144,
            )
        )
    return tasks


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed * 1009 + 11)
    return _build_arc_cases(rng) + _build_maze_cases(rng) + _build_region_cases(rng)
