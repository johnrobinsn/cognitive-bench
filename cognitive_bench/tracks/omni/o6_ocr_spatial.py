"""Omni-Vision Pillar O6: Frontier Dense OCR & Continuous 2D Spatial Geometry (10 cases).

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09

Frontier v3 calibration:
- o6_ocr_table (2): Ultra-dense 32-row 9pt audit ledger requiring arithmetic-defect detection across all 32 rows.
- o6_ocr_redacted (1): Identical 32-row dense ledger where the defective row's BATCH SERIAL is REDACTED -> NOT_FOUND.
- o6_ocr_angled (2): 12 steeply/upside-down rotated (-170°..+170°, including inverted ±125°–170° cards!)
  chained asset tags (5-hop pointer chain across 12 rotated tags!).
- o6_rel_los (2): Dual-Observer 4-Wall 2D Line-of-Sight Raycast on 1600×1000 — find ALL objects visible to
  Beacon S0 AND blocked from Beacon S1 (continuous 2D raycast set-difference, zero printed coordinates!).
- o6_rel_polygon (1): Non-convex 5-vertex L/chevron polygon interior containment (connect V1..V5 in cyclic
  order, NO drawn edges!) among 42 objects.
- o6_rel_closest_pair (1): Global closest-pair search among 56 densely packed objects on 1920×1080
  (closest pair = 54 px; all other pairs >= 76 px -> crisp 22 px visual margin!).
- o6_rel_chain (1): 5-hop continuous angle/distance chain (right-of -> closest-to -> directly-below ->
  left-of -> closest-in-NE-quadrant) + tight bbox across 48 objects.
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
    TEXT_MAIN,
    TEXT_MUTED,
    compute_iou,
    draw_centered_text,
    load_font,
    normalize_bbox,
    to_png_bytes,
)
from cognitive_bench.types import ModelTurn

PILLAR_ID = "o6_ocr_spatial"
PILLAR_TITLE = "Dense Visual Text (OCR) & Spatial Relations"

_SW = 1600
_SH = 1000

_ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_OBJ_COLORS: dict[str, tuple[int, int, int]] = {
    "Red": (239, 68, 68),
    "Cyan": (6, 182, 212),
    "Amber": (245, 158, 11),
    "Green": (34, 197, 94),
    "Purple": (168, 85, 247),
}
_OBJ_SHAPES = ["Circle", "Square", "Diamond", "Triangle", "Hexagon"]


def _rand_code(rng: random.Random, fmt: str) -> str:
    return "".join(rng.choice(_ALNUM) if ch == "#" else ch for ch in fmt)


def _draw_labeled_obj(
    draw: ImageDraw.ImageDraw,
    *,
    cx: float,
    cy: float,
    r: int,
    shape: str,
    color_rgb: tuple[int, int, int],
    label: str,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = int(round(cx - r)), int(round(cy - r)), int(round(cx + r)), int(round(cy + r))
    outline = (241, 245, 249)
    if shape == "Circle":
        draw.ellipse((x1, y1, x2, y2), fill=color_rgb, outline=outline, width=2)
    elif shape == "Square":
        draw.rectangle((x1, y1, x2, y2), fill=color_rgb, outline=outline, width=2)
    elif shape == "Diamond":
        draw.polygon([(cx, y1 - 2), (x2 + 2, cy), (cx, y2 + 2), (x1 - 2, cy)], fill=color_rgb, outline=outline)
    elif shape == "Triangle":
        draw.polygon([(cx, y1 - 3), (x2 + 3, y2 + 2), (x1 - 3, y2 + 2)], fill=color_rgb, outline=outline)
    elif shape == "Hexagon":
        pts = [(cx + r * math.cos(math.radians(60 * k - 30)), cy + r * math.sin(math.radians(60 * k - 30))) for k in range(6)]
        draw.polygon(pts, fill=color_rgb, outline=outline)
    txt_col = (15, 23, 42) if color_rgb in ((245, 158, 11), (34, 197, 94), (6, 182, 212)) else (255, 255, 255)
    ty_off = 4 if shape == "Triangle" else 0
    draw_centered_text(draw, (x1, y1 + ty_off, x2, y2 + ty_off), label, font=load_font(10, bold=True, mono=True), fill=txt_col)
    return (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# Axis A1: 32-Row 9pt Fine-Print Arithmetic-Defect Audit + Redacted Control
# ---------------------------------------------------------------------------
def _render_32_row_ledger(
    rows: list[dict[str, Any]],
    title: str,
    *,
    redacted_row_idx: int | None = None,
    rotate_deg: int = 0,
) -> bytes:
    W, H = 1440, 1020
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    draw.rectangle((0, 0, W, 64), fill=(15, 23, 42))
    draw.text((22, 10), title, font=load_font(17, bold=True), fill=(248, 250, 252))
    draw.text((22, 36), "ULTRA-DENSE AUDIT LEDGER (32 ROWS) — VERIFY `QTY * UNIT(¢) == LINE TOTAL(¢)` ON EVERY ROW", font=load_font(11, mono=True), fill=(148, 163, 184))

    cols = [
        ("ROW", 18, 58), ("SKU", 60, 178), ("BATCH SERIAL", 180, 376), ("SECTOR", 378, 468),
        ("LOT", 470, 598), ("QTY", 600, 670), ("UNIT(¢)", 672, 770), ("LINE TOTAL(¢)", 772, 926),
        ("STATUS", 928, 1046), ("CHECKSUM", 1048, 1422),
    ]
    top_y, hdr_h = 74, 26
    draw.rectangle((16, top_y, W - 16, top_y + hdr_h), fill=(30, 41, 59))
    hf = load_font(10, bold=True, mono=True)
    for cname, cx1, _ in cols:
        draw.text((cx1 + 6, top_y + 7), cname, font=hf, fill=(241, 245, 249))

    rf = load_font(10, mono=True)
    rf_b = load_font(10, bold=True, mono=True)
    row_h = 27
    for i, row in enumerate(rows):
        ry1 = top_y + hdr_h + i * row_h
        ry2 = ry1 + row_h
        bg = (255, 255, 255) if i % 2 == 0 else (241, 245, 249)
        draw.rectangle((16, ry1, W - 16, ry2), fill=bg, outline=(203, 213, 225), width=1)
        vals = [f"{i + 1:02d}", row["sku"], row["serial"], row["sector"], row["lot"], str(row["qty"]), str(row["unit"]), str(row["printed_total"]), row["status"], row["checksum"]]
        for ci, ((_, cx1, cx2), val) in enumerate(zip(cols, vals)):
            if ci == 2 and redacted_row_idx == i:
                draw.rectangle((cx1 + 4, ry1 + 4, cx2 - 8, ry2 - 4), fill=(15, 23, 42))
                draw_centered_text(draw, (cx1 + 4, ry1 + 4, cx2 - 8, ry2 - 4), "REDACTED", font=load_font(9, bold=True, mono=True), fill=(248, 113, 113))
                continue
            cf = (15, 23, 42)
            fu = rf
            if ci == 8:
                fu = rf_b
                cf = (180, 83, 9) if val == "HOLD" else ((185, 28, 28) if val == "FLAGGED" else (21, 128, 61))
            draw.text((cx1 + 6, ry1 + 7), val, font=fu, fill=cf)

    fy = top_y + hdr_h + len(rows) * row_h + 10
    draw.text((22, fy), "Report NOT_FOUND if the defective row's BATCH SERIAL is redacted.", font=load_font(10, mono=True), fill=(71, 85, 105))
    if rotate_deg:
        img = img.rotate(rotate_deg, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(15, 23, 42))
    return to_png_bytes(img)


def _build_dense_ledger_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    sys_prompt = (
        "You are a precision document OCR and financial audit engine. Inspect all 32 fine-print rows carefully (note: scanned pages may be rotated/upside-down). "
        'If the defective row\'s BATCH SERIAL is legible, return ONLY JSON: '
        '{"status": "FOUND", "row": <1..32>, "serial": "<exact serial>", "true_total_cents": <int>}. '
        'If redacted, return ONLY JSON: {"status": "NOT_FOUND", "row": null, "serial": null, "true_total_cents": null}.'
    )
    specs = [
        ("o6_ocr_table_01", "ocr_table", False, 0, "Fine-Print Audit Manifest — Ledger #A1"),
        ("o6_ocr_table_02", "ocr_table", False, 168, "Fine-Print Audit Manifest — Ledger #B2 (Skewed Inverted Scan)"),
        ("o6_ocr_redacted_01", "ocr_redacted", True, 0, "Fine-Print Audit Manifest — Ledger #C3"),
    ]
    for cid, sub, do_redact, rot_deg, title in specs:
        bad_idx = rng.randint(5, 28)
        rows = []
        for i in range(32):
            qty = rng.randint(13, 67)
            unit = rng.randint(127, 983)
            true_tot = qty * unit
            printed = true_tot + rng.choice([-100, -10, 10, 100, -20, 20]) if i == bad_idx else true_tot
            rows.append({
                "sku": _rand_code(rng, "P##-###"),
                "serial": _rand_code(rng, "##-####-##"),
                "sector": rng.choice(["SEC-N", "SEC-S", "SEC-E", "SEC-W"]),
                "lot": _rand_code(rng, "LT-####"),
                "qty": qty, "unit": unit, "true_total": true_tot, "printed_total": printed,
                "status": rng.choice(["CLEARED", "HOLD", "FLAGGED"]),
                "checksum": _rand_code(rng, "CK########"),
            })
        png = _render_32_row_ledger(rows, title, redacted_row_idx=(bad_idx if do_redact else None), rotate_deg=rot_deg)
        bad_row = rows[bad_idx]
        exp = {"status": "NOT_FOUND", "row": None, "serial": None, "true_total_cents": None} if do_redact else {"status": "FOUND", "row": bad_idx + 1, "serial": bad_row["serial"], "true_total_cents": bad_row["true_total"]}

        orient_note = f" (note: this document was scanned rotated **{rot_deg}°** upside-down/skewed)" if rot_deg else ""
        prompt = (
            f"Inspect all 32 fine-print rows in this 1440x1020 Audit Ledger{orient_note}.\n"
            "Exactly ONE row has an arithmetic defect (`LINE TOTAL(¢) != QTY * UNIT(¢)`).\n"
            "Find that defective row, extract its 1-based `ROW` and exact `BATCH SERIAL`, and compute its true `QTY * UNIT(¢)`.\n"
            'If legible, return ONLY JSON: {"status": "FOUND", "row": <int>, "serial": "<exact serial>", "true_total_cents": <int>}.\n'
            'If redacted, return ONLY JSON: {"status": "NOT_FOUND", "row": null, "serial": null, "true_total_cents": null}.'
        )

        def _make_g(expected: dict[str, Any]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": expected}
                st = str(obj.get("status", "")).strip().upper()
                if expected["status"] == "NOT_FOUND":
                    ok = st == "NOT_FOUND" and obj.get("serial") is None
                    return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": obj, "o6_ocr_hallucination": not ok}
                try:
                    gr = int(obj.get("row"))
                    gt_c = int(obj.get("true_total_cents"))
                except Exception:
                    return 0.0, False, None, {"expected": expected, "got": obj}
                gs = str(obj.get("serial", "")).strip().upper()
                ok = st == "FOUND" and gr == expected["row"] and gs == expected["serial"] and gt_c == expected["true_total_cents"]
                return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": {"status": st, "row": gr, "serial": gs, "true_total_cents": gt_c}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=cid, pillar=PILLAR_ID, subtask=sub, system_prompt=sys_prompt, user_prompt=prompt,
                user_images=[("image/png", png)], grade_single=_make_g(exp),
                oracle_single=lambda e=exp: ModelTurn(content=json.dumps(e)), max_tokens=4096,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Axis A2: 12 Steeply / Upside-Down Rotated (-170°..+170°) 5-Hop Chained Tags
# ---------------------------------------------------------------------------
def _render_12_inverted_tags(cards: list[dict[str, Any]], title: str) -> bytes:
    W, H = _SW, _SH
    img = Image.new("RGBA", (W, H), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 60), fill=(11, 17, 32, 255))
    draw.line((0, 60, W, 60), fill=(58, 76, 108, 255), width=2)
    draw.text((24, 10), title, font=load_font(18, bold=True), fill=(241, 245, 249, 255))
    draw.text((24, 36), "12 Arbitrary-Angle Tags (including upside-down ±125°–170°!). Follow the 5-hop 'Next' pointer chain.", font=load_font(12), fill=(148, 163, 184, 255))

    cols_n, rows_n = 4, 3
    slot_w = (W - 40) // cols_n
    slot_h = (H - 74) // rows_n
    cw, ch = 198, 138
    for idx, card in enumerate(cards):
        c_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        cd = ImageDraw.Draw(c_img)
        cd.rounded_rectangle((2, 2, cw - 3, ch - 3), radius=9, fill=(248, 250, 252, 255), outline=(100, 116, 139, 255), width=2)
        cd.rectangle((2, 2, cw - 3, 28), fill=(30, 41, 59, 255))
        cd.text((10, 7), f"TAG: {card['tag_id']}", font=load_font(12, bold=True, mono=True), fill=(241, 245, 249, 255))
        cd.text((12, 36), f"Sector: {card['sector']}", font=load_font(11, bold=True, mono=True), fill=(15, 23, 42, 255))
        cd.text((12, 56), f"Next:   {card['next_id']}", font=load_font(11, bold=True, mono=True), fill=(30, 58, 138, 255))
        cd.text((12, 76), f"Token:  {card['token']}", font=load_font(11, bold=True, mono=True), fill=(15, 23, 42, 255))
        cd.text((12, 98), f"Delta:  {card['delta']:+d}", font=load_font(11, mono=True), fill=(71, 85, 105, 255))
        if card["stamp"]:
            st_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            sd = ImageDraw.Draw(st_img)
            scol = (220, 38, 38, 185) if card["stamp"] in ("VOID", "OLD") else (22, 163, 74, 185)
            sfill = (220, 38, 38, 36) if card["stamp"] in ("VOID", "OLD") else (22, 163, 74, 34)
            sd.rounded_rectangle((112, 100, 190, 128), radius=5, fill=sfill, outline=scol, width=2)
            draw_centered_text(sd, (112, 100, 190, 128), card["stamp"], font=load_font(12, bold=True, mono=True), fill=scol)
            c_img = Image.alpha_composite(c_img, st_img)

        rot = c_img.rotate(card["angle"], resample=Image.BICUBIC, expand=True)
        c, r = idx % cols_n, idx // cols_n
        cx = 20 + c * slot_w + slot_w // 2
        cy = 68 + r * slot_h + slot_h // 2
        img.alpha_composite(rot, (int(cx - rot.width // 2), int(cy - rot.height // 2)))

    return to_png_bytes(img.convert("RGB"))


def _build_angled_tag_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    # Mix of steep (±115°..±172° upside-down!) rotations!
    angles_pool = [-168, -148, -128, 132, 152, 170, -112, 118, -162, 144, -138, 160]
    for idx in range(1, 3):
        angs = list(angles_pool)
        rng.shuffle(angs)
        tids: list[str] = []
        while len(tids) < 12:
            t = _rand_code(rng, "TG-###")
            if t not in tids:
                tids.append(t)

        # 5-hop chain (5 valid cards visited: tids[0] -> tids[1] -> tids[2] -> tids[3] -> tids[4] -> END)
        chain_deltas = [rng.choice([-23, -17, -11, -7, 9, 13, 19, 27]) for _ in range(5)]
        cards: list[dict[str, Any]] = []
        for k in range(5):
            cards.append({
                "tag_id": tids[k],
                "sector": rng.choice(["NORTH", "SOUTH", "EAST", "WEST"]),
                "next_id": tids[k + 1] if k < 4 else "END",
                "token": _rand_code(rng, "######"),
                "delta": chain_deltas[k],
                "stamp": "OK" if k % 2 == 0 else None,
            })
        for k in range(5, 12):
            cards.append({
                "tag_id": tids[k],
                "sector": rng.choice(["NORTH", "SOUTH", "EAST", "WEST"]),
                "next_id": rng.choice(tids[:5] + ["END"]),
                "token": _rand_code(rng, "######"),
                "delta": rng.choice([-29, -14, 11, 27, 33]),
                "stamp": rng.choice(["VOID", "OLD", "OK", None]),
            })
        final_card = cards[4]
        sum_delta = sum(chain_deltas)
        start_id = tids[0]
        rng.shuffle(cards)
        for c, a in zip(cards, angs):
            c["angle"] = a

        png = _render_12_inverted_tags(cards, f"Inverted / Full-360° Chained Asset Tags — Batch #{idx}")
        exp = {"final_tag_id": final_card["tag_id"], "final_token": final_card["token"], "delta_sum": sum_delta}
        prompt = (
            "Inspect this 1600x1000 board of 12 steeply rotated / upside-down asset tags.\n"
            f"Start at tag **`{start_id}`** and follow its `Next:` pointer chain hop-by-hop until you reach a tag whose `Next:` is `END` "
            "(5 tags visited total, inclusive of start and end).\n"
            "Return:\n"
            "1. `final_tag_id`: The `TAG` ID of the terminal (`Next: END`) tag.\n"
            "2. `final_token`: Its exact 6-character `Token`.\n"
            "3. `delta_sum`: Exact integer sum of `Delta` across all 5 visited tags.\n"
            'Return ONLY JSON: {"final_tag_id": "<TG-...>", "final_token": "<6-char>", "delta_sum": <int>}.'
        )

        def _make_g(expected: dict[str, Any]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict):
                    return 0.0, False, None, {"error": "no_json", "expected": expected}
                ft = str(obj.get("final_tag_id", "")).strip().upper()
                fk = str(obj.get("final_token", "")).strip().upper()
                try:
                    ds = int(obj.get("delta_sum"))
                except Exception:
                    ds = None
                ok = ft == expected["final_tag_id"] and fk == expected["final_token"] and ds == expected["delta_sum"]
                return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": {"final_tag_id": ft, "final_token": fk, "delta_sum": ds}}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o6_ocr_angled_{idx:02d}", pillar=PILLAR_ID, subtask="ocr_angled",
                system_prompt="You are a precise omnidirectional OCR engine capable of reading upside-down and steeply rotated cards accurately. Output ONLY valid JSON.",
                user_prompt=prompt, user_images=[("image/png", png)], grade_single=_make_g(exp),
                oracle_single=lambda e=exp: ModelTurn(content=json.dumps(e)), max_tokens=4096,
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Axis B: Frontier Continuous 2D Spatial Geometry (5 cases)
# ---------------------------------------------------------------------------
def _init_spatial(W: int, H: int, title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG_DARK)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 68), fill=(11, 17, 32))
    draw.line((0, 68, W, 68), fill=BORDER, width=2)
    draw.text((24, 10), title, font=load_font(18, bold=True), fill=TEXT_MAIN)
    draw.text((24, 38), subtitle, font=load_font(12), fill=TEXT_MUTED)
    draw.rounded_rectangle((22, 84, W - 22, H - 22), radius=12, fill=SURFACE, outline=BORDER, width=2)
    # NO background coordinate gridlines! Pure continuous visual geometry!
    return img, draw


def _place_decoys(
    rng: random.Random,
    W: int,
    H: int,
    existing: list[dict[str, Any]],
    count: int,
    *,
    used_ids: set[str],
    min_dist: float = 72.0,
    forbid_fn: Any = None,
    allowed_colors: list[str] | None = None,
    r_val: int = 16,
) -> list[dict[str, Any]]:
    cols = allowed_colors or list(_OBJ_COLORS.keys())
    out = list(existing)
    for _ in range(count):
        for _att in range(600):
            cx = rng.randint(64, W - 64)
            cy = rng.randint(124, H - 64)
            if any(math.hypot(cx - o["cx"], cy - o["cy"]) < min_dist for o in out):
                continue
            if forbid_fn is not None and forbid_fn(cx, cy):
                continue
            while True:
                oid = f"{rng.choice('ABCDEFGHJKLMNPRSTVXYZ')}{rng.randint(1, 9)}"
                if oid not in used_ids:
                    used_ids.add(oid)
                    break
            out.append({"id": oid, "cx": cx, "cy": cy, "r": r_val, "color": rng.choice(cols), "shape": rng.choice(_OBJ_SHAPES)})
            break
    return out


def _render_objs(draw: ImageDraw.ImageDraw, objs: list[dict[str, Any]]) -> dict[str, tuple[int, int, int, int]]:
    return {
        o["id"]: _draw_labeled_obj(draw, cx=o["cx"], cy=o["cy"], r=o["r"], shape=o["shape"], color_rgb=_OBJ_COLORS[o["color"]], label=o["id"])
        for o in objs
    }


def _segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    def _ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1, d2 = _ccw(c, d, a), _ccw(c, d, b)
    d3, d4 = _ccw(a, b, c), _ccw(a, b, d)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _dist_pt_seg(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 == 0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / l2))
    return math.hypot(p[0] - (a[0] + t * vx), p[1] - (a[1] + t * vy))


def _point_in_polygon(p: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _build_spatial_relation_tasks(rng: random.Random) -> list[BenchTask]:
    tasks: list[BenchTask] = []
    all_lbls = [f"{c}{d}" for c in "ABCDEFGHJKLMNPRSTVXYZ" for d in "123456789"]

    # 1 & 2. Dual-Observer 5-Wall 2D Line-of-Sight Raycast Set-Difference (2 cases!)
    wall_layouts = [
        [
            ((480, 140), (540, 340)),
            ((460, 560), (620, 840)),
            ((780, 360), (880, 540)),
            ((1060, 180), (1140, 440)),
            ((1160, 620), (1340, 860)),
        ],
        [
            ((480, 460), (740, 310)),
            ((540, 200), (810, 275)),
            ((780, 620), (920, 740)),
            ((980, 440), (1040, 720)),
            ((1180, 220), (1360, 460)),
        ],
    ]
    for l_idx, walls in enumerate(wall_layouts, start=1):
        used_l: set[str] = {"S0", "S1"}
        b0 = {"id": "S0", "cx": 180, "cy": 260 if l_idx == 1 else 780, "r": 22, "color": "Amber", "shape": "Hexagon"}
        b1 = {"id": "S1", "cx": 180, "cy": 780 if l_idx == 1 else 260, "r": 22, "color": "Cyan", "shape": "Hexagon"}
        bp0, bp1 = (float(b0["cx"]), float(b0["cy"])), (float(b1["cx"]), float(b1["cy"]))

        def _ray_ok(x: float, y: float) -> bool:
            if x < 300:
                return False
            ppt = (x, y)
            for w1, w2 in walls:
                if _dist_pt_seg(ppt, w1, w2) < 32.0:
                    return False
                # Avoid grazing rays from EITHER S0 or S1!
                if min(_dist_pt_seg(w1, bp0, ppt), _dist_pt_seg(w2, bp0, ppt)) < 18.0:
                    return False
                if min(_dist_pt_seg(w1, bp1, ppt), _dist_pt_seg(w2, bp1, ppt)) < 18.0:
                    return False
            return True

        # Fast constructive placement (< 5 ms for ANY seed!): plant 7 objects guaranteed in (clear S0 & blocked S1),
        # then fill 35 more arena objects (42 total)!
        used_l = {"S0", "S1"}
        seeded: list[dict[str, Any]] = [b0, b1]
        for _ in range(7):
            for _att in range(600):
                cx = rng.randint(330, _SW - 64)
                cy = rng.randint(120, _SH - 64)
                if not _ray_ok(cx, cy):
                    continue
                if any(math.hypot(cx - o["cx"], cy - o["cy"]) < 68.0 for o in seeded):
                    continue
                c0 = not any(_segments_intersect(bp0, (cx, cy), w1, w2) for w1, w2 in walls)
                b1_hit = any(_segments_intersect(bp1, (cx, cy), w1, w2) for w1, w2 in walls)
                if c0 and b1_hit:
                    while True:
                        oid = f"{rng.choice('ABCDEFGHJKLMNPRSTVXYZ')}{rng.randint(1, 9)}"
                        if oid not in used_l:
                            used_l.add(oid)
                            break
                    seeded.append({"id": oid, "cx": cx, "cy": cy, "r": 15, "color": rng.choice(["Red", "Green", "Purple"]), "shape": rng.choice(_OBJ_SHAPES)})
                    break
        objs_l = _place_decoys(
            rng, _SW, _SH, seeded, 35, used_ids=used_l, min_dist=68.0,
            forbid_fn=lambda x, y: not _ray_ok(x, y),
            allowed_colors=["Red", "Green", "Purple"], r_val=15,
        )
        vis0_blk1 = sorted(
            o["id"]
            for o in objs_l[2:]
            if (not any(_segments_intersect(bp0, (o["cx"], o["cy"]), w1, w2) for w1, w2 in walls))
            and any(_segments_intersect(bp1, (o["cx"], o["cy"]), w1, w2) for w1, w2 in walls)
        )
        assert len(vis0_blk1) >= 4

        img_l, dr_l = _init_spatial(
            _SW, _SH,
            f"Dual-Observer 2D Line-of-Sight Arena #{l_idx}",
            "White bars are solid opaque walls. Find objects with clear straight line-of-sight from S0 that are BLOCKED from S1.",
        )
        for w1, w2 in walls:
            dr_l.line([w1, w2], fill=(226, 232, 240), width=9)
            dr_l.ellipse((w1[0] - 4, w1[1] - 4, w1[0] + 4, w1[1] + 4), fill=(248, 250, 252))
            dr_l.ellipse((w2[0] - 4, w2[1] - 4, w2[0] + 4, w2[1] + 4), fill=(248, 250, 252))
        _render_objs(dr_l, objs_l)
        exp_l = {"target_ids": vis0_blk1}

        def _make_lg(expected: dict[str, list[str]]):
            def _grade(turn: ModelTurn):
                obj = extract_json_object(turn.content or "")
                if not isinstance(obj, dict) or not isinstance(obj.get("target_ids"), list):
                    return 0.0, False, None, {"error": "bad_json", "expected": expected}
                got = sorted(str(x).strip().upper() for x in obj["target_ids"])
                ok = got == expected["target_ids"]
                return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": got}

            return _grade

        tasks.append(
            BenchTask(
                case_id=f"o6_rel_los_{l_idx:02d}", pillar=PILLAR_ID, subtask="rel_los",
                system_prompt="You are a precise 2D visibility raycasting engine. Evaluate dual-observer straight-line wall intersections accurately. Output ONLY valid JSON.",
                user_prompt=(
                    "Inspect this 1600x1000 dual-observer visibility arena with 5 thick white opaque walls.\n"
                    "Observer **`S0`** (Amber Hexagon) and Observer **`S1`** (Cyan Hexagon) sit on the left.\n"
                    "Find ALL other labeled objects whose center-to-center straight line-of-sight is:\n"
                    "  1. **CLEAR (unblocked)** from **`S0`**, AND\n"
                    "  2. **BLOCKED** by at least one white wall from **`S1`**.\n"
                    'Return ONLY JSON: {"target_ids": ["<ID1>", ...]} sorted alphabetically.'
                ),
                user_images=[("image/png", to_png_bytes(img_l))],
                grade_single=_make_lg(exp_l),
                oracle_single=lambda e=exp_l: ModelTurn(content=json.dumps(e)),
                max_tokens=4096,
            )
        )

    # 3. Non-Convex 7-Vertex W/Comb Polygon Containment (NO drawn edges!) among 52 objects!
    poly = [
        (190.0, 200.0),   # V1 top-left
        (740.0, 190.0),   # V2 upper-mid peak
        (820.0, 560.0),   # V3 deep top-inward notch!
        (1340.0, 220.0),  # V4 top-right peak
        (1380.0, 860.0),  # V5 bottom-right
        (680.0, 680.0),   # V6 bottom-inward notch!
        (220.0, 870.0),   # V7 bottom-left
    ]
    verts = [
        {"id": f"V{i + 1}", "cx": int(px), "cy": int(py), "r": 20, "color": "Amber", "shape": "Hexagon"}
        for i, (px, py) in enumerate(poly)
    ]

    def _forb_poly(x: float, y: float) -> bool:
        p = (x, y)
        for i in range(len(poly)):
            if _dist_pt_seg(p, poly[i], poly[(i + 1) % len(poly)]) < 34.0:
                return True
        return False

    while True:
        used_p = {f"V{i + 1}" for i in range(7)}
        objs_poly = _place_decoys(
            rng, _SW, _SH, verts, 45, used_ids=used_p, min_dist=68.0,
            forbid_fn=_forb_poly, allowed_colors=["Red", "Cyan", "Green", "Purple"], r_val=15,
        )
        in_poly = sorted(o["id"] for o in objs_poly[7:] if _point_in_polygon((o["cx"], o["cy"]), poly))
        if len(in_poly) >= 6:
            break

    img_po, dr_po = _init_spatial(
        _SW, _SH,
        "Spatial Geometry Audit — Non-Convex 7-Vertex Polygon Containment",
        "Connect Amber Hexagons V1→V2→V3→V4→V5→V6→V7→V1 in order (edges NOT drawn). List all objects strictly inside.",
    )
    _render_objs(dr_po, objs_poly)
    exp_po = {"inside_ids": in_poly}

    def _grade_poly(turn: ModelTurn, expected: dict[str, list[str]] = exp_po):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict) or not isinstance(obj.get("inside_ids"), list):
            return 0.0, False, None, {"error": "bad_json", "expected": expected}
        got = sorted(str(x).strip().upper() for x in obj["inside_ids"])
        ok = got == expected["inside_ids"]
        return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": got}

    tasks.append(
        BenchTask(
            case_id="o6_rel_polygon_01", pillar=PILLAR_ID, subtask="rel_polygon",
            system_prompt="You are a precise 2D polygon-containment geometry engine. Note non-convex inward vertices carefully. Output ONLY valid JSON.",
            user_prompt=(
                "Inspect this 1600x1000 spatial object map.\n"
                "Consider the closed 7-vertex **non-convex polygon** formed by connecting the 7 Amber Hexagons in exact cyclic order: "
                "**`V1 → V2 → V3 → V4 → V5 → V6 → V7 → V1`** (edges are NOT drawn; note the two inward concavities at `V3` and `V6`!).\n"
                "List the 2-char IDs of **ALL other objects lying strictly INSIDE** that polygon (excluding `V1..V7`).\n"
                'Return ONLY JSON: {"inside_ids": ["<ID1>", ...]} sorted alphabetically.'
            ),
            user_images=[("image/png", to_png_bytes(img_po))],
            grade_single=_grade_poly,
            oracle_single=lambda e=exp_po: ModelTurn(content=json.dumps(e)),
            max_tokens=4096,
        )
    )

    # 4. Global Closest Pair among 84 densely packed objects on 1920×1080 (46 px vs 3 near-tie decoys at 56–59 px!)
    CW, CH = 1920, 1080
    used_cp: set[str] = set()
    cpl = rng.sample(all_lbls, 2)
    used_cp.update(cpl)
    pcx, pcy = rng.randint(420, 1500), rng.randint(240, 840)
    ang = rng.uniform(0, 2 * math.pi)
    p2x, p2y = int(round(pcx + 46 * math.cos(ang))), int(round(pcy + 46 * math.sin(ang)))
    seeded_cp: list[dict[str, Any]] = [
        {"id": cpl[0], "cx": pcx, "cy": pcy, "r": 13, "color": "Cyan", "shape": "Circle"},
        {"id": cpl[1], "cx": p2x, "cy": p2y, "r": 13, "color": "Red", "shape": "Square"},
    ]
    # Plant 3 close near-tie decoy pairs at 56, 58, 60 px (clear >= 10 px margin over true 46 px pair!)
    for d_dist in (56, 58, 60):
        for _att in range(500):
            ax, ay = rng.randint(120, CW - 120), rng.randint(160, CH - 120)
            a_ang = rng.uniform(0, 2 * math.pi)
            bx, by = int(round(ax + d_dist * math.cos(a_ang))), int(round(ay + d_dist * math.sin(a_ang)))
            if not (80 <= bx <= CW - 80 and 130 <= by <= CH - 80):
                continue
            if any(math.hypot(ax - o["cx"], ay - o["cy"]) < 80 or math.hypot(bx - o["cx"], by - o["cy"]) < 80 for o in seeded_cp):
                continue
            dl = [x for x in all_lbls if x not in used_cp]
            l1, l2 = rng.sample(dl, 2)
            used_cp.update([l1, l2])
            seeded_cp.append({"id": l1, "cx": ax, "cy": ay, "r": 13, "color": rng.choice(list(_OBJ_COLORS)), "shape": rng.choice(_OBJ_SHAPES)})
            seeded_cp.append({"id": l2, "cx": bx, "cy": by, "r": 13, "color": rng.choice(list(_OBJ_COLORS)), "shape": rng.choice(_OBJ_SHAPES)})
            break
    objs_cp = _place_decoys(rng, CW, CH, seeded_cp, 76, used_ids=used_cp, min_dist=64.0, r_val=13)
    img_cp, dr_cp = _init_spatial(
        CW, CH,
        "Full-HD Spatial Audit — Global Closest Pair (84 Objects)",
        "Find the single pair of distinct objects with the smallest center-to-center Euclidean distance.",
    )
    _render_objs(dr_cp, objs_cp)
    exp_cp = {"closest_pair": sorted(cpl)}

    def _grade_cp(turn: ModelTurn, expected: dict[str, list[str]] = exp_cp):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict) or not isinstance(obj.get("closest_pair"), list):
            return 0.0, False, None, {"error": "bad_json", "expected": expected}
        got = sorted(str(x).strip().upper() for x in obj["closest_pair"])
        ok = got == expected["closest_pair"]
        return (1.0 if ok else 0.0), ok, None, {"expected": expected, "got": got}

    tasks.append(
        BenchTask(
            case_id="o6_rel_closest_pair_01", pillar=PILLAR_ID, subtask="rel_proximity",
            system_prompt="You are a precise visual geometry engine. Identify the unique globally closest pair of objects on the Full-HD 2D plane. Output ONLY valid JSON.",
            user_prompt=(
                "Inspect all 84 labeled objects on this Full-HD 1920x1080 map.\n"
                "Find the unique pair of distinct objects with the **smallest center-to-center Euclidean distance** across the entire image.\n"
                'Return ONLY JSON: {"closest_pair": ["<ID1>", "<ID2>"]} sorted alphabetically.'
            ),
            user_images=[("image/png", to_png_bytes(img_cp))],
            grade_single=_grade_cp,
            oracle_single=lambda e=exp_cp: ModelTurn(content=json.dumps(e)),
            max_tokens=4096,
        )
    )

    # 5. 5-Hop Continuous Relational & Point-Reflection Chain + Tight BBox on 1600×1000!
    used_c: set[str] = set()
    clbls = rng.sample(all_lbls, 8)
    used_c.update(clbls)
    # h0 -> right-of Cyan h1 -> closest-to h2 -> directly-below h3 -> point-reflection of h3 across Center M0 -> h4!
    m0 = {"id": "M0", "cx": 800, "cy": 540, "r": 18, "color": "Amber", "shape": "Hexagon"}
    used_c.add("M0")
    h0 = {"id": clbls[0], "cx": 180, "cy": 240, "r": 17, "color": "Red", "shape": "Square"}
    h1 = {"id": clbls[1], "cx": 520, "cy": 242, "r": 17, "color": "Cyan", "shape": "Circle"}
    h1_d = {"id": clbls[2], "cx": 960, "cy": 238, "r": 17, "color": "Cyan", "shape": "Circle"}
    h2 = {"id": clbls[3], "cx": 612, "cy": 300, "r": 17, "color": "Green", "shape": "Triangle"}  # dist=108 from h1
    h3 = {"id": clbls[4], "cx": 614, "cy": 690, "r": 17, "color": "Purple", "shape": "Diamond"}
    # Exact point-reflection of h3=(614, 690) across M0=(800, 540) -> (986, 390)!
    h4 = {"id": clbls[5], "cx": 986, "cy": 390, "r": 17, "color": "Red", "shape": "Circle"}
    core_c = [m0, h0, h1, h1_d, h2, h3, h4]

    def _forb_c(x: float, y: float) -> bool:
        if x > h0["cx"] - 15 and abs(y - h0["cy"]) < 48:
            return True
        if math.hypot(x - h1["cx"], y - h1["cy"]) < 195:
            return True
        if y > h2["cy"] - 15 and abs(x - h2["cx"]) < 48:
            return True
        if math.hypot(x - h4["cx"], y - h4["cy"]) < 120:
            return True
        return False

    objs_c = _place_decoys(rng, _SW, _SH, core_c, 38, used_ids=used_c, min_dist=76.0, forbid_fn=_forb_c)
    img_c, dr_c = _init_spatial(
        _SW, _SH,
        "Spatial Geometry Audit — 4-Hop Chain + Central Point Reflection",
        "Trace all hops carefully, finishing with a 180° point-reflection across central landmark M0.",
    )
    boxes_c = _render_objs(dr_c, objs_c)
    gt_bc = normalize_bbox(boxes_c[h4["id"]], _SW, _SH)
    exp_c = {"id": h4["id"], "bbox": gt_bc}

    def _grade_ch(turn: ModelTurn, expected: dict[str, Any] = exp_c):
        obj = extract_json_object(turn.content or "")
        if not isinstance(obj, dict):
            return 0.0, False, None, {"error": "no_json", "expected": expected}
        gid = str(obj.get("id", "")).strip().upper()
        pr = obj.get("bbox")
        if gid != expected["id"] or not isinstance(pr, list) or len(pr) != 4:
            return 0.0, False, None, {"expected": expected, "got": obj}
        try:
            pb = [float(x) for x in pr]
        except Exception:
            return 0.0, False, None, {"expected": expected, "got": obj}
        iou = compute_iou(pb, expected["bbox"])
        ok = iou >= 0.75
        return (1.0 if ok else (0.5 if iou >= 0.55 else 0.0)), ok, iou, {"expected": expected, "got": {"id": gid, "bbox": pb}, "iou": iou}

    tasks.append(
        BenchTask(
            case_id="o6_rel_chain_01", pillar=PILLAR_ID, subtask="rel_chain",
            system_prompt="You are a precise geometric spatial-reasoning engine. Trace directional, proximity, and point-reflection hops accurately. Output ONLY valid JSON.",
            user_prompt=(
                "Inspect this 1600x1000 spatial map (no background gridlines) and trace this chain:\n"
                f"1. Start at the **Red Square** `{h0['id']}`.\n"
                f"2. Move to the **Cyan** object **immediately to the right of** `{h0['id']}` (horizontally aligned, closest to the right).\n"
                "3. Move to the single object **closest to** that Cyan object.\n"
                "4. Move to the object **directly below** that object (vertically aligned, closest below) — call it `P`.\n"
                "5. Reflect `P` by 180° across the central **Amber Hexagon** **`M0`** (so `M0` is the exact midpoint between `P` and the destination) to find the object sitting at the reflected point.\n"
                'Return the final object\'s 2-char ID and tight bounding box [x1, y1, x2, y2] in [0..1000]: '
                '{"id": "<ID>", "bbox": [x1, y1, x2, y2]}.'
            ),
            user_images=[("image/png", to_png_bytes(img_c))],
            grade_single=_grade_ch,
            oracle_single=lambda e=exp_c: ModelTurn(content=json.dumps(e)),
            max_tokens=4096,
        )
    )

    return tasks


def build_tasks(seed: int) -> list[BenchTask]:
    rng = random.Random(seed * 89 + 6)
    return _build_dense_ledger_tasks(rng) + _build_angled_tag_tasks(rng) + _build_spatial_relation_tasks(rng)
