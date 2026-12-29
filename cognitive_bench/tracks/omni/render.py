"""Deterministic Pillow rendering primitives and bounding-box geometry for CognitiveBench-Omni.

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
"""

from __future__ import annotations

import functools
import io
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# High-contrast modern palette (clear distinction for both human inspection and VLMs)
BG_DARK = (15, 23, 42)
SURFACE = (24, 34, 54)
SURFACE_ALT = (30, 41, 64)
BORDER = (58, 76, 108)
TEXT_MAIN = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)

BG_LIGHT = (248, 250, 252)
CARD_LIGHT = (255, 255, 255)
BORDER_LIGHT = (203, 213, 225)
TEXT_DARK = (15, 23, 42)
TEXT_SUB = (71, 85, 105)

# Named symbolic grid colors (maximally separated in RGB + luminance)
GRID_PALETTE: dict[str, tuple[int, int, int]] = {
    "K": (22, 28, 42),      # Empty / Dark Slate
    "R": (239, 68, 68),     # Red
    "G": (34, 197, 94),     # Green
    "B": (59, 130, 246),    # Blue
    "Y": (250, 204, 21),    # Yellow
    "P": (168, 85, 247),    # Purple
    "C": (6, 182, 212),     # Cyan
    "O": (249, 115, 22),    # Orange
}

GRID_COLOR_NAMES: dict[str, str] = {
    "K": "Dark/Empty",
    "R": "Red",
    "G": "Green",
    "B": "Blue",
    "Y": "Yellow",
    "P": "Purple",
    "C": "Cyan",
    "O": "Orange",
}

_FONT_CANDIDATES_REGULAR = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
]
_FONT_CANDIDATES_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Bold.ttf",
]
_FONT_CANDIDATES_MONO = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]


@functools.lru_cache(maxsize=64)
def load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = _FONT_CANDIDATES_MONO if mono else (_FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR)
    for path in cands:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default(size=size)


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def normalize_bbox(px_box: tuple[float, float, float, float], width: int, height: int) -> list[int]:
    """Convert pixel (x1, y1, x2, y2) into integer normalized [0..1000] coordinates."""
    x1, y1, x2, y2 = px_box
    nx1 = max(0, min(1000, int(round(x1 / width * 1000))))
    ny1 = max(0, min(1000, int(round(y1 / height * 1000))))
    nx2 = max(0, min(1000, int(round(x2 / width * 1000))))
    ny2 = max(0, min(1000, int(round(y2 / height * 1000))))
    return [min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2)]


def compute_iou(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3])
    bx1, by1, bx2, by2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return round(inter / union, 4) if union > 0 else 0.0


def center_in_box(pred: list[float] | tuple[float, ...], gt: list[float] | tuple[float, ...]) -> bool:
    if len(pred) != 4 or len(gt) != 4:
        return False
    cx = (pred[0] + pred[2]) / 2.0
    cy = (pred[1] + pred[3]) / 2.0
    gx1, gy1, gx2, gy2 = min(gt[0], gt[2]), min(gt[1], gt[3]), max(gt[0], gt[2]), max(gt[1], gt[3])
    return gx1 <= cx <= gx2 and gy1 <= cy <= gy2


def normalize_point(px: float, py: float, width: int, height: int) -> list[int]:
    """Convert pixel (x, y) into integer normalized [0..1000] coordinates."""
    nx = max(0, min(1000, int(round(px / width * 1000))))
    ny = max(0, min(1000, int(round(py / height * 1000))))
    return [nx, ny]


def point_in_px_box(
    norm_pt: list[float] | tuple[float, ...],
    px_box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[bool, float]:
    """Check whether a [0..1000] point lands inside a pixel hitbox; return (hit, center_err_px)."""
    if len(norm_pt) != 2:
        return False, float("inf")
    px = float(norm_pt[0]) / 1000.0 * width
    py = float(norm_pt[1]) / 1000.0 * height
    x1, y1, x2, y2 = min(px_box[0], px_box[2]), min(px_box[1], px_box[3]), max(px_box[0], px_box[2]), max(px_box[1], px_box[3])
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    err_px = round(math.hypot(px - cx, py - cy), 2)
    hit = (x1 <= px <= x2) and (y1 <= py <= y2)
    return hit, err_px


def bbox_edge_mae_px(
    pred_norm: list[float] | tuple[float, ...],
    gt_px: tuple[float, float, float, float],
    width: int,
    height: int,
) -> float:
    """Mean absolute edge error in pixels between a [0..1000] predicted bbox and pixel ground truth."""
    if len(pred_norm) != 4:
        return float("inf")
    px1, py1, px2, py2 = (
        min(pred_norm[0], pred_norm[2]) / 1000.0 * width,
        min(pred_norm[1], pred_norm[3]) / 1000.0 * height,
        max(pred_norm[0], pred_norm[2]) / 1000.0 * width,
        max(pred_norm[1], pred_norm[3]) / 1000.0 * height,
    )
    gx1, gy1, gx2, gy2 = min(gt_px[0], gt_px[2]), min(gt_px[1], gt_px[3]), max(gt_px[0], gt_px[2]), max(gt_px[1], gt_px[3])
    return round((abs(px1 - gx1) + abs(py1 - gy1) + abs(px2 - gx2) + abs(py2 - gy2)) / 4.0, 2)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    *,
    font: Any,
    fill: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = box
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tx = x1 + (x2 - x1 - tw) / 2.0 - tb[0]
    ty = y1 + (y2 - y1 - th) / 2.0 - tb[1]
    draw.text((tx, ty), text, font=font, fill=fill)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    font_size: int = 14,
) -> tuple[int, int, int, int]:
    h = box[3] - box[1]
    draw.rounded_rectangle(box, radius=h // 2, fill=bg, outline=outline or bg, width=1)
    draw_centered_text(draw, box, text, font=load_font(font_size, bold=True), fill=fg)
    return box


def draw_button(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    disabled: bool = False,
    font_size: int = 14,
) -> tuple[int, int, int, int]:
    if disabled:
        bg = (71, 85, 105)
        fg = (148, 163, 184)
        outline = (100, 116, 139)
    draw.rounded_rectangle(box, radius=8, fill=bg, outline=outline or bg, width=2)
    draw_centered_text(draw, box, text, font=load_font(font_size, bold=True), fill=fg)
    return box


def draw_toggle(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    *,
    on: bool,
    w: int = 50,
    h: int = 26,
) -> tuple[int, int, int, int]:
    box = (x, y, x + w, y + h)
    bg = (34, 197, 94) if on else (100, 116, 139)
    draw.rounded_rectangle(box, radius=h // 2, fill=bg)
    pad = 3
    d = h - 2 * pad
    kx = (x + w - pad - d) if on else (x + pad)
    draw.ellipse((kx, y + pad, kx + d, y + pad + d), fill=(255, 255, 255))
    return box


def draw_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r_outer: float,
    *,
    fill: tuple[int, int, int] = (250, 204, 21),
    outline: tuple[int, int, int] = (15, 23, 42),
) -> None:
    pts: list[tuple[float, float]] = []
    r_inner = r_outer * 0.45
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=fill, outline=outline)


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: tuple[int, int, int],
    width: int = 3,
    head_len: float = 13.0,
    curve_offset: float = 0.0,
) -> tuple[float, float]:
    """Draw a straight or quadratic-bezier curved arrow from p1 to p2; return midpoint for label."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    dist = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / dist, dx / dist  # unit normal
    mx = (x1 + x2) / 2.0 + nx * curve_offset
    my = (y1 + y2) / 2.0 + ny * curve_offset

    steps = 20 if abs(curve_offset) > 1.0 else 2
    pts = []
    for i in range(steps + 1):
        t = i / steps
        px = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * mx + t**2 * x2
        py = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * my + t**2 * y2
        pts.append((px, py))
    draw.line(pts, fill=color, width=width, joint="curve")

    # Arrowhead tangent from second-to-last point to p2
    tx, ty = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
    td = math.hypot(tx, ty) or 1.0
    ux, uy = tx / td, ty / td
    angle = 0.45
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    left = (x2 - head_len * (ux * cos_a - uy * sin_a), y2 - head_len * (ux * sin_a + uy * cos_a))
    right = (x2 - head_len * (ux * cos_a + uy * sin_a), y2 - head_len * (-ux * sin_a + uy * cos_a))
    draw.polygon([(x2, y2), left, right], fill=color)

    # Label anchor at t=0.5 on bezier
    lx = 0.25 * x1 + 0.5 * mx + 0.25 * x2
    ly = 0.25 * y1 + 0.5 * my + 0.25 * y2
    return (lx, ly)
