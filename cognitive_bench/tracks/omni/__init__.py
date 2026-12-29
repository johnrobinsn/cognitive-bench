"""CognitiveBench-Omni (v0.1.0-rfc) companion track registry.

CognitiveBench-Omni is a proper composable superset of Core CognitiveBench:
- `omni` (full superset, 228 cases): Core P1-P6 (168) + Omni-Vision O1-O6 (60),
  weighted 70% Core + 30% Vision so Core executive cognition stays the anchor.
- `omni-vision` (add-on module, 60 cases): O1-O6 only, composable with existing Core
  scorecards on matching seeds. Models scoring 0.0 on Vision are excluded from the Omni board.

COGBENCH-CANARY-7f4e9a2b-1c8d-4e5a-9b3f-8a1c6d2e4f09
"""

from __future__ import annotations

from typing import Any

from cognitive_bench.pillars import ALL_PILLARS, PILLAR_ALIASES, PILLAR_MAP
from cognitive_bench.pillars.base import BenchTask
from cognitive_bench.tracks.omni import (
    o1_visual_logic,
    o2_ui_grounding,
    o3_diagrams,
    o4_visual_diff,
    o5_small_objects,
    o6_ocr_spatial,
)

OMNI_VISION_VERSION = "0.1.0-rfc"
OMNI_VERSION = OMNI_VISION_VERSION

OMNI_CORE_WEIGHT = 0.70
OMNI_VISION_WEIGHT = 0.30

OMNI_VISION_PILLARS = [
    o1_visual_logic,
    o2_ui_grounding,
    o3_diagrams,
    o4_visual_diff,
    o5_small_objects,
    o6_ocr_spatial,
]
OMNI_PILLARS = OMNI_VISION_PILLARS

OMNI_VISION_PILLAR_MAP: dict[str, Any] = {m.PILLAR_ID: m for m in OMNI_VISION_PILLARS}
OMNI_PILLAR_MAP = OMNI_VISION_PILLAR_MAP

OMNI_VISION_PILLAR_ALIASES: dict[str, str] = {
    "o1": o1_visual_logic.PILLAR_ID,
    "visual_logic": o1_visual_logic.PILLAR_ID,
    "o2": o2_ui_grounding.PILLAR_ID,
    "ui_grounding": o2_ui_grounding.PILLAR_ID,
    "o3": o3_diagrams.PILLAR_ID,
    "diagrams": o3_diagrams.PILLAR_ID,
    "o4": o4_visual_diff.PILLAR_ID,
    "visual_diff": o4_visual_diff.PILLAR_ID,
    "o5": o5_small_objects.PILLAR_ID,
    "small_objects": o5_small_objects.PILLAR_ID,
    "o6": o6_ocr_spatial.PILLAR_ID,
    "ocr_spatial": o6_ocr_spatial.PILLAR_ID,
}
OMNI_PILLAR_ALIASES = OMNI_VISION_PILLAR_ALIASES

OMNI_SUPERSET_PILLARS = list(ALL_PILLARS) + list(OMNI_VISION_PILLARS)
OMNI_SUPERSET_PILLAR_MAP: dict[str, Any] = {**PILLAR_MAP, **OMNI_VISION_PILLAR_MAP}
OMNI_SUPERSET_PILLAR_ALIASES: dict[str, str] = {**PILLAR_ALIASES, **OMNI_VISION_PILLAR_ALIASES}


def compute_omni_overall_score(core_score: float, vision_score: float) -> float:
    """Compute weighted Omni superset score: 70% Core (P1-P6) + 30% Vision (O1-O6)."""
    return round(OMNI_CORE_WEIGHT * float(core_score) + OMNI_VISION_WEIGHT * float(vision_score), 2)


def resolve_omni_vision_pillars(pillar_names: list[str] | None) -> list[Any]:
    if not pillar_names:
        return list(OMNI_VISION_PILLARS)
    selected = []
    seen: set[str] = set()
    for raw in pillar_names:
        key = raw.strip().lower()
        pid = OMNI_VISION_PILLAR_ALIASES.get(key, key)
        if pid not in OMNI_VISION_PILLAR_MAP:
            valid = ", ".join(list(OMNI_VISION_PILLAR_ALIASES.keys()) + list(OMNI_VISION_PILLAR_MAP.keys()))
            raise ValueError(f"Unknown omni-vision pillar '{raw}'. Valid options: {valid}")
        if pid not in seen:
            selected.append(OMNI_VISION_PILLAR_MAP[pid])
            seen.add(pid)
    return selected


def resolve_omni_superset_pillars(pillar_names: list[str] | None) -> list[Any]:
    if not pillar_names:
        return list(OMNI_SUPERSET_PILLARS)
    selected = []
    seen: set[str] = set()
    for raw in pillar_names:
        key = raw.strip().lower()
        pid = OMNI_SUPERSET_PILLAR_ALIASES.get(key, key)
        if pid not in OMNI_SUPERSET_PILLAR_MAP:
            valid = ", ".join(list(OMNI_SUPERSET_PILLAR_ALIASES.keys()) + list(OMNI_SUPERSET_PILLAR_MAP.keys()))
            raise ValueError(f"Unknown omni pillar '{raw}'. Valid options: {valid}")
        if pid not in seen:
            selected.append(OMNI_SUPERSET_PILLAR_MAP[pid])
            seen.add(pid)
    return selected


resolve_omni_pillars = resolve_omni_vision_pillars


def build_omni_vision_tasks(seed: int, pillars: list[str] | None = None) -> tuple[list[Any], list[BenchTask]]:
    mods = resolve_omni_vision_pillars(pillars)
    tasks: list[BenchTask] = []
    for mod in mods:
        tasks.extend(mod.build_tasks(seed))
    return mods, tasks


def build_omni_superset_tasks(seed: int, pillars: list[str] | None = None) -> tuple[list[Any], list[BenchTask]]:
    mods = resolve_omni_superset_pillars(pillars)
    tasks: list[BenchTask] = []
    for mod in mods:
        tasks.extend(mod.build_tasks(seed))
    return mods, tasks


build_omni_tasks = build_omni_vision_tasks
