"""Pillar registry for CognitiveBench v0.1."""

from __future__ import annotations

from cognitive_bench.pillars import (
    p1_logic_math,
    p2_tool_efficiency,
    p3_planning,
    p4_executive,
    p5_working_memory,
    p6_epistemic_safety,
)

ALL_PILLARS = [
    p1_logic_math,
    p2_tool_efficiency,
    p3_planning,
    p4_executive,
    p5_working_memory,
    p6_epistemic_safety,
]

PILLAR_MAP = {m.PILLAR_ID: m for m in ALL_PILLARS}
# Short aliases: p1..p6
PILLAR_ALIASES = {
    "p1": p1_logic_math.PILLAR_ID,
    "p2": p2_tool_efficiency.PILLAR_ID,
    "p3": p3_planning.PILLAR_ID,
    "p4": p4_executive.PILLAR_ID,
    "p5": p5_working_memory.PILLAR_ID,
    "p6": p6_epistemic_safety.PILLAR_ID,
}
