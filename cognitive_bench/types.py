"""Core schemas and result types for CognitiveBench."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable


@dataclasses.dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclasses.dataclass
class ModelTurn:
    content: str
    reasoning: str = ""
    tool_calls: list[ToolCall] = dataclasses.field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float = 0.0


@dataclasses.dataclass
class CaseResult:
    case_id: str
    pillar: str
    subtask: str
    score: float  # [0.0, 1.0]
    passed: bool
    efficiency: float | None = None  # optional [0.0, 1.0] tool/path efficiency
    turns: int = 1
    tool_calls: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    integrity_ok: bool = True
    details: dict[str, Any] = dataclasses.field(default_factory=dict)
    trace: list[dict[str, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class PillarSummary:
    pillar: str
    title: str
    score: float
    passed: int
    total: int
    subtasks: dict[str, float]
    avg_efficiency: float | None
    avg_latency_ms: float
    avg_ttft_ms: float
    total_tokens: int
    integrity_failures: int


@dataclasses.dataclass
class InteractiveEnv:
    """Deterministic stateful environment for multi-turn / tool-use tasks."""

    tools: list[dict[str, Any]]
    execute_fn: Callable[[str, dict[str, Any]], tuple[bool, str]]
    grade_fn: Callable[[str, list[dict[str, Any]]], tuple[float, bool, float | None, dict[str, Any]]]
    max_turns: int = 12
    oracle_fn: Callable[[list[dict[str, Any]]], ModelTurn] | None = None
