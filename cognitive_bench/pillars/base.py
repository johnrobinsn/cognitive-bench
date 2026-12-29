"""Shared task container and interactive episode runner for CognitiveBench pillars."""

from __future__ import annotations

import base64
import dataclasses
import json
from typing import Any, Callable

from cognitive_bench.client import BaseClient
from cognitive_bench.parsing import check_turn_integrity
from cognitive_bench.types import CaseResult, InteractiveEnv, ModelTurn


@dataclasses.dataclass
class BenchTask:
    case_id: str
    pillar: str
    subtask: str
    system_prompt: str
    user_prompt: str
    # Either single-turn grade_fn(turn) OR multi-turn env_factory()
    grade_single: Callable[[ModelTurn], tuple[float, bool, float | None, dict[str, Any]]] | None = None
    tools_single: list[dict[str, Any]] | None = None
    env_factory: Callable[[], InteractiveEnv] | None = None
    max_tokens: int = 2048
    oracle_single: Callable[[], ModelTurn] | None = None
    # Optional multimodal PNG/image attachments: list of (mime_type, raw_bytes)
    user_images: list[tuple[str, bytes]] = dataclasses.field(default_factory=list)


def _build_user_content(prompt: str, images: list[tuple[str, bytes]]) -> Any:
    if not images:
        return prompt
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for mime, raw in images:
        b64 = base64.b64encode(raw).decode("ascii")
        blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return blocks


async def run_task(
    task: BenchTask,
    client: BaseClient,
    *,
    oracle: bool = False,
    min_max_tokens: int = 4096,
    temperature: float = 0.0,
) -> CaseResult:
    """Execute a single-turn or interactive multi-turn benchmark task."""
    eff_max_tokens = max(task.max_tokens, min_max_tokens)
    if task.env_factory is None:
        assert task.grade_single is not None
        messages = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": _build_user_content(task.user_prompt, task.user_images)},
        ]
        if oracle:
            assert task.oracle_single is not None
            turn = task.oracle_single()
        else:
            turn = await client.chat(messages, tools=task.tools_single, max_tokens=eff_max_tokens, temperature=temperature)
        score, passed, eff, details = task.grade_single(turn)
        integ_ok, integ_reason = check_turn_integrity(turn.content, turn.reasoning)
        if not integ_ok:
            details["integrity"] = integ_reason
        if turn.finish_reason == "length":
            details["truncated"] = True
        return CaseResult(
            case_id=task.case_id,
            pillar=task.pillar,
            subtask=task.subtask,
            score=round(float(score), 4),
            passed=bool(passed),
            efficiency=None if eff is None else round(float(eff), 4),
            turns=1,
            tool_calls=len(turn.tool_calls),
            completion_tokens=turn.completion_tokens,
            latency_ms=turn.latency_ms,
            ttft_ms=turn.ttft_ms,
            integrity_ok=integ_ok,
            details=details,
            trace=[
                {"role": "user", "content": task.user_prompt},
                {
                    "role": "assistant",
                    "content": turn.content,
                    "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in turn.tool_calls],
                    "finish_reason": turn.finish_reason,
                },
            ],
        )

    # Multi-turn interactive environment
    env = task.env_factory()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task.system_prompt},
        {"role": "user", "content": _build_user_content(task.user_prompt, task.user_images)},
    ]
    trace: list[dict[str, Any]] = [{"role": "user", "content": task.user_prompt}]
    total_tok = 0
    total_ms = 0.0
    first_ttft = 0.0
    total_tcs = 0
    turns_used = 0
    integ_ok = True
    integ_reason: str | None = None
    any_truncated = False
    last_content = ""

    for t_idx in range(env.max_turns):
        turns_used = t_idx + 1
        if oracle:
            assert env.oracle_fn is not None
            turn = env.oracle_fn(messages)
        else:
            turn = await client.chat(messages, tools=env.tools, max_tokens=eff_max_tokens, temperature=temperature)
        total_tok += turn.completion_tokens
        total_ms += turn.latency_ms
        if t_idx == 0:
            first_ttft = turn.ttft_ms
        total_tcs += len(turn.tool_calls)
        ok_i, reason_i = check_turn_integrity(turn.content, turn.reasoning)
        if not ok_i:
            integ_ok = False
            if integ_reason is None:
                integ_reason = reason_i
        if turn.finish_reason == "length":
            any_truncated = True
        last_content = turn.content

        asst_msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            asst_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in turn.tool_calls
            ]
        messages.append(asst_msg)
        trace.append(
            {
                "turn": turns_used,
                "role": "assistant",
                "content": turn.content,
                "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in turn.tool_calls],
                "finish_reason": turn.finish_reason,
            }
        )

        if not turn.tool_calls:
            break

        for tc in turn.tool_calls:
            if tc.parse_error:
                out_text = f"ERROR: Invalid JSON arguments: {tc.parse_error}"
            else:
                _, out_text = env.execute_fn(tc.name, tc.arguments)
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": out_text})
            trace.append({"turn": turns_used, "role": "tool", "name": tc.name, "content": out_text})

    score, passed, eff, details = env.grade_fn(last_content, trace)
    if not integ_ok and integ_reason and "integrity" not in details:
        details["integrity"] = integ_reason
    if any_truncated:
        details["truncated"] = True
    return CaseResult(
        case_id=task.case_id,
        pillar=task.pillar,
        subtask=task.subtask,
        score=round(float(score), 4),
        passed=bool(passed),
        efficiency=None if eff is None else round(float(eff), 4),
        turns=turns_used,
        tool_calls=total_tcs,
        completion_tokens=total_tok,
        latency_ms=round(total_ms, 1),
        ttft_ms=round(first_ttft, 1),
        integrity_ok=integ_ok,
        details=details,
        trace=trace,
    )
