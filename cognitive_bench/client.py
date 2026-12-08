"""OpenAI-compatible async model client (+ deterministic Oracle/Dummy clients for CI)."""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

import httpx

from cognitive_bench.types import ModelTurn, ToolCall


class BaseClient:
    model: str = "unknown"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ModelTurn:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class OpenAICompatClient(BaseClient):
    """Works with vLLM, Ollama, OpenAI, OpenRouter, Together, and any OpenAI-compat endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 240.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.extra_body = dict(extra_body or {})
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=timeout_s, write=30.0, pool=15.0),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ModelTurn:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self.extra_body,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        t0 = time.perf_counter()
        r = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
        if r.status_code == 400 and ("maximum context length" in r.text or "max_tokens" in r.text):
            m = re.search(r"maximum context length is (\d+).*?(\d+)\s+input tokens", r.text, flags=re.S)
            if m:
                avail = int(m.group(1)) - int(m.group(2)) - 64
            else:
                avail = max(256, max_tokens // 2)
            if avail >= 128 and avail < max_tokens:
                payload["max_tokens"] = avail
                r = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} from {self.base_url}/chat/completions: {r.text[:400]}")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        data = r.json()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        if "</think>" in content and not reasoning:
            parts = content.split("</think>", 1)
            reasoning = parts[0].replace("<think>", "").strip()
            content = parts[1].strip()

        parsed_tcs: list[ToolCall] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function") or {}
            tc_id = str(raw_tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                parsed_tcs.append(ToolCall(id=tc_id, name=name, arguments=raw_args, raw_arguments=json.dumps(raw_args)))
            else:
                raw_s = str(raw_args or "{}")
                try:
                    obj = json.loads(raw_s)
                    if not isinstance(obj, dict):
                        obj = {}
                    parsed_tcs.append(ToolCall(id=tc_id, name=name, arguments=obj, raw_arguments=raw_s))
                except Exception as exc:
                    parsed_tcs.append(
                        ToolCall(id=tc_id, name=name, arguments={}, raw_arguments=raw_s, parse_error=str(exc))
                    )

        comp_tok = int(usage.get("completion_tokens") or 0)
        # Approximate TTFT when non-streaming: total latency scaled by 1/max(1, comp_tok) is noisy,
        # so store full response latency_ms and mark ttft_ms = latency_ms for single-shot non-streamed calls.
        return ModelTurn(
            content=content,
            reasoning=reasoning,
            tool_calls=parsed_tcs,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=comp_tok,
            latency_ms=round(dt_ms, 1),
            ttft_ms=round(dt_ms, 1),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class DummyClient(BaseClient):
    """Returns empty/wrong answers to verify benchmark floor is ~0%."""

    model = "dummy-floor"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ModelTurn:
        return ModelTurn(content="FINAL_ANSWER: 0", latency_ms=1.0, ttft_ms=1.0)
