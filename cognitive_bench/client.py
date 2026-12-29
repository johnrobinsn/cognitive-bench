"""OpenAI-compatible async model client (+ deterministic Oracle/Dummy clients for CI)."""

from __future__ import annotations

import asyncio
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
        last_err: Exception | None = None
        r: httpx.Response | None = None
        for attempt in range(3):
            try:
                r = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(2.0 * (attempt + 1))
                    continue
                raise
            if r.status_code == 400 and ("maximum context length" in r.text or "max_tokens" in r.text):
                m = re.search(r"maximum context length is (\d+).*?(\d+)\s+input tokens", r.text, flags=re.S)
                if m:
                    avail = int(m.group(1)) - int(m.group(2)) - 64
                else:
                    avail = max(256, max_tokens // 2)
                if avail >= 128 and avail < max_tokens:
                    payload["max_tokens"] = avail
                    r = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                last_err = RuntimeError(f"HTTP {r.status_code} from {self.base_url}/chat/completions: {r.text[:400]}")
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            break
        if r is None:
            raise RuntimeError(f"OpenAI-compat request failed: {last_err}")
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


class AnthropicClient(BaseClient):
    """Native Anthropic Messages API client (`/v1/messages`) supporting tools and extended thinking."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.anthropic.com",
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 240.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.model = model
        self.api_key = api_key
        self.extra_body = dict(extra_body or {})
        # Cache unmodified assistant content blocks (incl. signed thinking blocks) keyed by first tool_use id
        # so multi-turn extended-thinking tool loops satisfy Anthropic's signature round-trip requirement.
        self._thinking_blocks_by_tc: dict[str, list[dict[str, Any]]] = {}
        self._no_temperature: bool = False
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=timeout_s, write=30.0, pool=15.0),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )

    def _convert_messages(self, messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m.get("role")
            if role == "system":
                txt = str(m.get("content") or "").strip()
                if txt:
                    system_parts.append(txt)
                i += 1
                continue
            if role == "user":
                raw_c = m.get("content")
                if isinstance(raw_c, list):
                    anth_blocks: list[dict[str, Any]] = []
                    for part in raw_c:
                        if not isinstance(part, dict):
                            continue
                        ptype = part.get("type")
                        if ptype == "text":
                            anth_blocks.append({"type": "text", "text": str(part.get("text") or "")})
                        elif ptype == "image_url":
                            url = str((part.get("image_url") or {}).get("url") or "")
                            if url.startswith("data:") and ";base64," in url:
                                head, b64data = url.split(";base64,", 1)
                                media_type = head[5:] or "image/png"
                                anth_blocks.append(
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type,
                                            "data": b64data,
                                        },
                                    }
                                )
                    out.append({"role": "user", "content": anth_blocks or ""})
                else:
                    out.append({"role": "user", "content": str(raw_c or "")})
                i += 1
                continue
            if role == "assistant":
                tcs = m.get("tool_calls") or []
                first_tc_id = str(tcs[0].get("id") or "") if tcs else ""
                cached = self._thinking_blocks_by_tc.get(first_tc_id) if first_tc_id else None
                if cached is not None:
                    out.append({"role": "assistant", "content": cached})
                else:
                    blocks: list[dict[str, Any]] = []
                    txt = str(m.get("content") or "")
                    if txt:
                        blocks.append({"type": "text", "text": txt})
                    for tc in tcs:
                        fn = tc.get("function") or {}
                        raw_args = fn.get("arguments")
                        try:
                            inp = raw_args if isinstance(raw_args, dict) else json.loads(str(raw_args or "{}"))
                            if not isinstance(inp, dict):
                                inp = {}
                        except Exception:
                            inp = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                                "name": str(fn.get("name") or ""),
                                "input": inp,
                            }
                        )
                    if not blocks:
                        blocks.append({"type": "text", "text": ""})
                    out.append({"role": "assistant", "content": blocks})
                i += 1
                continue
            if role == "tool":
                tool_blocks: list[dict[str, Any]] = []
                while i < len(messages) and messages[i].get("role") == "tool":
                    tm = messages[i]
                    tool_blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": str(tm.get("tool_call_id") or ""),
                            "content": str(tm.get("content") or ""),
                        }
                    )
                    i += 1
                out.append({"role": "user", "content": tool_blocks})
                continue
            i += 1
        return "\n\n".join(system_parts), out

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        out: list[dict[str, Any]] = []
        for t in tools:
            fn = t.get("function") or t
            out.append(
                {
                    "name": str(fn.get("name") or ""),
                    "description": str(fn.get("description") or ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return out

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ModelTurn:
        system_txt, anth_msgs = self._convert_messages(messages)
        anth_tools = self._convert_tools(tools)

        thinking_cfg = self.extra_body.get("thinking")
        eff_max = max_tokens
        if isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "enabled":
            budget = int(thinking_cfg.get("budget_tokens") or 4096)
            if eff_max <= budget:
                eff_max = budget + 2048

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": anth_msgs,
            "max_tokens": eff_max,
            **self.extra_body,
        }
        if not thinking_cfg and not self._no_temperature:
            payload["temperature"] = temperature
        if system_txt:
            payload["system"] = system_txt
        if anth_tools:
            payload["tools"] = anth_tools

        t0 = time.perf_counter()
        last_err = ""
        data: dict[str, Any] | None = None
        for attempt in range(7):
            r = await self._client.post(f"{self.base_url}/v1/messages", json=payload)
            if r.status_code == 400 and "temperature" in payload and "temperature" in r.text.lower():
                self._no_temperature = True
                payload.pop("temperature", None)
                continue
            if r.status_code in (429, 500, 502, 503, 529):
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                retry_after = r.headers.get("retry-after")
                wait_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(30.0, 1.5 * (2**attempt))
                await asyncio.sleep(wait_s)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code} from {self.base_url}/v1/messages: {r.text[:400]}")
            data = r.json()
            break
        if data is None:
            raise RuntimeError(f"Anthropic API failed after retries: {last_err}")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        blocks = data.get("content") or []
        text_parts: list[str] = []
        think_parts: list[str] = []
        parsed_tcs: list[ToolCall] = []

        for blk in blocks:
            btype = blk.get("type")
            if btype == "text":
                text_parts.append(str(blk.get("text") or ""))
            elif btype == "thinking":
                think_parts.append(str(blk.get("thinking") or ""))
            elif btype == "tool_use":
                tc_id = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                name = str(blk.get("name") or "")
                inp = blk.get("input")
                args = inp if isinstance(inp, dict) else {}
                parsed_tcs.append(ToolCall(id=tc_id, name=name, arguments=args, raw_arguments=json.dumps(args)))

        if parsed_tcs:
            self._thinking_blocks_by_tc[parsed_tcs[0].id] = list(blocks)

        usage = data.get("usage") or {}
        stop_reason = str(data.get("stop_reason") or "end_turn")
        finish_map = {"end_turn": "stop", "max_tokens": "length", "tool_use": "tool_calls"}
        return ModelTurn(
            content="\n".join(text_parts).strip(),
            reasoning="\n".join(think_parts).strip(),
            tool_calls=parsed_tcs,
            finish_reason=finish_map.get(stop_reason, stop_reason),
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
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
