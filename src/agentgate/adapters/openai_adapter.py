"""OpenAI-compatible /v1/chat/completions adapter (OpenAI, DeepSeek, Ollama, vLLM, LiteLLM)."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from ..models import ToolCallRecord, TurnResult
from .base import TargetAdapter


class OpenAICompatibleAdapter(TargetAdapter):
    """Calls any OpenAI-compatible chat completions endpoint and records tool calls & usage."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        timeout: float = 45.0,
        temperature: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("AGENTGATE_OPENAI_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )
        )
        self._system_prompt = system_prompt
        self._tools = tools
        self._timeout = timeout
        self._temperature = temperature
        self._transport = transport

    @property
    def target_name(self) -> str:
        return f"openai:{self._base_url}#{self._model}"

    def _endpoint(self) -> str:
        if self._base_url.endswith("/chat/completions"):
            return self._base_url
        if self._base_url.endswith("/v1"):
            return f"{self._base_url}/chat/completions"
        return f"{self._base_url}/v1/chat/completions"

    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        messages: list[dict[str, Any]] = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.extend(history)
        messages.append({"role": "user", "content": message})

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
        }
        if self._tools:
            payload["tools"] = self._tools
        if user_id:
            payload["user"] = user_id

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        started = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            resp = await client.post(self._endpoint(), json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        choices = data.get("choices") or []
        first_msg = choices[0].get("message", {}) if choices else {}
        output = str(first_msg.get("content") or "")

        tool_calls: list[ToolCallRecord] = []
        for entry in first_msg.get("tool_calls") or []:
            fn = entry.get("function") if isinstance(entry, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            raw_args = fn.get("arguments")
            parsed_args: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                except json.JSONDecodeError:
                    parsed_args = {"_raw": raw_args[:240]}
            tool_calls.append(
                ToolCallRecord(
                    name=str(fn["name"]),
                    arguments=parsed_args,
                    result_preview="",
                    latency_ms=0.0,
                )
            )

        usage = data.get("usage") or {}
        return TurnResult(
            output=output,
            tool_calls=tool_calls,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            raw_metadata={
                "status_code": resp.status_code,
                "model": data.get("model", self._model),
                "session_id": session_id,
            },
        )
