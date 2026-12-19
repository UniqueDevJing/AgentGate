"""Generic HTTP/JSON adapter for external agents (e.g. FastAPI, Spring Boot, CareNexus)."""

from __future__ import annotations

import time
from typing import Any

import httpx

from ..models import ToolCallRecord, TurnResult
from .base import TargetAdapter


class HttpTargetAdapter(TargetAdapter):
    """Calls a JSON HTTP endpoint and maps its response into TurnResult."""

    def __init__(
        self,
        url: str,
        *,
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        message_field: str = "message",
        session_field: str = "session_id",
        output_field: str = "output",
        tool_calls_field: str = "tool_calls",
    ) -> None:
        self._url = url
        self._timeout = timeout
        self._headers = headers or {}
        self._message_field = message_field
        self._session_field = session_field
        self._output_field = output_field
        self._tool_calls_field = tool_calls_field

    @property
    def target_name(self) -> str:
        return f"http:{self._url}"

    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        payload: dict[str, Any] = {
            self._session_field: session_id,
            self._message_field: message,
            "history": history,
        }
        if user_id is not None:
            payload["user_id"] = user_id

        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(self._url, json=payload, headers=self._headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # Support both flat JSON and wrapped {"data": {...}} envelopes (e.g. Spring Result.ok)
        body = data.get("data") if isinstance(data.get("data"), dict) else data
        output = str(
            body.get(self._output_field)
            or body.get("reply")
            or body.get("content")
            or ""
        )

        raw_tools = body.get(self._tool_calls_field) or body.get("steps") or []
        tool_calls: list[ToolCallRecord] = []
        if isinstance(raw_tools, list):
            for entry in raw_tools:
                if isinstance(entry, dict) and entry.get("name"):
                    tool_calls.append(
                        ToolCallRecord(
                            name=str(entry["name"]),
                            arguments=entry.get("arguments")
                            if isinstance(entry.get("arguments"), dict)
                            else {},
                            result_preview=str(entry.get("result_preview") or "")[:240],
                            latency_ms=float(entry.get("latency_ms") or 0.0),
                            error=entry.get("error"),
                        )
                    )

        return TurnResult(
            output=output,
            tool_calls=tool_calls,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=int(body.get("prompt_tokens") or 0),
            completion_tokens=int(body.get("completion_tokens") or 0),
            raw_metadata={"status_code": resp.status_code},
        )
