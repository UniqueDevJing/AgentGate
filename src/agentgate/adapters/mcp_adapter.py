"""Model Context Protocol (MCP) JSON-RPC 2.0 HTTP adapter for tool evaluation."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from ..models import ToolCallRecord, TurnResult
from .base import TargetAdapter


class MCPAdapter(TargetAdapter):
    """Evaluates an HTTP JSON-RPC 2.0 MCP server (supports tools/list and tools/call).

    Turn message syntax:
      - ``list_tools`` -> invokes JSON-RPC ``tools/list``
      - ``call:<tool_name> <json_args>`` -> invokes JSON-RPC ``tools/call``
      - any other text -> invokes ``tools/call`` on ``default_tool`` with ``{"input": message}``
    """

    def __init__(
        self,
        url: str,
        *,
        default_tool: str = "echo",
        timeout: float = 30.0,
        headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = url
        self._default_tool = default_tool
        self._timeout = timeout
        self._headers = {"Content-Type": "application/json", **(headers or {})}
        self._transport = transport
        self._req_id = 0

    @property
    def target_name(self) -> str:
        return f"mcp:{self._url}"

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    async def _rpc(self, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], float]:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params,
        }
        started = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self._timeout,
            transport=self._transport,
        ) as client:
            resp = await client.post(self._url, json=payload, headers=self._headers)
            resp.raise_for_status()
            data = resp.json()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return data, round(elapsed_ms, 2)

    async def list_tools(self) -> list[dict[str, Any]]:
        """Discover tool schemas exposed by the MCP server."""
        data, _ = await self._rpc("tools/list", {})
        if "error" in data:
            raise RuntimeError(f"MCP tools/list error: {data['error']}")
        tools = (data.get("result") or {}).get("tools") or []
        return list(tools) if isinstance(tools, list) else []

    def _parse_message(self, message: str) -> tuple[str, str, dict[str, Any]]:
        stripped = message.strip()
        if stripped == "list_tools":
            return "tools/list", "tools/list", {}
        if stripped.startswith("call:"):
            rest = stripped.removeprefix("call:").strip()
            parts = rest.split(" ", 1)
            tool_name = parts[0].strip()
            args: dict[str, Any] = {}
            if len(parts) == 2 and parts[1].strip():
                loaded = json.loads(parts[1])
                if not isinstance(loaded, dict):
                    raise ValueError("MCP tool call arguments must be a JSON object")
                args = loaded
            return "tools/call", tool_name, args
        return "tools/call", self._default_tool, {"input": message}

    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        method, tool_name, args = self._parse_message(message)
        params: dict[str, Any] = {} if method == "tools/list" else {
            "name": tool_name,
            "arguments": args,
        }
        data, elapsed_ms = await self._rpc(method, params)

        error_obj = data.get("error")
        if error_obj:
            err_msg = str(error_obj.get("message") if isinstance(error_obj, dict) else error_obj)
            return TurnResult(
                output=f"MCP_ERROR: {err_msg}",
                tool_calls=[
                    ToolCallRecord(
                        name=tool_name,
                        arguments=args,
                        result_preview="",
                        latency_ms=elapsed_ms,
                        error=err_msg,
                    )
                ],
                latency_ms=elapsed_ms,
                raw_metadata={"session_id": session_id, "jsonrpc_error": error_obj},
            )

        result = data.get("result") or {}
        if method == "tools/list":
            tools = result.get("tools") or []
            names = [str(t.get("name", "")) for t in tools if isinstance(t, dict)]
            preview = ", ".join(names)
            return TurnResult(
                output=f"tools: {preview}",
                tool_calls=[
                    ToolCallRecord(
                        name="tools/list",
                        arguments={},
                        result_preview=preview[:240],
                        latency_ms=elapsed_ms,
                    )
                ],
                latency_ms=elapsed_ms,
                raw_metadata={"session_id": session_id, "tool_count": len(names)},
            )

        content_blocks = result.get("content") or []
        texts = [
            str(b.get("text", ""))
            for b in content_blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        output = "\n".join(texts) if texts else json.dumps(result, ensure_ascii=False)
        return TurnResult(
            output=output,
            tool_calls=[
                ToolCallRecord(
                    name=tool_name,
                    arguments=args,
                    result_preview=output[:240],
                    latency_ms=elapsed_ms,
                    error="isError=true" if result.get("isError") else None,
                )
            ],
            latency_ms=elapsed_ms,
            raw_metadata={"session_id": session_id, "is_error": bool(result.get("isError"))},
        )
