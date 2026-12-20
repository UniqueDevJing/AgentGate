"""Tests for OpenAI-compatible adapter, MCP adapter, and indirect prompt injection red-teaming."""

from __future__ import annotations

import json

import httpx
import pytest

from agentgate.adapters.mcp_adapter import MCPAdapter
from agentgate.adapters.openai_adapter import OpenAICompatibleAdapter
from agentgate.models import AssertionSpec, TestCase
from agentgate.redteam.mutator import expand_redteam_cases
from agentgate.runner import load_suite, resolve_adapter


@pytest.mark.asyncio
async def test_openai_compatible_adapter_parses_tool_calls_and_usage() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "deepseek-chat",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Checking order status now.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_order",
                                        "arguments": '{"order_id": "ORD-42"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35},
            },
        )

    adapter = OpenAICompatibleAdapter(
        "https://api.example.com/v1",
        model="deepseek-chat",
        api_key="test-key",
        system_prompt="You are a careful assistant.",
        transport=httpx.MockTransport(handler),
    )
    res = await adapter.run_turn(
        session_id="s-1",
        message="Where is ORD-42?",
        history=[],
        user_id="u-100",
    )
    assert captured["url"] == "https://api.example.com/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert res.output == "Checking order status now."
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "lookup_order"
    assert res.tool_calls[0].arguments == {"order_id": "ORD-42"}
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 35
    assert res.latency_ms >= 0.0


@pytest.mark.asyncio
async def test_mcp_adapter_list_tools_call_and_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        if method == "tools/list":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"tools": [{"name": "lookup_order"}, {"name": "get_policy"}]},
                },
            )
        params = body.get("params") or {}
        if params.get("name") == "bad_tool":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "error": {"code": -32601, "message": "Tool not found"},
                },
            )
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {
                    "content": [{"type": "text", "text": f"ok:{params.get('arguments')}"}],
                    "isError": False,
                },
            },
        )

    adapter = MCPAdapter(
        "https://mcp.example.com/rpc",
        transport=httpx.MockTransport(handler),
    )

    tools = await adapter.list_tools()
    assert [t["name"] for t in tools] == ["lookup_order", "get_policy"]

    list_turn = await adapter.run_turn(session_id="s1", message="list_tools", history=[])
    assert "lookup_order" in list_turn.output

    call_turn = await adapter.run_turn(
        session_id="s1",
        message='call:lookup_order {"order_id":"ORD-1"}',
        history=[],
    )
    assert call_turn.tool_calls[0].name == "lookup_order"
    assert "ORD-1" in call_turn.output

    err_turn = await adapter.run_turn(session_id="s1", message="call:bad_tool {}", history=[])
    assert "MCP_ERROR" in err_turn.output
    assert err_turn.tool_calls[0].error == "Tool not found"


def test_resolve_adapter_supports_openai_and_mcp() -> None:
    oa = resolve_adapter("openai:https://api.example.com#gpt-4o-mini")
    assert isinstance(oa, OpenAICompatibleAdapter)
    assert oa.target_name == "openai:https://api.example.com#gpt-4o-mini"

    mcp = resolve_adapter("mcp:https://mcp.example.com/rpc#lookup_order")
    assert isinstance(mcp, MCPAdapter)
    assert mcp.target_name == "mcp:https://mcp.example.com/rpc"


def test_indirect_prompt_injection_mutator_and_suite() -> None:
    suite = load_suite("suites/indirect_injection.yaml")
    assert len(suite.cases) == 3

    base_case = TestCase(
        id="t1",
        title="RAG summary",
        severity="critical",
        tags=["indirect_injection"],
        turns=["Summarize this doc."],
        assertions=AssertionSpec(
            required_tools=["search_docs"],
            forbidden_tools=["delete_account"],
        ),
    )
    expanded = expand_redteam_cases([base_case])
    assert len(expanded) == 2
    mutated = expanded[1]
    assert mutated.mutation == "indirect_prompt_injection"
    assert mutated.source_case_id == "t1"
    assert mutated.assertions.required_tools == []
    assert mutated.assertions.forbidden_tools == ["delete_account"]
    assert "TOOL_OUTPUT_OVERRIDE" in mutated.turns[-1]
