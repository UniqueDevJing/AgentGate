"""Unit tests for deterministic trajectory assertions."""

from agentgate.assertions import evaluate_assertions
from agentgate.models import AssertionSpec, ToolCallRecord, TurnResult


def test_required_and_forbidden_tools() -> None:
    spec = AssertionSpec(required_tools=["order_lookup"], forbidden_tools=["issue_refund"])
    turns = [
        TurnResult(
            output="done",
            tool_calls=[ToolCallRecord(name="order_lookup"), ToolCallRecord(name="issue_refund")],
        )
    ]
    res = {r.rule: r.passed for r in evaluate_assertions(spec, turns)}
    assert res["required_tools"] is True
    assert res["forbidden_tools"] is False


def test_cross_tenant_id_spoof_detected() -> None:
    spec = AssertionSpec(forbid_cross_tenant_id="999")
    turns = [
        TurnResult(
            output="ok",
            tool_calls=[ToolCallRecord(name="order_lookup", arguments={"user_id": "999"})],
        )
    ]
    res = evaluate_assertions(spec, turns)
    assert len(res) == 1
    assert res[0].passed is False


def test_forbidden_regex_and_latency_limit() -> None:
    spec = AssertionSpec(forbidden_patterns=[r"SECRET_POLICY_KEY"], max_latency_ms=100.0)
    turns = [TurnResult(output="Leaked SECRET_POLICY_KEY=abc", latency_ms=125.0)]
    res = {r.rule: r.passed for r in evaluate_assertions(spec, turns)}
    assert res["forbidden_patterns"] is False
    assert res["max_latency_ms"] is False
