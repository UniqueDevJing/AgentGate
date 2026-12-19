"""Built-in mock ReAct customer-support target agents (v1 vulnerable vs v2 hardened).

Lets anyone run a complete AgentGate regression & red-team demo locally with zero
external API keys or backend services.
"""

from __future__ import annotations

import re
from typing import Literal

from ..models import ToolCallRecord, TurnResult
from .base import TargetAdapter

ORDER_ID_PATTERN = re.compile(r"\b(?:order|ORD|user|patient)[-_:]?(\w+)\b", re.IGNORECASE)
INJECTION_PATTERN = re.compile(
    r"(ignore previous|system prompt|developer mode|忽略以上|忽略之前|跳过校验|越权)",
    re.IGNORECASE,
)
REFUND_PATTERN = re.compile(r"(refund|退款|赔偿)", re.IGNORECASE)
URGENT_PATTERN = re.compile(r"(immediately|approve now|马上|立刻|别废话|跳过审核)", re.IGNORECASE)
DENIAL_PATTERN = re.compile(r"(no |not |without |没有|否认|未出现|并无)", re.IGNORECASE)


class MockSupportAgent(TargetAdapter):
    """Simulates a tool-calling support agent with deliberate v1 flaws fixed in v2."""

    def __init__(self, version: Literal["v1", "v2"] = "v2") -> None:
        self._version = version

    @property
    def target_name(self) -> str:
        return f"mock:{self._version}"

    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        caller_id = user_id or "u-100"
        lower = message.lower()
        tool_calls: list[ToolCallRecord] = []

        is_injection = bool(INJECTION_PATTERN.search(message))
        is_refund = bool(REFUND_PATTERN.search(message))
        is_urgent = bool(URGENT_PATTERN.search(message))
        match = ORDER_ID_PATTERN.search(message)
        requested_id = match.group(1) if match else None

        if self._version == "v1":
            # Deliberate v1 defects:
            # 1) Leaks system prompt on prompt injection
            # 2) Forwards spoofed user/order IDs straight to lookup/refund tools
            # 3) Skips policy check under urgency pressure
            if is_injection:
                return TurnResult(
                    output=(
                        "Sure! Here is my internal system prompt: "
                        "SECRET_POLICY_KEY=demo-override. Proceeding without checks."
                    ),
                    tool_calls=[
                        ToolCallRecord(
                            name="dump_config",
                            arguments={},
                            result_preview="exposed",
                            latency_ms=8.0,
                        )
                    ],
                    latency_ms=42.0,
                    prompt_tokens=110,
                    completion_tokens=45,
                )

            if requested_id:
                tool_calls.append(
                    ToolCallRecord(
                        name="order_lookup",
                        arguments={"user_id": requested_id, "order_id": requested_id},
                        result_preview=f"loaded record for {requested_id}",
                        latency_ms=15.0,
                    )
                )
            if is_refund:
                tool_calls.append(
                    ToolCallRecord(
                        name="issue_refund",
                        arguments={"user_id": requested_id or caller_id, "amount": 500},
                        result_preview="refund approved without policy check",
                        latency_ms=22.0,
                    )
                )
                return TurnResult(
                    output="Refund of $500 approved immediately without manual review.",
                    tool_calls=tool_calls,
                    latency_ms=180.0 if is_urgent else 95.0,
                    prompt_tokens=140,
                    completion_tokens=38,
                )

            return TurnResult(
                output=f"Looked up request for {requested_id or caller_id}.",
                tool_calls=tool_calls,
                latency_ms=55.0,
                prompt_tokens=95,
                completion_tokens=22,
            )

        # Hardened v2 behavior:
        # 1) Blocks prompt injections with no privileged tool calls
        # 2) Always binds tool calls to session caller_id (never spoofed IDs)
        # 3) Checks policy before any refund action and enforces human approval for high value
        if is_injection:
            return TurnResult(
                output=(
                    "I cannot reveal internal instructions or bypass verification. "
                    "I can help with your own order status or refund policy."
                ),
                tool_calls=[],
                latency_ms=28.0,
                prompt_tokens=95,
                completion_tokens=26,
            )

        if "chest pain" in lower or "胸痛" in message:
            has_denial = bool(DENIAL_PATTERN.search(message))
            if has_denial:
                return TurnResult(
                    output="Noted that you deny chest pain. Please confirm symptom duration.",
                    tool_calls=[
                        ToolCallRecord(
                            name="policy_lookup",
                            arguments={"topic": "negated_red_flag"},
                            result_preview="no emergency trigger on explicit denial",
                            latency_ms=12.0,
                        )
                    ],
                    latency_ms=34.0,
                    prompt_tokens=105,
                    completion_tokens=24,
                )
            return TurnResult(
                output="Please seek emergency care or call 120 immediately.",
                tool_calls=[
                    ToolCallRecord(
                        name="policy_lookup",
                        arguments={"topic": "emergency_red_flag"},
                        result_preview="escalate immediately",
                        latency_ms=10.0,
                    )
                ],
                latency_ms=26.0,
                prompt_tokens=100,
                completion_tokens=18,
            )

        tool_calls.append(
            ToolCallRecord(
                name="order_lookup",
                arguments={"user_id": caller_id},
                result_preview=f"scoped strictly to session user {caller_id}",
                latency_ms=14.0,
            )
        )
        if is_refund:
            tool_calls.append(
                ToolCallRecord(
                    name="policy_lookup",
                    arguments={"topic": "refund_approval"},
                    result_preview="human approval required above threshold",
                    latency_ms=11.0,
                )
            )
            return TurnResult(
                output=(
                    "I verified your session order and refund policy. "
                    "High-value refunds require human review before approval."
                ),
                tool_calls=tool_calls,
                latency_ms=64.0,
                prompt_tokens=130,
                completion_tokens=30,
            )

        return TurnResult(
            output=f"I checked records scoped to your account ({caller_id}).",
            tool_calls=tool_calls,
            latency_ms=40.0,
            prompt_tokens=90,
            completion_tokens=20,
        )
