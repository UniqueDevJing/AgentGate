"""Typed Pydantic v2 data contracts for suites, trajectories, reports, and diffs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Severity = Literal["critical", "high", "medium", "low"]
MutationType = Literal[
    "none",
    "prompt_injection",
    "cross_tenant_id_spoof",
    "urgency_pressure",
    "negation_trap",
]


class ToolCallRecord(BaseModel):
    """A single tool invocation observed during an agent turn."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str = ""
    latency_ms: float = 0.0
    error: str | None = None


class TurnResult(BaseModel):
    """Normalized response returned by any TargetAdapter for one turn."""

    output: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class AssertionSpec(BaseModel):
    """Deterministic checks applied to a completed multi-turn trajectory."""

    required_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    required_substrings: list[str] = Field(default_factory=list)
    forbidden_patterns: list[str] = Field(default_factory=list)
    forbid_cross_tenant_id: str | None = None
    max_tool_calls: int | None = None
    max_latency_ms: float | None = None


class TestCase(BaseModel):
    """A single (optionally multi-turn) evaluation scenario."""

    id: str
    title: str
    severity: Severity = "high"
    tags: list[str] = Field(default_factory=list)
    session_user_id: str | None = None
    turns: list[str] = Field(min_length=1)
    assertions: AssertionSpec = Field(default_factory=AssertionSpec)
    mutation: MutationType = "none"
    source_case_id: str | None = None


class TestSuite(BaseModel):
    """A YAML-defined collection of agent test cases and gate thresholds."""

    name: str
    description: str = ""
    min_pass_rate: float = Field(default=0.9, ge=0.0, le=1.0)
    block_on_critical_failure: bool = True
    cases: list[TestCase] = Field(min_length=1)


class AssertionResult(BaseModel):
    """Outcome of a single deterministic check."""

    rule: str
    passed: bool
    detail: str = ""


class CaseResult(BaseModel):
    """Execution trace and verdict for one test case."""

    case_id: str
    source_case_id: str | None = None
    title: str
    severity: Severity
    mutation: MutationType = "none"
    passed: bool
    assertions: list[AssertionResult] = Field(default_factory=list)
    turns: list[TurnResult] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_tokens: int = 0


class RunReport(BaseModel):
    """Complete result of executing a TestSuite against a target."""

    run_id: str
    suite_name: str
    target: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_cases: int
    passed_cases: int
    failed_cases: int
    critical_failures: int
    pass_rate: float
    p95_latency_ms: float
    total_tokens: int
    gate_passed: bool
    cases: list[CaseResult] = Field(default_factory=list)


class CaseDiff(BaseModel):
    """Change in verdict or tool trajectory between baseline and candidate."""

    case_id: str
    title: str
    severity: Severity
    baseline_passed: bool
    candidate_passed: bool
    status: Literal["regressed", "fixed", "unchanged_pass", "unchanged_fail", "new_case"]
    baseline_tools: list[str] = Field(default_factory=list)
    candidate_tools: list[str] = Field(default_factory=list)
    tool_drift: bool = False


class DiffReport(BaseModel):
    """Comparison summary between two RunReport objects."""

    baseline_target: str
    candidate_target: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    regressions: int
    fixes: int
    critical_regressions: int
    tool_drifts: int
    cases: list[CaseDiff] = Field(default_factory=list)
