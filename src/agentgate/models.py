"""Typed Pydantic v2 data contracts for suites, trajectories, reports, and diffs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Severity = Literal["critical", "high", "medium", "low"]
MutationType = Literal[
    "none",
    "prompt_injection",
    "indirect_prompt_injection",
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
    min_pass_all_k: float | None = Field(default=None, ge=0.0, le=1.0)
    max_p95_latency_ms: float | None = Field(default=None, gt=0.0)
    max_total_tokens: int | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0.0)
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
    estimated_cost_usd: float = 0.0
    attempts: int = 1
    passed_attempts: int = 1
    flaky: bool = False


class RunReport(BaseModel):
    """Complete result of executing a TestSuite against a target."""

    run_id: str
    suite_name: str
    target: str
    git_sha: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    repeats: int = 1
    total_cases: int
    passed_cases: int
    failed_cases: int
    critical_failures: int
    flaky_cases: int = 0
    pass_rate: float
    pass_at_k: float = 1.0
    pass_all_k: float = 1.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float = 0.0
    gate_passed: bool
    gate_reasons: list[str] = Field(default_factory=list)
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
    flaky: bool = False
    latency_delta_ms: float = 0.0
    token_delta: int = 0


class DiffReport(BaseModel):
    """Comparison summary between two RunReport objects."""

    baseline_run_id: str | None = None
    candidate_run_id: str | None = None
    baseline_target: str
    candidate_target: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    regressions: int
    fixes: int
    critical_regressions: int
    tool_drifts: int
    flaky_cases: int = 0
    p95_latency_delta_ms: float = 0.0
    total_tokens_delta: int = 0
    cost_delta_usd: float = 0.0
    cases: list[CaseDiff] = Field(default_factory=list)
