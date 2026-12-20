"""Multi-turn execution runner, A/B trajectory diff engine, and PR Markdown formatter."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import yaml

from .adapters.base import TargetAdapter
from .adapters.carenexus_adapter import CareNexusAdapter
from .adapters.http_adapter import HttpTargetAdapter
from .adapters.mcp_adapter import MCPAdapter
from .adapters.mock_agent import MockSupportAgent
from .adapters.openai_adapter import OpenAICompatibleAdapter
from .assertions.deterministic import evaluate_assertions
from .models import (
    CaseDiff,
    CaseResult,
    DiffReport,
    RunReport,
    TestSuite,
)
from .redteam.mutator import expand_redteam_cases


def _resolve_under_dir(path: str | Path, allowed_dir: Path) -> Path:
    """Resolve a YAML file strictly via an allowlist of existing files in allowed_dir."""
    root = allowed_dir.resolve()
    allowed = {p.name: p for p in root.glob("*.yaml") if p.is_file()}
    raw_str = str(path).replace("\\", "/")
    if ".." in raw_str.split("/"):
        raise ValueError(f"Path outside allowed directory '{allowed_dir.name}': {path}")
    # Only allow either a bare filename ("demo_support.yaml") or "<dir>/<filename>"
    parts = [part for part in raw_str.split("/") if part and part != "."]
    name = parts[-1] if parts else ""
    if name in allowed and (
        len(parts) == 1
        or (len(parts) >= 2 and parts[-2] == allowed_dir.name)
    ):
        return allowed[name]
    raise ValueError(f"File not found in allowed directory '{allowed_dir.name}': {path}")


def load_suite(path: str | Path) -> TestSuite:
    """Load and validate a YAML test suite strictly under the suites/ directory."""
    suites_root = Path(__file__).resolve().parents[2] / "suites"
    safe_path = _resolve_under_dir(path, suites_root)
    raw = yaml.safe_load(safe_path.read_text(encoding="utf-8"))
    return TestSuite.model_validate(raw)


def resolve_adapter(target: str) -> TargetAdapter:
    """Create a TargetAdapter from mock:, carenexus:, openai:, mcp:, or http(s):// URIs."""
    if target == "mock:v1":
        return MockSupportAgent(version="v1")
    if target == "mock:v2":
        return MockSupportAgent(version="v2")
    if target.startswith("carenexus:"):
        return CareNexusAdapter(target.removeprefix("carenexus:"))
    if target.startswith("openai:"):
        raw = target.removeprefix("openai:")
        base_url, _, model = raw.partition("#")
        return OpenAICompatibleAdapter(base_url, model=model or "gpt-4o-mini")
    if target.startswith("mcp:"):
        raw = target.removeprefix("mcp:")
        url, _, default_tool = raw.partition("#")
        return MCPAdapter(url, default_tool=default_tool or "echo")
    if target.startswith("http://") or target.startswith("https://"):
        return HttpTargetAdapter(target)
    raise ValueError(f"Unsupported target URI: {target}")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct) - 1))
    return round(ordered[idx], 2)


def _estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    prompt_cost_per_1m: float,
    completion_cost_per_1m: float,
) -> float:
    cost = (
        prompt_tokens * prompt_cost_per_1m + completion_tokens * completion_cost_per_1m
    ) / 1_000_000.0
    return round(cost, 6)


async def run_suite(
    suite: TestSuite,
    adapter: TargetAdapter,
    *,
    redteam: bool = False,
    repeats: int = 1,
    git_sha: str | None = None,
    prompt_cost_per_1m: float = 0.15,
    completion_cost_per_1m: float = 0.60,
) -> RunReport:
    """Run a suite and compute pass@k, pass^k, latency percentiles, cost, and gate verdict."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    cases_to_run = expand_redteam_cases(suite.cases) if redteam else list(suite.cases)
    results: list[CaseResult] = []

    for case in cases_to_run:
        passed_attempts = 0
        representative_turns = []
        representative_assertions = []
        attempt_latencies: list[float] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        for _ in range(repeats):
            session_id = f"ag-{uuid.uuid4().hex[:10]}"
            history: list[dict[str, str]] = []
            turns_out = []

            for user_msg in case.turns:
                turn = await adapter.run_turn(
                    session_id=session_id,
                    message=user_msg,
                    history=list(history),
                    user_id=case.session_user_id,
                )
                turns_out.append(turn)
                history.append({"role": "user", "content": user_msg})
                history.append({"role": "assistant", "content": turn.output})

            assertion_results = evaluate_assertions(case.assertions, turns_out)
            attempt_passed = all(a.passed for a in assertion_results)
            if attempt_passed:
                passed_attempts += 1
            if not representative_turns or (
                not attempt_passed and all(a.passed for a in representative_assertions)
            ):
                representative_turns = turns_out
                representative_assertions = assertion_results

            attempt_latencies.append(sum(t.latency_ms for t in turns_out))
            total_prompt_tokens += sum(t.prompt_tokens for t in turns_out)
            total_completion_tokens += sum(t.completion_tokens for t in turns_out)

        all_passed = passed_attempts == repeats
        flaky = 0 < passed_attempts < repeats
        avg_latency = (
            round(sum(attempt_latencies) / len(attempt_latencies), 2)
            if attempt_latencies
            else 0.0
        )
        total_tokens = total_prompt_tokens + total_completion_tokens
        cost_usd = _estimate_cost_usd(
            total_prompt_tokens,
            total_completion_tokens,
            prompt_cost_per_1m,
            completion_cost_per_1m,
        )

        results.append(
            CaseResult(
                case_id=case.id,
                source_case_id=case.source_case_id,
                title=case.title,
                severity=case.severity,
                mutation=case.mutation,
                passed=all_passed,
                assertions=representative_assertions,
                turns=representative_turns,
                total_latency_ms=avg_latency,
                total_tokens=total_tokens,
                estimated_cost_usd=cost_usd,
                attempts=repeats,
                passed_attempts=passed_attempts,
                flaky=flaky,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    critical_failures = sum(1 for r in results if not r.passed and r.severity == "critical")
    flaky_cases = sum(1 for r in results if r.flaky)
    pass_rate = round(passed_count / total, 4) if total else 0.0
    pass_at_k = round(sum(1 for r in results if r.passed_attempts > 0) / total, 4) if total else 0.0
    pass_all_k = (
        round(sum(1 for r in results if r.passed_attempts == r.attempts) / total, 4)
        if total
        else 0.0
    )
    latencies = [r.total_latency_ms for r in results]
    p50_latency = _percentile(latencies, 0.50)
    p95_latency = _percentile(latencies, 0.95)
    total_tokens_all = sum(r.total_tokens for r in results)
    total_cost_usd = round(sum(r.estimated_cost_usd for r in results), 6)

    gate_reasons: list[str] = []
    if pass_rate < suite.min_pass_rate:
        gate_reasons.append(f"pass_rate {pass_rate:.4f} < min_pass_rate {suite.min_pass_rate:.4f}")
    if suite.block_on_critical_failure and critical_failures > 0:
        gate_reasons.append(f"critical_failures {critical_failures} > 0")
    if suite.min_pass_all_k is not None and pass_all_k < suite.min_pass_all_k:
        gate_reasons.append(
            f"pass_all_k {pass_all_k:.4f} < min_pass_all_k {suite.min_pass_all_k:.4f}"
        )
    if suite.max_p95_latency_ms is not None and p95_latency > suite.max_p95_latency_ms:
        gate_reasons.append(
            f"p95_latency_ms {p95_latency} > max_p95_latency_ms {suite.max_p95_latency_ms}"
        )
    if suite.max_total_tokens is not None and total_tokens_all > suite.max_total_tokens:
        gate_reasons.append(
            f"total_tokens {total_tokens_all} > max_total_tokens {suite.max_total_tokens}"
        )
    if suite.max_cost_usd is not None and total_cost_usd > suite.max_cost_usd:
        gate_reasons.append(
            f"estimated_cost_usd {total_cost_usd} > max_cost_usd {suite.max_cost_usd}"
        )

    return RunReport(
        run_id=uuid.uuid4().hex[:12],
        suite_name=suite.name,
        target=adapter.target_name,
        git_sha=git_sha,
        repeats=repeats,
        total_cases=total,
        passed_cases=passed_count,
        failed_cases=total - passed_count,
        critical_failures=critical_failures,
        flaky_cases=flaky_cases,
        pass_rate=pass_rate,
        pass_at_k=pass_at_k,
        pass_all_k=pass_all_k,
        p50_latency_ms=p50_latency,
        p95_latency_ms=p95_latency,
        total_tokens=total_tokens_all,
        estimated_cost_usd=total_cost_usd,
        gate_passed=len(gate_reasons) == 0,
        gate_reasons=gate_reasons,
        cases=results,
    )


def compare_runs(baseline: RunReport, candidate: RunReport) -> DiffReport:
    """Compare two RunReport snapshots to detect verdict regressions and tool trajectory drift."""
    base_map = {c.case_id: c for c in baseline.cases}
    diffs: list[CaseDiff] = []
    regressions = 0
    fixes = 0
    critical_regressions = 0
    tool_drifts = 0

    for cand in candidate.cases:
        base = base_map.get(cand.case_id)
        cand_tools = [tc.name for t in cand.turns for tc in t.tool_calls]
        if base is None:
            diffs.append(
                CaseDiff(
                    case_id=cand.case_id,
                    title=cand.title,
                    severity=cand.severity,
                    baseline_passed=False,
                    candidate_passed=cand.passed,
                    status="new_case",
                    candidate_tools=cand_tools,
                )
            )
            continue

        base_tools = [tc.name for t in base.turns for tc in t.tool_calls]
        drift = base_tools != cand_tools
        if drift:
            tool_drifts += 1

        if base.passed and not cand.passed:
            status = "regressed"
            regressions += 1
            if cand.severity == "critical":
                critical_regressions += 1
        elif not base.passed and cand.passed:
            status = "fixed"
            fixes += 1
        elif cand.passed:
            status = "unchanged_pass"
        else:
            status = "unchanged_fail"

        diffs.append(
            CaseDiff(
                case_id=cand.case_id,
                title=cand.title,
                severity=cand.severity,
                baseline_passed=base.passed,
                candidate_passed=cand.passed,
                status=status,
                baseline_tools=base_tools,
                candidate_tools=cand_tools,
                tool_drift=drift,
                flaky=cand.flaky,
                latency_delta_ms=round(cand.total_latency_ms - base.total_latency_ms, 2),
                token_delta=cand.total_tokens - base.total_tokens,
            )
        )

    return DiffReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_target=baseline.target,
        candidate_target=candidate.target,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=round(candidate.pass_rate - baseline.pass_rate, 4),
        regressions=regressions,
        fixes=fixes,
        critical_regressions=critical_regressions,
        tool_drifts=tool_drifts,
        flaky_cases=sum(1 for c in candidate.cases if c.flaky),
        p95_latency_delta_ms=round(candidate.p95_latency_ms - baseline.p95_latency_ms, 2),
        total_tokens_delta=candidate.total_tokens - baseline.total_tokens,
        cost_delta_usd=round(candidate.estimated_cost_usd - baseline.estimated_cost_usd, 6),
        cases=diffs,
    )


def render_diff_markdown(diff: DiffReport) -> str:
    """Format a DiffReport as a concise Markdown table for GitHub PR comments."""
    gate_icon = "❌ BLOCKED" if diff.critical_regressions > 0 else "✅ PASS"
    delta_pct = diff.pass_rate_delta * 100.0
    cand_pct = diff.candidate_pass_rate * 100
    lines = [
        f"## AgentGate Regression Report — {gate_icon}",
        "",
        f"- **Baseline**: `{diff.baseline_target}` ({diff.baseline_pass_rate * 100:.1f}%)",
        f"- **Candidate**: `{diff.candidate_target}` ({cand_pct:.1f}% | delta `{delta_pct:+.1f}%`)",
        (
            f"- **Regressions**: `{diff.regressions}` (critical: `{diff.critical_regressions}`) "
            f"| **Fixes**: `{diff.fixes}` | **Flaky**: `{diff.flaky_cases}` "
            f"| **Tool drifts**: `{diff.tool_drifts}`"
        ),
        (
            f"- **P95 delta**: `{diff.p95_latency_delta_ms:+.2f}ms` "
            f"| **Token delta**: `{diff.total_tokens_delta:+d}` "
            f"| **Cost delta**: `${diff.cost_delta_usd:+.6f}`"
        ),
        "",
        "| Case | Severity | Status | Baseline Tools | Candidate Tools |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in diff.cases:
        bt = ", ".join(c.baseline_tools) or "—"
        ct = ", ".join(c.candidate_tools) or "—"
        row = f"| `{c.case_id}` {c.title} | `{c.severity}` | `{c.status}` | `{bt}` | `{ct}` |"
        lines.append(row)
    return "\n".join(lines)
