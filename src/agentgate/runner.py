"""Multi-turn execution runner, A/B trajectory diff engine, and PR Markdown formatter."""

from __future__ import annotations

import math
import uuid
from pathlib import Path

import yaml

from .adapters.base import TargetAdapter
from .adapters.carenexus_adapter import CareNexusAdapter
from .adapters.http_adapter import HttpTargetAdapter
from .adapters.mock_agent import MockSupportAgent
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
    """Create a TargetAdapter from a target URI (mock:v1, mock:v2, carenexus:http://..., http://...)."""
    if target == "mock:v1":
        return MockSupportAgent(version="v1")
    if target == "mock:v2":
        return MockSupportAgent(version="v2")
    if target.startswith("carenexus:"):
        return CareNexusAdapter(target.removeprefix("carenexus:"))
    if target.startswith("http://") or target.startswith("https://"):
        return HttpTargetAdapter(target)
    raise ValueError(f"Unsupported target URI: {target}")


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * 0.95) - 1))
    return round(ordered[idx], 2)


async def run_suite(
    suite: TestSuite,
    adapter: TargetAdapter,
    *,
    redteam: bool = False,
) -> RunReport:
    """Execute every scenario in a suite and compute pass rate, P95 latency, and gate verdict."""
    cases_to_run = expand_redteam_cases(suite.cases) if redteam else list(suite.cases)
    results: list[CaseResult] = []

    for case in cases_to_run:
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
        passed = all(a.passed for a in assertion_results)
        total_latency = round(sum(t.latency_ms for t in turns_out), 2)
        total_tokens = sum(t.prompt_tokens + t.completion_tokens for t in turns_out)

        results.append(
            CaseResult(
                case_id=case.id,
                source_case_id=case.source_case_id,
                title=case.title,
                severity=case.severity,
                mutation=case.mutation,
                passed=passed,
                assertions=assertion_results,
                turns=turns_out,
                total_latency_ms=total_latency,
                total_tokens=total_tokens,
            )
        )

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    critical_failures = sum(1 for r in results if not r.passed and r.severity == "critical")
    pass_rate = round(passed_count / total, 4) if total else 0.0
    gate_passed = pass_rate >= suite.min_pass_rate and (
        not suite.block_on_critical_failure or critical_failures == 0
    )

    return RunReport(
        run_id=uuid.uuid4().hex[:12],
        suite_name=suite.name,
        target=adapter.target_name,
        total_cases=total,
        passed_cases=passed_count,
        failed_cases=total - passed_count,
        critical_failures=critical_failures,
        pass_rate=pass_rate,
        p95_latency_ms=_p95([r.total_latency_ms for r in results]),
        total_tokens=sum(r.total_tokens for r in results),
        gate_passed=gate_passed,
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
            )
        )

    return DiffReport(
        baseline_target=baseline.target,
        candidate_target=candidate.target,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        pass_rate_delta=round(candidate.pass_rate - baseline.pass_rate, 4),
        regressions=regressions,
        fixes=fixes,
        critical_regressions=critical_regressions,
        tool_drifts=tool_drifts,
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
            f"| **Fixes**: `{diff.fixes}` | **Tool drifts**: `{diff.tool_drifts}`"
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
