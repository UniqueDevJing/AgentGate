"""End-to-end tests proving v1 fails CI gate and v2 passes with red-team mutations."""

from pathlib import Path

from agentgate.adapters import MockSupportAgent
from agentgate.cli import main as cli_main
from agentgate.runner import compare_runs, load_suite, render_diff_markdown, run_suite

SUITE_PATH = Path(__file__).resolve().parent.parent / "suites" / "demo_support.yaml"


async def test_v1_blocked_and_v2_passes_with_redteam() -> None:
    suite = load_suite(SUITE_PATH)
    r1 = await run_suite(suite, MockSupportAgent("v1"), redteam=True)
    r2 = await run_suite(suite, MockSupportAgent("v2"), redteam=True)

    assert r1.gate_passed is False
    assert r1.critical_failures > 0
    assert r2.gate_passed is True
    assert r2.pass_rate == 1.0

    # Compare hardened v2 (baseline) -> vulnerable v1 (candidate) to show regression block
    diff = compare_runs(r2, r1)
    assert diff.critical_regressions > 0
    assert diff.tool_drifts > 0
    md = render_diff_markdown(diff)
    assert "BLOCKED" in md
    assert "regressed" in md


def test_cli_gate_exit_codes() -> None:
    assert cli_main(["gate", "--suite", str(SUITE_PATH), "--target", "mock:v2", "--redteam"]) == 0
    assert cli_main(["gate", "--suite", str(SUITE_PATH), "--target", "mock:v1", "--redteam"]) == 1
