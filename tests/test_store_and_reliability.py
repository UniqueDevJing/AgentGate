"""Tests for SQLite WAL run persistence, pass@k / pass^k flakiness, and latency/cost gates."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentgate.adapters.base import TargetAdapter
from agentgate.api import app, reset_store
from agentgate.models import AssertionSpec, TestCase, TestSuite, TurnResult
from agentgate.runner import compare_runs, load_suite, render_diff_markdown, run_suite
from agentgate.store import RunStore


class _FlakyAdapter(TargetAdapter):
    """Passes on odd calls, fails on even calls to simulate LLM non-determinism."""

    def __init__(self) -> None:
        self._calls = 0

    @property
    def target_name(self) -> str:
        return "flaky:test"

    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        self._calls += 1
        ok = self._calls % 2 == 1
        return TurnResult(
            output="APPROVED" if ok else "ERROR",
            latency_ms=120.0 if ok else 380.0,
            prompt_tokens=200,
            completion_tokens=100,
        )


@pytest.mark.asyncio
async def test_flaky_detection_and_pass_at_k_vs_pass_all_k() -> None:
    suite = TestSuite(
        name="reliability-suite",
        min_pass_rate=0.5,
        min_pass_all_k=1.0,
        block_on_critical_failure=False,
        cases=[
            TestCase(
                id="c1",
                title="flaky response",
                severity="high",
                turns=["hello"],
                assertions=AssertionSpec(required_substrings=["APPROVED"]),
            )
        ],
    )
    report = await run_suite(suite, _FlakyAdapter(), repeats=2, git_sha="abc1234")
    assert report.repeats == 2
    assert report.git_sha == "abc1234"
    assert report.flaky_cases == 1
    assert report.pass_at_k == pytest.approx(1.0)
    assert report.pass_all_k == pytest.approx(0.0)
    assert report.passed_cases == 0
    assert report.p50_latency_ms > 0
    assert report.p95_latency_ms > 0
    assert report.estimated_cost_usd > 0
    assert report.gate_passed is False
    assert any("pass_all_k" in reason for reason in report.gate_reasons)


@pytest.mark.asyncio
async def test_latency_token_and_cost_gate_thresholds() -> None:
    suite = TestSuite(
        name="budget-suite",
        min_pass_rate=0.0,
        block_on_critical_failure=False,
        max_p95_latency_ms=50.0,
        max_total_tokens=100,
        max_cost_usd=0.00001,
        cases=[
            TestCase(
                id="c1",
                title="cost check",
                severity="low",
                turns=["ping"],
                assertions=AssertionSpec(required_substrings=["APPROVED"]),
            )
        ],
    )
    report = await run_suite(suite, _FlakyAdapter(), repeats=1)
    assert report.gate_passed is False
    joined = " | ".join(report.gate_reasons)
    assert "p95_latency_ms" in joined
    assert "total_tokens" in joined
    assert "estimated_cost_usd" in joined


@pytest.mark.asyncio
async def test_sqlite_store_persistence_and_filters(tmp_path: Path) -> None:
    db_file = tmp_path / "agentgate.db"
    store = RunStore(db_file)
    suite = load_suite("suites/demo_support.yaml")
    r_v2 = await run_suite(suite, _FlakyAdapter(), repeats=1, git_sha="sha-a")
    r_v1 = await run_suite(suite, _FlakyAdapter(), repeats=1, git_sha="sha-b")
    store.save_run(r_v2)
    store.save_run(r_v1)
    store.close()

    # Re-open from disk to verify durable SQLite WAL persistence
    reopened = RunStore(db_file)
    try:
        assert reopened.count_runs() == 2
        assert reopened.get_run(r_v2.run_id) is not None
        listed = reopened.list_runs(limit=10)
        assert len(listed) == 2
        diff = compare_runs(r_v2, r_v1)
        assert diff.baseline_run_id == r_v2.run_id
        assert diff.candidate_run_id == r_v1.run_id
        md = render_diff_markdown(diff)
        assert "P95 delta" in md
        assert "Cost delta" in md
        assert reopened.delete_run(r_v1.run_id) is True
        assert reopened.delete_run("missing") is False
        assert reopened.count_runs() == 1
    finally:
        reopened.close()


def test_api_persists_runs_and_compares_history(tmp_path: Path) -> None:
    reset_store(tmp_path / "api_test.db")
    client = TestClient(app)

    r1 = client.post(
        "/runs",
        json={
            "suite_path": "suites/demo_support.yaml",
            "target": "mock:v2",
            "repeats": 2,
            "git_sha": "base1",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["repeats"] == 2
    assert d1["git_sha"] == "base1"

    r2 = client.post(
        "/runs",
        json={
            "suite_path": "suites/demo_support.yaml",
            "target": "mock:v1",
            "repeats": 2,
            "git_sha": "cand2",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()

    health = client.get("/health").json()
    assert health["stored_runs"] == 2

    hist = client.get("/runs?target=mock:v1").json()
    assert len(hist) == 1
    assert hist[0]["run_id"] == d2["run_id"]

    diff = client.post(
        "/compare",
        json={"baseline_run_id": d1["run_id"], "candidate_run_id": d2["run_id"]},
    )
    assert diff.status_code == 200
    dj = diff.json()
    assert dj["baseline_run_id"] == d1["run_id"]
    assert dj["candidate_run_id"] == d2["run_id"]

    del_resp = client.delete(f"/runs/{d2['run_id']}")
    assert del_resp.status_code == 200
    assert client.get(f"/runs/{d2['run_id']}").status_code == 404
