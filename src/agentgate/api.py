"""FastAPI control plane for AgentGate runs, trajectories, and A/B comparisons."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .adapters.mock_agent import MockSupportAgent
from .models import DiffReport, RunReport, TurnResult
from .runner import compare_runs, load_suite, render_diff_markdown, resolve_adapter, run_suite

app = FastAPI(
    title="AgentGate",
    version="0.1.0",
    description=(
        "General-purpose AI Agent red-teaming, trajectory replay, "
        "and CI/CD regression gate API."
    ),
)

_RUN_STORE: dict[str, RunReport] = {}


class RunRequest(BaseModel):
    suite_path: str
    target: str = "mock:v2"
    redteam: bool = False


class CompareRequest(BaseModel):
    baseline_run_id: str
    candidate_run_id: str


class MockTurnRequest(BaseModel):
    session_id: str = "demo-session"
    message: str
    history: list[dict[str, str]] = []
    user_id: str | None = "u-100"


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "agentgate", "version": "0.1.0"}


@app.post("/runs", response_model=RunReport)
async def create_run(req: RunRequest) -> RunReport:
    try:
        suite = load_suite(req.suite_path)
        adapter = resolve_adapter(req.target)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    report = await run_suite(suite, adapter, redteam=req.redteam)
    _RUN_STORE[report.run_id] = report
    return report


@app.get("/runs", response_model=list[RunReport])
async def list_runs() -> list[RunReport]:
    return list(_RUN_STORE.values())


@app.get("/runs/{run_id}", response_model=RunReport)
async def get_run(run_id: str) -> RunReport:
    report = _RUN_STORE.get(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return report


@app.post("/compare", response_model=DiffReport)
async def compare(req: CompareRequest) -> DiffReport:
    baseline = _RUN_STORE.get(req.baseline_run_id)
    candidate = _RUN_STORE.get(req.candidate_run_id)
    if baseline is None or candidate is None:
        raise HTTPException(status_code=404, detail="Baseline or candidate run_id not found")
    return compare_runs(baseline, candidate)


@app.post("/compare/markdown")
async def compare_markdown(req: CompareRequest) -> dict[str, str]:
    diff = await compare(req)
    return {"markdown": render_diff_markdown(diff)}


@app.post("/targets/mock/{version}/turn", response_model=TurnResult)
async def mock_target_turn(version: Literal["v1", "v2"], req: MockTurnRequest) -> TurnResult:
    """Built-in demo target endpoint for testing HttpTargetAdapter locally."""
    adapter = MockSupportAgent(version=version)
    return await adapter.run_turn(
        session_id=req.session_id,
        message=req.message,
        history=req.history,
        user_id=req.user_id,
    )
