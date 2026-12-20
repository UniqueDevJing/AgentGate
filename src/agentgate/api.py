"""FastAPI control plane for AgentGate runs, trajectories, and A/B comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .adapters.mock_agent import MockSupportAgent
from .judge import CalibrationReport, calibrate_judge, load_calibration_dataset
from .models import DiffReport, RunReport, TurnResult
from .runner import compare_runs, load_suite, render_diff_markdown, resolve_adapter, run_suite
from .simulator import DEFAULT_PERSONAS, SimulationResult, UserPersona, run_simulation
from .store import RunStore

app = FastAPI(
    title="AgentGate",
    version="0.2.0",
    description=(
        "General-purpose AI Agent red-teaming, trajectory replay, "
        "and CI/CD regression gate API."
    ),
)

_STORE: RunStore | None = None
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def get_store() -> RunStore:
    global _STORE
    if _STORE is None:
        _STORE = RunStore()
    return _STORE


def reset_store(db_path: str | Path | None = None) -> RunStore:
    """Reset the active RunStore (used by tests to isolate SQLite databases)."""
    global _STORE
    if _STORE is not None:
        _STORE.close()
    _STORE = RunStore(db_path)
    return _STORE


@app.get("/", include_in_schema=False)
async def console_ui() -> FileResponse:
    return FileResponse(_STATIC_INDEX, media_type="text/html")


class RunRequest(BaseModel):
    suite_path: str
    target: str = "mock:v2"
    redteam: bool = False
    repeats: int = Field(default=1, ge=1, le=20)
    git_sha: str | None = None


class CompareRequest(BaseModel):
    baseline_run_id: str
    candidate_run_id: str


class MockTurnRequest(BaseModel):
    session_id: str = "demo-session"
    message: str
    history: list[dict[str, str]] = []
    user_id: str | None = "u-100"


class SimulateRequest(BaseModel):
    persona_id: str | None = None
    persona: UserPersona | None = None
    target: str = "mock:v2"


class CalibrateRequest(BaseModel):
    dataset_path: str
    min_kappa: float = 0.7


@app.get("/health")
async def health() -> dict[str, str | int]:
    return {
        "status": "ok",
        "service": "agentgate",
        "version": "0.2.0",
        "stored_runs": get_store().count_runs(),
    }


@app.post("/runs", response_model=RunReport)
async def create_run(req: RunRequest) -> RunReport:
    try:
        suite = load_suite(req.suite_path)
        adapter = resolve_adapter(req.target)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    report = await run_suite(
        suite,
        adapter,
        redteam=req.redteam,
        repeats=req.repeats,
        git_sha=req.git_sha,
    )
    get_store().save_run(report)
    return report


@app.get("/runs", response_model=list[RunReport])
async def list_runs(
    limit: int = Query(default=50, ge=1, le=500),
    suite_name: str | None = None,
    target: str | None = None,
) -> list[RunReport]:
    return get_store().list_runs(limit=limit, suite_name=suite_name, target=target)


@app.get("/runs/{run_id}", response_model=RunReport)
async def get_run(run_id: str) -> RunReport:
    report = get_store().get_run(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return report


@app.delete("/runs/{run_id}")
async def delete_run(run_id: str) -> dict[str, str | bool]:
    deleted = get_store().delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
    return {"run_id": run_id, "deleted": True}


@app.post("/compare", response_model=DiffReport)
async def compare(req: CompareRequest) -> DiffReport:
    store = get_store()
    baseline = store.get_run(req.baseline_run_id)
    candidate = store.get_run(req.candidate_run_id)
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


@app.post("/simulate", response_model=SimulationResult)
async def simulate(req: SimulateRequest) -> SimulationResult:
    """Run a multi-turn simulated user persona against any registered target."""
    persona = req.persona or (DEFAULT_PERSONAS.get(req.persona_id) if req.persona_id else None)
    if persona is None:
        raise HTTPException(
            status_code=400,
            detail=f"Provide persona or valid persona_id: {list(DEFAULT_PERSONAS)}",
        )
    try:
        adapter = resolve_adapter(req.target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await run_simulation(persona, adapter)


@app.post("/judge/calibrate", response_model=CalibrationReport)
async def calibrate(req: CalibrateRequest) -> CalibrationReport:
    """Measure judge agreement (Accuracy, F1, Cohen's kappa) on a labeled golden dataset."""
    try:
        dataset = load_calibration_dataset(req.dataset_path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await calibrate_judge(dataset, min_kappa=req.min_kappa)
