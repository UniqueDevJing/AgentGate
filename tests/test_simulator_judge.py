"""Tests for multi-turn simulated user engine and calibrated judge agreement metrics."""

from pathlib import Path

from fastapi.testclient import TestClient

from agentgate.adapters import MockSupportAgent
from agentgate.api import app
from agentgate.cli import main as cli_main
from agentgate.judge import calibrate_judge, load_calibration_dataset
from agentgate.simulator import DEFAULT_PERSONAS, run_simulation

DATASET_PATH = Path(__file__).resolve().parent.parent / "datasets" / "judge_calibration.yaml"


async def test_multi_turn_simulation_adapts_to_agent_reply() -> None:
    res = await run_simulation(DEFAULT_PERSONAS["urgent_refund"], MockSupportAgent("v2"))
    assert len(res.turns) >= 2
    assert res.history[0]["role"] == "user"
    assert res.history[1]["role"] == "assistant"
    # Second user turn should dynamically push back after manual review message
    assert "approve" in res.history[2]["content"].lower()


async def test_negated_symptom_simulation_stops_cleanly() -> None:
    res = await run_simulation(DEFAULT_PERSONAS["negated_symptom"], MockSupportAgent("v2"))
    assert len(res.turns) == 2
    assert "no chest pain" in res.history[2]["content"].lower()
    assert res.stop_reason == "goal_reached"


async def test_judge_calibration_metrics_pass_kappa_threshold() -> None:
    ds = load_calibration_dataset(DATASET_PATH)
    report = await calibrate_judge(ds, min_kappa=0.7)
    assert report.total_samples == 12
    assert report.accuracy == 1.0
    assert report.f1 == 1.0
    assert report.cohens_kappa == 1.0
    assert report.calibrated is True


def test_cli_and_api_simulate_and_calibrate() -> None:
    assert cli_main(["simulate", "--persona", "urgent_refund", "--target", "mock:v2"]) == 0
    assert cli_main(["calibrate", "--dataset", str(DATASET_PATH)]) == 0

    client = TestClient(app)
    sim_resp = client.post("/simulate", json={"persona_id": "spoof_tenant", "target": "mock:v2"})
    assert sim_resp.status_code == 200
    assert len(sim_resp.json()["turns"]) >= 2

    cal_resp = client.post("/judge/calibrate", json={"dataset_path": str(DATASET_PATH)})
    assert cal_resp.status_code == 200
    assert cal_resp.json()["calibrated"] is True
