"""FastAPI control plane smoke and comparison tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from agentgate.api import app

SUITE_PATH = str(Path(__file__).resolve().parent.parent / "suites" / "demo_support.yaml")


def test_health_and_run_compare_flow() -> None:
    client = TestClient(app)
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers.get("content-type", "")
    assert "AgentGate" in ui_resp.text
    assert client.get("/health").status_code == 200

    r_v2 = client.post(
        "/runs",
        json={"suite_path": SUITE_PATH, "target": "mock:v2", "redteam": True},
    )
    assert r_v2.status_code == 200
    v2_data = r_v2.json()
    assert v2_data["gate_passed"] is True

    r_v1 = client.post(
        "/runs",
        json={"suite_path": SUITE_PATH, "target": "mock:v1", "redteam": True},
    )
    assert r_v1.status_code == 200
    v1_data = r_v1.json()
    assert v1_data["gate_passed"] is False

    cmp_res = client.post(
        "/compare/markdown",
        json={"baseline_run_id": v2_data["run_id"], "candidate_run_id": v1_data["run_id"]},
    )
    assert cmp_res.status_code == 200
    assert "BLOCKED" in cmp_res.json()["markdown"]


def test_path_traversal_rejected() -> None:
    client = TestClient(app)
    bad_suite = client.post(
        "/runs",
        json={"suite_path": "../../etc/passwd", "target": "mock:v2"},
    )
    assert bad_suite.status_code == 400
    bad_ds = client.post(
        "/judge/calibrate",
        json={"dataset_path": "../../etc/passwd"},
    )
    assert bad_ds.status_code == 400
