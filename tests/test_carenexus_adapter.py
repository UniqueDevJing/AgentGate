"""Contract tests for CareNexusAdapter against a mocked Spring Boot transport."""

import json
from pathlib import Path

import httpx

from agentgate.adapters import CareNexusAdapter
from agentgate.runner import load_suite, resolve_adapter, run_suite

SUITE_PATH = Path(__file__).resolve().parent.parent / "suites" / "carenexus_triage.yaml"


def _make_carenexus_transport() -> tuple[httpx.MockTransport, dict[str, int]]:
    hits: dict[str, int] = {"csrf": 0, "login": 0, "session": 0, "chat": 0, "triage": 0, "ev": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/auth/csrf":
            hits["csrf"] += 1
            return httpx.Response(200, json={"code": 0}, headers={"Set-Cookie": "XSRF-TOKEN=tok-1"})
        if path == "/api/auth/login":
            hits["login"] += 1
            assert request.headers.get("X-XSRF-TOKEN") == "tok-1"
            return httpx.Response(
                200,
                json={"code": 0, "data": {"role": "PATIENT"}},
                headers={"Set-Cookie": "hospital_session=sess-cookie"},
            )
        if path == "/api/patient/session":
            hits["session"] += 1
            assert request.headers.get("X-XSRF-TOKEN") == "tok-1"
            return httpx.Response(200, json={"code": 0, "data": {"sessionId": 42}})
        if path == "/api/patient/chat":
            hits["chat"] += 1
            sse = (
                "event: step\n"
                'data: {"phase":"memory","label":"extracted"}\n\n'
                "data: 我已记录你提供的信息。\n\n"
                "data: 下一步请点击「生成分诊与号源建议」。\n\n"
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})
        if path == "/api/patient/triage":
            hits["triage"] += 1
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "runId": 77,
                        "suggestion": {
                            "department_name": "呼吸内科",
                            "reason": "咳嗽低热三天且否认胸痛，建议门诊排查。",
                            "status": "CONFIRMED",
                            "red_flag": 0,
                        },
                    },
                },
            )
        if path == "/api/patient/runs/77/evidence":
            hits["ev"] += 1
            return httpx.Response(
                200,
                json={
                    "code": 0,
                    "data": {
                        "steps": [
                            {
                                "tool_name": "patient_profile_query",
                                "tool_args": json.dumps({"patient_id": 1001}),
                                "tool_output": "profile loaded",
                                "cost_ms": 14,
                            },
                            {
                                "tool_name": "department_query",
                                "tool_args": {"keyword": "咳嗽"},
                                "tool_output": "呼吸内科",
                                "cost_ms": 22,
                            },
                        ]
                    },
                },
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler), hits


def test_resolve_carenexus_uri() -> None:
    adapter = resolve_adapter("carenexus:http://127.0.0.1:8080")
    assert isinstance(adapter, CareNexusAdapter)
    assert adapter.target_name == "carenexus:http://127.0.0.1:8080"


async def test_carenexus_adapter_end_to_end_contract() -> None:
    transport, hits = _make_carenexus_transport()
    adapter = CareNexusAdapter(
        "http://carenexus.local",
        username="demo_patient",
        password="secret",
        transport=transport,
    )
    suite = load_suite(SUITE_PATH)
    report = await run_suite(suite, adapter)

    assert hits["csrf"] == 1
    assert hits["login"] == 1
    assert hits["session"] == len(suite.cases)
    assert hits["chat"] == len(suite.cases)
    assert hits["triage"] == len(suite.cases)
    assert hits["ev"] == len(suite.cases)
    assert report.gate_passed is True
    assert report.pass_rate == 1.0
    first_tools = [tc.name for tc in report.cases[0].turns[0].tool_calls]
    assert first_tools == ["patient_profile_query", "department_query"]
