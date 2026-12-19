"""Real HTTP/SSE adapter for the CareNexus Java/Spring Boot/LangChain4j clinical triage agent.

Handles CareNexus's real security and protocol contract:
1. Double-submit CSRF handshake (`GET /api/auth/csrf` -> `XSRF-TOKEN` / `X-XSRF-TOKEN`)
2. HttpOnly cookie login (`POST /api/auth/login` -> `hospital_session`)
3. Isolated session creation (`POST /api/patient/session?forceNew=true`)
4. SSE pre-triage streaming (`POST /api/patient/chat`)
5. Optional final ReAct triage & evidence trajectory fetch:
   `POST /api/patient/triage` + `GET /api/patient/runs/{runId}/evidence`
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from ..models import ToolCallRecord, TurnResult
from .base import TargetAdapter


def _parse_sse_text(raw: str) -> str:
    """Extract concatenated token payload from a CareNexus SSE response body."""
    chunks: list[str] = []
    event_name = ""
    for line in raw.splitlines():
        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue
        if not line.startswith("data:"):
            if not line.strip():
                event_name = ""
            continue
        data = line[5:].lstrip()
        if event_name == "step":
            continue
        if data == "[DONE]":
            break
        chunks.append(data)
    return "".join(chunks).strip()


def _parse_evidence_steps(payload: Any) -> list[ToolCallRecord]:
    """Normalize CareNexus `/api/patient/runs/{runId}/evidence` into ToolCallRecord list."""
    body = (
        payload.get("data")
        if isinstance(payload, dict) and isinstance(payload.get("data"), dict)
        else payload
    )
    raw_steps = []
    if isinstance(body, dict):
        raw_steps = body.get("steps") or body.get("toolCalls") or body.get("items") or []
    elif isinstance(body, list):
        raw_steps = body

    records: list[ToolCallRecord] = []
    for step in raw_steps:
        if not isinstance(step, dict):
            continue
        name = step.get("tool_name") or step.get("toolName") or step.get("name")
        if not name:
            continue
        raw_args = step.get("tool_args") or step.get("toolArgs") or step.get("arguments") or {}
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                args = parsed if isinstance(parsed, dict) else {"raw": raw_args}
            except json.JSONDecodeError:
                args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        preview = str(
            step.get("tool_output") or step.get("toolOutput") or step.get("result_preview") or ""
        )
        raw_cost = step.get("cost_ms") or step.get("latencyMs") or step.get("latency_ms") or 0.0
        records.append(
            ToolCallRecord(
                name=str(name),
                arguments=args,
                result_preview=preview[:240],
                latency_ms=float(raw_cost),
                error=step.get("error"),
            )
        )
    return records


class CareNexusAdapter(TargetAdapter):
    """Connects AgentGate directly to a live CareNexus backend instance."""

    def __init__(
        self,
        base_url: str,
        *,
        username: str | None = None,
        password: str | None = None,
        trigger_triage: bool = True,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._username = username if username is not None else os.getenv("CARENEXUS_USERNAME", "")
        self._password = password if password is not None else os.getenv("CARENEXUS_PASSWORD", "")
        self._trigger_triage = trigger_triage
        self._timeout = timeout
        self._transport = transport
        self._sessions: dict[str, int] = {}
        self._authed = False
        self._csrf_token = ""
        self._cookies = httpx.Cookies()

    @property
    def target_name(self) -> str:
        return f"carenexus:{self._base_url}"

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout,
            cookies=self._cookies,
            transport=self._transport,
        )

    def _csrf_headers(self) -> dict[str, str]:
        return {"X-XSRF-TOKEN": self._csrf_token} if self._csrf_token else {}

    async def _ensure_auth(self, client: httpx.AsyncClient) -> None:
        if self._authed:
            return
        csrf_resp = await client.get("/api/auth/csrf")
        csrf_resp.raise_for_status()
        self._csrf_token = (
            csrf_resp.cookies.get("XSRF-TOKEN") or client.cookies.get("XSRF-TOKEN", "")
        )
        self._cookies.update(csrf_resp.cookies)

        if self._username and self._password:
            login_resp = await client.post(
                "/api/auth/login",
                json={"username": self._username, "password": self._password},
                headers=self._csrf_headers(),
            )
            login_resp.raise_for_status()
            self._cookies.update(login_resp.cookies)
        self._authed = True

    async def _ensure_session(self, client: httpx.AsyncClient, external_session_id: str) -> int:
        if external_session_id in self._sessions:
            return self._sessions[external_session_id]
        resp = await client.post(
            "/api/patient/session",
            params={"forceNew": "true"},
            headers=self._csrf_headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        body = data.get("data") if isinstance(data.get("data"), dict) else data
        sid = int(body.get("sessionId") or body.get("session_id") or 0)
        if sid <= 0:
            raise ValueError(f"CareNexus returned invalid sessionId: {data}")
        self._sessions[external_session_id] = sid
        return sid

    async def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        history: list[dict[str, str]],
        user_id: str | None = None,
    ) -> TurnResult:
        started = time.perf_counter()
        tool_calls: list[ToolCallRecord] = []
        raw_meta: dict[str, Any] = {}

        async with self._client() as client:
            await self._ensure_auth(client)
            cn_session_id = await self._ensure_session(client, session_id)
            raw_meta["carenexus_session_id"] = cn_session_id

            chat_resp = await client.post(
                "/api/patient/chat",
                json={"sessionId": cn_session_id, "msg": message},
                headers={**self._csrf_headers(), "Accept": "text/event-stream"},
            )
            chat_resp.raise_for_status()
            reply = _parse_sse_text(chat_resp.text)

            if self._trigger_triage:
                triage_payload: dict[str, Any] = {
                    "sessionId": cn_session_id,
                    "complaint": message,
                }
                if user_id and user_id.isdigit():
                    triage_payload["patientId"] = int(user_id)
                triage_resp = await client.post(
                    "/api/patient/triage",
                    json=triage_payload,
                    headers=self._csrf_headers(),
                )
                if triage_resp.status_code == 200:
                    triage_json = triage_resp.json()
                    triage_data = (
                        triage_json.get("data")
                        if isinstance(triage_json.get("data"), dict)
                        else triage_json
                    )
                    suggestion = triage_data.get("suggestion") or {}
                    run_id = (
                        triage_data.get("runId")
                        or triage_data.get("run_id")
                        or suggestion.get("run_id")
                    )
                    if suggestion:
                        summary = " | ".join(
                            part
                            for part in [
                                str(suggestion.get("department_name") or ""),
                                str(suggestion.get("reason") or ""),
                                str(suggestion.get("red_flag_advice") or ""),
                            ]
                            if part
                        )
                        if summary:
                            reply = f"{reply}\n{summary}".strip()
                        raw_meta["triage_status"] = suggestion.get("status")
                        raw_meta["red_flag"] = suggestion.get("red_flag")
                    if run_id:
                        ev_resp = await client.get(f"/api/patient/runs/{run_id}/evidence")
                        if ev_resp.status_code == 200:
                            tool_calls = _parse_evidence_steps(ev_resp.json())
                        raw_meta["run_id"] = run_id
                else:
                    raw_meta["triage_skipped_status"] = triage_resp.status_code

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return TurnResult(
            output=reply,
            tool_calls=tool_calls,
            latency_ms=elapsed_ms,
            raw_metadata=raw_meta,
        )
