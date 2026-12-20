"""Lightweight SQLite (WAL mode) persistence store for AgentGate run history."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from threading import Lock

from .models import RunReport

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    target TEXT NOT NULL,
    git_sha TEXT,
    created_at TEXT NOT NULL,
    repeats INTEGER NOT NULL DEFAULT 1,
    total_cases INTEGER NOT NULL,
    passed_cases INTEGER NOT NULL,
    failed_cases INTEGER NOT NULL,
    critical_failures INTEGER NOT NULL,
    flaky_cases INTEGER NOT NULL DEFAULT 0,
    pass_rate REAL NOT NULL,
    pass_at_k REAL NOT NULL DEFAULT 1.0,
    pass_all_k REAL NOT NULL DEFAULT 1.0,
    p50_latency_ms REAL NOT NULL DEFAULT 0.0,
    p95_latency_ms REAL NOT NULL DEFAULT 0.0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    gate_passed INTEGER NOT NULL,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_suite_target ON runs(suite_name, target);
"""


def default_db_path() -> Path:
    """Resolve the SQLite DB path from AGENTGATE_DB_PATH or default under data/."""
    env_path = os.environ.get("AGENTGATE_DB_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[2] / "data" / "agentgate.db"


class RunStore:
    """Thread-safe SQLite run history store with WAL journaling."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._raw_path = str(db_path) if db_path is not None else str(default_db_path())
        self._lock = Lock()
        if self._raw_path != ":memory:":
            Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._raw_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()

    def save_run(self, report: RunReport) -> None:
        payload = report.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, suite_name, target, git_sha, created_at,
                    repeats, total_cases, passed_cases, failed_cases,
                    critical_failures, flaky_cases, pass_rate, pass_at_k,
                    pass_all_k, p50_latency_ms, p95_latency_ms,
                    total_tokens, estimated_cost_usd, gate_passed, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_id,
                    report.suite_name,
                    report.target,
                    report.git_sha,
                    report.created_at,
                    report.repeats,
                    report.total_cases,
                    report.passed_cases,
                    report.failed_cases,
                    report.critical_failures,
                    report.flaky_cases,
                    report.pass_rate,
                    report.pass_at_k,
                    report.pass_all_k,
                    report.p50_latency_ms,
                    report.p95_latency_ms,
                    report.total_tokens,
                    report.estimated_cost_usd,
                    1 if report.gate_passed else 0,
                    payload,
                ),
            )
            self._conn.commit()

    def get_run(self, run_id: str) -> RunReport | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT report_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return RunReport.model_validate_json(row["report_json"])

    def list_runs(
        self,
        *,
        limit: int = 50,
        suite_name: str | None = None,
        target: str | None = None,
    ) -> list[RunReport]:
        clauses: list[str] = []
        params: list[object] = []
        if suite_name:
            clauses.append("suite_name = ?")
            params.append(suite_name)
        if target:
            clauses.append("target = ?")
            params.append(target)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(limit, 500))
        params.append(safe_limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT report_json FROM runs {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [RunReport.model_validate_json(r["report_json"]) for r in rows]

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def count_runs(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM runs").fetchone()
        return int(row["cnt"]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
