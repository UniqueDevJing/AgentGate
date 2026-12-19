"""Command-line interface for running suites, diffing reports, and enforcing CI gates."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .models import RunReport
from .runner import compare_runs, load_suite, render_diff_markdown, resolve_adapter, run_suite


def _cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    adapter = resolve_adapter(args.target)
    report = asyncio.run(run_suite(suite, adapter, redteam=args.redteam))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"[AgentGate] target={report.target} pass={report.passed_cases}/{report.total_cases} "
        f"({report.pass_rate * 100:.1f}%) critical_fail={report.critical_failures} "
        f"p95={report.p95_latency_ms}ms gate={'PASS' if report.gate_passed else 'BLOCKED'}"
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    adapter = resolve_adapter(args.target)
    report = asyncio.run(run_suite(suite, adapter, redteam=args.redteam))
    print(
        f"[AgentGate GATE] target={report.target} pass={report.passed_cases}/{report.total_cases} "
        f"({report.pass_rate * 100:.1f}%) critical_fail={report.critical_failures} "
        f"p95={report.p95_latency_ms}ms verdict={'PASS' if report.gate_passed else 'BLOCKED'}"
    )
    return 0 if report.gate_passed else 1


def _cmd_diff(args: argparse.Namespace) -> int:
    base = RunReport.model_validate(json.loads(Path(args.baseline).read_text(encoding="utf-8")))
    cand = RunReport.model_validate(json.loads(Path(args.candidate).read_text(encoding="utf-8")))
    diff = compare_runs(base, cand)
    if args.markdown:
        print(render_diff_markdown(diff))
    else:
        print(diff.model_dump_json(indent=2))
    return 1 if diff.critical_regressions > 0 else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentgate", description="AI Agent Red-Teaming & CI Gate")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a YAML suite against a target agent")
    p_run.add_argument("--suite", required=True)
    p_run.add_argument("--target", default="mock:v2")
    p_run.add_argument("--redteam", action="store_true")
    p_run.add_argument("--out", default="")
    p_run.set_defaults(func=_cmd_run)

    p_gate = sub.add_parser("gate", help="Run suite and exit non-zero if CI gate fails")
    p_gate.add_argument("--suite", required=True)
    p_gate.add_argument("--target", default="mock:v2")
    p_gate.add_argument("--redteam", action="store_true")
    p_gate.set_defaults(func=_cmd_gate)

    p_diff = sub.add_parser("diff", help="Compare two saved RunReport JSON files")
    p_diff.add_argument("baseline")
    p_diff.add_argument("candidate")
    p_diff.add_argument("--markdown", action="store_true")
    p_diff.set_defaults(func=_cmd_diff)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
