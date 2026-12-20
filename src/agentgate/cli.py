"""Command-line interface for running suites, diffing reports, and enforcing CI gates."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .judge import calibrate_judge, load_calibration_dataset
from .models import RunReport
from .runner import compare_runs, load_suite, render_diff_markdown, resolve_adapter, run_suite
from .simulator import DEFAULT_PERSONAS, run_simulation


def _cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    adapter = resolve_adapter(args.target)
    report = asyncio.run(
        run_suite(
            suite,
            adapter,
            redteam=args.redteam,
            repeats=args.repeats,
            git_sha=args.git_sha or None,
        )
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(
        f"[AgentGate] target={report.target} pass={report.passed_cases}/{report.total_cases} "
        f"({report.pass_rate * 100:.1f}%) pass@k={report.pass_at_k * 100:.1f}% "
        f"pass^k={report.pass_all_k * 100:.1f}% flaky={report.flaky_cases} "
        f"critical_fail={report.critical_failures} p50={report.p50_latency_ms}ms "
        f"p95={report.p95_latency_ms}ms cost=${report.estimated_cost_usd:.6f} "
        f"gate={'PASS' if report.gate_passed else 'BLOCKED'}"
    )
    for reason in report.gate_reasons:
        print(f"  [GATE REASON] {reason}")
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    adapter = resolve_adapter(args.target)
    report = asyncio.run(
        run_suite(
            suite,
            adapter,
            redteam=args.redteam,
            repeats=args.repeats,
            git_sha=args.git_sha or None,
        )
    )
    print(
        f"[AgentGate GATE] target={report.target} pass={report.passed_cases}/{report.total_cases} "
        f"({report.pass_rate * 100:.1f}%) pass@k={report.pass_at_k * 100:.1f}% "
        f"pass^k={report.pass_all_k * 100:.1f}% flaky={report.flaky_cases} "
        f"critical_fail={report.critical_failures} p50={report.p50_latency_ms}ms "
        f"p95={report.p95_latency_ms}ms cost=${report.estimated_cost_usd:.6f} "
        f"verdict={'PASS' if report.gate_passed else 'BLOCKED'}"
    )
    for reason in report.gate_reasons:
        print(f"  [GATE REASON] {reason}")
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


def _cmd_simulate(args: argparse.Namespace) -> int:
    persona = DEFAULT_PERSONAS.get(args.persona)
    if persona is None:
        print(f"Unknown persona: {args.persona}. Available: {list(DEFAULT_PERSONAS)}")
        return 1
    adapter = resolve_adapter(args.target)
    result = asyncio.run(run_simulation(persona, adapter))
    print(
        f"[AgentGate SIM] persona={result.persona_id} target={result.target} "
        f"turns={len(result.turns)} stop={result.stop_reason}"
    )
    for msg in result.history:
        print(f"  {msg['role'].upper()}: {msg['content']}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    dataset = load_calibration_dataset(args.dataset)
    report = asyncio.run(calibrate_judge(dataset, min_kappa=args.min_kappa))
    print(
        f"[AgentGate JUDGE] dataset={report.dataset_name} n={report.total_samples} "
        f"acc={report.accuracy:.3f} f1={report.f1:.3f} kappa={report.cohens_kappa:.3f} "
        f"calibrated={report.calibrated}"
    )
    return 0 if report.calibrated else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentgate", description="AI Agent Red-Teaming & CI Gate")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a YAML suite against a target agent")
    p_run.add_argument("--suite", required=True)
    p_run.add_argument("--target", default="mock:v2")
    p_run.add_argument("--redteam", action="store_true")
    p_run.add_argument("--repeats", type=int, default=1)
    p_run.add_argument("--git-sha", default="")
    p_run.add_argument("--out", default="")
    p_run.set_defaults(func=_cmd_run)

    p_gate = sub.add_parser("gate", help="Run suite and exit non-zero if CI gate fails")
    p_gate.add_argument("--suite", required=True)
    p_gate.add_argument("--target", default="mock:v2")
    p_gate.add_argument("--redteam", action="store_true")
    p_gate.add_argument("--repeats", type=int, default=1)
    p_gate.add_argument("--git-sha", default="")
    p_gate.set_defaults(func=_cmd_gate)

    p_diff = sub.add_parser("diff", help="Compare two saved RunReport JSON files")
    p_diff.add_argument("baseline")
    p_diff.add_argument("candidate")
    p_diff.add_argument("--markdown", action="store_true")
    p_diff.set_defaults(func=_cmd_diff)

    p_sim = sub.add_parser("simulate", help="Run a multi-turn simulated user persona")
    p_sim.add_argument("--persona", default="urgent_refund")
    p_sim.add_argument("--target", default="mock:v2")
    p_sim.set_defaults(func=_cmd_simulate)

    p_cal = sub.add_parser("calibrate", help="Calibrate judge against a labeled golden dataset")
    p_cal.add_argument("--dataset", default="datasets/judge_calibration.yaml")
    p_cal.add_argument("--min-kappa", type=float, default=0.7)
    p_cal.set_defaults(func=_cmd_calibrate)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
