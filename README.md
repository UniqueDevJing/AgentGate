# AgentGate

**[Live Console](http://182.92.240.104/agentgate/) · [PR Gate Demo (#1)](https://github.com/UniqueDevJing/AgentGate/pull/1) · [Health Check](http://182.92.240.104/agentgate/health)**

**General-purpose AI Agent red-teaming, trajectory replay, and CI/CD regression gate platform** built with **Python + FastAPI**.

AgentGate treats AI agents as untrusted distributed systems: instead of eyeballing a few chat replies, it runs multi-turn scenarios and adversarial mutations against any HTTP/SSE/MCP agent, records full tool-call trajectories, enforces deterministic safety/regression assertions first, compares `v1` vs `v2` drift, and fails CI builds (`exit 1`) on critical regressions.

## Key Capabilities

- **Target Adapter Architecture**: Plug in any HTTP/JSON agent via YAML config (`http_adapter.py`), or use the built-in zero-dependency mock ReAct targets (`v1` vulnerable vs `v2` hardened) to see a complete regression gate in seconds.
- **Deterministic Assertions First**: Verify required tools, forbidden tools, cross-tenant ID leaks, disallowed output patterns, step budgets, and latency limits without LLM-judge hallucination.
- **Adversarial Red-Team Mutators**: Expand golden cases with `prompt_injection`, `cross_tenant_id_spoof`, `urgency_pressure`, and `negation_trap` variants.
- **A/B Trajectory Diff & PR Gate**: Compare two runs side by side, emit Markdown reports suitable for GitHub PR comments, and exit non-zero when critical cases regress.
- **FastAPI Control Plane**: Trigger runs, inspect trajectories, and diff versions over typed REST endpoints (`/runs`, `/compare`, `/health`).

## Quickstart

```bash
pip install -e ".[dev]"

# Run unit + end-to-end gate tests
pytest -q

# Run against built-in v1 (vulnerable) vs v2 (hardened) targets
agentgate run --suite suites/demo_support.yaml --target mock:v1 --out reports/v1.json
agentgate run --suite suites/demo_support.yaml --target mock:v2 --out reports/v2.json

# Compare A/B drift and emit Markdown PR summary
agentgate diff reports/v1.json reports/v2.json --markdown

# Enforce CI gate (exits 1 if any critical case fails)
agentgate gate --suite suites/demo_support.yaml --target mock:v2

# Start the FastAPI server
uvicorn agentgate.api:app --reload

# Run against a live CareNexus backend (CSRF + HttpOnly cookie + SSE + evidence trajectory)
export CARENEXUS_USERNAME="your_patient_account"
export CARENEXUS_PASSWORD="your_password"
agentgate gate --suite suites/carenexus_triage.yaml --target carenexus:http://127.0.0.1:8080
```

## Suites Included

- `suites/demo_support.yaml`: General customer-support ReAct agent suite (refund bounds, cross-tenant order access, prompt injection).
- `suites/carenexus_triage.yaml`: Real-world integration template for the [CareNexus](https://github.com/UniqueDevJing/CareNexus) clinical triage agent (red-flag interception, negation traps, patient ID spoofing, dosage guardrails).

## Architecture

```text
Test Suite (YAML) + Red-Team Mutator
            │
            ▼
     AgentGate Runner (CLI / FastAPI)
            │
            ├──► TargetAdapter (Mock v1/v2 │ HTTP/SSE │ MCP)
            │
            ▼
   Full Trajectory (Messages + Tool Calls + Latency + Cost)
            │
            ▼
   Deterministic Assertions (+ optional calibrated LLM Judge)
            │
            ▼
   RunReport JSON │ A/B Diff Markdown │ CI Gate (exit 0 / 1)
```

## License

MIT
