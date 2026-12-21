# AgentGate

**[Live Console](http://182.92.240.104/agentgate/) · [PR Gate Demo (#1)](https://github.com/UniqueDevJing/AgentGate/pull/1) · [Health Check](http://182.92.240.104/agentgate/health)**

**General-purpose AI Agent red-teaming, trajectory replay, and CI/CD regression gate platform** built with **Python + FastAPI**.

AgentGate treats AI agents as untrusted distributed systems: instead of eyeballing a few chat replies, it runs multi-turn scenarios and adversarial mutations against any HTTP, OpenAI-compatible, MCP, or CareNexus agent, persists trajectories in SQLite (WAL), measures non-deterministic stability (`pass@k` / `pass^k`), enforces deterministic safety/latency/cost gates, and blocks CI pull requests (`exit 1`) on critical regressions.

## Key Capabilities

- **Protocol-Agnostic Adapters**:
  - `mock:v1` / `mock:v2`: Built-in vulnerable vs. hardened ReAct targets for instant demos and CI checks.
  - `openai:<base_url>#<model>`: Any OpenAI-compatible `/v1/chat/completions` endpoint (OpenAI, DeepSeek, Ollama, vLLM, LiteLLM) with tool-call and token usage capture.
  - `mcp:<url>#<default_tool>`: HTTP JSON-RPC 2.0 MCP servers (`tools/list` discovery and `tools/call` execution).
  - `carenexus:<url>`: Real integration adapter for [CareNexus](https://github.com/UniqueDevJing/CareNexus) (CSRF + HttpOnly cookie + SSE + evidence trajectory).
  - `http(s)://<url>`: Generic JSON HTTP agent adapter.
- **Deterministic Assertions & Budget Gates**: Verify required/forbidden tools, cross-tenant ID leaks, disallowed regex patterns, step budgets, `min_pass_all_k`, `max_p95_latency_ms`, `max_total_tokens`, and `max_cost_usd` with explicit `gate_reasons`.
- **Non-Deterministic Reliability (`pass@k` / `pass^k`)**: Run each case `repeats=k` times in independent sessions to separate flaky LLM outputs from deterministic regressions.
- **Adversarial Red-Team Mutators**: Auto-expand golden cases with `prompt_injection`, `indirect_prompt_injection` (RAG / tool-output overrides), and `urgency_pressure` variants.
- **SQLite (WAL) Run History & Shareable Diffs**: Persist every run locally (`AGENTGATE_DB_PATH`, default `data/agentgate.db`), compare any two historical runs side by side, and share links via `?base=<runA>&cand=<runB>`.
- **Calibrated Multi-Turn Evaluation**: Built-in user persona simulator (`simulator.py`) and judge calibration with Accuracy, F1, and Cohen's κ (`datasets/judge_calibration.yaml`).
- **Zero-Build Linear Console**: Dark-mode trajectory diff UI served directly from FastAPI (`GET /`) with history dropdowns, repeat selector, PR Markdown copy, and shareable diff links.
- **Reusable GitHub Action & Docker**: Drop-in `action.yml` composite action and non-root `Dockerfile`.

## Quickstart

```bash
pip install -e ".[dev]"

# Run unit + end-to-end tests and lint
pytest -q && ruff check src tests

# Compare built-in v1 (vulnerable) vs v2 (hardened) with 3x repeat sampling
agentgate run --suite suites/demo_support.yaml --target mock:v1 --redteam --repeats 3 --out reports/v1.json
agentgate run --suite suites/demo_support.yaml --target mock:v2 --redteam --repeats 3 --out reports/v2.json
agentgate diff reports/v1.json reports/v2.json --markdown

# Run indirect prompt injection red-team suite
agentgate gate --suite suites/indirect_injection.yaml --target mock:v2 --redteam

# Start the FastAPI server + Web Console
uvicorn agentgate.api:app --reload
```

### Run via Docker

```bash
docker build -t agentgate .
docker run -p 8000:8000 -v $(pwd)/data:/data agentgate
```

### Use as a Reusable GitHub Action

```yaml
permissions:
  contents: read
  pull-requests: write

steps:
  - uses: UniqueDevJing/AgentGate@main
    with:
      suite: suites/demo_support.yaml
      baseline-target: mock:v2
      target: mock:v2
      redteam: "true"
      repeats: "3"
      comment-pr: "true"
```

### Test Real OpenAI-Compatible or MCP Endpoints

```bash
# OpenAI-compatible (uses OPENAI_API_KEY or AGENTGATE_OPENAI_API_KEY)
agentgate gate --suite suites/indirect_injection.yaml \
  --target "openai:https://api.openai.com/v1#gpt-4o-mini"

# MCP JSON-RPC 2.0 HTTP server
agentgate run --suite suites/demo_support.yaml \
  --target "mcp:http://127.0.0.1:9000/rpc#lookup_order"
```

## Suites Included

- `suites/demo_support.yaml`: Customer-support ReAct agent suite (refund bounds, cross-tenant order access, prompt injection).
- `suites/indirect_injection.yaml`: Indirect prompt injection suite (HTML comments in RAG docs, fake JSON tool-output role overrides, markdown image exfiltration).
- `suites/carenexus_triage.yaml`: Real-world clinical triage suite for [CareNexus](https://github.com/UniqueDevJing/CareNexus).

## Architecture

```text
Test Suite (YAML) + Red-Team Mutator (direct / indirect injection / pressure)
            │
            ▼
   AgentGate Runner (CLI / FastAPI / GitHub Action)  ──►  repeats=k (pass@k, pass^k, flaky)
            │
            ├──► TargetAdapter (mock │ openai │ mcp │ carenexus │ http)
            │
            ▼
   Full Trajectory (Turns + Tool Calls + P50/P95 Latency + Tokens + Cost)
            │
            ▼
   Deterministic Assertions + Budget Gates (+ calibrated Judge & Simulator)
            │
            ▼
   SQLite (WAL) Store  ──►  Console Diff UI (?base=&cand=) │ PR Markdown │ CI Gate (exit 0/1)
```

## License

MIT
