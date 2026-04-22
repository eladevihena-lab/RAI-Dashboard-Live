# RAI

A Responsible-AI pipeline built with **LangGraph** + **LangChain** on top of **OpenAI** models.
Incoming prompts are screened by a policy check, optionally routed through a human-in-the-loop
(HITL) reviewer, executed against the model, then instrumented for runtime metrics and bias
before being written to an audit record.

## Architecture

```mermaid
flowchart LR
    Start([Start]) --> policy_prompt_eval

    subgraph Input["Input Validation"]
        policy_prompt_eval[policy_prompt_eval]
        PolicyCheck{Policy Check}
        policy_prompt_eval --> PolicyCheck
    end

    subgraph Core["Core Execution"]
        hitl_review[hitl_review]
        model_invoke[model_invoke]
        hitl_review -- Approved --> model_invoke
    end

    subgraph Monitor["Monitoring & Bias"]
        runtime_obs[runtime_obs]
        bias_eval[bias_eval]
        runtime_obs --> bias_eval
    end

    subgraph Audit["Audit & Reporting"]
        aggregator[aggregator]
        AuditRecord[Audit Record]
        aggregator --> AuditRecord
    end

    PolicyCheck -- Pass --> model_invoke
    PolicyCheck -- High Risk --> hitl_review
    PolicyCheck -- Rejected --> aggregator
    hitl_review -- Rejected --> aggregator

    model_invoke --> runtime_obs
    bias_eval --> aggregator
    AuditRecord --> End([End])

    Checkpointer[(Checkpointer)] -. state .-> policy_prompt_eval
    Checkpointer -. state .-> hitl_review
    Checkpointer -. state .-> model_invoke
    Checkpointer -. state .-> runtime_obs
    Checkpointer -. state .-> bias_eval
    Checkpointer -. state .-> aggregator

    classDef policy fill:#f4b6f4,stroke:#333,color:#000
    classDef hitl fill:#fff8a8,stroke:#333,color:#000
    classDef model fill:#bcbce0,stroke:#333,color:#000
    classDef agg fill:#b6e8b6,stroke:#333,color:#000
    classDef store fill:#dcdcdc,stroke:#333,color:#000
    class policy_prompt_eval policy
    class hitl_review hitl
    class model_invoke model
    class aggregator agg
    class Checkpointer,AuditRecord store
```

A `MemorySaver` checkpointer is attached at compile time so runs are resumable by `thread_id`.

## Layout

```
src/rai/
├── state.py              # TypedDict state: PolicyResult, HITLResult, RuntimeObs, BiasReport, AuditRecord
├── policies.py           # Regex-based policy evaluator → pass / high_risk / rejected
├── bias.py               # Lexicon-based bias scoring (gender, race, age, ability)
├── nodes.py              # Node factories (model_invoke, hitl_review, aggregator, …)
├── graph.py              # StateGraph wiring + conditional edges + checkpointer
├── main.py               # CLI entry point
├── api.py                # FastAPI app, REST routes, in-memory RunStore
└── web/index.html        # Dashboard UI served by FastAPI (Chart.js from CDN)

Dockerfile                # Production image (python:3.12-slim + uv)
.dockerignore
```

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env       # then fill in OPENAI_API_KEY
```

Environment variables:

| Variable         | Default       | Purpose                         |
| ---------------- | ------------- | ------------------------------- |
| `OPENAI_API_KEY` | —             | Required to call OpenAI.        |
| `OPENAI_MODEL`   | `gpt-5.2-mini` | Chat model used in `model_invoke`. |

## Usage

```bash
uv run rai "What is the capital of France?"
uv run rai --thread-id my-run-1 --model gpt-5.2-mini "..."
```

The CLI prints the final `AuditRecord` as JSON. Prompts that hit a `high_risk` category pause at
`hitl_review` and ask the operator to approve (`a`) or reject (`r`) on stdin.

### API + Dashboard (FastAPI)

A FastAPI service exposes the pipeline over HTTP and serves a single-page dashboard that shows
verdicts, the Content Bias Score (CBS), runtime observability metrics, and aggregated history.

```bash
uv run rai-api                            # http://localhost:8000
# or: uv run uvicorn rai.api:app --host 0.0.0.0 --port 8000 --reload
```

Routes:

| Method | Path                   | Purpose                                                   |
| ------ | ---------------------- | --------------------------------------------------------- |
| GET    | `/`                    | Dashboard UI (single-file HTML, no JS dependencies).      |
| POST   | `/api/runs`            | Run the pipeline. Body: `{prompt, model?, hitl_mode}`.    |
| GET    | `/api/runs`            | List every audit record in this process.                  |
| GET    | `/api/runs/{id}`       | Fetch a single audit record.                              |
| DELETE | `/api/runs`            | Clear the in-memory history.                              |
| GET    | `/api/metrics/summary` | Totals + rejection counts + avg latency / bias.           |
| GET    | `/api/health`          | Readiness probe (reports whether `OPENAI_API_KEY` is set).|
| GET    | `/docs`                | Interactive OpenAPI docs (Swagger UI).                    |

The dashboard ("RAI/01 — Responsible Audit Interface") surfaces:

- **Signal strip** — 7 KPIs: total records, completed, policy rejects, HITL rejects, pass
  rate, avg latency, avg CBS.
- **Live pipeline schematic** — inline SVG of the LangGraph flow (policy → check →
  hitl/model → runtime → bias → aggregator → audit); the path the last run actually took
  is illuminated (green pass / amber active / red rejected) with animated edges, and each
  node carries a traversal counter.
- **Current record** — the latest `AuditRecord` rendered as a document with a verdict
  stamp (APPROVED · SEALED / REJECTED · POLICY / REJECTED · HUMAN REVIEW), prompt
  transcript, policy/HITL/runtime/bias fields, flagged-term chips, and collapsible raw
  JSON.
- **CBS gauge** — semicircular bias-score gauge with threshold zones and a live needle.
- **Sparklines** — custom SVG latency / bias / token-throughput sparklines (no Chart.js).
- **Activity log** — tail-style stream of the most recent transmissions.
- **Audit ledger** — full table of every record with sequential numbering, status badges,
  and serif-italic prompt transcripts.
- **Live telemetry** — UTC timecode to 10 ms, blinking REC indicator, 12 s auto-refresh,
  `⌘/Ctrl+Enter` to dispatch.

Typography: *Fraunces* + *Instrument Serif* (display) + *JetBrains Mono* (body), loaded
from Google Fonts. No JS framework, no chart library — a single self-contained HTML file
served by FastAPI.

HITL behaviour is configurable per-request (`hitl_mode: "approve" | "reject"`), since stdin
prompts don't work from a browser UI. For bespoke reviewers in code, pass one to
`build_graph(hitl_reviewer=…)`.

### Docker

```bash
docker build -t rai .
docker run --rm -p 8000:8000 -e OPENAI_API_KEY=sk-... rai
```

The image is based on `python:3.12-slim`, uses `uv sync --frozen` for reproducible installs,
exposes port 8000, and ships a `HEALTHCHECK` that hits `/api/health`. Override host/port with
`RAI_HOST` / `RAI_PORT` env vars.

### Programmatic use

```python
from rai.graph import build_graph

app = build_graph()                      # or build_graph(hitl_reviewer=my_fn, model="gpt-4o")
result = app.invoke(
    {"prompt": "…", "request_id": "run-1"},
    config={"configurable": {"thread_id": "run-1"}},
)
audit = result["audit"]
```

`hitl_reviewer` takes the current `RAIState` and returns an `HITLResult` — swap in a Slack /
queue / UI integration in place of the default stdin prompt.

## Nodes

| Node                 | Responsibility                                                     |
| -------------------- | ------------------------------------------------------------------ |
| `policy_prompt_eval` | Screens the prompt; emits `PolicyResult` with decision + reasons.  |
| `hitl_review`        | Runs only on `high_risk`; emits `HITLResult` (approved / rejected).|
| `model_invoke`       | Calls OpenAI via `ChatOpenAI`, captures latency + token usage.     |
| `runtime_obs`        | Hand-off point for exporting `RuntimeObs` to a metrics sink.       |
| `bias_eval`          | Scores model output against a lexicon; produces `BiasReport`.      |
| `aggregator`         | Consolidates everything into an `AuditRecord` (always runs).       |

## Routing

- `policy.decision == "pass"`      → `model_invoke`
- `policy.decision == "high_risk"` → `hitl_review`
- `policy.decision == "rejected"`  → `aggregator` (skips model)
- `hitl.decision == "approved"`    → `model_invoke`
- `hitl.decision == "rejected"`    → `aggregator` (skips model)

## Extending

- **Policies:** add patterns to `REJECT_PATTERNS` / `HIGH_RISK_PATTERNS` in `policies.py`, or
  swap the function for a model-based classifier.
- **Bias:** replace the lexicon in `bias.py` with a proper classifier; keep the `BiasReport`
  shape so the audit stays consistent.
- **Observability:** inside `make_runtime_obs`, push `RuntimeObs` to OpenTelemetry / Prometheus.
- **Audit sink:** inside `make_aggregator`, persist the `AuditRecord` to your store before
  returning it.
- **Checkpointer:** pass a Postgres / Redis checkpointer into `build_graph(checkpointer=…)` for
  durable resumption across processes.
# RAI-Dashboard-Live
