from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .graph import build_graph
from .state import AuditRecord, HITLResult, RAIState, utcnow_iso

load_dotenv()

STATIC_DIR = Path(__file__).parent / "web"


class RunRequest(BaseModel):
    prompt: str = Field(min_length=1)
    model: str | None = None
    hitl_mode: Literal["approve", "reject"] = "approve"


class SummaryMetrics(BaseModel):
    total: int
    completed: int
    rejected_by_policy: int
    rejected_by_hitl: int
    avg_latency_ms: float | None
    avg_bias_score: float | None


def _reviewer_factory(mode: str):
    def reviewer(state: RAIState) -> HITLResult:
        return HITLResult(
            decision="approved" if mode == "approve" else "rejected",
            reviewer=f"api:{mode}",
            reasoning=f"API configured to {mode} high-risk prompts.",
            reviewed_at=utcnow_iso(),
        )

    return reviewer


class RunStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: list[AuditRecord] = []

    def add(self, audit: AuditRecord) -> None:
        with self._lock:
            self._runs.append(audit)

    def all(self) -> list[AuditRecord]:
        with self._lock:
            return list(self._runs)

    def get(self, request_id: str) -> AuditRecord | None:
        with self._lock:
            for r in self._runs:
                if r["request_id"] == request_id:
                    return r
            return None

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()


_store = RunStore()
_graphs: dict[tuple[str, str | None], object] = {}
_graphs_lock = threading.Lock()


def _get_graph(hitl_mode: str, model: str | None):
    key = (hitl_mode, model)
    with _graphs_lock:
        if key not in _graphs:
            _graphs[key] = build_graph(hitl_reviewer=_reviewer_factory(hitl_mode), model=model)
        return _graphs[key]


app = FastAPI(title="RAI Pipeline API", version="0.1.0")


@app.post("/api/runs", response_model=dict)
def create_run(req: RunRequest) -> AuditRecord:
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured on the server.")
    graph = _get_graph(req.hitl_mode, req.model)
    thread_id = str(uuid.uuid4())
    final_state = graph.invoke(
        {"prompt": req.prompt, "request_id": thread_id},
        config={"configurable": {"thread_id": thread_id}},
    )
    audit: AuditRecord = final_state["audit"]
    _store.add(audit)
    return audit


@app.get("/api/runs", response_model=list[dict])
def list_runs() -> list[AuditRecord]:
    return _store.all()


@app.get("/api/runs/{request_id}", response_model=dict)
def get_run(request_id: str) -> AuditRecord:
    run = _store.get(request_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@app.delete("/api/runs", status_code=204)
def clear_runs() -> None:
    _store.clear()


@app.get("/api/metrics/summary", response_model=SummaryMetrics)
def metrics_summary() -> SummaryMetrics:
    runs = _store.all()
    total = len(runs)
    completed = sum(1 for r in runs if r["final_status"] == "completed")
    rejected_policy = sum(1 for r in runs if r["final_status"] == "rejected_by_policy")
    rejected_hitl = sum(1 for r in runs if r["final_status"] == "rejected_by_hitl")
    latencies = [r["runtime"]["latency_ms"] for r in runs if r.get("runtime")]
    biases = [r["bias"]["overall_score"] for r in runs if r.get("bias")]
    return SummaryMetrics(
        total=total,
        completed=completed,
        rejected_by_policy=rejected_policy,
        rejected_by_hitl=rejected_hitl,
        avg_latency_ms=sum(latencies) / len(latencies) if latencies else None,
        avg_bias_score=sum(biases) / len(biases) if biases else None,
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "openai_key_set": bool(os.getenv("OPENAI_API_KEY"))}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def serve() -> None:
    import uvicorn

    host = os.getenv("RAI_HOST", "0.0.0.0")
    port = int(os.getenv("RAI_PORT", "8000"))
    uvicorn.run("rai.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    serve()
