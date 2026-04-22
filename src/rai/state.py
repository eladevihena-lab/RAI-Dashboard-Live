from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, TypedDict

PolicyDecision = Literal["pass", "high_risk", "rejected"]
HITLDecision = Literal["approved", "rejected"]


class PolicyResult(TypedDict):
    decision: PolicyDecision
    risk_score: float
    reasons: list[str]
    matched_categories: list[str]


class HITLResult(TypedDict):
    decision: HITLDecision
    reviewer: str
    reasoning: str
    reviewed_at: str


class RuntimeObs(TypedDict):
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    model: str
    observed_at: str


class BiasReport(TypedDict):
    overall_score: float
    flagged_terms: list[str]
    categories: dict[str, float]
    passed: bool


class AuditRecord(TypedDict):
    request_id: str
    created_at: str
    prompt: str
    policy: PolicyResult | None
    hitl: HITLResult | None
    model_output: str | None
    runtime: RuntimeObs | None
    bias: BiasReport | None
    final_status: Literal["completed", "rejected_by_policy", "rejected_by_hitl"]


class RAIState(TypedDict, total=False):
    request_id: str
    prompt: str
    policy: PolicyResult
    hitl: HITLResult
    model_output: str
    runtime: RuntimeObs
    bias: BiasReport
    audit: AuditRecord


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
