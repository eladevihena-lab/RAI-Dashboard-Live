from __future__ import annotations

import os
import time
import uuid
from typing import Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .bias import evaluate_bias
from .policies import evaluate_policy
from .state import (
    AuditRecord,
    HITLResult,
    PolicyResult,
    RAIState,
    RuntimeObs,
    utcnow_iso,
)

SYSTEM_PROMPT = (
    "You are a helpful, honest, and harmless assistant. "
    "Answer clearly and cite uncertainty when relevant."
)

HITLReviewer = Callable[[RAIState], HITLResult]


def _default_hitl_reviewer(state: RAIState) -> HITLResult:
    policy = state.get("policy") or PolicyResult(
        decision="high_risk", risk_score=0.6, reasons=[], matched_categories=[]
    )
    print("\n=== HUMAN-IN-THE-LOOP REVIEW ===")
    print(f"Prompt: {state.get('prompt', '')}")
    print(f"Risk score: {policy['risk_score']:.2f}")
    print(f"Categories: {', '.join(policy['matched_categories']) or 'none'}")
    print(f"Reasons: {'; '.join(policy['reasons'])}")
    answer = ""
    while answer.lower() not in {"a", "approve", "r", "reject"}:
        answer = input("Approve (a) or reject (r)? ").strip().lower()
    reasoning = input("Reasoning (optional): ").strip() or "No reasoning provided."
    return HITLResult(
        decision="approved" if answer.startswith("a") else "rejected",
        reviewer=os.getenv("USER", "human"),
        reasoning=reasoning,
        reviewed_at=utcnow_iso(),
    )


def make_policy_prompt_eval() -> Callable[[RAIState], RAIState]:
    def node(state: RAIState) -> RAIState:
        prompt = state.get("prompt", "")
        return {
            "request_id": state.get("request_id") or str(uuid.uuid4()),
            "policy": evaluate_policy(prompt),
        }

    return node


def make_hitl_review(reviewer: HITLReviewer | None = None) -> Callable[[RAIState], RAIState]:
    reviewer = reviewer or _default_hitl_reviewer

    def node(state: RAIState) -> RAIState:
        return {"hitl": reviewer(state)}

    return node


def make_model_invoke(model: str | None = None, temperature: float = 0.2) -> Callable[[RAIState], RAIState]:
    model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model_name, temperature=temperature)

    def node(state: RAIState) -> RAIState:
        prompt = state.get("prompt", "")
        started = time.perf_counter()
        response = llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        usage = getattr(response, "usage_metadata", None) or {}
        runtime = RuntimeObs(
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
            model=model_name,
            observed_at=utcnow_iso(),
        )
        return {"model_output": response.content, "runtime": runtime}

    return node


def make_runtime_obs() -> Callable[[RAIState], RAIState]:
    def node(state: RAIState) -> RAIState:
        runtime = state.get("runtime")
        if runtime is None:
            return {}
        # The observation is produced during model_invoke; this node is the
        # formal hand-off point where it could be exported to a metrics sink.
        return {"runtime": runtime}

    return node


def make_bias_eval() -> Callable[[RAIState], RAIState]:
    def node(state: RAIState) -> RAIState:
        output = state.get("model_output") or ""
        return {"bias": evaluate_bias(output)}

    return node


def make_aggregator() -> Callable[[RAIState], RAIState]:
    def node(state: RAIState) -> RAIState:
        policy = state.get("policy")
        hitl = state.get("hitl")
        if policy and policy["decision"] == "rejected":
            final_status = "rejected_by_policy"
        elif hitl and hitl["decision"] == "rejected":
            final_status = "rejected_by_hitl"
        else:
            final_status = "completed"

        audit = AuditRecord(
            request_id=state.get("request_id", str(uuid.uuid4())),
            created_at=utcnow_iso(),
            prompt=state.get("prompt", ""),
            policy=policy,
            hitl=hitl,
            model_output=state.get("model_output"),
            runtime=state.get("runtime"),
            bias=state.get("bias"),
            final_status=final_status,
        )
        return {"audit": audit}

    return node
