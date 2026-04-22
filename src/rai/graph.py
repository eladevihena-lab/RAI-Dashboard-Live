from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import (
    HITLReviewer,
    make_aggregator,
    make_bias_eval,
    make_hitl_review,
    make_model_invoke,
    make_policy_prompt_eval,
    make_runtime_obs,
)
from .state import RAIState


def _route_after_policy(state: RAIState) -> Literal["model_invoke", "hitl_review", "aggregator"]:
    decision = state["policy"]["decision"]
    if decision == "pass":
        return "model_invoke"
    if decision == "high_risk":
        return "hitl_review"
    return "aggregator"


def _route_after_hitl(state: RAIState) -> Literal["model_invoke", "aggregator"]:
    return "model_invoke" if state["hitl"]["decision"] == "approved" else "aggregator"


def build_graph(
    *,
    hitl_reviewer: HITLReviewer | None = None,
    model: str | None = None,
    checkpointer: MemorySaver | None = None,
):
    graph = StateGraph(RAIState)

    graph.add_node("policy_prompt_eval", make_policy_prompt_eval())
    graph.add_node("hitl_review", make_hitl_review(hitl_reviewer))
    graph.add_node("model_invoke", make_model_invoke(model=model))
    graph.add_node("runtime_obs", make_runtime_obs())
    graph.add_node("bias_eval", make_bias_eval())
    graph.add_node("aggregator", make_aggregator())

    graph.add_edge(START, "policy_prompt_eval")
    graph.add_conditional_edges(
        "policy_prompt_eval",
        _route_after_policy,
        {
            "model_invoke": "model_invoke",
            "hitl_review": "hitl_review",
            "aggregator": "aggregator",
        },
    )
    graph.add_conditional_edges(
        "hitl_review",
        _route_after_hitl,
        {"model_invoke": "model_invoke", "aggregator": "aggregator"},
    )
    graph.add_edge("model_invoke", "runtime_obs")
    graph.add_edge("runtime_obs", "bias_eval")
    graph.add_edge("bias_eval", "aggregator")
    graph.add_edge("aggregator", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
