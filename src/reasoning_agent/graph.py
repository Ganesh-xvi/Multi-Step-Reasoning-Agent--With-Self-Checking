"""
LangGraph workflow — wires Planner → Executor → Verifier with retry logic.

Graph topology
--------------
START → planner → executor → verifier ─┬─(pass)──→ END
                     ↑                  │
                     └──────(retry)─────┘
                                        └─(failed)─→ END
"""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from reasoning_agent.nodes import executor_node, planner_node, verifier_node
from reasoning_agent.state import AgentState

logger = logging.getLogger(__name__)


def _route_after_verifier(state: AgentState) -> str:
    """
    Conditional edge: decide where to go after the Verifier runs.

    Returns
    -------
    "planner"  — retry: go back and re-plan
    "__end__"  — done: either success or max-retries-exceeded failure
    """
    status = state.get("status", "")
    if status == "retry":
        logger.info("[Router] Verifier said RETRY — looping back to Planner.")
        return "planner"
    logger.info("[Router] Verifier said %s — finishing.", status.upper())
    return END


def build_graph() -> StateGraph:
    """
    Construct and compile the reasoning agent StateGraph.

    Returns a compiled LangGraph app that can be invoked with:
        app.invoke({"question": "...", "retries": 0})
    """
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("verifier", verifier_node)

    # Static edges
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "executor")
    builder.add_edge("executor", "verifier")

    # Conditional edge: retry or end
    builder.add_conditional_edges(
        "verifier",
        _route_after_verifier,
        {"planner": "planner", END: END},
    )

    return builder.compile()


# Module-level compiled app — import this for all invocations
app = build_graph()
