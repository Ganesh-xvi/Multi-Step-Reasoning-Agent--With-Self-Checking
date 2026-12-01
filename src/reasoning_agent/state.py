"""
LangGraph AgentState — the single source of truth that every node reads
and writes.  Using TypedDict keeps it compatible with LangGraph internals
while remaining fully type-safe.
"""

from __future__ import annotations

from typing import Annotated, Any

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """
    Shared state threaded through every node in the reasoning graph.

    Fields
    ------
    question          : The original user question (immutable after entry).
    plan              : Step-by-step plan produced by the Planner node.
    intermediate      : Raw intermediate work produced by the Executor node.
    answer            : Final short answer (set by Executor, confirmed by Verifier).
    checks            : List of verification results from the Verifier node.
    status            : "success" | "failed"
    reasoning_summary : Clean explanation written for the end-user.
    retries           : Running retry counter.
    feedback          : Verification feedback passed to subsequent retry cycles.
    error             : Optional error message when a node hard-fails.
    messages          : LangGraph message history (append-only via add_messages).
    """

    question: str
    plan: str
    intermediate: str
    answer: str
    checks: list[dict[str, Any]]
    status: str
    reasoning_summary: str
    retries: int
    feedback: str
    error: str

    # LangGraph message accumulator — append-only, used for internal LLM calls
    messages: Annotated[list[Any], add_messages]
