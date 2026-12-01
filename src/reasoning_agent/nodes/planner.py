"""
Planner node — reads the user question and produces a step-by-step plan.
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from reasoning_agent.config import settings
from reasoning_agent.prompts import PLANNER_HUMAN, PLANNER_SYSTEM, RETRY_FEEDBACK_TEMPLATE
from reasoning_agent.state import AgentState
from reasoning_agent.utils import strip_thinking

logger = logging.getLogger(__name__)


def build_planner_llm() -> ChatGroq:
    """Instantiate the Groq LLM for the Planner (no tools needed)."""
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=settings.llm_temperature,
    )


def planner_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Planner.

    Reads the question from state, calls the LLM with the planner prompt,
    and writes the resulting plan back to state.
    """
    question = state["question"]
    feedback = state.get("feedback", "")
    feedback_section = (
        RETRY_FEEDBACK_TEMPLATE.format(feedback=feedback) if feedback else ""
    )

    logger.info("[Planner] Planning for question: %s", question)

    llm = build_planner_llm()
    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(
            content=PLANNER_HUMAN.format(
                question=question,
                feedback_section=feedback_section,
            )
        ),
    ]

    response = llm.invoke(messages)
    plan = strip_thinking(str(response.content))

    logger.info("[Planner] Plan generated:\n%s", plan)
    return {**state, "plan": plan}
