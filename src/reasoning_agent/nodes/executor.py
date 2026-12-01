"""
Executor node — follows the plan to produce an intermediate solution.

The Executor is a tool-calling agent: it can invoke any skill from the
skills package (calculator, time_parser, constraint_checker) to perform
arithmetic or validation, then writes the final answer JSON to state.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from groq import BadRequestError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from reasoning_agent.config import settings
from reasoning_agent.prompts import EXECUTOR_HUMAN, EXECUTOR_SYSTEM, RETRY_FEEDBACK_TEMPLATE
from reasoning_agent.skills import ALL_SKILLS
from reasoning_agent.state import AgentState
from reasoning_agent.utils import extract_json, strip_thinking

logger = logging.getLogger(__name__)


def build_executor_llm(with_tools: bool = True) -> Runnable[Any, Any]:
    """Instantiate the Groq LLM for the Executor, optionally bound with skills."""
    llm = ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=settings.llm_temperature,
    )
    return llm.bind_tools(ALL_SKILLS) if with_tools else llm


def _recover_json_tool_failure(exc: BadRequestError) -> str | None:
    """
    If Groq rejected a pseudo tool call named 'json' whose arguments already
    contain the final JSON payload, extract and return it without an extra LLM call.
    """
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    error = body.get("error", {})
    if error.get("code") != "tool_use_failed":
        return None
    failed_gen = error.get("failed_generation")
    if not isinstance(failed_gen, str):
        return None
    try:
        payload = json.loads(failed_gen)
    except json.JSONDecodeError:
        return None
    if payload.get("name") == "json" and isinstance(payload.get("arguments"), dict):
        args = payload["arguments"]
        if "answer" in args:
            return json.dumps(args)
    return None


def _run_tool_calls(
    response: Any,
    llm_with_tools: Runnable[Any, Any],
    base_llm: Runnable[Any, Any],
    initial_messages: list[Any],
) -> str:
    """
    Agentic tool-call loop: keep executing tool calls until the LLM
    produces a final text response (no more tool calls).
    Recovers cleanly if the model emits a pseudo 'json' tool call.
    """
    tool_map = {t.name: t for t in ALL_SKILLS}
    tool_results: list[str] = []
    messages_history = list(initial_messages) + [response]

    max_tool_rounds = 10  # safety cap
    for _ in range(max_tool_rounds):
        if not getattr(response, "tool_calls", None):
            break

        for call in response.tool_calls:
            tool_name = call["name"]
            tool_args = call["args"]
            tool_id = call["id"]

            if tool_name in tool_map:
                result = tool_map[tool_name].invoke(tool_args)
            else:
                result = f"ERROR: unknown tool '{tool_name}'"

            tool_results.append(f"Tool {tool_name}({tool_args}) -> {result}")
            messages_history.append(
                ToolMessage(content=str(result), tool_call_id=tool_id)
            )

        try:
            response = llm_with_tools.invoke(messages_history)
        except BadRequestError as exc:
            recovered = _recover_json_tool_failure(exc)
            if recovered is not None:
                logger.debug("[Executor] Recovered JSON payload from pseudo tool call.")
                response = AIMessage(content=recovered)
                break
            if "tool_use_failed" in str(exc):
                logger.debug("[Executor] Tool validation failed; falling back to unbound LLM.")
                response = base_llm.invoke(messages_history)
                messages_history.append(response)
                break
            raise
        messages_history.append(response)

    tool_summary = "\n".join(tool_results)
    final_content = strip_thinking(str(response.content))
    return f"{tool_summary}\n\n{final_content}".strip()


def executor_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Executor.

    Uses the question + plan from state, runs the LLM (with tools),
    and writes intermediate work + answer to state.
    """
    question = state["question"]
    plan = state.get("plan", "")
    feedback = state.get("feedback", "")
    feedback_section = (
        RETRY_FEEDBACK_TEMPLATE.format(feedback=feedback) if feedback else ""
    )

    logger.info("[Executor] Executing plan for: %s", question)

    base_llm = build_executor_llm(with_tools=False)
    llm_with_tools = build_executor_llm(with_tools=True)

    messages = [
        SystemMessage(content=EXECUTOR_SYSTEM),
        HumanMessage(
            content=EXECUTOR_HUMAN.format(
                question=question,
                plan=plan,
                feedback_section=feedback_section,
            )
        ),
    ]

    try:
        response = llm_with_tools.invoke(messages)
    except BadRequestError as exc:
        recovered = _recover_json_tool_failure(exc)
        if recovered is not None:
            response = AIMessage(content=recovered)
        elif "tool_use_failed" in str(exc):
            logger.debug("[Executor] Initial tool call failed; falling back to unbound LLM.")
            response = base_llm.invoke(messages)
        else:
            raise

    intermediate = _run_tool_calls(response, llm_with_tools, base_llm, messages)

    logger.info("[Executor] Intermediate output:\n%s", intermediate)

    parsed = extract_json(intermediate)
    answer = str(parsed.get("answer", "")).strip()
    reasoning_summary = str(parsed.get("reasoning_summary", "")).strip()

    if not answer:
        logger.warning("[Executor] Could not extract JSON answer from response.")
        answer = ""
        reasoning_summary = intermediate[:500]

    return {
        **state,
        "intermediate": intermediate,
        "answer": answer,
        "reasoning_summary": reasoning_summary,
    }
