"""
Verifier node — independently re-checks the Executor's answer.

If verification fails and retries remain, the graph loops back to the
Planner for another attempt.  After max_retries, it marks status "failed".
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from reasoning_agent.config import settings
from reasoning_agent.prompts import VERIFIER_HUMAN, VERIFIER_SYSTEM
from reasoning_agent.state import AgentState
from reasoning_agent.utils import extract_json

logger = logging.getLogger(__name__)


def build_verifier_llm() -> ChatGroq:
    """Instantiate the Groq LLM for the Verifier (no tools — pure reasoning)."""
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.0,  # Always deterministic for verification
    )


def _format_failure_feedback(checks: list[dict[str, Any]], corrected: str | None) -> str:
    """Build concise feedback from failed checks for the next retry cycle."""
    failed_details = [
        f"- {c['check_name']}: {c['details']}"
        for c in checks
        if not c["passed"]
    ]
    lines = failed_details or ["- Verification failed."]
    if corrected:
        lines.append(f"Verifier suggested answer: {corrected}")
    return "\n".join(lines)


def verifier_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Verifier.

    Calls the LLM to independently verify the Executor's answer.
    Updates state with checks, verdict, and (if pass) final status.
    If the verifier finds a corrected answer, it replaces the original.
    """
    question = state["question"]
    answer = state.get("answer", "")
    intermediate = state.get("intermediate", "")
    retries = state.get("retries", 0)

    logger.info("[Verifier] Verifying answer '%s' (retry #%d)", answer, retries)

    # Edge case: Executor produced no answer
    if not answer:
        new_retries = retries + 1
        checks = [
            {
                "check_name": "answer_present",
                "passed": False,
                "details": "Executor did not produce a valid JSON answer.",
            }
        ]
        feedback = (
            "Previous execution did not output a valid ```json``` block with "
            "'answer' and 'reasoning_summary'. Ensure the final output ends with "
            "the exact required JSON block."
        )
        if new_retries >= settings.max_retries:
            logger.error("[Verifier] Max retries reached without an answer. Marking as failed.")
            fallback_summary = (
                state.get("reasoning_summary")
                or "Execution failed to produce a valid final answer."
            )
            return {
                **state,
                "answer": "Unable to produce a verified answer.",
                "reasoning_summary": fallback_summary,
                "checks": checks,
                "status": "failed",
                "retries": new_retries,
                "feedback": feedback,
            }
        logger.warning(
            "[Verifier] No answer to verify — triggering retry (%d/%d).",
            new_retries,
            settings.max_retries,
        )
        return {
            **state,
            "checks": checks,
            "status": "retry",
            "retries": new_retries,
            "feedback": feedback,
        }

    llm = build_verifier_llm()
    messages = [
        SystemMessage(content=VERIFIER_SYSTEM),
        HumanMessage(
            content=VERIFIER_HUMAN.format(
                question=question,
                answer=answer,
                intermediate=intermediate,
            )
        ),
    ]

    response = llm.invoke(messages)
    raw = str(response.content).strip()
    logger.info("[Verifier] Raw response:\n%s", raw)

    parsed = extract_json(raw)
    verdict = str(parsed.get("verdict", "fail")).lower()
    checks = parsed.get("checks", [])
    corrected = parsed.get("corrected_answer")

    # Normalise check dicts
    normalised_checks: list[dict[str, Any]] = []
    if isinstance(checks, list):
        for c in checks:
            if isinstance(c, dict):
                normalised_checks.append({
                    "check_name": str(c.get("check_name", "unknown")),
                    "passed": bool(c.get("passed", False)),
                    "details": str(c.get("details", "")),
                })

    if not normalised_checks:
        normalised_checks.append({
            "check_name": "verifier_output_parse",
            "passed": verdict == "pass",
            "details": "Verifier completed without detailed check entries.",
        })

    all_checks_passed = all(c["passed"] for c in normalised_checks)
    if verdict == "pass" and all_checks_passed:
        logger.info("[Verifier] PASSED.")
        return {
            **state,
            "checks": normalised_checks,
            "status": "success",
            "feedback": "",
        }

    logger.warning("[Verifier] FAILED. corrected_answer=%s", corrected)
    new_retries = retries + 1
    updated_answer = str(corrected).strip() if corrected else answer
    feedback = _format_failure_feedback(normalised_checks, corrected)

    if new_retries >= settings.max_retries:
        logger.error("[Verifier] Max retries reached. Marking as failed.")
        return {
            **state,
            "answer": updated_answer,
            "checks": normalised_checks,
            "status": "failed",
            "retries": new_retries,
            "feedback": feedback,
        }

    return {
        **state,
        "answer": updated_answer,
        "checks": normalised_checks,
        "status": "retry",
        "retries": new_retries,
        "feedback": feedback,
    }
