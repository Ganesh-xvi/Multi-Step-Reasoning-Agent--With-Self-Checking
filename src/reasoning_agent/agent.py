"""
Public API for the Reasoning Agent.

solve(question) is the single entry point for all interfaces
(CLI, HTTP, notebook, tests).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from reasoning_agent.config import settings
from reasoning_agent.graph import app
from reasoning_agent.schemas import AgentMetadata, AgentResponse, CheckResult

logger = logging.getLogger(__name__)


def solve(question: str) -> AgentResponse:
    """
    Solve a word problem using the multi-step reasoning agent.

    Parameters
    ----------
    question : str
        The plain-text question to solve.

    Returns
    -------
    AgentResponse
        Fully structured response including answer, status, reasoning, and metadata.
    """
    logger.info("=== solve() called with: %s ===", question)

    initial_state = {
        "question": question,
        "retries": 0,
        "feedback": "",
        "checks": [],
        "messages": [],
    }

    final_state = app.invoke(initial_state)

    checks = [
        CheckResult(
            check_name=c["check_name"],
            passed=c["passed"],
            details=c["details"],
        )
        for c in final_state.get("checks", [])
    ]

    metadata = AgentMetadata(
        plan=final_state.get("plan", ""),
        checks=checks,
        retries=final_state.get("retries", 0),
    )

    response = AgentResponse(
        answer=final_state.get("answer", ""),
        status=final_state.get("status", "failed"),
        reasoning_visible_to_user=final_state.get("reasoning_summary", ""),
        metadata=metadata,
    )

    _write_log(question, response)
    return response


def _write_log(question: str, response: AgentResponse) -> None:
    """Append the run to a JSONL log file in the logs/ directory."""
    try:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "runs.jsonl"
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "question": question,
            "response": response.model_dump(),
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as exc:
        logger.warning("Failed to write log: %s", exc)
