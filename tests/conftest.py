"""
Shared pytest fixtures for all test modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Put src/ on the path so tests can import reasoning_agent
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from reasoning_agent.schemas import AgentResponse


@pytest.fixture(scope="session")
def solve_fn():
    """Return the solve() function — single session-scoped import."""
    from reasoning_agent.agent import solve
    return solve


def assert_valid_response(response: AgentResponse) -> None:
    """Shared assertion helper for all test cases."""
    assert isinstance(response, AgentResponse), "Response must be an AgentResponse"
    assert response.status in {"success", "failed"}, f"Unexpected status: {response.status}"
    assert response.answer, "Answer must not be empty"
    assert response.reasoning_visible_to_user, "Reasoning must not be empty"
    assert isinstance(response.metadata.retries, int)
    assert response.metadata.retries >= 0
