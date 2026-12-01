"""
Tricky test cases — edge cases where naive one-step reasoning often fails.

These test multi-step logic, boundary conditions, slot-fitting, and
ambiguous quantities.
"""

from __future__ import annotations

import pytest

from tests.conftest import assert_valid_response


TRICKY_CASES = [
    # 1. Meeting slot fitting — boundary condition (slot exactly fits)
    (
        "A meeting needs 60 minutes. Free slots are: 09:00–09:30, 09:45–10:30, 11:00–12:00. "
        "Which slots can fit the meeting?",
        ["11:00", "12:00"],  # Only the 60-minute slot fits
        "Only the 11:00–12:00 slot (exactly 60 min) should be accepted; 09:45–10:30 is only 45 min",
    ),
    # 2. Overnight journey — naive subtraction gives negative result
    (
        "A bus departs at 23:00 and arrives at 02:30 the next morning. "
        "How long is the journey?",
        ["3", "30"],  # 3 hours 30 minutes crossing midnight
        "Must handle times that cross midnight (add 24h to end time)",
    ),
    # 3. Ambiguous phrasing — 'as many as' vs 'times as many'
    (
        "Tom has 5 stickers. Sara has as many stickers as Tom has plus 3. "
        "How many stickers does Sara have?",
        ["8"],
        "5 + 3 = 8; must not interpret 'as many as' as multiplication",
    ),
    # 4. Multi-step chained percentage
    (
        "A jacket costs $80. It is first discounted by 20%, then discounted again by 10% "
        "on the new price. What is the final price?",
        ["57.60", "57.6"],  # 80 * 0.8 * 0.9 = 57.60
        "Must apply discounts sequentially, not additively (20+10=30% would give $56)",
    ),
    # 5. Edge case: zero result
    (
        "A train departs at 10:00 and arrives at 10:00 the same day. How long is the journey?",
        ["0", "zero", "no time", "instantly"],
        "Zero-duration journey must not produce a negative or error result",
    ),
]


@pytest.mark.parametrize("question, keywords, hint", TRICKY_CASES)
def test_tricky_question(solve_fn, question: str, keywords: list[str], hint: str) -> None:
    """
    Tricky questions must return a valid response.

    We accept both 'success' and 'failed' statuses — the important thing is
    that the agent runs to completion and the response is well-formed.
    For success cases we additionally check that the answer contains a keyword.
    """
    response = solve_fn(question)
    assert_valid_response(response)

    print(f"\n🧩 Q: {question}")
    print(f"   Hint: {hint}")
    print(f"   A: {response.answer}")
    print(f"   Status: {response.status} | Retries: {response.metadata.retries}")
    for c in response.metadata.checks:
        icon = "✅" if c.passed else "❌"
        print(f"   {icon} {c.check_name}: {c.details}")

    if response.status == "success":
        answer_lower = response.answer.lower()
        assert any(kw.lower() in answer_lower for kw in keywords), (
            f"Expected one of {keywords} in answer '{response.answer}'.\n"
            f"Hint: {hint}"
        )
