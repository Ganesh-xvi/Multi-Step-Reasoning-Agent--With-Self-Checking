"""
Easy test cases — basic arithmetic and time-difference problems.

These should always pass on the first attempt with zero retries.
"""

from __future__ import annotations

import pytest

from tests.conftest import assert_valid_response


EASY_CASES = [
    # (question, expected_keywords_in_answer)
    (
        "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
        ["3", "35"],  # 3 hours 35 minutes
    ),
    (
        "Alice has 3 red apples and twice as many green apples as red. How many apples does she have in total?",
        ["9"],
    ),
    (
        "What is 15% of 200?",
        ["30"],
    ),
    (
        "A shop sells pencils for $0.50 each. If I buy 12 pencils, how much do I pay?",
        ["6"],
    ),
    (
        "A car travels at 60 km/h for 2.5 hours. How far does it travel?",
        ["150"],
    ),
    (
        "If today is Monday and an event is in 10 days, what day of the week is the event?",
        ["thursday", "Thursday"],
    ),
    (
        "A recipe calls for 3/4 cup of sugar. If I triple the recipe, how much sugar do I need?",
        ["2", "quarter", "2.25", "nine"],  # 2.25 cups or 2 and 1/4 cups
    ),
    (
        "What is 2 to the power of 8?",
        ["256"],
    ),
    (
        "If a meeting starts at 09:15 and lasts 45 minutes, when does it end?",
        ["10:00", "10:00"],
    ),
    (
        "Bob earns $1,200 per month. How much does he earn per year?",
        ["14400", "14,400"],
    ),
]


@pytest.mark.parametrize("question, keywords", EASY_CASES)
def test_easy_question(solve_fn, question: str, keywords: list[str]) -> None:
    """Each easy question must return a valid response containing expected keywords."""
    response = solve_fn(question)
    assert_valid_response(response)

    answer_lower = response.answer.lower()
    # At least one keyword must appear in the answer
    assert any(kw.lower() in answer_lower for kw in keywords), (
        f"Expected one of {keywords} in answer '{response.answer}' "
        f"for question: '{question}'"
    )

    print(f"\n✅ Q: {question}")
    print(f"   A: {response.answer}")
    print(f"   Status: {response.status} | Retries: {response.metadata.retries}")
