"""
Skills package — exports all LangChain tools available to the agent.
"""

from reasoning_agent.skills.calculator import calculate
from reasoning_agent.skills.constraint_checker import (
    check_integer_result,
    check_non_negative,
    check_slot_fits,
)
from reasoning_agent.skills.time_parser import (
    compute_duration,
    slot_duration_minutes,
    time_to_minutes,
)

ALL_SKILLS = [
    calculate,
    time_to_minutes,
    compute_duration,
    slot_duration_minutes,
    check_non_negative,
    check_slot_fits,
    check_integer_result,
]

__all__ = [
    "ALL_SKILLS",
    "calculate",
    "time_to_minutes",
    "compute_duration",
    "slot_duration_minutes",
    "check_non_negative",
    "check_slot_fits",
    "check_integer_result",
]
