"""
Constraint-checker skill — validates logical constraints in word problems.

Provides tools the Executor and Verifier can call to check non-negative
counts, slot fits, and boundary conditions without asking the LLM to do it.
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def check_non_negative(value: float, label: str = "value") -> str:
    """
    Check that a numeric value is non-negative.

    Returns a plain-English pass/fail message.

    Examples
    --------
    check_non_negative(9, "total apples")   -> "PASS: total apples (9) is non-negative."
    check_non_negative(-3, "duration")      -> "FAIL: duration (-3) must be non-negative."
    """
    if value >= 0:
        return f"PASS: {label} ({value}) is non-negative."
    return f"FAIL: {label} ({value}) must be non-negative."


@tool
def check_slot_fits(required_minutes: int, slot: str) -> str:
    """
    Check whether a time slot is long enough to fit a meeting.

    slot format: 'HH:MM–HH:MM' or 'HH:MM-HH:MM'.

    Examples
    --------
    check_slot_fits(60, "09:00–09:30") -> "FAIL: slot 09:00–09:30 is 30 min, need 60 min."
    check_slot_fits(60, "11:00–12:00") -> "PASS: slot 11:00–12:00 is 60 min, fits 60 min meeting."
    check_slot_fits(45, "09:45–10:30") -> "PASS: slot 09:45–10:30 is 45 min, fits 45 min meeting."
    """
    for sep in ["–", "-", "to"]:
        if sep in slot:
            parts = slot.split(sep, 1)
            break
    else:
        return f"ERROR: cannot parse slot '{slot}'"

    try:
        def _to_min(s: str) -> int:
            h, m = s.strip().split(":")
            return int(h) * 60 + int(m)

        start_min = _to_min(parts[0])
        end_min = _to_min(parts[1])
        duration = end_min - start_min

        if duration < 0:
            return f"ERROR: slot '{slot}' has negative duration"
        if duration >= required_minutes:
            return (
                f"PASS: slot {slot} is {duration} min, "
                f"fits {required_minutes} min meeting."
            )
        return (
            f"FAIL: slot {slot} is {duration} min, "
            f"need {required_minutes} min."
        )
    except Exception as exc:
        return f"ERROR: {exc}"


@tool
def check_integer_result(value: float, label: str = "result") -> str:
    """
    Check whether a floating-point result is a whole number (no remainder).

    Useful for detecting division errors (e.g., apple counts must be integers).

    Examples
    --------
    check_integer_result(9.0, "total apples") -> "PASS: total apples (9.0) is a whole number."
    check_integer_result(9.5, "total apples") -> "FAIL: total apples (9.5) is not a whole number."
    """
    if float(value).is_integer():
        return f"PASS: {label} ({value}) is a whole number."
    return f"FAIL: {label} ({value}) is not a whole number — check for rounding or division error."
