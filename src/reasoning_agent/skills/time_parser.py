"""
Time-parser skill — parses HH:MM time strings and computes durations.

Provides tools the Executor can call to handle time-based problems reliably
without relying on the LLM to do raw arithmetic on time values.
"""

from __future__ import annotations

from langchain_core.tools import tool


def _parse_hhmm(time_str: str) -> int:
    """Convert 'HH:MM' string to total minutes from midnight."""
    time_str = time_str.strip()
    parts = time_str.split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM format, got: '{time_str}'")
    hours, minutes = int(parts[0]), int(parts[1])
    if not (0 <= hours <= 23 and 0 <= minutes <= 59):
        raise ValueError(f"Invalid time: {hours}:{minutes:02d}")
    return hours * 60 + minutes


def _minutes_to_hhmm(total_minutes: int) -> str:
    """Convert total minutes to 'Xh Ym' human-readable string."""
    hours, mins = divmod(abs(total_minutes), 60)
    sign = "-" if total_minutes < 0 else ""
    if hours == 0:
        return f"{sign}{mins} minute{'s' if mins != 1 else ''}"
    if mins == 0:
        return f"{sign}{hours} hour{'s' if hours != 1 else ''}"
    return f"{sign}{hours} hour{'s' if hours != 1 else ''} {mins} minute{'s' if mins != 1 else ''}"


@tool
def time_to_minutes(time_str: str) -> str:
    """
    Convert a time string in HH:MM format to total minutes from midnight.

    Examples
    --------
    time_to_minutes("14:30") -> "870"
    time_to_minutes("18:05") -> "1085"
    time_to_minutes("09:00") -> "540"
    """
    try:
        result = _parse_hhmm(time_str)
        return str(result)
    except ValueError as exc:
        return f"ERROR: {exc}"


@tool
def compute_duration(start_time: str, end_time: str) -> str:
    """
    Compute the duration between two HH:MM times.

    Returns a human-readable string like "3 hours 35 minutes".
    Both times must be on the same day (end_time >= start_time).

    Examples
    --------
    compute_duration("14:30", "18:05") -> "3 hours 35 minutes"
    compute_duration("09:45", "10:30") -> "45 minutes"
    compute_duration("11:00", "12:00") -> "1 hour"
    """
    try:
        start_min = _parse_hhmm(start_time)
        end_min = _parse_hhmm(end_time)
        if end_min < start_min:
            return f"ERROR: end_time '{end_time}' is before start_time '{start_time}'"
        duration = end_min - start_min
        return _minutes_to_hhmm(duration)
    except ValueError as exc:
        return f"ERROR: {exc}"


@tool
def slot_duration_minutes(slot: str) -> str:
    """
    Compute the duration of a time slot in minutes.

    The slot must be in 'HH:MM–HH:MM' or 'HH:MM-HH:MM' format.

    Examples
    --------
    slot_duration_minutes("09:00–09:30") -> "30"
    slot_duration_minutes("09:45–10:30") -> "45"
    slot_duration_minutes("11:00–12:00") -> "60"
    """
    try:
        for sep in ["–", "-", "to"]:
            if sep in slot:
                parts = slot.split(sep, 1)
                break
        else:
            return "ERROR: Could not find separator in slot string"

        start_min = _parse_hhmm(parts[0].strip())
        end_min = _parse_hhmm(parts[1].strip())
        if end_min < start_min:
            return f"ERROR: end is before start in slot '{slot}'"
        return str(end_min - start_min)
    except ValueError as exc:
        return f"ERROR: {exc}"
