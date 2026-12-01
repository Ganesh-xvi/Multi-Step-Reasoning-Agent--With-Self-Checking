"""
Skill unit tests — verify each tool produces the correct output independently.
No LLM calls are made here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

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


class TestCalculator:
    def test_addition(self):
        assert calculate.invoke({"expression": "14 * 60 + 30"}) == "870"

    def test_subtraction(self):
        assert calculate.invoke({"expression": "1085 - 870"}) == "215"

    def test_floor_division(self):
        assert calculate.invoke({"expression": "215 // 60"}) == "3"

    def test_modulo(self):
        assert calculate.invoke({"expression": "215 % 60"}) == "35"

    def test_power(self):
        assert calculate.invoke({"expression": "2 ** 8"}) == "256"

    def test_percentage(self):
        assert calculate.invoke({"expression": "0.15 * 200"}) == "30"

    def test_chained_discount(self):
        result = calculate.invoke({"expression": "80 * 0.8 * 0.9"})
        assert result == "57.6" or float(result) == pytest.approx(57.6)

    def test_invalid_expression(self):
        result = calculate.invoke({"expression": "__import__('os')"})
        assert result.startswith("ERROR")


class TestTimeParser:
    def test_time_to_minutes(self):
        assert time_to_minutes.invoke({"time_str": "14:30"}) == "870"
        assert time_to_minutes.invoke({"time_str": "18:05"}) == "1085"
        assert time_to_minutes.invoke({"time_str": "00:00"}) == "0"

    def test_compute_duration(self):
        assert compute_duration.invoke({"start_time": "14:30", "end_time": "18:05"}) == "3 hours 35 minutes"
        assert compute_duration.invoke({"start_time": "09:45", "end_time": "10:30"}) == "45 minutes"
        assert compute_duration.invoke({"start_time": "11:00", "end_time": "12:00"}) == "1 hour"

    def test_slot_duration_minutes(self):
        assert slot_duration_minutes.invoke({"slot": "09:00–09:30"}) == "30"
        assert slot_duration_minutes.invoke({"slot": "09:45–10:30"}) == "45"
        assert slot_duration_minutes.invoke({"slot": "11:00–12:00"}) == "60"

    def test_invalid_time(self):
        result = time_to_minutes.invoke({"time_str": "25:99"})
        assert result.startswith("ERROR")


class TestConstraintChecker:
    def test_non_negative_pass(self):
        result = check_non_negative.invoke({"value": 9.0, "label": "total"})
        assert "PASS" in result

    def test_non_negative_fail(self):
        result = check_non_negative.invoke({"value": -1.0, "label": "count"})
        assert "FAIL" in result

    def test_slot_fits_pass(self):
        result = check_slot_fits.invoke({"required_minutes": 60, "slot": "11:00–12:00"})
        assert "PASS" in result

    def test_slot_fits_fail(self):
        result = check_slot_fits.invoke({"required_minutes": 60, "slot": "09:00–09:30"})
        assert "FAIL" in result

    def test_integer_result_pass(self):
        result = check_integer_result.invoke({"value": 9.0, "label": "apples"})
        assert "PASS" in result

    def test_integer_result_fail(self):
        result = check_integer_result.invoke({"value": 9.5, "label": "apples"})
        assert "FAIL" in result
