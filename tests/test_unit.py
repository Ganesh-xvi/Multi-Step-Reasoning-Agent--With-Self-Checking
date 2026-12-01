"""
Unit tests for utils and graph retry/verification logic (no live LLM calls).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from groq import BadRequestError
import httpx

from reasoning_agent.nodes.executor import _recover_json_tool_failure
from reasoning_agent.nodes.verifier import verifier_node
from reasoning_agent.utils import extract_json, strip_thinking


class TestUtils:
    def test_strip_thinking_closed(self):
        text = "<think>long reasoning</think>\n```json\n{\"answer\": \"9\"}\n```"
        assert strip_thinking(text) == '```json\n{"answer": "9"}\n```'

    def test_strip_thinking_unclosed(self):
        text = "1. Step one\n<think>truncated thought"
        assert strip_thinking(text) == "1. Step one"

    def test_extract_json_from_fence_with_thinking(self):
        raw = '<think>hmm</think>\nStep 1 done.\n```json\n{"answer": "42", "reasoning_summary": "Done."}\n```'
        parsed = extract_json(raw)
        assert parsed["answer"] == "42"
        assert parsed["reasoning_summary"] == "Done."

    def test_extract_json_raw_object_fallback(self):
        raw = 'Final result: {"verdict": "pass", "checks": [], "corrected_answer": null}'
        parsed = extract_json(raw)
        assert parsed["verdict"] == "pass"


class TestVerifierRetryBounds:
    def test_empty_answer_stops_at_max_retries(self):
        state = {
            "question": "Test?",
            "answer": "",
            "intermediate": "partial",
            "retries": 2,  # max_retries is 3 -> next is 3 -> failed
        }
        result = verifier_node(state)
        assert result["status"] == "failed"
        assert result["retries"] == 3
        assert result["answer"]
        assert result["checks"][0]["passed"] is False

    def test_empty_answer_retries_below_max(self):
        state = {
            "question": "Test?",
            "answer": "",
            "intermediate": "partial",
            "retries": 0,
        }
        result = verifier_node(state)
        assert result["status"] == "retry"
        assert result["retries"] == 1
        assert "feedback" in result

    def test_verifier_pass_sets_success(self):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content='```json\n{"verdict": "pass", "checks": [{"check_name": "re_solve", "passed": true, "details": "OK"}], "corrected_answer": null}\n```'
        )
        with patch("reasoning_agent.nodes.verifier.build_verifier_llm", return_value=mock_llm):
            result = verifier_node({
                "question": "1+1?",
                "answer": "2",
                "intermediate": "1+1=2",
                "retries": 0,
            })
        assert result["status"] == "success"
        assert result["checks"][0]["passed"] is True


class TestExecutorRecovery:
    def test_recover_json_tool_failure(self):
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(400, request=req)
        body = {
            "error": {
                "code": "tool_use_failed",
                "failed_generation": (
                    '{"name": "json", "arguments": {"answer": "3 hours 35 minutes", '
                    '"reasoning_summary": "Difference is 215 minutes."}}'
                ),
            }
        }
        exc = BadRequestError("tool_use_failed", response=resp, body=body)
        recovered = _recover_json_tool_failure(exc)
        assert recovered is not None
        parsed = extract_json(recovered)
        assert parsed["answer"] == "3 hours 35 minutes"
