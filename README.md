# Reasoning Agent 🤖

> Multi-Step Reasoning Agent with Self-Checking — Interview Assignment  
> **Stack:** LangGraph · LangChain · Groq (qwen/qwen3.8-27b) · Pydantic · Python 3.11+

---

## What It Does

Solves structured word problems (math, logic, time/constraint) in **three phases**:

1. **Planner** — reads the question and generates a step-by-step plan
2. **Executor** — follows the plan, calls tools (calculator, time parser, constraint checker) to produce an intermediate answer
3. **Verifier** — independently re-solves and checks the answer; retries up to 3× if it fails

The user sees only a clean JSON output — not raw chain-of-thought.

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) **or** pip
- A Groq API key → [console.groq.com](https://console.groq.com)

### 2. Install

**Using `uv` (recommended — fast, reproducible):**
```bash
uv sync
```

**Using pip:**
```bash
pip install -r requirements.txt
```

**Install in editable mode (for development):**
```bash
pip install -e ".[dev]"
```

### 3. Configure

The `.env` file is already present. Ensure it contains:
```env
groq_api_key = your_groq_api_key_here
```

### 4. Run

```bash
# Single question — raw JSON output
python agent.py "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"

# Single question — pretty formatted output
python agent.py --pretty "Alice has 3 red apples and twice as many green. Total?"

# Interactive REPL
python agent.py --pretty
```

---

## Example Output

```json
{
  "answer": "3 hours 35 minutes",
  "status": "success",
  "reasoning_visible_to_user": "The train departs at 14:30 and arrives at 18:05. The difference is 3 hours and 35 minutes.",
  "metadata": {
    "plan": "1. Extract times  2. Convert to minutes  3. Subtract  4. Format",
    "checks": [
      {
        "check_name": "independent_re_solve",
        "passed": true,
        "details": "18:05 - 14:30 = 3h 35m, matches proposed answer."
      },
      {
        "check_name": "non_negative_check",
        "passed": true,
        "details": "Duration 215 minutes > 0."
      }
    ],
    "retries": 0
  }
}
```

---

## Project Structure

```
14_interview_assignment/
├── .env                          # API keys (not committed)
├── .python-version               # Python 3.11 (for uv)
├── pyproject.toml                # uv project + tool config
├── requirements.txt              # pip-compatible dependencies
├── AGENTS.md                     # AI agent architecture docs
├── agent.py                      # CLI entry point
│
├── src/reasoning_agent/
│   ├── __init__.py               # Public API: solve()
│   ├── agent.py                  # solve() + logging
│   ├── cli.py                    # CLI & REPL entry point
│   ├── config.py                 # Settings (pydantic-settings)
│   ├── graph.py                  # LangGraph StateGraph
│   ├── prompts.py                # All LLM prompts
│   ├── schemas.py                # Pydantic output schemas
│   ├── state.py                  # AgentState TypedDict
│   ├── utils.py                  # Thinking-tag stripping & JSON extraction
│   │
│   ├── nodes/
│   │   ├── planner.py            # Planner node
│   │   ├── executor.py           # Executor node (tool-calling)
│   │   └── verifier.py           # Verifier node
│   │
│   └── skills/                   # LangChain tools
│       ├── calculator.py         # Safe AST-based math eval
│       ├── time_parser.py        # HH:MM parsing & duration
│       └── constraint_checker.py # Non-negative, slot-fits checks
│
├── tests/
│   ├── conftest.py               # Shared fixtures
│   ├── test_skills.py            # Unit tests (no LLM)
│   ├── test_easy.py              # 10 easy integration tests
│   └── test_tricky.py            # 5 tricky edge-case tests
│
└── logs/
    └── runs.jsonl                # Auto-generated run log
```

---

## Running Tests

```bash
# Fast skill unit tests (no LLM — run these first)
pytest tests/test_skills.py -v

# Integration tests (require Groq API key + network)
pytest tests/test_easy.py -v
pytest tests/test_tricky.py -v

# Full suite with coverage report
pytest --cov=src/reasoning_agent --cov-report=term-missing
```

---

## Where Prompts Live

All three prompts are in [`src/reasoning_agent/prompts.py`](src/reasoning_agent/prompts.py):

| Prompt | Variables | Purpose |
|--------|-----------|---------|
| Planner | `PLANNER_SYSTEM`, `PLANNER_HUMAN` | Generate numbered plan |
| Executor | `EXECUTOR_SYSTEM`, `EXECUTOR_HUMAN` | Follow plan, output JSON |
| Verifier | `VERIFIER_SYSTEM`, `VERIFIER_HUMAN` | Independently verify, output JSON |

Each prompt:
- Specifies the **exact output format** (numbered list or JSON block)
- Includes **2–3 few-shot examples** for reliability
- Uses `{placeholder}` variables for question/plan/answer injection

---

## Prompt Design Rationale

### Why separate prompts?
Keeping prompts isolated means you can tune one phase without affecting the others.
The Planner needs no examples of arithmetic; the Executor needs no examples of planning.

### Why few-shot examples in every prompt?
LLMs reliably produce the expected JSON format when shown 2–3 concrete examples.
Without them, format drift causes parsing failures.

### Why temperature=0?
All three phases require deterministic, reproducible outputs.
Higher temperatures cause non-JSON responses that break parsing.

### What didn't work well
- Combining Planner + Executor into one prompt: the LLM would skip plan steps
- Using `response_format={"type": "json_object"}` with Groq: not all models support it reliably
- Giving the Verifier access to tools: it would over-call tools and forget to output a verdict

### What would improve with more time
- Stream intermediate reasoning to the user (via LangGraph streaming)
- Add a Router node that picks the right skill set per question type
- Fine-tune the verifier to also output confidence scores
- Persist conversation state to Redis for multi-turn support

---

## Skills (Tools)

The Executor can call these deterministic Python tools:

| Tool | Description |
|------|-------------|
| `calculate(expr)` | Safe math evaluation via Python AST (no `eval`) |
| `time_to_minutes(HH:MM)` | Convert time string to minutes from midnight |
| `compute_duration(start, end)` | Compute human-readable duration between two times |
| `slot_duration_minutes(slot)` | Compute slot length in minutes |
| `check_non_negative(value)` | Assert a value ≥ 0 |
| `check_slot_fits(minutes, slot)` | Check if a slot is long enough for a meeting |
| `check_integer_result(value)` | Assert a value is a whole number |

---

## Assumptions

1. All time problems are **same-day** unless the question explicitly says otherwise.
2. The agent uses **qwen/qwen3.8-27b** on Groq — swap via `groq_model` in `.env`.
3. The `.env` file uses `groq_api_key` (lowercase with underscore) as the key name.
4. Run logs are written to `logs/runs.jsonl` (auto-created).
