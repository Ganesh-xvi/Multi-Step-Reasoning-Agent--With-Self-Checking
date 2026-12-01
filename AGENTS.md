# AGENTS.md

> **What is this file?**
> `AGENTS.md` documents the AI agent architecture for this project — following the
> convention popularised by [Anthropic's CLAUDE.md](https://docs.anthropic.com/en/docs/agents-and-tools/agents).
> Any AI coding assistant (Antigravity, Copilot, Cursor, etc.) **must read this file**
> before making changes to the agent code.

---

## Project: Multi-Step Reasoning Agent

A **LangGraph**-powered agent that solves structured word problems in three
distinct phases — Plan, Execute, Verify — with automatic retry logic and
Groq LLM inference.

---

## Architecture Overview

```
START
  │
  ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│ PLANNER  │───▶│ EXECUTOR │───▶│ VERIFIER │
└──────────┘    └──────────┘    └──────────┘
                                      │
                        ┌─────────────┤
                        │             │
                    "retry"        "pass" / "failed"
                        │             │
                        ▼             ▼
                   (loops back)     END
                   to PLANNER
```

### Node Responsibilities

| Node | File | Responsibility |
|------|------|----------------|
| **Planner** | `nodes/planner.py` | Reads question → produces numbered step-by-step plan |
| **Executor** | `nodes/executor.py` | Follows plan → produces intermediate answer (may call skills) |
| **Verifier** | `nodes/verifier.py` | Independently re-checks answer → passes or triggers retry |

---

## Skills (LangChain Tools)

Skills are **deterministic Python tools** bound to the Executor LLM.
They prevent arithmetic errors by keeping math out of the LLM's raw output.

| Skill | File | Tools Provided |
|-------|------|----------------|
| **Calculator** | `skills/calculator.py` | `calculate(expression)` — safe AST-based math eval |
| **Time Parser** | `skills/time_parser.py` | `time_to_minutes`, `compute_duration`, `slot_duration_minutes` |
| **Constraint Checker** | `skills/constraint_checker.py` | `check_non_negative`, `check_slot_fits`, `check_integer_result` |

> ⚠️ **Never use `eval()` in skills.** The calculator uses Python's `ast` module
> for safe expression parsing. All skills must be pure functions with no side effects.

---

## State Shape

All nodes communicate via `AgentState` (a LangGraph `TypedDict`):

```python
class AgentState(TypedDict):
    question: str           # Immutable after entry
    plan: str               # Written by Planner
    intermediate: str       # Written by Executor (raw LLM + tool output)
    answer: str             # Written by Executor, possibly corrected by Verifier
    checks: list[dict]      # Written by Verifier
    status: str             # "success" | "failed" | "retry"
    reasoning_summary: str  # Written by Executor (user-facing)
    retries: int            # Incremented by Verifier on each retry
    error: str              # Set on hard failures
    messages: list          # LangGraph message accumulator
```

---

## Prompts

All prompts live in **`src/reasoning_agent/prompts.py`** — never inline them in node code.

| Prompt | Variable | Purpose |
|--------|----------|---------|
| Planner | `PLANNER_SYSTEM` / `PLANNER_HUMAN` | Produce a numbered plan |
| Executor | `EXECUTOR_SYSTEM` / `EXECUTOR_HUMAN` | Follow plan, output JSON block |
| Verifier | `VERIFIER_SYSTEM` / `VERIFIER_HUMAN` | Independently verify, output JSON |

**Output format contract** — every prompt specifies the exact JSON schema
the downstream node parser expects. Breaking a schema here will break parsing.

---

## Configuration

All configuration is in `src/reasoning_agent/config.py` via `pydantic-settings`.
Environment variables (or `.env`) override defaults:

| Variable | Default | Description |
|----------|---------|-------------|
| `groq_api_key` | *(required)* | Groq API key |
| `groq_model` | `qwen/qwen3.8-27b` | LLM model name |
| `llm_temperature` | `0.0` | Temperature (0 = deterministic) |
| `max_retries` | `3` | Max Planner→Executor→Verifier cycles |
| `log_level` | `INFO` | Python logging level |
| `log_dir` | `logs` | Directory for JSONL run logs |

---

## Adding a New Skill

1. Create `src/reasoning_agent/skills/my_skill.py`.
2. Decorate your function(s) with `@tool` from `langchain_core.tools`.
3. Add them to `ALL_SKILLS` in `src/reasoning_agent/skills/__init__.py`.
4. Add unit tests in `tests/test_skills.py`.

> Skills are automatically available to the Executor — no other wiring needed.

---

## Running the Agent

```bash
# Single question (JSON output)
python agent.py "If a train leaves at 14:30 and arrives at 18:05, how long?"

# Single question (pretty output)
python agent.py --pretty "Alice has 3 red apples and twice as many green. Total?"

# Interactive REPL
python agent.py --pretty
```

---

## Testing

```bash
# Skill unit tests (no LLM calls, fast)
pytest tests/test_skills.py -v

# Easy integration tests
pytest tests/test_easy.py -v

# Tricky integration tests
pytest tests/test_tricky.py -v

# Full suite with coverage
pytest --cov=src/reasoning_agent --cov-report=term-missing
```

---

## Code Conventions

- **Type hints everywhere** — all functions must have full type annotations.
- **No business logic in prompts.py** — prompts are strings only.
- **No LLM calls in skills** — skills are pure Python tools.
- **Logging over print** — use `logger = logging.getLogger(__name__)`.
- **Pydantic for all schemas** — no raw dicts crossing public API boundaries.
- **Single responsibility per node** — a node does exactly one of: Plan, Execute, Verify.

---

## Directory Map

```
src/reasoning_agent/
├── __init__.py          ← Public API: solve()
├── agent.py             ← solve() implementation + logging
├── cli.py               ← CLI & REPL entry point
├── config.py            ← Settings (pydantic-settings)
├── graph.py             ← LangGraph StateGraph
├── prompts.py           ← All LLM prompts
├── schemas.py           ← Pydantic output schemas
├── state.py             ← AgentState TypedDict
├── utils.py             ← JSON extraction & thinking-tag helpers
├── nodes/
│   ├── planner.py
│   ├── executor.py
│   └── verifier.py
└── skills/
    ├── __init__.py      ← ALL_SKILLS list
    ├── calculator.py
    ├── time_parser.py
    └── constraint_checker.py
```
