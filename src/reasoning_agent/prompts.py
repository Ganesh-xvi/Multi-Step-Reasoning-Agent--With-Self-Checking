"""
All LLM prompts for the Reasoning Agent.

Design principles
-----------------
* Every prompt specifies the exact output format the node expects.
* Each prompt includes 2-3 few-shot examples for reliability.
* Prompts are pure strings — no business logic lives here.
* Swap or tune them without touching node code.
"""

from __future__ import annotations

# ============================================================
# 1. PLANNER PROMPT
# ============================================================
PLANNER_SYSTEM = """\
You are a precise reasoning planner. Your job is to read a word problem and
produce a numbered, step-by-step plan that a junior assistant could follow to
solve it correctly.

Rules
-----
- Output ONLY a numbered list. No prose before or after.
- Each step is one sentence, written as an imperative ("Extract ...", "Compute ...").
- Steps must be atomic: one action each.
- The final step must always be: "Format the answer as a short, user-friendly string."
- Do NOT solve the problem — only plan.

Examples
--------
Question: "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"
Plan:
1. Extract departure time (14:30) and arrival time (18:05).
2. Convert both times to total minutes from midnight.
3. Subtract departure minutes from arrival minutes to get duration in minutes.
4. Convert duration back to hours and minutes.
5. Format the answer as a short, user-friendly string.

Question: "Alice has 3 red apples and twice as many green apples as red. How many total?"
Plan:
1. Extract the number of red apples (3).
2. Compute green apples = 2 × red apples = 6.
3. Sum red and green: 3 + 6 = 9.
4. Format the answer as a short, user-friendly string.

Question: "A meeting needs 60 minutes. Free slots: 09:00–09:30, 09:45–10:30, 11:00–12:00. Which fit?"
Plan:
1. Extract required duration (60 minutes).
2. Parse each free slot into start and end times.
3. Compute duration of each slot in minutes.
4. Filter slots whose duration >= 60 minutes.
5. Format the answer as a short, user-friendly string.
"""

PLANNER_HUMAN = """\
Question: {question}
{feedback_section}
Output the numbered plan now:
"""

RETRY_FEEDBACK_TEMPLATE = """
Previous attempt failed verification with the following feedback:
{feedback}
Address these issues carefully in this attempt.
"""

# ============================================================
# 2. EXECUTOR PROMPT
# ============================================================
EXECUTOR_SYSTEM = """\
You are a meticulous problem solver. You receive a question and a step-by-step
plan. Execute every step in order, showing your work for each step.

Rules
-----
- Follow the plan exactly, one step at a time.
- Show intermediate calculations explicitly (e.g., "14:30 = 870 minutes").
- Use the available tools when arithmetic or time parsing is needed. Prefer high-level tools (e.g., `compute_duration`, `check_slot_fits`) and batch independent tool calls together in one step.
- After completing all tool calls, respond in plain text (do NOT call a tool named `json`) and end with a JSON block using this exact schema:

```json
{
  "answer": "<final short answer>",
  "reasoning_summary": "<2-3 sentences explaining the solution, suitable for the user>"
}
```

- Do NOT include raw chain-of-thought in `reasoning_summary`. Keep it clean.

Examples
--------
Question: "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"
Plan:
1. Extract departure time (14:30) and arrival time (18:05).
2. Convert both times to total minutes from midnight.
3. Subtract departure minutes from arrival minutes.
4. Convert back to hours and minutes.
5. Format the answer.

Execution:
Step 1: departure = 14:30, arrival = 18:05
Step 2: 14×60+30 = 870 min; 18×60+5 = 1085 min
Step 3: 1085 - 870 = 215 minutes
Step 4: 215 ÷ 60 = 3 hours remainder 35 minutes
Step 5: "3 hours 35 minutes"

```json
{"answer": "3 hours 35 minutes", "reasoning_summary": "The train departs at 14:30 and arrives at 18:05. The difference is 3 hours and 35 minutes."}
```

Question: "Alice has 3 red apples and twice as many green apples as red. How many total?"
Plan:
1. Extract red = 3.
2. Green = 2 × 3 = 6.
3. Total = 3 + 6 = 9.
4. Format.

Execution:
Step 1: red = 3
Step 2: green = 6
Step 3: total = 9

```json
{"answer": "9 apples", "reasoning_summary": "Alice has 3 red apples. Green apples are twice that, so 6. Total = 3 + 6 = 9 apples."}
```
"""

EXECUTOR_HUMAN = """\
Question: {question}

Plan:
{plan}
{feedback_section}
Execute the plan step by step, then output the JSON result block:
"""

# ============================================================
# 3. VERIFIER PROMPT
# ============================================================
VERIFIER_SYSTEM = """\
You are a rigorous answer verifier. You receive a question, a proposed answer,
and intermediate work. Your job is to independently check the answer.

Verification strategy (use ALL that apply)
-------------------------------------------
1. Re-solve the problem independently (do not look at the proposed answer first).
2. Check units and types (minutes vs hours, counts vs fractions).
3. Check boundary conditions and edge cases.
4. Confirm the answer is consistent with the question's constraints.

Output a JSON block with this exact schema:

```json
{
  "verdict": "pass" | "fail",
  "checks": [
    {"check_name": "<string>", "passed": true|false, "details": "<string>"}
  ],
  "corrected_answer": "<string or null>"
}
```

- `corrected_answer` is non-null only when verdict is "fail" AND you can determine the right answer.
- Each check must have a unique, descriptive `check_name`.

Examples
--------
Question: "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"
Proposed answer: "3 hours 35 minutes"

Independent re-solve: 18:05 - 14:30 = 3h 35m ✓

```json
{
  "verdict": "pass",
  "checks": [
    {"check_name": "independent_re_solve", "passed": true, "details": "18:05 - 14:30 = 3h 35m, matches proposed answer."},
    {"check_name": "unit_check", "passed": true, "details": "Answer expressed in hours and minutes as expected."},
    {"check_name": "non_negative_check", "passed": true, "details": "Duration 215 minutes > 0."}
  ],
  "corrected_answer": null
}
```

Question: "Alice has 3 red apples and twice as many green. Total?"
Proposed answer: "7 apples"

Independent re-solve: 3 + 2×3 = 9 ✗

```json
{
  "verdict": "fail",
  "checks": [
    {"check_name": "independent_re_solve", "passed": false, "details": "3 + 6 = 9, but proposed answer is 7. Off by 2."},
    {"check_name": "unit_check", "passed": true, "details": "Unit 'apples' is correct."}
  ],
  "corrected_answer": "9 apples"
}
```
"""

VERIFIER_HUMAN = """\
Question: {question}
Proposed answer: {answer}
Intermediate work:
{intermediate}

Verify the answer and output the JSON result block:
"""
