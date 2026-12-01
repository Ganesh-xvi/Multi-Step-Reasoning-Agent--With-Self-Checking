"""
CLI module for the Reasoning Agent.

Exposed both via `reasoning-agent` console script and root `agent.py`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from reasoning_agent.agent import solve
from reasoning_agent.config import settings
from reasoning_agent.schemas import AgentResponse

_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "groq",
    "groq._base_client",
    "langsmith",
)


def _configure_logging(quiet: bool = False) -> None:
    """Show agent step logs cleanly while silencing noisy HTTP/SDK logs."""
    console_level = (
        logging.WARNING
        if quiet
        else getattr(logging, settings.log_level.upper(), logging.INFO)
    )

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    try:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "agent.log", encoding="utf-8")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
    except OSError:
        pass

    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def _print_response(response: AgentResponse, pretty: bool = False) -> None:
    data = response.model_dump()
    if pretty:
        print("\n" + "=" * 60)
        print(f"  Answer : {data['answer']}")
        print(f"  Status : {data['status']}")
        print(f"  Reason : {data['reasoning_visible_to_user']}")
        print(f"  Retries: {data['metadata']['retries']}")
        print("=" * 60)
        checks = data["metadata"]["checks"]
        if checks:
            print("  Checks:")
            for c in checks:
                icon = "✅" if c["passed"] else "❌"
                print(f"    {icon} {c['check_name']}: {c['details']}")
        print()
    else:
        print(json.dumps(data, indent=2))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Step Reasoning Agent — powered by LangGraph + Groq"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to solve (omit for interactive REPL mode)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        default=False,
        help="Human-friendly output instead of raw JSON",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="Hide intermediate Planner/Executor/Verifier logs on console",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for CLI and REPL."""
    args = _parse_args()
    _configure_logging(quiet=args.quiet)

    if args.question:
        response = solve(args.question)
        _print_response(response, pretty=args.pretty)
        return

    print("🤖 Reasoning Agent — type your question, or 'quit' to exit.")
    print("   Use --pretty flag for formatted output.\n")
    while True:
        try:
            question = input("❓ Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        response = solve(question)
        _print_response(response, pretty=args.pretty)
