"""
CLI entry point wrapper for the Reasoning Agent.

Usage
-----
    python agent.py                        # Interactive REPL
    python agent.py "How long is 14:30 to 18:05?"
    python agent.py --pretty               # Interactive with pretty-print output
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is on the path when running directly without editable install
sys.path.insert(0, str(Path(__file__).parent / "src"))

from reasoning_agent.cli import main

if __name__ == "__main__":
    main()
