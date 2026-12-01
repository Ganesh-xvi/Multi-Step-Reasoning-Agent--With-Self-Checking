"""
Calculator skill — safe arithmetic evaluation tool for the Executor.

Uses Python's ast module for safe expression parsing (no eval() on raw strings).
"""

from __future__ import annotations

import ast
import math
import operator

from langchain_core.tools import tool

# Allowed operators for the safe evaluator
_OPERATORS: dict[type, any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "sqrt": math.sqrt,
    "min": min,
    "max": max,
}


def _safe_eval(node: ast.AST) -> int | float:
    """Recursively evaluate an AST node using only allowed operators."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _OPERATORS[op_type](_safe_eval(node.operand))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed")
        func_name = node.func.id
        if func_name not in _SAFE_FUNCTIONS:
            raise ValueError(f"Function '{func_name}' is not allowed")
        args = [_safe_eval(a) for a in node.args]
        return _SAFE_FUNCTIONS[func_name](*args)

    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


@tool
def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression and return the numeric result.

    Supports: +, -, *, /, //, %, **, abs(), round(), floor(), ceil(),
              sqrt(), min(), max().

    Examples
    --------
    calculate("14 * 60 + 30")       -> "870.0"
    calculate("1085 - 870")          -> "215.0"
    calculate("215 / 60")            -> "3.5833..."
    calculate("215 // 60")           -> "3.0"
    calculate("215 % 60")            -> "35.0"
    calculate("round(3.14159, 2)")   -> "3.14"
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        # Return integer representation when the result is a whole number
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)
    except Exception as exc:
        return f"ERROR: {exc}"
