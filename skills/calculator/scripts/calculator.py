#!/usr/bin/env python3
"""
Calculator script for evaluating mathematical expressions.
Supports arithmetic, math functions, constants, and basic statistics.

Usage:
    python3 calculator.py "2 + 3 * 4"
    python3 calculator.py "sqrt(16) + sin(pi/2)"
    python3 calculator.py "mean([1, 2, 3, 4, 5])"
"""

import sys
import math
import statistics
import re


def safe_eval(expression: str) -> float:
    """Safely evaluate a mathematical expression."""
    # Define allowed names
    allowed_names = {
        # Constants
        "pi": math.pi,
        "e": math.e,
        # Math functions
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "log": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "abs": abs,
        "round": round,
        "floor": math.floor,
        "ceil": math.ceil,
        "factorial": math.factorial,
        "pow": pow,
        # Statistics functions
        "mean": statistics.mean,
        "median": statistics.median,
        "stdev": statistics.stdev,
        "variance": statistics.variance,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
    }

    # Check for unsafe patterns
    unsafe_patterns = ["__", "import", "eval", "exec", "open", "file"]
    for pattern in unsafe_patterns:
        if pattern in expression:
            raise ValueError(f"Unsafe expression: '{pattern}' is not allowed")

    # Evaluate
    return eval(expression, {"__builtins__": {}}, allowed_names)


def format_result(result: float) -> str:
    """Format the result with reasonable precision."""
    if isinstance(result, float):
        if result == int(result) and abs(result) < 1e15:
            return str(int(result))
        return f"{result:.4f}".rstrip("0").rstrip(".")
    return str(result)


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 calculator.py <expression>")
        print("Examples:")
        print('  calculator.py "2 + 3 * 4"')
        print('  calculator.py "sqrt(16) + sin(pi/2)"')
        print('  calculator.py "mean([1, 2, 3, 4, 5])"')
        sys.exit(1)

    expression = " ".join(sys.argv[1:])

    try:
        result = safe_eval(expression)
        print(format_result(result))
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
