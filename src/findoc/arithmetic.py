"""Arithmetic written in answers: how to write it, and how to redo it.

A small model often picks the right figures and then miscalculates. Fine-tuning teaches it to write
its working in one fixed form, such as "15 - 12 = 3; 3 / 12 = 0.25, so the answer is 25% [1].", and
that form can be worked out again exactly.
"""

from __future__ import annotations

import math
import operator
import re

OPERATIONS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "^": operator.pow,
}

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?%?"
_OPERAND = rf"(?:{_NUMBER}|\({_NUMBER}\))"
_STEP = rf"{_OPERAND} [-+*/^] {_OPERAND} = {_NUMBER}"
_STEP_RE = re.compile(rf"({_OPERAND}) ([-+*/^]) ({_OPERAND}) = ({_NUMBER})")
_ANSWER_RE = re.compile(rf"({_STEP}(?:; {_STEP})*), so the answer is ({_NUMBER})(\D.*)?", re.DOTALL)


def read_number(text: str) -> float:
    """Read a written number. 12.5% is 0.125."""
    digits = text.replace(",", "")
    return float(digits.rstrip("%")) / (100 if digits.endswith("%") else 1)


def count_decimals(text: str) -> int:
    return len(text.rstrip("%").partition(".")[2]) + 2 * text.endswith("%")


def show(value: float, decimals: int | None = None) -> str:
    """Write a number without float noise, to four significant digits unless told otherwise."""
    if decimals is None:
        decimals = max(0, 3 - math.floor(math.log10(abs(value)))) if value else 0
    text = f"{value:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def calculate(left: tuple[str, float], symbol: str, right: tuple[str, float]) -> tuple[str, float]:
    """Work out one step. Numbers go in and come out as (text, value), so that no precision is lost."""
    value = float(OPERATIONS[symbol](left[1], right[1]))
    exact = symbol in "+-"
    return show(value, max(count_decimals(left[0]), count_decimals(right[0])) if exact else None), value


def write_step(left: str, symbol: str, right: str, result: str) -> str:
    return f"{left} {symbol} {f'({right})' if right.startswith('-') else right} = {result}"


def _is_right(written: str, value: float) -> bool:
    """Whether a written result is the value, to the precision it shows and within 0.5%."""
    allowed = min(0.5 * 10 ** -count_decimals(written), 0.005 * abs(value))
    return abs(read_number(written) - value) <= allowed + 1e-12


def redo(answer: str) -> tuple[str, list[str] | None]:
    """Redo the working in an answer, carrying each corrected result into the steps that use it.

    Returns the answer, and the parts of it that were not calculated here: the figures it started
    from, and anything after the result. Results that were right stay as written. An answer that
    isn't in the fixed form, or isn't the result of its own last step, comes back as it was with None.
    """
    match = _ANSWER_RE.fullmatch(answer.strip())
    if not match:
        return answer, None
    working, answered, rest = match.groups()
    given: list[str] = [rest or ""]
    results: dict[str, tuple[str, float]] = {}
    lines: list[str] = []
    for step in working.split("; "):
        first, symbol, second, written = _STEP_RE.fullmatch(step).groups()
        operands = []
        for text in (first.strip("()"), second.strip("()")):
            if text.replace(",", "") not in results:
                given.append(text)
            operands.append(results.get(text.replace(",", ""), (text, read_number(text))))
        left, right = operands
        try:
            shown, value = calculate(left, symbol, right)
        except (ArithmeticError, TypeError, ValueError):
            return answer, None
        if written.endswith("%"):
            # "0.344 * 100 = 34.4%" gives 34.4, while "12.5% - 10% = 2.5%" gives 0.025.
            percent = read_number(written) * 100
            if abs(percent - value) < abs(percent / 100 - value):
                value /= 100
            shown = f"{show(value * 100)}%"
        if _is_right(written, value):
            shown = written
        results[written.replace(",", "")] = (shown, value)
        lines.append(write_step(left[0], symbol, right[0], shown))

    number, percent = answered.rstrip("%"), "%" * answered.endswith("%")
    for scale in (1, 100) if percent else (1,):
        if math.isclose(read_number(number), read_number(written) * scale, rel_tol=0.006, abs_tol=1e-9):
            break
    else:
        return answer, None
    final = number if _is_right(number, value * scale) else show(value * scale)
    if final == number and all(shown == old for old, (shown, _) in results.items()):
        return answer, given
    return f"{'; '.join(lines)}, so the answer is {final}{percent}{rest or ''}", given
