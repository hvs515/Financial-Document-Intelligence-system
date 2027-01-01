"""Build chat-format JSONL training data from FinQA, using the same prompt as production.

    python -m findoc.finetune.prepare --out data/finetune --negatives 0.1

FinQA (https://github.com/czyssrs/FinQA, MIT license) records the calculation behind each answer.
Training answers show that calculation, because the production prompt asks for it.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
import random
import re
from pathlib import Path

import httpx

from ..qa import NOT_FOUND, build_messages

# Pinned to a commit, so that the same command always builds the same data.
SOURCE = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset"
SPLITS = {"train": "train", "valid": "dev", "test": "test"}
LABEL = "filing excerpt"

_OPERATIONS = {
    "add": ("+", operator.add),
    "subtract": ("-", operator.sub),
    "multiply": ("*", operator.mul),
    "divide": ("/", operator.truediv),
    "exp": ("^", operator.pow),
}
_STEP_RE = re.compile(rf"({'|'.join(_OPERATIONS)})\(([^(),]+), ([^(),]+)\)")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _show(value: float, decimals: int | None = None) -> str:
    """Write a number without float noise, to four significant digits unless told otherwise."""
    if decimals is None:
        decimals = max(0, 3 - math.floor(math.log10(abs(value)))) if value else 0
    text = f"{value:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _decimals(text: str) -> int:
    return len(text.rstrip("%").partition(".")[2]) + 2 * text.endswith("%")


def work_out(program: str) -> tuple[str, float] | None:
    """Turn a FinQA program into written arithmetic and its result.

    "subtract(15, 12), divide(#0, 12)" gives "15 - 12 = 3; 3 / 12 = 0.25" and 0.25. Programs that
    use anything but arithmetic, such as a table average, give None.
    """
    steps = _STEP_RE.findall(program)
    if not steps or ", ".join(f"{name}({a}, {b})" for name, a, b in steps) != program.strip():
        return None
    lines: list[str] = []
    results: list[tuple[str, float]] = []

    def operand(raw: str) -> tuple[str, float]:
        if raw.startswith("#"):
            return results[int(raw[1:])]
        text = raw.replace("const_m", "-").replace("const_", "")
        return text, float(text.rstrip("%")) / (100 if text.endswith("%") else 1)

    for name, first, second in steps:
        symbol, calculate = _OPERATIONS[name]
        try:
            (left, a), (right, b) = operand(first), operand(second)
            value = float(calculate(a, b))
            exact = name in ("add", "subtract")
            shown = _show(value, max(_decimals(left), _decimals(right)) if exact else None)
        except (ValueError, IndexError, ArithmeticError, TypeError):
            return None
        results.append((shown, value))
        lines.append(f"{left} {symbol} {f'({right})' if right.startswith('-') else right} = {shown}")
    return "; ".join(lines), results[-1][1]


def _agree(value: float, written: str) -> bool:
    """Whether the annotator's written answer matches the calculation, allowing for its rounding."""
    match = _NUMBER_RE.search(written)
    if not match:
        return True  # nothing to compare with
    figure = float(match.group().replace(",", ""))
    rounding = 0.5 * 10 ** -_decimals(match.group())
    return any(abs(abs(value) * scale - figure) <= max(rounding, 0.01 * figure) for scale in (1, 100, 0.01))


def write_answer(qa: dict) -> str | None:
    """Write a training answer that shows its working, or None when the label can't be trusted."""
    worked = work_out(qa["program"])
    if worked is None or isinstance(qa["exe_ans"], str):
        return None
    working, value = worked
    if not math.isclose(value, qa["exe_ans"], rel_tol=1e-3, abs_tol=2e-5) or not _agree(value, qa["answer"]):
        return None
    result = _show(value)
    if "%" in qa["answer"]:
        # Annotators write 0.25 as 25%, but some programs already multiply by 100.
        figure = float(_NUMBER_RE.search(qa["answer"]).group().replace(",", ""))
        is_share = abs(abs(value) * 100 - figure) < abs(abs(value) - figure)
        result = f"{_show(value * 100 if is_share else value)}%"
    return f"{working}, so the answer is {result} [1]."


def format_context(row: dict) -> str:
    """Lay out text and table as the PDF parser does: prose, then a Markdown table, then prose."""
    header, *body = row["table"]
    table = [header, ["---"] * len(header), *body]
    parts = [
        " ".join(row["pre_text"]),
        "\n".join(f"|{'|'.join(cells)}|" for cells in table),
        " ".join(row["post_text"]),
    ]
    return "\n\n".join(part.strip() for part in parts if part.strip(" ."))


def to_example(question: str, context: str, target: str, gold: str) -> dict:
    """`target` is what the model learns to write. `gold` is what evaluation scores against."""
    messages = build_messages(question, [(LABEL, context)])
    return {"messages": messages + [{"role": "assistant", "content": target}], "gold": gold}


def convert(rows: list[dict], negatives: float = 0.0, seed: int = 13, keep_all: bool = False) -> list[dict]:
    """Convert rows, adding unanswerable examples that teach the model to refuse.

    Rows whose calculation can't be checked are left out, unless `keep_all` is set. Test data
    keeps them, so that the score covers every question.

    A negative pairs a question with a different filing's context. Without these, every
    training example has an answer, which teaches the model to always produce a figure.
    """
    rng = random.Random(seed)
    usable = []
    for row in rows:
        gold, target = str(row["qa"]["exe_ans"]), write_answer(row["qa"])
        if target or keep_all:
            usable.append((row["qa"]["question"], format_context(row), target or f"{gold} [1]", gold))

    examples = [to_example(*item) for item in usable]
    if len(usable) > 1:
        for _ in range(int(len(usable) * negatives)):
            first, second = rng.sample(usable, 2)
            if first[1] != second[1]:
                examples.append(to_example(first[0], second[1], NOT_FOUND, NOT_FOUND))
    rng.shuffle(examples)
    return examples


def write_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/finetune"))
    parser.add_argument("--negatives", type=float, default=0.1, help="share of refusal examples")
    parser.add_argument("--limit", type=int, help="cap rows per split, for smoke tests")
    args = parser.parse_args()

    for name, split in SPLITS.items():
        response = httpx.get(f"{SOURCE}/{split}.json", timeout=300, follow_redirects=True)
        response.raise_for_status()
        rows = response.json()[: args.limit]
        # Refusals go in every split so evaluation can measure them as well.
        examples = convert(rows, negatives=args.negatives, keep_all=name == "test")
        path = args.out / f"{name}.jsonl"
        write_jsonl(examples, path)
        refusals = sum(example["gold"] == NOT_FOUND for example in examples)
        print(f"{path}: {len(examples)} examples from {len(rows)} rows, {refusals} of them refusals")


if __name__ == "__main__":
    main()
