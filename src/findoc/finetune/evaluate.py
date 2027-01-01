"""Compare the base model with a trained adapter on the same held-out examples.

    python -m findoc.finetune.evaluate --model Qwen/Qwen2.5-7B-Instruct \
        --adapter outputs/qwen-finqa --test data/finetune/test.jsonl --limit 200

Add --prompted and --examples to see whether changing only the prompt does as well as training.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

from ..arithmetic import redo
from ..llm import TransformersLLM, generate_all
from ..qa import NOT_FOUND

_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_CITATION_RE = re.compile(r"\[\d+\]")
_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\b\.?"
)
# Digits that belong to a date or a name, and so aren't the figure asked for. A year has to stand
# alone, which leaves the digits of 0.1919, $2,015 and 2015.5 in place.
_DATE_RE = re.compile(
    rf"\b{_MONTH}\s+\d{{1,2}}\b(?![.,]\d|\s?%)"
    r"|(?<![\d.,$])(?:\bFY\s?)?(?:19|20)\d\d\b(?![.,]\d)"
    r"|\bQ[1-4]\b|\bS&P\s?500\b",
    re.IGNORECASE,
)

# The format that fine-tuning teaches, asked for in words. If asking is enough, training isn't needed.
FORMAT_RULE = (
    "\n- When you calculate, write nothing but the steps and the result, in exactly this form: "
    '"15 - 12 = 3; 3 / 12 = 0.25, so the answer is 25% [1]." Or, when the result is not a percentage: '
    '"385 + 383 = 768; 768 / 2 = 384, so the answer is 384 [1]."'
)


def _numbers(text: str) -> list[float]:
    return [float(match.replace(",", "")) for match in _NUMBER_RE.findall(text)]


def result_of(answer: str) -> str:
    """The part of an answer that gives its result: what follows "answer is", or else the last
    sentence with a figure in it."""
    *_, answer = re.split(r"\banswer is\b", _CITATION_RE.sub(" ", answer), flags=re.IGNORECASE)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return next((text for text in reversed(sentences) if _NUMBER_RE.search(_DATE_RE.sub(" ", text))), answer)


def gives_figure(answer: str, target: float, allowed: float) -> bool:
    """Whether the part of an answer that gives its result holds the target figure.

    Every figure in that part counts. A model that answers in prose may add one, as in "18.75% of the
    loans exceed a 90% ratio", so taking only the last would favor a model with a fixed form. Signs
    are ignored, because filings print outflows in brackets, and 12% matches 0.12.
    """
    result, target = result_of(answer), abs(target)
    if not 1900 <= target < 2100:
        result = _DATE_RE.sub(" ", result)
    return any(
        abs(abs(value) * scale - target) <= allowed for value in _numbers(result) for scale in (1, 100, 0.01)
    )


def is_correct(prediction: str, gold: str, tolerance: float = 0.005) -> bool:
    """Score one answer against a number, "yes", "no" or a refusal."""
    gold = _CITATION_RE.sub("", gold).strip()
    if gold == NOT_FOUND:
        return NOT_FOUND.lower().rstrip(".") in prediction.lower()
    if figures := _numbers(gold):
        return gives_figure(prediction, figures[-1], max(abs(figures[-1]) * tolerance, 1e-9))
    words = re.findall(r"\b(?:yes|no)\b", f"{result_of(prediction)} {prediction}".lower())
    return bool(words) and words[0] == gold.lower()


def ask_for_format(example: dict) -> dict:
    system, *rest = example["messages"]
    return {**example, "messages": [{**system, "content": system["content"] + FORMAT_RULE}, *rest]}


def pick_examples(rows: list[dict], calculations: int = 3, max_chars: int = 2000) -> list[dict]:
    """The first short training examples: calculations, and one refusal as a reminder that it may refuse."""
    short = [row for row in rows if len(row["messages"][1]["content"]) <= max_chars]
    answered = [row for row in short if row["gold"] != NOT_FOUND]
    return answered[:calculations] + [row for row in short if row["gold"] == NOT_FOUND][:1]


def show_examples(example: dict, shown: list[dict]) -> dict:
    """Put worked examples before the question, as earlier turns of the chat."""
    system, *question = example["messages"]
    turns = [message for row in shown for message in row["messages"][1:]]
    return {**example, "messages": [system, *turns, *question]}


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def score(examples: list[dict], answers: list[str]) -> dict:
    totals = {
        "answerable": 0, "answerable_correct": 0, "answerable_correct_redone": 0,
        "unanswerable": 0, "unanswerable_refused": 0,
        "cited": 0,
    }
    predictions = []
    for example, prediction in zip(examples, answers):
        gold = example["gold"]
        redone, _ = redo(prediction)
        correct, correct_redone = is_correct(prediction, gold), is_correct(redone, gold)
        if gold == NOT_FOUND:
            totals["unanswerable"] += 1
            totals["unanswerable_refused"] += correct
        else:
            totals["answerable"] += 1
            totals["answerable_correct"] += correct
            totals["answerable_correct_redone"] += correct_redone
            totals["cited"] += bool(_CITATION_RE.search(prediction))
        predictions.append({"gold": gold, "prediction": prediction, "correct": correct})
        if redone != prediction:
            predictions[-1] |= {"redone": redone, "correct_redone": correct_redone}
    summary = {
        "accuracy": totals["answerable_correct"] / max(totals["answerable"], 1),
        # The pipeline redoes any arithmetic it can read, so this is the accuracy a user gets.
        "accuracy_redone": totals["answerable_correct_redone"] / max(totals["answerable"], 1),
        "refusal_rate": totals["unanswerable_refused"] / max(totals["unanswerable"], 1),
        "citation_rate": totals["cited"] / max(totals["answerable"], 1),
        **totals,
    }
    return {"summary": summary, "predictions": predictions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", help="omit to evaluate only the base model")
    parser.add_argument(
        "--prompted", action="store_true", help="also ask the base model for the format that training teaches"
    )
    parser.add_argument(
        "--examples", type=Path, help="also show the base model worked examples from this training file"
    )
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--skip", type=int, default=0, help="leave out the first N, if already looked at")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8, help="lower it if memory runs out")
    # The base model works step by step. A tight limit would cut it off before its answer and make
    # the adapter, which answers briefly, look better than it is.
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--out", type=Path, default=Path("outputs/eval.json"))
    parser.add_argument("--resume", action="store_true", help="keep the runs that --out already holds")
    args = parser.parse_args()

    examples = read_rows(args.test)[args.skip :][: args.limit]
    runs = [("base", "", examples)]
    if args.adapter:
        runs.append(("adapter", args.adapter, examples))
    if args.prompted:
        runs.append(("prompted", "", [ask_for_format(example) for example in examples]))
    if args.examples:
        shown = pick_examples(read_rows(args.examples))
        runs.append(("examples", "", [ask_for_format(show_examples(example, shown)) for example in examples]))
    results = {}
    if args.resume and args.out.exists():
        results = json.loads(args.out.read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, adapter, rows in runs:
        if name in results:
            continue
        llm = TransformersLLM(args.model, adapter, args.load_in_4bit)
        prompts = [example["messages"][:-1] for example in rows]
        answers = generate_all(llm, prompts, args.max_new_tokens, args.batch_size)
        results[name] = score(rows, answers)
        print(name, json.dumps(results[name]["summary"]))
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del llm
        gc.collect()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
