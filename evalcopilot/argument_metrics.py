"""Measure each tool argument separately: time, date, title, text, missing.

scoring.py only asks "are all arguments identical?", so a harmless
"Meeting" vs "meeting" and a reminder translated into English both count
as wrong_arguments. This module splits that single answer by argument and
by language, and scores every argument twice:

    exact       the value is identical
    normalized  the value is identical when letter case is ignored

exact < normalized means a formatting problem (upper/lower case). A low
normalized score means the content itself is wrong.

It reads a saved results file, so the model does not run again.

Usage:
    python -m evalcopilot.argument_metrics data/generated/train.jsonl results/train_qwen3.5_4b.jsonl
"""

import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from evalcopilot.contracts import Example, PredictionRecord
from evalcopilot.dataset import load_examples

# Turkish has two letters: I/ı and İ/i. Python's lower() turns "I" into "i",
# so "ISITICI" would never match "ısıtıcı". We map all four to "i".
TURKISH_I = str.maketrans({"I": "i", "İ": "i", "ı": "i"})

# Row order in the printed table.
LANGUAGES = ("en", "tr", "mixed", "all")


@dataclass
class ArgumentScore:
    """The comparison of one argument in one example."""

    example_id: str
    language: str
    argument: str
    expected: Any
    predicted: Any  # None if the model left the argument out
    exact: bool
    normalized: bool


def normalize(value: Any) -> Any:
    """Ignore letter case and extra spaces in text; keep other types as is."""
    if isinstance(value, str):
        return " ".join(value.translate(TURKISH_I).lower().split())
    return value


def score_arguments(example: Example, record: PredictionRecord) -> list[ArgumentScore]:
    """Compare every expected argument with the predicted one.

    Args:
        example: The labeled example.
        record: The model's prediction on that example.

    Returns:
        One ArgumentScore per expected argument. Empty if the tool is
        wrong: that error is already counted in tool_accuracy, and another
        tool has other arguments, so comparing them means nothing.
    """
    if not record.tool_correct:
        return []
    scores = []
    for name, expected in example.expected.arguments.items():
        predicted = record.predicted.arguments.get(name)
        scores.append(
            ArgumentScore(
                example_id=example.id,
                language=example.language,
                argument=name,
                expected=expected,
                predicted=predicted,
                exact=predicted == expected,
                normalized=normalize(predicted) == normalize(expected),
            )
        )
    return scores


def summarize_arguments(scores: list[ArgumentScore]) -> dict[tuple[str, str], dict[str, int]]:
    """Count correct values per (argument, language), plus an "all" language.

    Returns counts instead of rates: "1/7" shows how small the sample is,
    "0.14" hides it.
    """
    table: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"n": 0, "exact": 0, "normalized": 0}
    )
    for s in scores:
        for language in (s.language, "all"):
            row = table[(s.argument, language)]
            row["n"] += 1
            row["exact"] += s.exact
            row["normalized"] += s.normalized
    return dict(table)


def main() -> None:
    """Print the argument x language table, then every content error."""
    data_path, results_path = sys.argv[1], sys.argv[2]
    examples = {e.id: e for e in load_examples(data_path)}
    scores: list[ArgumentScore] = []
    with open(results_path, encoding="utf-8") as f:
        for line in f:
            record = PredictionRecord.model_validate_json(line)
            scores += score_arguments(examples[record.example_id], record)

    print(f"{'argument':<10}{'language':<10}{'exact':>8}{'normalized':>12}")
    table = summarize_arguments(scores)
    for argument, language in sorted(table, key=lambda k: (k[0], LANGUAGES.index(k[1]))):
        row = table[(argument, language)]
        exact = f"{row['exact']}/{row['n']}"
        normalized = f"{row['normalized']}/{row['n']}"
        print(f"{argument:<10}{language:<10}{exact:>8}{normalized:>12}")

    print("\nContent errors (still wrong when letter case is ignored):")
    for s in scores:
        if not s.normalized:
            print(f"  {s.example_id} {s.argument}: expected {s.expected!r}, got {s.predicted!r}")


if __name__ == "__main__":
    main()
