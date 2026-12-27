"""Load and validate dataset files.

Usage:
    python -m evalcopilot.dataset data/generated/train.jsonl
"""

import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from evalcopilot.contracts import Example


def load_examples(path: str | Path) -> list[Example]:
    """Read a JSONL file and validate every line against the Example contract.

    Args:
        path: A JSONL file, one JSON object per line.

    Returns:
        The validated examples, in file order.

    Raises:
        ValueError: If a line is invalid (the message gives its line
            number) or if two examples share an id.
    """
    examples = []
    # utf-8 keeps Turkish characters (ü, ş, ğ) intact on every platform.
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                examples.append(Example.model_validate_json(line))
            except ValidationError as e:
                # Point at the exact line: in a file of thousands of rows,
                # "invalid example" alone would be useless.
                raise ValueError(f"{path}, line {line_no}: invalid example\n{e}") from e

    ids = [ex.id for ex in examples]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate ids: {duplicates}")

    return examples


def main() -> None:
    """Print a short summary: counts by language and tool, and group count.

    The counts show at a glance whether the dataset is balanced.
    """
    examples = load_examples(sys.argv[1])
    print(f"{len(examples)} valid examples")
    print("By language:", dict(Counter(ex.language for ex in examples)))
    print("By tool:    ", dict(Counter(ex.expected.tool for ex in examples)))
    print("Groups:     ", len({ex.group_id for ex in examples}))


if __name__ == "__main__":
    main()
