"""Load and validate dataset files."""

import sys
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from evalcopilot.contracts import Example


def load_examples(path: str | Path) -> list[Example]:
    """Read a JSONL file and validate every line against the Example contract."""
    examples = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                examples.append(Example.model_validate_json(line))
            except ValidationError as e:
                raise ValueError(f"{path}, line {line_no}: invalid example\n{e}") from e

    ids = [ex.id for ex in examples]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate ids: {duplicates}")

    return examples


if __name__ == "__main__":
    examples = load_examples(sys.argv[1])
    print(f"{len(examples)} valid examples")
    print("By language:", dict(Counter(ex.language for ex in examples)))
    print("By tool:    ", dict(Counter(ex.expected.tool for ex in examples)))
    print("Groups:     ", len({ex.group_id for ex in examples}))