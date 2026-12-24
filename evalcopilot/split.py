"""Split examples into train and test sets without leaking paraphrases."""

import math
import random

from evalcopilot.contracts import Example


def split_by_group(
    examples: list[Example], test_fraction: float = 0.25, seed: int = 42
) -> tuple[list[Example], list[Example]]:
    """Put every group_id entirely in train or entirely in test."""
    groups = sorted({ex.group_id for ex in examples})
    random.Random(seed).shuffle(groups)
    n_test = max(1, math.ceil(len(groups) * test_fraction))
    test_groups = set(groups[:n_test])

    train = [ex for ex in examples if ex.group_id not in test_groups]
    test = [ex for ex in examples if ex.group_id in test_groups]
    return train, test