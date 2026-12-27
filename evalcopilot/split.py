"""Split examples into train and test sets without leaking paraphrases.

If "Cuma günü ne var?" is in train and "What do I have on Friday?" is in
test, a good test score may only mean the model has seen the answer. This
is paraphrase leakage. We split by group_id, never by row.
"""

import math
import random

from evalcopilot.contracts import Example


def split_by_group(
    examples: list[Example], test_fraction: float = 0.25, seed: int = 42
) -> tuple[list[Example], list[Example]]:
    """Put every group_id entirely in train or entirely in test.

    Args:
        examples: The examples to split.
        test_fraction: Share of groups (not rows) that go to test.
        seed: Random seed. The same seed always gives the same split,
            so experiments are reproducible.

    Returns:
        A (train, test) pair of example lists.
    """
    # Sort first so the shuffle starts from the same order on every run.
    groups = sorted({ex.group_id for ex in examples})
    random.Random(seed).shuffle(groups)
    # At least one test group, even for a tiny dataset.
    n_test = max(1, math.ceil(len(groups) * test_fraction))
    test_groups = set(groups[:n_test])

    train = [ex for ex in examples if ex.group_id not in test_groups]
    test = [ex for ex in examples if ex.group_id in test_groups]
    return train, test
