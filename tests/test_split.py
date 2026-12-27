"""Split tests: no leakage, no lost examples, reproducible."""

from evalcopilot.dataset import load_examples
from evalcopilot.split import split_by_group


def test_no_group_appears_in_both_sets():
    train, test = split_by_group(load_examples("data/examples.jsonl"))
    train_groups = {ex.group_id for ex in train}
    test_groups = {ex.group_id for ex in test}
    assert train_groups.isdisjoint(test_groups)


def test_every_example_is_kept_once():
    examples = load_examples("data/examples.jsonl")
    train, test = split_by_group(examples)
    assert sorted(ex.id for ex in train + test) == sorted(ex.id for ex in examples)


def test_same_seed_gives_same_split():
    examples = load_examples("data/examples.jsonl")
    _, test_a = split_by_group(examples, seed=42)
    _, test_b = split_by_group(examples, seed=42)
    assert [ex.id for ex in test_a] == [ex.id for ex in test_b]
