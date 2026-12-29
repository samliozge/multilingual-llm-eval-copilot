"""Generator tests: R5 labels, no leakage between splits, reproducible output."""

import importlib.util

from evalcopilot.dataset import load_examples

spec = importlib.util.spec_from_file_location("generate_dataset", "scripts/generate_dataset.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def test_bare_hour_rule_matches_guidelines():
    assert gen.bare_hour_label(3) == "15:00"
    assert gen.bare_hour_label(6) == "18:00"
    assert gen.bare_hour_label(8) is None
    assert gen.bare_hour_label(11) is None
    assert gen.bare_hour_label(12) == "12:00"


def test_generated_splits_are_valid_and_disjoint(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "OUT_DIR", tmp_path)
    gen.main()
    splits = {s: load_examples(tmp_path / f"{s}.jsonl") for s in ("train", "dev", "test")}
    groups = {s: {ex.group_id for ex in exs} for s, exs in splits.items()}
    assert groups["train"].isdisjoint(groups["dev"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["dev"].isdisjoint(groups["test"])
    assert all(ex.rules for exs in splits.values() for ex in exs)


def test_generation_is_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "OUT_DIR", tmp_path)
    gen.main()
    first = (tmp_path / "test.jsonl").read_text(encoding="utf-8")
    gen.main()
    assert (tmp_path / "test.jsonl").read_text(encoding="utf-8") == first


def test_no_memorizable_answer_is_shared_between_splits(tmp_path, monkeypatch):
    """Reminder tasks and bare hours in dev or test must be new to the model."""
    monkeypatch.setattr(gen, "OUT_DIR", tmp_path)
    gen.main()
    seen = {}
    for split in ("train", "dev", "test"):
        for ex in load_examples(tmp_path / f"{split}.jsonl"):
            keys = [ex.query]
            if ex.expected.tool == "create_reminder":
                keys.append(ex.expected.arguments["text"])
            if ex.rules == ["R5"] and ex.language == "en":
                hour = ex.query.split()[-1]
                keys.append(f"hour {hour}")
                assert split == "train" or hour not in ("five", "nine")
            for key in keys:
                assert seen.setdefault(key, split) == split, key


def test_every_rule_is_in_every_split(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "OUT_DIR", tmp_path)
    gen.main()
    rules = [{r for ex in load_examples(tmp_path / f"{s}.jsonl") for r in ex.rules}
             for s in ("train", "dev", "test")]
    assert rules[0] == rules[1] == rules[2]
