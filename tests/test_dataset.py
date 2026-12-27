"""Dataset loader tests: the real dataset is valid and bad files fail clearly."""

import json

import pytest

from evalcopilot.dataset import load_examples

GOOD = {
    "id": "ex_001",
    "group_id": "grp_001",
    "language": "tr",
    "query": "Cuma günü ne var?",
    "expected": {"tool": "list_events", "arguments": {"date": "friday"}},
}


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def test_real_dataset_is_valid():
    examples = load_examples("data/examples.jsonl")
    assert len(examples) == 15


def test_bad_line_reports_line_number(tmp_path):
    bad = {**GOOD, "id": "ex_002", "language": "de"}
    path = write_jsonl(tmp_path / "broken.jsonl", [GOOD, bad])
    with pytest.raises(ValueError, match="line 2"):
        load_examples(path)


def test_duplicate_ids_are_rejected(tmp_path):
    path = write_jsonl(tmp_path / "dupes.jsonl", [GOOD, GOOD])
    with pytest.raises(ValueError, match="Duplicate ids"):
        load_examples(path)
