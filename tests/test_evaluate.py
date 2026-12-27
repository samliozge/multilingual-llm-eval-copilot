"""Evaluation tests: the baseline, the summary math and latency."""

import json

from evalcopilot.baselines import keyword_baseline
from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import run_model, summarize


def test_keyword_baseline_returns_valid_json():
    data = json.loads(keyword_baseline("Bu akşam annemi aramayı hatırlat"))
    assert data["tool"] == "create_reminder"


def test_summarize_counts_correctly():
    examples = load_examples("data/examples.jsonl")

    def always_list(query: str) -> str:
        """A fake model that always answers list_events: 3 of 15 are right."""
        return '{"tool": "list_events", "arguments": {}}'

    summary = summarize(run_model(examples, always_list, model_id="always-list"))
    assert summary["all"]["n"] == 15
    assert summary["all"]["tool_accuracy"] == 3 / 15
    assert summary["tr"]["valid_json_rate"] == 1.0


def test_run_model_records_latency():
    examples = load_examples("data/examples.jsonl")[:2]
    records = run_model(examples, keyword_baseline, model_id="keyword")
    assert all(r.latency_ms is not None and r.latency_ms >= 0 for r in records)
