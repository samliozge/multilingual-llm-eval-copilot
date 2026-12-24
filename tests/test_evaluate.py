import json

from evalcopilot.baselines import keyword_baseline
from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import run_model, summarize


def test_keyword_baseline_returns_valid_json():
    data = json.loads(keyword_baseline("Bu akşam annemi aramayı hatırlat"))
    assert data["tool"] == "create_reminder"


def test_summarize_counts_correctly():
    examples = load_examples("data/examples.jsonl")
    always_list = lambda q: '{"tool": "list_events", "arguments": {}}'
    summary = summarize(run_model(examples, always_list, model_id="always-list"))
    assert summary["all"]["n"] == 12
    assert summary["all"]["tool_accuracy"] == 3 / 12
    assert summary["tr"]["valid_json_rate"] == 1.0
