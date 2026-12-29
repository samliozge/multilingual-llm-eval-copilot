"""Argument metric tests: case, translation, missing values, wrong tool."""

import json

import pytest

from evalcopilot.argument_metrics import normalize, score_arguments, summarize_arguments
from evalcopilot.contracts import Example
from evalcopilot.scoring import score_output

EXAMPLE = Example(
    id="gen_026_tr",
    group_id="gen_026",
    language="tr",
    query="Yarın sabah süt almayı hatırlat",
    expected={
        "tool": "create_reminder",
        "arguments": {"text": "süt al", "date": "tomorrow", "time": "morning"},
    },
)


def score(tool: str, **arguments) -> dict:
    """Score one fake model answer; return {argument: ArgumentScore}."""
    raw = json.dumps({"tool": tool, "arguments": arguments})
    record = score_output(EXAMPLE, raw, model_id="fake")
    return {s.argument: s for s in score_arguments(EXAMPLE, record)}


def test_case_difference_is_only_a_format_error():
    s = score("create_reminder", text="Süt al", date="tomorrow", time="morning")
    assert not s["text"].exact
    assert s["text"].normalized


def test_translation_is_a_content_error_and_other_arguments_stay_correct():
    s = score("create_reminder", text="Milk to buy", date="tomorrow", time="morning")
    assert not s["text"].normalized
    assert s["date"].exact and s["time"].exact


def test_missing_argument_is_wrong():
    s = score("create_reminder", text="süt al", date="tomorrow")
    assert s["time"].predicted is None
    assert not s["time"].normalized


def test_wrong_tool_is_not_scored():
    assert score("ask_clarification", missing=["time"]) == {}


@pytest.mark.parametrize("a, b", [("ISITICI", "ısıtıcı"), ("İlaç al", "ilaç al")])
def test_normalize_handles_turkish_i(a, b):
    assert normalize(a) == normalize(b)


def test_summary_counts_per_language_and_all():
    good = score("create_reminder", text="süt al", date="tomorrow", time="morning")
    bad = score("create_reminder", text="Milk to buy", date="tomorrow", time="morning")
    table = summarize_arguments([good["text"], bad["text"]])
    assert table[("text", "tr")] == {"n": 2, "exact": 1, "normalized": 1}
    assert table[("text", "all")] == table[("text", "tr")]
