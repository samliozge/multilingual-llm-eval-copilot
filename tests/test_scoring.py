"""Scoring tests: one example, five kinds of model output."""

import pytest

from evalcopilot.contracts import Example
from evalcopilot.scoring import score_output

EXAMPLE = Example(
    id="ex_013",
    group_id="grp_005",
    language="en",
    query="Add a meeting tomorrow at eight",
    expected={"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}},
)


@pytest.mark.parametrize(
    "raw_output, valid_json, tool_correct, error_tags",
    [
        ('{"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}}', True, True, []),
        ('{"tool": "ask_clarification", "arguments": {"missing": ["date"]}}', True, True, ["wrong_arguments"]),
        ('{"tool": "create_event", "arguments": {"time": "03:00"}}', True, False, ["wrong_tool"]),
        ('{"tool": "send_email"}', True, False, ["schema_error"]),
        ("Sure! I will create the meeting.", False, False, ["invalid_json"]),
    ],
)
def test_score_output(raw_output, valid_json, tool_correct, error_tags):
    record = score_output(EXAMPLE, raw_output, model_id="fake")
    assert record.valid_json == valid_json
    assert record.tool_correct == tool_correct
    assert record.error_tags == error_tags
