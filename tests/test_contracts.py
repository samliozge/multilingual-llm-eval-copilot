"""Contract tests: valid data passes, invalid data is rejected."""

import pytest
from pydantic import ValidationError

from evalcopilot.contracts import Example, PredictionRecord

VALID_EXAMPLE = {
    "id": "ex_0142",
    "group_id": "grp_031",
    "language": "mixed",
    "query": "Yarın saat üçe meeting ekle",
    "expected": {"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}},
}


def test_valid_example_parses():
    ex = Example.model_validate(VALID_EXAMPLE)
    assert ex.expected.tool == "ask_clarification"


def test_example_round_trips_through_json():
    ex = Example.model_validate(VALID_EXAMPLE)
    assert Example.model_validate_json(ex.model_dump_json()) == ex


@pytest.mark.parametrize(
    "field, bad_value",
    [("language", "de"), ("query", ""), ("expected", {"tool": "delete_everything"})],
)
def test_invalid_example_is_rejected(field, bad_value):
    with pytest.raises(ValidationError):
        Example.model_validate({**VALID_EXAMPLE, field: bad_value})


def test_unparseable_prediction_cannot_be_correct():
    with pytest.raises(ValidationError):
        PredictionRecord(
            example_id="ex_0142",
            model_id="baseline-v1",
            language="mixed",
            raw_output="not json",
            predicted=None,
            valid_json=False,
            tool_correct=True,
        )
