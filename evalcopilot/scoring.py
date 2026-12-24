"""Score one raw model output against one labeled example."""

import json

from pydantic import ValidationError

from evalcopilot.contracts import Example, PredictionRecord, ToolCall


def score_output(example: Example, raw_output: str, model_id: str) -> PredictionRecord:
    """Parse the model's raw text and compare it with the expected tool call."""
    try:
        data = json.loads(raw_output)
        valid_json = True
    except json.JSONDecodeError:
        data = None
        valid_json = False

    predicted = None
    error_tags: list[str] = []
    if not valid_json:
        error_tags.append("invalid_json")
    else:
        try:
            predicted = ToolCall.model_validate(data)
        except ValidationError:
            error_tags.append("schema_error")

    tool_correct = predicted is not None and predicted.tool == example.expected.tool
    if predicted is not None and not tool_correct:
        error_tags.append("wrong_tool")
    if tool_correct and predicted.arguments != example.expected.arguments:
        error_tags.append("wrong_arguments")

    return PredictionRecord(
        example_id=example.id,
        model_id=model_id,
        language=example.language,
        raw_output=raw_output,
        predicted=predicted,
        valid_json=valid_json,
        tool_correct=tool_correct,
        error_tags=error_tags,
    )
