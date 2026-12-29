"""Score one raw model output against one labeled example.

An LLM returns plain text. Scoring asks four questions in order and tags
each failure, so errors can later be counted by type:

    1. Is it valid JSON?            no -> "invalid_json"
    2. Does it fit the tool schema? no -> "schema_error"
    3. Is it the right tool?        no -> "wrong_tool"
    4. Are the arguments right?     no -> "wrong_arguments"
"""

import json

from pydantic import ValidationError

from evalcopilot.contracts import Example, PredictionRecord, ToolCall


def score_output(example: Example, raw_output: str, model_id: str) -> PredictionRecord:
    """Parse the model's raw text and compare it with the expected tool call.

    Args:
        example: The labeled example the model answered.
        raw_output: The model's text, exactly as returned.
        model_id: Name of the model, stored in the record.

    Returns:
        A PredictionRecord with the parse result and error tags.
        latency_ms is left empty: the caller measures it.
    """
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
            # Valid JSON, but not our format (e.g. an unknown tool name).
            error_tags.append("schema_error")

    tool_correct = predicted is not None and predicted.tool == example.expected.tool
    if predicted is not None and not tool_correct:
        error_tags.append("wrong_tool")
    # Strict on purpose: "Meeting" vs "meeting" counts as wrong here.
    # argument_metrics.py separates format errors from content errors.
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
