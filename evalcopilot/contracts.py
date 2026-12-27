"""Shared data contracts.

Every component reads and writes these formats, so the dataset, the
agent, the evaluation code and (later) the copilot agree on one shape.
Pydantic validates each object when it is created: a bad value such as an
unknown language or an empty query fails loudly instead of silently
corrupting training data or metrics.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# Literal types: only these exact values are accepted.
Language = Literal["en", "tr", "mixed"]
ToolName = Literal["create_event", "list_events", "create_reminder", "ask_clarification"]


class ToolCall(BaseModel):
    """One tool call: what the agent decided to do.

    Attributes:
        tool: Name of the tool to call.
        arguments: Tool arguments, e.g. {"title": "meeting", "time": "15:00"}.
    """

    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class Example(BaseModel):
    """One labeled dataset example: a user query and the correct tool call.

    Attributes:
        id: Unique example id.
        group_id: Shared by all translations and paraphrases of the same
            request. Splits are made by group, never by row, so a sentence
            and its translation can never land in train and test at once.
        language: "en", "tr" or "mixed" (code-switched).
        query: The user's request as text.
        expected: The correct tool call, per docs/annotation_guidelines.md.
        rules: Guideline rule ids this example tests (e.g. ["R5"]), so
            errors can be traced back to a rule.
    """

    id: str
    group_id: str
    language: Language
    query: str = Field(min_length=1)
    expected: ToolCall
    rules: list[str] = Field(default_factory=list)


class PredictionRecord(BaseModel):
    """One model output on one example, as stored in results/.

    Attributes:
        example_id: Id of the Example this prediction is for.
        model_id: Which model produced it, so models can be compared.
        language: Copied from the example for per-language reporting.
        raw_output: The model's text exactly as returned. Kept so that a
            parse failure can still be inspected later.
        predicted: The parsed tool call, or None if parsing failed.
        valid_json: Whether raw_output was valid JSON.
        tool_correct: Whether the predicted tool matches the expected one.
        latency_ms: Time for the model call. None until actually measured:
            we never fill in a number we did not measure.
        error_tags: Error labels from scoring, e.g. ["wrong_tool"].
    """

    example_id: str
    model_id: str
    language: Language
    raw_output: str
    predicted: ToolCall | None
    valid_json: bool
    tool_correct: bool
    latency_ms: float | None = None
    error_tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_consistency(self) -> "PredictionRecord":
        """Reject impossible records: an unparsed output cannot be correct."""
        if self.predicted is None and self.tool_correct:
            raise ValueError("tool_correct cannot be True when predicted is None")
        return self
