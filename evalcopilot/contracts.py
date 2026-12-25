"""Shared data contracts. Every component reads and writes these formats."""

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Language = Literal["en", "tr", "mixed"]
ToolName = Literal["create_event", "list_events", "create_reminder", "ask_clarification"]


class ToolCall(BaseModel):
    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)


class Example(BaseModel):
    """One labeled dataset example."""

    id: str
    group_id: str  # translations and paraphrases share a group_id
    language: Language
    query: str = Field(min_length=1)
    expected: ToolCall
    rules: list[str] = Field(default_factory=list)  # guideline rules this example tests


class PredictionRecord(BaseModel):
    """One model output on one example, as stored by the evaluation engine."""

    example_id: str
    model_id: str
    language: Language
    raw_output: str
    predicted: ToolCall | None  # None if the output could not be parsed
    valid_json: bool
    tool_correct: bool
    latency_ms: float | None = None  # None until actually measured
    error_tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_consistency(self) -> "PredictionRecord":
        if self.predicted is None and self.tool_correct:
            raise ValueError("tool_correct cannot be True when predicted is None")
        return self
