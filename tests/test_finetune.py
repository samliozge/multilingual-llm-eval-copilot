"""Fine-tuning data tests. Skipped where MLX is not installed."""

import json

import pytest

pytest.importorskip("mlx_lm")

from evalcopilot.contracts import Example
from evalcopilot.finetune import ToolCallDataset

EXAMPLE = Example(
    id="x", group_id="x", language="tr", query="Yarın sabah süt almayı hatırlat",
    expected={"tool": "create_reminder", "arguments": {"text": "süt al"}},
)


class FakeTokenizer:
    """One token per character, so the test needs no model."""

    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs) -> list[int]:
        assert kwargs["enable_thinking"] is False
        return [ord(c) for c in messages[-1]["content"]]

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return [ord(c) for c in text]


def test_only_the_answer_is_graded():
    tokens, prompt_length = ToolCallDataset([EXAMPLE], FakeTokenizer())[0]
    assert "".join(map(chr, tokens[:prompt_length])) == EXAMPLE.query
    answer = tokens[prompt_length:]
    assert answer[-1] == FakeTokenizer.eos_token_id
    assert json.loads("".join(map(chr, answer[:-1]))) == EXAMPLE.expected.model_dump()
