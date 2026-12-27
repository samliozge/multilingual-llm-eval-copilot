"""LLM agent tests. A FakeClient stands in for Ollama (mocking),
so these run in milliseconds without a model."""

from types import SimpleNamespace

from evalcopilot.llm_agent import make_llm_agent


class FakeClient:
    """Stands in for ollama.Client so tests run without a model."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


def test_agent_sends_system_prompt_and_query():
    client = FakeClient('{"tool": "list_events", "arguments": {"date": "friday"}}')
    agent = make_llm_agent("fake-model", client=client)
    agent("Cuma günü ne var?")
    messages = client.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Cuma günü ne var?"


def test_agent_strips_think_block():
    client = FakeClient('<think>hmm</think>\n{"tool": "list_events", "arguments": {}}')
    agent = make_llm_agent("fake-model", client=client)
    assert agent("x") == '{"tool": "list_events", "arguments": {}}'


def test_agent_strips_thinking_without_opening_tag():
    # Real qwen3:4b output shape: reasoning, a closing tag, then the answer.
    reply = 'Okay, the user asks about Friday...\n</think>\n\n{"tool": "list_events", "arguments": {}}'
    client = FakeClient(reply)
    agent = make_llm_agent("fake-model", client=client)
    assert agent("x") == '{"tool": "list_events", "arguments": {}}'
