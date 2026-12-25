"""LLM baseline agent served by a local Ollama model."""

import ollama

SYSTEM_PROMPT = """You are a calendar and reminder assistant.
Users write in English, Turkish, or a mix of both.
Reply with ONLY one JSON object and no other text:
{"tool": "<tool name>", "arguments": {...}}

Tools:
- create_event: {"title": str, "date": str, "time": "HH:MM"}
- create_reminder: {"text": str, "date": str, "time": str}
- list_events: {"date": str}
- ask_clarification: {"missing": [str]}

Rules:
- If an hour could be morning or afternoon (for example "at five" or
  "saat beşte"), use ask_clarification with {"missing": ["am_pm"]}.
- Write dates as lowercase English words: "today", "tomorrow", "friday".
"""


def strip_thinking(text: str) -> str:
    """Drop any reasoning text that ends with </think>, with or without <think>."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def make_llm_agent(model: str, client=None, timeout_s: float = 60):
    """Return a function query -> raw text, so it plugs into run_model."""
    client = client or ollama.Client(timeout=timeout_s)

    def agent(query: str) -> str:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            think=False,
            options={"temperature": 0},
        )
        return strip_thinking(response.message.content)

    return agent
