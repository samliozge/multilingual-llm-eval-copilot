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
- An event hour with no AM/PM or part-of-day word, in any language:
  1 to 6 means afternoon ("at five", "saat beşte" -> 17:00);
  7 to 11 is ambiguous ("at nine", "saat dokuzda"): use
  ask_clarification with {"missing": ["am_pm"]}; 12 means 12:00.
- Times like "17.00", "17:00", "5 PM", "akşam dokuzda" are clear. Do not ask.
- A reminder with a part of day ("tonight", "bu akşam") needs no clock
  time: use "morning", "afternoon" or "evening".
- If an event has no time, or only "öğlen", ask for {"missing": ["time"]}.
- Write event times as HH:MM. Write dates as lowercase English words:
  "today", "tomorrow", "friday". "Tonight" is "today".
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
