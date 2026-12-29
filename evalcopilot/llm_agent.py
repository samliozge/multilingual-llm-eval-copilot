"""LLM baseline agent served by a local Ollama model.

The model runs on this Mac through Ollama: no internet and no paid API.
The system prompt states the tools and the labeling rules from
docs/annotation_guidelines.md. Its examples ("at five", "saat beşte",
"saat dokuzda") never appear in dev or test: the generator keeps those
two hours in train, because an example in the prompt gives the answer away.
"""

import ollama

# Rules mirror the guidelines: R5 (bare hours), R6 (marked times),
# R3/R7 (reminders), R8/R14 (missing time), R1/R2 (normalization).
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
    """Drop any reasoning text that ends with </think>.

    Some models still write reasoning before the answer. qwen3:4b closed
    it with </think> but never opened it with <think>, so we cut at the
    last </think> instead of matching a <think>...</think> pair.

    Args:
        text: The model's message.

    Returns:
        The text after the reasoning, stripped of whitespace.
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def make_llm_agent(model: str, client=None, timeout_s: float = 60):
    """Build an agent function for an Ollama model.

    Args:
        model: Ollama model name, e.g. "qwen3.5:4b".
        client: Anything with a chat() method like ollama.Client. Tests
            pass a fake client so they run without a model.
        timeout_s: Seconds to wait for an answer, so one stuck call
            cannot hang a whole evaluation run.

    Returns:
        A function query -> raw text, the same shape as keyword_baseline,
        so it plugs into evaluate.run_model.
    """
    client = client or ollama.Client(timeout=timeout_s)

    def agent(query: str) -> str:
        """Send one query with the system prompt; return the model's text."""
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            # Reasoning multiplies latency (one qwen3:4b answer took 1684
            # tokens and 33 s); a voice assistant needs well under 1 s.
            think=False,
            # temperature 0: the same query always gets the same answer,
            # so every evaluation run is reproducible.
            options={"temperature": 0},
        )
        return strip_thinking(response.message.content)

    return agent
