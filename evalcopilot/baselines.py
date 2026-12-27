"""A keyword-rule baseline.

No ML at all: it sets the bar an LLM must beat. If an LLM cannot beat a
few keyword rules, something is wrong with the LLM setup, not the rules.
"""

import json


def keyword_baseline(query: str) -> str:
    """Pick a tool by keywords and return it as a raw JSON string.

    It returns text, like an LLM does, so the same scoring code can grade
    both. It never extracts arguments and never asks for clarification:
    those are exactly the abilities an LLM has to add.

    Args:
        query: The user's request.

    Returns:
        A JSON string such as '{"tool": "list_events", "arguments": {}}'.
    """
    q = query.lower()
    if "remind" in q or "hatırlat" in q:
        tool = "create_reminder"
    elif "what do i have" in q or "ne var" in q or "hangi" in q:
        tool = "list_events"
    else:
        tool = "create_event"
    return json.dumps({"tool": tool, "arguments": {}})
