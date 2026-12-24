"""A keyword-rule baseline. No ML: it sets the bar an LLM must beat."""

import json


def keyword_baseline(query: str) -> str:
    """Return a raw JSON string, like an LLM would."""
    q = query.lower()
    if "remind" in q or "hatırlat" in q:
        tool = "create_reminder"
    elif "what do i have" in q or "ne var" in q or "hangi" in q:
        tool = "list_events"
    else:
        tool = "create_event"
    return json.dumps({"tool": tool, "arguments": {}})
