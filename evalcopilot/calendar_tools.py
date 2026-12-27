"""A simulated in-memory calendar. The agent's tool calls run here.

Simulated on purpose: tests stay fast, offline and deterministic, which a
real calendar API cannot give. It also acts as a second safety layer: a
tool call with a missing or badly formatted time is refused, so a model
error cannot create a broken event.
"""

import re

from evalcopilot.contracts import ToolCall

# 24-hour HH:MM from 00:00 to 23:59 (guideline R2). "3 PM" and "25:00" fail.
TIME_PATTERN = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
EVENT_FIELDS = ("title", "date", "time")


class SimulatedCalendar:
    """Holds events and reminders in memory and executes tool calls.

    Attributes:
        events: Created events, each {"title", "date", "time"}.
        reminders: Created reminders, each with at least "text".
    """

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.reminders: list[dict] = []

    def execute(self, call: ToolCall) -> dict:
        """Run one tool call and return a result the agent could show the user.

        Args:
            call: The tool call to run.

        Returns:
            A dict with "status": "ok", "error" or "needs_clarification",
            plus details. A refused call changes nothing.
        """
        args = call.arguments
        if call.tool == "create_event":
            missing = [k for k in EVENT_FIELDS if not args.get(k)]
            if missing:
                return {"status": "error", "reason": f"missing {missing}"}
            if not TIME_PATTERN.match(str(args["time"])):
                return {"status": "error", "reason": "time must be HH:MM"}
            self.events.append({k: args[k] for k in EVENT_FIELDS})
            return {"status": "ok", "created": self.events[-1]}

        if call.tool == "create_reminder":
            if not args.get("text"):
                return {"status": "error", "reason": "missing ['text']"}
            self.reminders.append(dict(args))
            return {"status": "ok", "created": self.reminders[-1]}

        if call.tool == "list_events":
            date = args.get("date")
            return {"status": "ok", "events": [e for e in self.events if e["date"] == date]}

        # ask_clarification: change nothing. Asking is better than creating
        # an event at the wrong time (e.g. 03:00 instead of 15:00).
        return {"status": "needs_clarification", "missing": args.get("missing", [])}
