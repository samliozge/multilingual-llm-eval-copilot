"""A simulated in-memory calendar. The agent's tool calls run here."""

import re

from evalcopilot.contracts import ToolCall

TIME_PATTERN = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class SimulatedCalendar:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.reminders: list[dict] = []

    def execute(self, call: ToolCall) -> dict:
        """Run one tool call and return a result the agent could show the user."""
        args = call.arguments
        if call.tool == "create_event":
            missing = [k for k in ("title", "date", "time") if not args.get(k)]
            if missing:
                return {"status": "error", "reason": f"missing {missing}"}
            if not TIME_PATTERN.match(str(args["time"])):
                return {"status": "error", "reason": "time must be HH:MM"}
            self.events.append({k: args[k] for k in ("title", "date", "time")})
            return {"status": "ok", "created": self.events[-1]}

        if call.tool == "create_reminder":
            if not args.get("text"):
                return {"status": "error", "reason": "missing ['text']"}
            self.reminders.append(dict(args))
            return {"status": "ok", "created": self.reminders[-1]}

        if call.tool == "list_events":
            date = args.get("date")
            return {"status": "ok", "events": [e for e in self.events if e["date"] == date]}

        return {"status": "needs_clarification", "missing": args.get("missing", [])}
