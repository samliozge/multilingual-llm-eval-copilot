"""Simulated calendar tests: valid calls work, invalid calls change nothing."""

from evalcopilot.calendar_tools import SimulatedCalendar
from evalcopilot.contracts import ToolCall


def call(tool, **arguments):
    return ToolCall(tool=tool, arguments=arguments)


def test_create_then_list_event():
    cal = SimulatedCalendar()
    assert cal.execute(call("create_event", title="toplantı", date="friday", time="15:00"))["status"] == "ok"
    assert cal.execute(call("list_events", date="friday"))["events"] == [
        {"title": "toplantı", "date": "friday", "time": "15:00"}
    ]
    assert cal.execute(call("list_events", date="monday"))["events"] == []


def test_event_without_time_is_rejected():
    cal = SimulatedCalendar()
    result = cal.execute(call("create_event", title="meeting", date="tomorrow"))
    assert result["status"] == "error"
    assert cal.events == []


def test_invalid_time_format_is_rejected():
    cal = SimulatedCalendar()
    result = cal.execute(call("create_event", title="meeting", date="tomorrow", time="3 PM"))
    assert result == {"status": "error", "reason": "time must be HH:MM"}


def test_clarification_changes_nothing():
    cal = SimulatedCalendar()
    result = cal.execute(call("ask_clarification", missing=["am_pm"]))
    assert result == {"status": "needs_clarification", "missing": ["am_pm"]}
    assert cal.events == [] and cal.reminders == []
