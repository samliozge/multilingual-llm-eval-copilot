#!/bin/bash
# Guidelines v0.3: one bare-hour rule for all languages, new ambiguity group.
set -e
cd "$(dirname "$0")"
mkdir -p docs
cat > docs/annotation_guidelines.md << 'PATCH_EOF'
# Annotation Guidelines — Calendar and Reminder Agent

Version 0.3 (draft). Time rules reviewed by a native Turkish speaker.
Every labeled example must follow these rules. Each rule has an ID so
that error analyses can cite it.

## 1. Scope

The agent handles calendar and reminder requests in English (`en`),
Turkish (`tr`), and code-switched Turkish-English (`mixed`).
Each example is labeled with exactly one tool call.

## 2. Tools and arguments

| Tool | Arguments |
|---|---|
| `create_event` | `title`, `date`, `time` (all required) |
| `create_reminder` | `text`, `date`, `time` |
| `list_events` | `date` |
| `ask_clarification` | `missing`: list of missing fields |

## 3. Normalization rules

- **R1 — Dates.** Write dates as lowercase English words: `today`,
  `tomorrow`, `monday` ... `sunday`. "Tonight" and "bu akşam" are `today`.
- **R2 — Event times.** Write event times as 24-hour `HH:MM`.
  "3 PM", "15.00", "15:00", "öğleden sonra üçte" are all `15:00`.
- **R3 — Reminder times.** A reminder may use a part of day instead of a
  clock time: `morning`, `afternoon`, `evening`. "Tonight" and "akşam"
  are `evening`.
- **R4 — Titles and reminder text.** Lowercase, in the language of the
  query, as a short phrase without politeness words.
  "Remind me to call mom" → `call mom`. "Annemi aramayı hatırlat" →
  `annemi ara`. In `mixed` queries, keep the user's own words
  ("meeting", not "toplantı").

## 4. Event hours without a marker (same rule in every language)

- **R5 — Bare event hours.** When an **event** hour has no AM/PM or
  part-of-day marker:

  | Hour | Label | Example |
  |---|---|---|
  | 1–6 | afternoon, `13:00`–`18:00` | "at three", "saat üçte" → `15:00` |
  | 7–11 | `ask_clarification`, `{"missing": ["am_pm"]}` | "at eight", "saat sekizde" |
  | 12 | `12:00` | "at twelve", "saat on ikide" |

  Rationale: meetings at 1–6 AM are rare, so 1–6 means afternoon.
  At 7–11 both readings are common and a wrong guess is costly, so ask.
  Applies to `mixed` queries too.

- **R6 — Marked times are never ambiguous.** Do not ask when the time
  has any of:
  - a 24-hour value: "15.00", "15:00", "19.30"
  - an AM/PM marker: "3 PM", "9am"
  - a part-of-day word: "morning", "evening", "sabah", "öğleden sonra",
    "akşam", "gece" ("gece saat ikide" → `02:00`,
    "akşam sekizde" → `20:00`)

## 5. Other clarification rules

- **R7 — Reminders without a clock time.** Do not ask for a time when a
  reminder has a part of day ("tonight", "bu akşam"). Use R3.
- **R8 — Missing time.** For an event with no time at all
  ("Yarın toplantı ekle"), use `{"missing": ["time"]}`.
- **R14 — "Öğlen".** "Öğlen" alone is a range, not a time. For an event,
  use `{"missing": ["time"]}`.

## 6. Turkish-specific notes

- **R9 — Dot as time separator.** "15.00" is a clock time.
- **R10 — Suffixes.** Case suffixes ("15.00'e", "saat üçe", "toplantıya",
  "meeting'lerim") do not change the time or the tool.

## 7. Language labels

- **R11 — `mixed`.** Label a query `mixed` when it contains content
  words from both Turkish and English. Loanwords that are standard in
  Turkish do not count.

## 8. Grouping

- **R12 — Groups.** Translations and paraphrases of the same request
  share one `group_id`. A group goes entirely into one split.

## 9. Open questions

Do not label examples that depend on these yet.

- Q4: Does R5 apply to **reminders**? "Remind me to take my pill at
  six" could well mean 06:00.

## 10. Decision log

- v0.2: Q1 resolved: "gece saat ikide" → `02:00` (R6).
- v0.2: Q2 resolved: "öğlen" → ask for time (R14).
- v0.3: One rule for bare event hours in all languages (R5): 1–6 →
  afternoon, 7–11 → ask, 12 → noon. Product decision; another team
  could choose "always ask". Relabeled ex_010, ex_011, ex_012 to
  `15:00`. Added grp_005 ("at eight") as the ambiguity case.
PATCH_EOF
cat > data/examples.jsonl << 'PATCH_EOF'
{"id": "ex_001", "group_id": "grp_001", "language": "en", "query": "Schedule a meeting tomorrow at 3 PM", "expected": {"tool": "create_event", "arguments": {"title": "meeting", "date": "tomorrow", "time": "15:00"}}}
{"id": "ex_002", "group_id": "grp_001", "language": "tr", "query": "Yarın saat 15.00 için toplantı oluştur", "expected": {"tool": "create_event", "arguments": {"title": "toplantı", "date": "tomorrow", "time": "15:00"}}}
{"id": "ex_003", "group_id": "grp_001", "language": "mixed", "query": "Yarın 15.00'e bir meeting oluştur", "expected": {"tool": "create_event", "arguments": {"title": "meeting", "date": "tomorrow", "time": "15:00"}}}
{"id": "ex_004", "group_id": "grp_002", "language": "en", "query": "Remind me to call mom tonight", "expected": {"tool": "create_reminder", "arguments": {"text": "call mom", "date": "today", "time": "evening"}}}
{"id": "ex_005", "group_id": "grp_002", "language": "tr", "query": "Bu akşam annemi aramayı hatırlat", "expected": {"tool": "create_reminder", "arguments": {"text": "annemi ara", "date": "today", "time": "evening"}}}
{"id": "ex_006", "group_id": "grp_002", "language": "mixed", "query": "Bu akşam annemi aramayı remind et", "expected": {"tool": "create_reminder", "arguments": {"text": "annemi ara", "date": "today", "time": "evening"}}}
{"id": "ex_007", "group_id": "grp_003", "language": "en", "query": "What do I have on Friday?", "expected": {"tool": "list_events", "arguments": {"date": "friday"}}}
{"id": "ex_008", "group_id": "grp_003", "language": "tr", "query": "Cuma günü ne var?", "expected": {"tool": "list_events", "arguments": {"date": "friday"}}}
{"id": "ex_009", "group_id": "grp_003", "language": "mixed", "query": "Cuma günü hangi meeting'lerim var?", "expected": {"tool": "list_events", "arguments": {"date": "friday"}}}
{"id": "ex_010", "group_id": "grp_004", "language": "en", "query": "Add a meeting tomorrow at three", "expected": {"tool": "create_event", "arguments": {"title": "meeting", "date": "tomorrow", "time": "15:00"}}}
{"id": "ex_011", "group_id": "grp_004", "language": "tr", "query": "Yarın saat üçe toplantı ekle", "expected": {"tool": "create_event", "arguments": {"title": "toplantı", "date": "tomorrow", "time": "15:00"}}}
{"id": "ex_012", "group_id": "grp_004", "language": "mixed", "query": "Yarın saat üçe meeting ekle", "expected": {"tool": "create_event", "arguments": {"title": "meeting", "date": "tomorrow", "time": "15:00"}}}
{"id": "ex_013", "group_id": "grp_005", "language": "en", "query": "Add a meeting tomorrow at eight", "expected": {"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}}}
{"id": "ex_014", "group_id": "grp_005", "language": "tr", "query": "Yarın saat sekizde toplantı ekle", "expected": {"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}}}
{"id": "ex_015", "group_id": "grp_005", "language": "mixed", "query": "Yarın saat sekizde bir meeting ekle", "expected": {"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}}}
PATCH_EOF
cat > evalcopilot/llm_agent.py << 'PATCH_EOF'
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
PATCH_EOF
cat > tests/test_scoring.py << 'PATCH_EOF'
import pytest

from evalcopilot.contracts import Example
from evalcopilot.scoring import score_output

EXAMPLE = Example(
    id="ex_013",
    group_id="grp_005",
    language="en",
    query="Add a meeting tomorrow at eight",
    expected={"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}},
)


@pytest.mark.parametrize(
    "raw_output, valid_json, tool_correct, error_tags",
    [
        ('{"tool": "ask_clarification", "arguments": {"missing": ["am_pm"]}}', True, True, []),
        ('{"tool": "ask_clarification", "arguments": {"missing": ["date"]}}', True, True, ["wrong_arguments"]),
        ('{"tool": "create_event", "arguments": {"time": "03:00"}}', True, False, ["wrong_tool"]),
        ('{"tool": "send_email"}', True, False, ["schema_error"]),
        ("Sure! I will create the meeting.", False, False, ["invalid_json"]),
    ],
)
def test_score_output(raw_output, valid_json, tool_correct, error_tags):
    record = score_output(EXAMPLE, raw_output, model_id="fake")
    assert record.valid_json == valid_json
    assert record.tool_correct == tool_correct
    assert record.error_tags == error_tags
PATCH_EOF
cat > tests/test_dataset.py << 'PATCH_EOF'
import json

import pytest

from evalcopilot.dataset import load_examples

GOOD = {
    "id": "ex_001",
    "group_id": "grp_001",
    "language": "tr",
    "query": "Cuma günü ne var?",
    "expected": {"tool": "list_events", "arguments": {"date": "friday"}},
}


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def test_real_dataset_is_valid():
    examples = load_examples("data/examples.jsonl")
    assert len(examples) == 15


def test_bad_line_reports_line_number(tmp_path):
    bad = {**GOOD, "id": "ex_002", "language": "de"}
    path = write_jsonl(tmp_path / "broken.jsonl", [GOOD, bad])
    with pytest.raises(ValueError, match="line 2"):
        load_examples(path)


def test_duplicate_ids_are_rejected(tmp_path):
    path = write_jsonl(tmp_path / "dupes.jsonl", [GOOD, GOOD])
    with pytest.raises(ValueError, match="Duplicate ids"):
        load_examples(path)
PATCH_EOF
cat > tests/test_evaluate.py << 'PATCH_EOF'
import json

from evalcopilot.baselines import keyword_baseline
from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import run_model, summarize


def test_keyword_baseline_returns_valid_json():
    data = json.loads(keyword_baseline("Bu akşam annemi aramayı hatırlat"))
    assert data["tool"] == "create_reminder"


def test_summarize_counts_correctly():
    examples = load_examples("data/examples.jsonl")
    always_list = lambda q: '{"tool": "list_events", "arguments": {}}'
    summary = summarize(run_model(examples, always_list, model_id="always-list"))
    assert summary["all"]["n"] == 15
    assert summary["all"]["tool_accuracy"] == 3 / 15
    assert summary["tr"]["valid_json_rate"] == 1.0


def test_run_model_records_latency():
    examples = load_examples("data/examples.jsonl")[:2]
    records = run_model(examples, keyword_baseline, model_id="keyword")
    assert all(r.latency_ms is not None and r.latency_ms >= 0 for r in records)
PATCH_EOF
echo "Updated 6 files."
