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
