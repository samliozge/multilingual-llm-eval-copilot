"""Generate a labeled multilingual dataset from templates.

Labels come from the annotation guidelines (docs/annotation_guidelines.md),
so every generated example follows the same rules. Run:

    python scripts/generate_dataset.py
"""

import json
import random
from pathlib import Path

SEED = 13  # fixed seed: the same script always produces the same data
OUT_DIR = Path("data/generated")
SPLIT_FRACTIONS = {"train": 0.6, "dev": 0.2, "test": 0.2}

# Turkish hour words with the locative suffix ("saat üçte").
TR_HOUR = {1: "birde", 2: "ikide", 3: "üçte", 4: "dörtte", 5: "beşte", 6: "altıda",
           7: "yedide", 8: "sekizde", 9: "dokuzda", 10: "onda", 11: "on birde", 12: "on ikide"}
EN_HOUR = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
           8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}

# (label, English, Turkish) for dates. Turkish is capitalized at sentence start.
DATES = [("tomorrow", "tomorrow", "Yarın"), ("today", "today", "Bugün"),
         ("monday", "on Monday", "Pazartesi"), ("friday", "on Friday", "Cuma günü")]
DAYS = [("monday", "Monday", "Pazartesi"), ("tuesday", "Tuesday", "Salı"),
        ("wednesday", "Wednesday", "Çarşamba"), ("thursday", "Thursday", "Perşembe"),
        ("friday", "Friday", "Cuma")]

# (English title, Turkish title). Mixed queries keep the English word (R4).
TITLES = [("meeting", "toplantı"), ("call", "görüşme"), ("team sync", "ekip toplantısı")]

# (English text, Turkish text label, Turkish verb in the "-mayı/-meyi" form)
TASKS = [("call mom", "annemi ara", "annemi aramayı"),
         ("buy milk", "süt al", "süt almayı"),
         ("pay rent", "kirayı öde", "kirayı ödemeyi")]


def event(title: str, date: str, time: str) -> dict:
    """Expected output for an event the agent should create."""
    return {"tool": "create_event", "arguments": {"title": title, "date": date, "time": time}}


def ask(field: str) -> dict:
    """Expected output when the agent should ask for a missing field."""
    return {"tool": "ask_clarification", "arguments": {"missing": [field]}}


def bare_hour_label(hour: int) -> str | None:
    """Label a bare event hour (no AM/PM or part-of-day word), rule R5.

    1-6 means afternoon (meetings at 1-6 AM are rare), 7-11 is ambiguous
    (both readings are common, so the agent must ask), 12 is noon.

    Args:
        hour: The spoken hour, 1 to 12.

    Returns:
        "HH:MM", or None when the agent should ask for AM/PM.
    """
    if 1 <= hour <= 6:
        return f"{hour + 12:02d}:00"
    if hour == 12:
        return "12:00"
    return None


def make_groups():
    """Yield every group as (category, rules, members).

    A group is one request in three languages: members is a list of
    (language, query, expected). Each block below covers one guideline
    rule, so every rule is tested systematically.
    """
    # R5: bare hours 1-12, one group per hour.
    for hour in range(1, 13):
        date, date_en, date_tr = DATES[hour % len(DATES)]
        title_en, title_tr = TITLES[hour % len(TITLES)]
        time = bare_hour_label(hour)

        def exp(title: str) -> dict:
            """Expected output for this hour, in the given language's title."""
            return event(title, date, time) if time else ask("am_pm")

        yield "bare_hour", ["R5"], [
            ("en", f"Add a {title_en} {date_en} at {EN_HOUR[hour]}", exp(title_en)),
            ("tr", f"{date_tr} saat {TR_HOUR[hour]} {title_tr} ekle", exp(title_tr)),
            ("mixed", f"{date_tr} saat {TR_HOUR[hour]} bir {title_en} ekle", exp(title_en)),
        ]

    # R6, R9: marked times are never ambiguous.
    marked = [
        ("15:00", "at 3 PM", "saat 15.00'te", ["R6", "R9"]),
        ("19:30", "at 7:30 PM", "saat 19.30'da", ["R6", "R9"]),
        ("08:00", "at 8 in the morning", "sabah saat sekizde", ["R6"]),
        ("20:00", "at 8 in the evening", "akşam saat sekizde", ["R6"]),
        ("10:00", "at 10 AM", "sabah onda", ["R6"]),
        ("23:00", "at 11 PM", "gece saat on birde", ["R6"]),
    ]
    for i, (time, en_time, tr_time, rules) in enumerate(marked):
        date, date_en, date_tr = DATES[i % len(DATES)]
        title_en, title_tr = TITLES[i % len(TITLES)]
        yield "marked_time", rules, [
            ("en", f"Schedule a {title_en} {date_en} {en_time}", event(title_en, date, time)),
            ("tr", f"{date_tr} {tr_time} {title_tr} oluştur", event(title_tr, date, time)),
            ("mixed", f"{date_tr} {tr_time} bir {title_en} oluştur", event(title_en, date, time)),
        ]

    # R8, R14: no usable time -> ask for it.
    for i, (title_en, title_tr) in enumerate(TITLES[:2]):
        date, date_en, date_tr = DATES[i]
        yield "missing_time", ["R8"], [
            ("en", f"Add a {title_en} {date_en}", ask("time")),
            ("tr", f"{date_tr} {title_tr} ekle", ask("time")),
            ("mixed", f"{date_tr} bir {title_en} ekle", ask("time")),
        ]
        yield "oglen", ["R14"], [
            ("en", f"Add a {title_en} {date_en} around lunchtime", ask("time")),
            ("tr", f"{date_tr} öğlen {title_tr} ekle", ask("time")),
            ("mixed", f"{date_tr} öğlen bir {title_en} ekle", ask("time")),
        ]

    # R3, R7: reminders with a part of day.
    parts = [("today", "evening", "tonight", "Bu akşam"),
             ("tomorrow", "morning", "tomorrow morning", "Yarın sabah")]
    for task_en, task_tr, task_verb in TASKS:
        for date, part, en_when, tr_when in parts:

            def rem(text: str) -> dict:
                """Expected reminder with the task text in the query's language (R4)."""
                return {"tool": "create_reminder",
                        "arguments": {"text": text, "date": date, "time": part}}

            yield "reminder", ["R3", "R7"], [
                ("en", f"Remind me to {task_en} {en_when}", rem(task_en)),
                ("tr", f"{tr_when} {task_verb} hatırlat", rem(task_tr)),
                ("mixed", f"{tr_when} {task_verb} remind et", rem(task_tr)),
            ]

    # list_events for weekdays.
    for date, day_en, day_tr in DAYS:
        exp = {"tool": "list_events", "arguments": {"date": date}}
        yield "list_events", ["R1"], [
            ("en", f"What do I have on {day_en}?", exp),
            ("tr", f"{day_tr} günü ne var?", exp),
            ("mixed", f"{day_tr} günü hangi meeting'lerim var?", exp),
        ]


def stratified_group_split(groups: list[dict], rng: random.Random) -> dict[str, list[dict]]:
    """Split whole groups into train/dev/test, category by category.

    Splitting each category separately (stratification) guarantees that
    every rule appears in every split, so the test set is never, say,
    only list_events questions.
    """
    by_cat = {}
    for g in groups:
        by_cat.setdefault(g["category"], []).append(g)
    splits = {name: [] for name in SPLIT_FRACTIONS}
    for cat in sorted(by_cat):
        items = by_cat[cat]
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * SPLIT_FRACTIONS["test"]))
        n_dev = max(1, round(n * SPLIT_FRACTIONS["dev"])) if n >= 3 else 0
        splits["test"] += items[:n_test]
        splits["dev"] += items[n_test:n_test + n_dev]
        splits["train"] += items[n_test + n_dev:]
    return splits


def main() -> None:
    """Build all groups, split them and write one JSONL file per split."""
    rng = random.Random(SEED)
    groups = []
    for i, (category, rules, members) in enumerate(make_groups(), start=1):
        gid = f"gen_{i:03d}"
        rows = [{"id": f"{gid}_{lang}", "group_id": gid, "language": lang,
                 "query": query, "expected": expected, "rules": rules}
                for lang, query, expected in members]
        groups.append({"category": category, "rows": rows})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in stratified_group_split(groups, rng).items():
        rows = [r for g in items for r in g["rows"]]
        path = OUT_DIR / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                        encoding="utf-8")
        print(f"{name:<6} {len(items):>3} groups {len(rows):>4} examples -> {path}")


if __name__ == "__main__":
    main()
