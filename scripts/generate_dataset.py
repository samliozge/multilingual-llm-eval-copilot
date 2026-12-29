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
SPLIT_FRACTIONS = {"train": 0.5, "dev": 0.25, "test": 0.25}
# Ids of dataset v2 start with "v2_", so a results file from v1 fails loudly
# instead of being compared with the wrong examples.
ID_PREFIX = "v2"
# The system prompt in llm_agent.py shows these two hours as examples, so
# they may only appear in train: in dev or test the answer would be given away.
PROMPT_HOURS = {5, 9}
BARE_HOUR_VARIANTS = 3  # different date and title for the same hour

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
        ("friday", "Friday", "Cuma"), ("saturday", "Saturday", "Cumartesi"),
        ("sunday", "Sunday", "Pazar")]

# (English title, Turkish title). Mixed queries keep the English word (R4).
TITLES = [("meeting", "toplantı"), ("call", "görüşme"), ("team sync", "ekip toplantısı"),
          ("job interview", "iş görüşmesi"), ("dentist appointment", "dişçi randevusu"),
          ("workout", "antrenman"), ("birthday party", "doğum günü partisi"),
          ("parent meeting", "veli toplantısı")]

# (English text, Turkish text label, Turkish verb in the "-mayı/-meyi" form)
TASKS = [("call mom", "annemi ara", "annemi aramayı"),
         ("buy milk", "süt al", "süt almayı"),
         ("pay rent", "kirayı öde", "kirayı ödemeyi"),
         ("water the plants", "çiçekleri sula", "çiçekleri sulamayı"),
         ("take my pill", "ilacımı al", "ilacımı almayı"),
         ("walk the dog", "köpeği gezdir", "köpeği gezdirmeyi"),
         ("pay the electricity bill", "elektrik faturasını öde", "elektrik faturasını ödemeyi"),
         ("take out the trash", "çöpü çıkar", "çöpü çıkarmayı"),
         ("charge my phone", "telefonumu şarj et", "telefonumu şarj etmeyi"),
         ("buy bread", "ekmek al", "ekmek almayı"),
         ("reply to the email", "e-postaya cevap ver", "e-postaya cevap vermeyi"),
         ("book a dentist appointment", "dişçiden randevu al", "dişçiden randevu almayı"),
         ("pick up the package", "kargoyu al", "kargoyu almayı"),
         ("lock the door", "kapıyı kilitle", "kapıyı kilitlemeyi"),
         ("do the laundry", "çamaşırları yıka", "çamaşırları yıkamayı")]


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

    members is a list of (language, query, expected). A group holds every
    sentence whose answer could be memorized from another one: the three
    languages of a request, all reminders about one task, and all requests
    with one bare hour. Dev and test therefore ask for tasks and hours the
    model has not seen in train. Each block covers one guideline rule.
    """
    # R5: bare hours 1-12, one group per hour.
    for hour in range(1, 13):
        time = bare_hour_label(hour)
        if hour in PROMPT_HOURS:
            category = "train_only"
        else:
            category = "bare_hour_clear" if time else "bare_hour_ambiguous"
        members = []
        for i in range(BARE_HOUR_VARIANTS):
            date, date_en, date_tr = DATES[(hour + i) % len(DATES)]
            title_en, title_tr = TITLES[(hour * BARE_HOUR_VARIANTS + i) % len(TITLES)]
            exp_en = event(title_en, date, time) if time else ask("am_pm")
            exp_tr = event(title_tr, date, time) if time else ask("am_pm")
            members += [
                ("en", f"Add a {title_en} {date_en} at {EN_HOUR[hour]}", exp_en),
                ("tr", f"{date_tr} saat {TR_HOUR[hour]} {title_tr} ekle", exp_tr),
                ("mixed", f"{date_tr} saat {TR_HOUR[hour]} bir {title_en} ekle", exp_en),
            ]
        yield category, ["R5"], members

    # R6, R9: marked times are never ambiguous.
    marked = [
        ("15:00", "at 3 PM", "saat 15.00'te", ["R6", "R9"]),
        ("19:30", "at 7:30 PM", "saat 19.30'da", ["R6", "R9"]),
        ("08:00", "at 8 in the morning", "sabah saat sekizde", ["R6"]),
        ("20:00", "at 8 in the evening", "akşam saat sekizde", ["R6"]),
        ("10:00", "at 10 AM", "sabah onda", ["R6"]),
        ("23:00", "at 11 PM", "gece saat on birde", ["R6"]),
        ("14:00", "at 2 in the afternoon", "öğleden sonra saat ikide", ["R6"]),
        ("19:00", "at 7 PM", "akşam yedide", ["R6"]),
        ("11:45", "at 11:45 AM", "saat 11.45'te", ["R6", "R9"]),
        ("17:30", "at 5:30 PM", "saat 17.30'da", ["R6", "R9"]),
    ]
    for i, (time, en_time, tr_time, rules) in enumerate(marked):
        date, date_en, date_tr = DATES[i % len(DATES)]
        title_en, title_tr = TITLES[i % len(TITLES)]
        # Digital times ("15.00'te") are split on their own, so R9 is in every split.
        yield "clock_time" if "R9" in rules else "marked_time", rules, [
            ("en", f"Schedule a {title_en} {date_en} {en_time}", event(title_en, date, time)),
            ("tr", f"{date_tr} {tr_time} {title_tr} oluştur", event(title_tr, date, time)),
            ("mixed", f"{date_tr} {tr_time} bir {title_en} oluştur", event(title_en, date, time)),
        ]

    # R8, R14: no usable time -> ask for it.
    for i, (title_en, title_tr) in enumerate(TITLES):
        date, date_en, date_tr = DATES[i % len(DATES)]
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
        members = []
        for date, part, en_when, tr_when in parts:

            def rem(text: str) -> dict:
                """Expected reminder with the task text in the query's language (R4)."""
                return {"tool": "create_reminder",
                        "arguments": {"text": text, "date": date, "time": part}}

            members += [
                ("en", f"Remind me to {task_en} {en_when}", rem(task_en)),
                ("tr", f"{tr_when} {task_verb} hatırlat", rem(task_tr)),
                ("mixed", f"{tr_when} {task_verb} remind et", rem(task_tr)),
            ]
        yield "reminder", ["R3", "R4", "R7"], members

    # list_events for every day of the week.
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
    only list_events questions. The "train_only" category goes to train.
    """
    by_cat = {}
    for g in groups:
        by_cat.setdefault(g["category"], []).append(g)
    splits = {name: [] for name in SPLIT_FRACTIONS}
    splits["train"] += by_cat.pop("train_only", [])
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
        gid = f"{ID_PREFIX}_{i:03d}"
        # Every group lists en, tr, mixed in turn: n // 3 numbers the variants.
        rows = [{"id": f"{gid}_{n // 3 + 1}_{lang}", "group_id": gid, "language": lang,
                 "query": query, "expected": expected, "rules": rules}
                for n, (lang, query, expected) in enumerate(members)]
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
