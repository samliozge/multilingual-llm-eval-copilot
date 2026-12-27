"""Show tool errors with their sentence, guideline rule and language.

It joins two files: the dataset (which sentence, which rule) and a
results file (what the model did). The rule x language table shows
whether errors follow a rule or a language. This is the analysis the
copilot will automate in Sprint 3.

Usage:
    python -m evalcopilot.error_report data/generated/train.jsonl results/train_qwen3.5_4b.jsonl
"""

import json
import sys
from collections import Counter

from evalcopilot.dataset import load_examples

# Only errors where the action itself is wrong. Argument errors are left
# out here: many are harmless case differences ("Meeting" vs "meeting").
TOOL_ERRORS = {"wrong_tool", "invalid_json"}


def main() -> None:
    """Print each tool error, then error counts by (rule, language)."""
    data_path, results_path = sys.argv[1], sys.argv[2]
    examples = {e.id: e for e in load_examples(data_path)}
    counts: Counter[tuple[str, str]] = Counter()

    for line in open(results_path, encoding="utf-8"):
        r = json.loads(line)
        if not TOOL_ERRORS & set(r["error_tags"]):
            continue
        e = examples[r["example_id"]]
        rule = e.rules[0] if e.rules else "-"
        counts[(rule, r["language"])] += 1
        tool = r["predicted"]["tool"] if r["predicted"] else "-"
        print(f"{rule:<4} {r['language']:<6} {e.query!r} -> {tool}")

    print("\nrule lang   errors")
    for (rule, lang), n in sorted(counts.items()):
        print(f"{rule:<4} {lang:<6} {n}")


if __name__ == "__main__":
    main()
