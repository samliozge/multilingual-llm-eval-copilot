"""Show tool errors with their sentence, rule and language.

Usage:
    python -m evalcopilot.error_report data/generated/train.jsonl results/train_qwen3.5_4b.jsonl
"""

import json
import sys
from collections import Counter

from evalcopilot.dataset import load_examples

data_path, results_path = sys.argv[1], sys.argv[2]
examples = {e.id: e for e in load_examples(data_path)}
counts = Counter()

for line in open(results_path, encoding="utf-8"):
    r = json.loads(line)
    if "wrong_tool" not in r["error_tags"] and "invalid_json" not in r["error_tags"]:
        continue
    e = examples[r["example_id"]]
    rule = e.rules[0] if e.rules else "-"
    counts[(rule, r["language"])] += 1
    tool = r["predicted"]["tool"] if r["predicted"] else "-"
    print(f"{rule:<4} {r['language']:<6} {e.query!r} -> {tool}")

print("\nrule lang   errors")
for (rule, lang), n in sorted(counts.items()):
    print(f"{rule:<4} {lang:<6} {n}")
