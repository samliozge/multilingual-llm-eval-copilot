"""Run a model over examples and summarize the results by language."""

import sys
from collections import defaultdict
from typing import Callable

from evalcopilot.contracts import Example, PredictionRecord
from evalcopilot.dataset import load_examples
from evalcopilot.scoring import score_output


def run_model(
    examples: list[Example], model: Callable[[str], str], model_id: str
) -> list[PredictionRecord]:
    return [score_output(ex, model(ex.query), model_id) for ex in examples]


def summarize(records: list[PredictionRecord]) -> dict[str, dict[str, float]]:
    """Tool accuracy and valid-JSON rate per language, plus overall."""
    groups: dict[str, list[PredictionRecord]] = defaultdict(list)
    for r in records:
        groups[r.language].append(r)
        groups["all"].append(r)
    return {
        lang: {
            "n": len(rs),
            "tool_accuracy": sum(r.tool_correct for r in rs) / len(rs),
            "valid_json_rate": sum(r.valid_json for r in rs) / len(rs),
        }
        for lang, rs in groups.items()
    }


if __name__ == "__main__":
    from evalcopilot.baselines import keyword_baseline

    examples = load_examples(sys.argv[1])
    records = run_model(examples, keyword_baseline, model_id="keyword-baseline")
    print(f"{'language':<10}{'n':>4}{'tool_acc':>10}{'json_ok':>10}")
    for lang, m in summarize(records).items():
        print(f"{lang:<10}{m['n']:>4}{m['tool_accuracy']:>10.2f}{m['valid_json_rate']:>10.2f}")
    print("\nErrors:")
    for r in records:
        if r.error_tags:
            ex = next(e for e in examples if e.id == r.example_id)
            print(f"  {r.example_id} [{r.language}] {ex.query!r} -> {r.predicted.tool} {r.error_tags}")
