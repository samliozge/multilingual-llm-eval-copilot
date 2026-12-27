"""Run a model over examples and summarize the results by language.

Any model is a function query -> raw text, so the keyword baseline and
the LLM agent plug into run_model the same way and are graded by the
same code.

Usage (keyword baseline):
    python -m evalcopilot.evaluate data/generated/dev.jsonl
"""

import statistics
import sys
import time
from collections import defaultdict
from typing import Callable

from evalcopilot.contracts import Example, PredictionRecord
from evalcopilot.dataset import load_examples
from evalcopilot.scoring import score_output

# A model takes a user query and returns raw text.
Model = Callable[[str], str]


def run_model(examples: list[Example], model: Model, model_id: str) -> list[PredictionRecord]:
    """Call the model on every example, score it and time the call.

    Args:
        examples: The examples to run.
        model: Function from query to raw text.
        model_id: Name stored in every record.

    Returns:
        One PredictionRecord per example, with latency_ms filled in.
    """
    records = []
    for i, ex in enumerate(examples, start=1):
        # perf_counter is a monotonic clock: right for measuring durations.
        start = time.perf_counter()
        raw = model(ex.query)
        latency_ms = (time.perf_counter() - start) * 1000
        record = score_output(ex, raw, model_id)
        record.latency_ms = round(latency_ms, 1)
        records.append(record)
        # Progress goes to stderr so it does not mix with the report.
        print(f"[{i}/{len(examples)}] {ex.id} {latency_ms:.0f} ms", file=sys.stderr)
    return records


def summarize(records: list[PredictionRecord]) -> dict[str, dict[str, float]]:
    """Compute metrics per language, plus an "all" row.

    Metrics:
        n: number of examples.
        tool_accuracy: share with the correct tool.
        valid_json_rate: share whose output parsed as JSON.
        median_latency_ms: the median, not the mean, so one slow call
            (such as the first, while the model loads) does not skew it.

    Args:
        records: Scored predictions.

    Returns:
        A dict from language ("en", "tr", "mixed", "all") to its metrics.
    """
    groups: dict[str, list[PredictionRecord]] = defaultdict(list)
    for r in records:
        groups[r.language].append(r)
        groups["all"].append(r)
    return {
        lang: {
            "n": len(rs),
            "tool_accuracy": sum(r.tool_correct for r in rs) / len(rs),
            "valid_json_rate": sum(r.valid_json for r in rs) / len(rs),
            "median_latency_ms": statistics.median(r.latency_ms for r in rs),
        }
        for lang, rs in groups.items()
    }


def print_report(records: list[PredictionRecord]) -> None:
    """Print the per-language table and one line per error."""
    print(f"{'language':<10}{'n':>4}{'tool_acc':>10}{'json_ok':>10}{'p50_ms':>10}")
    for lang, m in summarize(records).items():
        print(
            f"{lang:<10}{m['n']:>4}{m['tool_accuracy']:>10.2f}"
            f"{m['valid_json_rate']:>10.2f}{m['median_latency_ms']:>10.0f}"
        )
    print("\nErrors:")
    for r in records:
        if r.error_tags:
            tool = r.predicted.tool if r.predicted else "-"
            print(f"  {r.example_id} [{r.language}] -> {tool} {r.error_tags} raw={r.raw_output[:80]!r}")


def main() -> None:
    """Evaluate the keyword baseline on the dataset given as an argument."""
    from evalcopilot.baselines import keyword_baseline

    print_report(run_model(load_examples(sys.argv[1]), keyword_baseline, "keyword-baseline"))


if __name__ == "__main__":
    main()
