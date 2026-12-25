"""Run a model over examples and summarize the results by language."""

import statistics
import sys
import time
from collections import defaultdict
from typing import Callable

from evalcopilot.contracts import Example, PredictionRecord
from evalcopilot.dataset import load_examples
from evalcopilot.scoring import score_output


def run_model(
    examples: list[Example], model: Callable[[str], str], model_id: str
) -> list[PredictionRecord]:
    """Call the model on every example, timing each call."""
    records = []
    for i, ex in enumerate(examples, start=1):
        start = time.perf_counter()
        raw = model(ex.query)
        latency_ms = (time.perf_counter() - start) * 1000
        record = score_output(ex, raw, model_id)
        record.latency_ms = round(latency_ms, 1)
        records.append(record)
        print(f"[{i}/{len(examples)}] {ex.id} {latency_ms:.0f} ms", file=sys.stderr)
    return records


def summarize(records: list[PredictionRecord]) -> dict[str, dict[str, float]]:
    """Tool accuracy, valid-JSON rate and median latency per language, plus overall."""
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


if __name__ == "__main__":
    from evalcopilot.baselines import keyword_baseline

    print_report(run_model(load_examples(sys.argv[1]), keyword_baseline, "keyword-baseline"))
