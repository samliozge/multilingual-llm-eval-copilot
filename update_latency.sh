#!/bin/bash
# Adds latency, progress, timeout and the thinking-strip fix.
set -e
cd "$(dirname "$0")"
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
- If an hour could be morning or afternoon (for example "at five" or
  "saat beşte"), use ask_clarification with {"missing": ["am_pm"]}.
- Write dates as lowercase English words: "today", "tomorrow", "friday".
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
cat > evalcopilot/evaluate.py << 'PATCH_EOF'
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
PATCH_EOF
cat > evalcopilot/run_llm.py << 'PATCH_EOF'
"""Evaluate the LLM agent and save every prediction to results/."""

import sys
from pathlib import Path

from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import print_report, run_model
from evalcopilot.llm_agent import make_llm_agent

if __name__ == "__main__":
    data_path, model = sys.argv[1], sys.argv[2]
    records = run_model(load_examples(data_path), make_llm_agent(model), model_id=model)

    out = Path("results") / f"{model.replace(':', '_')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    print_report(records)
    print(f"\nSaved {len(records)} predictions to {out}")
PATCH_EOF
cat > tests/test_llm_agent.py << 'PATCH_EOF'
from types import SimpleNamespace

from evalcopilot.llm_agent import make_llm_agent


class FakeClient:
    """Stands in for ollama.Client so tests run without a model."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


def test_agent_sends_system_prompt_and_query():
    client = FakeClient('{"tool": "list_events", "arguments": {"date": "friday"}}')
    agent = make_llm_agent("fake-model", client=client)
    agent("Cuma günü ne var?")
    messages = client.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Cuma günü ne var?"


def test_agent_strips_think_block():
    client = FakeClient('<think>hmm</think>\n{"tool": "list_events", "arguments": {}}')
    agent = make_llm_agent("fake-model", client=client)
    assert agent("x") == '{"tool": "list_events", "arguments": {}}'


def test_agent_strips_thinking_without_opening_tag():
    client = FakeClient('Okay, the user asks about Friday...\n</think>\n\n{"tool": "list_events", "arguments": {}}')
    agent = make_llm_agent("fake-model", client=client)
    assert agent("x") == '{"tool": "list_events", "arguments": {}}'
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
    assert summary["all"]["n"] == 12
    assert summary["all"]["tool_accuracy"] == 3 / 12
    assert summary["tr"]["valid_json_rate"] == 1.0


def test_run_model_records_latency():
    examples = load_examples("data/examples.jsonl")[:2]
    records = run_model(examples, keyword_baseline, model_id="keyword")
    assert all(r.latency_ms is not None and r.latency_ms >= 0 for r in records)
PATCH_EOF
echo "Updated 5 files."
