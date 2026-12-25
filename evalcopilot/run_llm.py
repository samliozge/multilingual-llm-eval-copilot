"""Evaluate the LLM agent and save every prediction to results/."""

import sys
from pathlib import Path

from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import run_model, summarize
from evalcopilot.llm_agent import make_llm_agent

if __name__ == "__main__":
    data_path, model = sys.argv[1], sys.argv[2]
    examples = load_examples(data_path)
    records = run_model(examples, make_llm_agent(model), model_id=model)

    out = Path("results") / f"{model.replace(':', '_')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    print(f"{'language':<10}{'n':>4}{'tool_acc':>10}{'json_ok':>10}")
    for lang, m in summarize(records).items():
        print(f"{lang:<10}{m['n']:>4}{m['tool_accuracy']:>10.2f}{m['valid_json_rate']:>10.2f}")
    print("\nErrors:")
    for r in records:
        if r.error_tags:
            tool = r.predicted.tool if r.predicted else "-"
            print(f"  {r.example_id} [{r.language}] -> {tool} {r.error_tags} raw={r.raw_output[:80]!r}")
    print(f"\nSaved {len(records)} predictions to {out}")
