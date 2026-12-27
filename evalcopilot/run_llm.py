"""Evaluate the LLM agent and save every prediction to results/.

The saved file is the results store: later analysis (error_report, and
the copilot in Sprint 3) reads it instead of calling the model again.

Usage:
    python -m evalcopilot.run_llm data/generated/dev.jsonl qwen3.5:4b
"""

import sys
from pathlib import Path

from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import print_report, run_model
from evalcopilot.llm_agent import make_llm_agent


def results_path(data_path: str, model: str) -> Path:
    """Name the results file after the dataset and the model.

    Both parts matter: without the dataset name, a dev run would
    overwrite a train run. "dev.jsonl" + "qwen3.5:4b" gives
    results/dev_qwen3.5_4b.jsonl (":" is not safe in file names).
    """
    return Path("results") / f"{Path(data_path).stem}_{model.replace(':', '_')}.jsonl"


def main() -> None:
    """Run the agent on a dataset, save the predictions, print the report."""
    data_path, model = sys.argv[1], sys.argv[2]
    records = run_model(load_examples(data_path), make_llm_agent(model), model_id=model)

    out = results_path(data_path, model)
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    print_report(records)
    print(f"\nSaved {len(records)} predictions to {out}")


if __name__ == "__main__":
    main()
