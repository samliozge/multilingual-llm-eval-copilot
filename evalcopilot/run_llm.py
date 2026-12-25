"""Evaluate the LLM agent and save every prediction to results/."""

import sys
from pathlib import Path

from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import print_report, run_model
from evalcopilot.llm_agent import make_llm_agent

if __name__ == "__main__":
    data_path, model = sys.argv[1], sys.argv[2]
    records = run_model(load_examples(data_path), make_llm_agent(model), model_id=model)

    out = Path("results") / f"{Path(data_path).stem}_{model.replace(':', '_')}.jsonl"    
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    print_report(records)
    print(f"\nSaved {len(records)} predictions to {out}")
