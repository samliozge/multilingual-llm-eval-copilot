# Architecture

The system has three worlds that change at different speeds and have
different needs:

| World | Job | Needs |
|---|---|---|
| **Offline (training)** | Build and improve the model | Reproducibility, GPU time |
| **Online (inference)** | Answer the user | Low latency |
| **Analysis (evaluation)** | Measure and explain the model | Repeatable, comparable numbers |

They do not call each other's code. They connect through **files with fixed
formats** (`evalcopilot/contracts.py`), so each part can change on its own.

## Components

Solid boxes exist today; dashed boxes are planned.

```mermaid
flowchart LR
    G[Annotation guidelines<br/>docs/] --> GEN[Dataset generator<br/>scripts/]
    GEN --> D[(Dataset<br/>train / dev / test)]

    D -- train --> T[Fine-tuning<br/>LoRA, Sprint 2]
    T --> A[(Model adapters)]

    U[User query] --> AG[Task agent<br/>llm_agent.py]
    A -.-> AG
    AG --> CAL[Simulated calendar<br/>calendar_tools.py]

    D -- dev / test --> EV[Evaluation<br/>evaluate.py + scoring.py]
    AG --> EV
    EV --> R[(Results store<br/>results/)]

    R --> ER[Error report<br/>error_report.py]
    R --> CP[Evaluation copilot<br/>RAG, Sprint 3]
    G --> CP
    CP --> ENG[ML engineer]
    ER --> ENG
    ENG -. changes data or rules .-> G

    classDef planned stroke-dasharray: 5 5
    class T,A,CP planned

    click G "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/docs/annotation_guidelines.md"
    click GEN "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/scripts/generate_dataset.py"
    click AG "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/llm_agent.py"
    click CAL "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/calendar_tools.py"
    click EV "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/evaluate.py"
    click ER "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/error_report.py"
```

The loop is closed by a person: the engineer reads the analysis and decides
what to change. This is a deliberate human-in-the-loop choice.

## ML pipeline

The pipeline turns written labeling rules into a trained, measured model.
The data layer is built; the training layer is planned for Sprint 2 and
plugs into the same evaluation code the baselines already use.

```mermaid
flowchart LR
    subgraph DATA["Data · done"]
        direction LR
        G[Guidelines<br/>rules R1–R14] --> GEN[Generator<br/>templates, seed 13]
        GEN --> VAL[Validation<br/>pydantic contracts]
        VAL --> SPL[Group split<br/>train / dev / test]
    end
    subgraph TRAIN["Training · planned, Sprint 2"]
        direction LR
        INS[Instruction data<br/>query → JSON target] --> LORA[LoRA fine-tuning<br/>MLX on the Mac]
        LORA --> AD[Adapters<br/>small LoRA weights]
        AD --> LOG[Experiment log<br/>config, loss, seed]
    end
    subgraph EVAL["Evaluation · baseline done"]
        direction LR
        BASE[Baseline<br/>rules + qwen3.5:4b] --> DEV[Dev runs<br/>pick the checkpoint]
        DEV --> TEST[Locked test<br/>one final run]
        TEST --> CMP[Comparison<br/>by rule × language]
    end
    SPL -- train split --> INS
    AD -.-> DEV

    classDef planned stroke-dasharray: 5 5
    class INS,LORA,AD,LOG,DEV,TEST,CMP planned
```

| Step | Why it matters |
|---|---|
| Group split | Translations of one request never land in both train and test |
| Instruction data | Each training example is the query plus the exact JSON the agent should output |
| LoRA fine-tuning | Trains a small set of extra weights instead of the whole model: fits a 32 GB Mac |
| Experiment log | Config, seed and loss saved with every run, so results can be reproduced |
| Dev runs | Choose the checkpoint on dev; the test set is not used for decisions |
| Locked test | One final run, so the reported number is not tuned to the test set |
| Comparison | Baseline vs fine-tuned on the same code, by guideline rule and language |

## Responsibilities

Each component does one job. What it does **not** do matters as much.

| Component | Does | Does not |
|---|---|---|
| Annotation guidelines | Define the correct answer, rule by rule (R1–R14) | Contain code |
| Dataset generator | Turn rules and templates into labeled examples and split them | Decide what is correct: it applies the guidelines |
| Dataset loader (`dataset.py`) | Validate every line against the contracts | Change data |
| Task agent (`llm_agent.py`) | Turn a query into a tool call | Judge its own output |
| Simulated calendar | Execute tool calls; refuse invalid ones | Call any real service |
| Scoring (`scoring.py`) | Grade one output and tag its errors | Call the model |
| Evaluation (`evaluate.py`) | Run a model over a dataset, time it, summarize | Interpret errors |
| Results store (`results/`) | Keep every prediction with its raw output | Compute anything |
| Error report | Count errors by rule and language | Call the model |
| Evaluation copilot (planned) | Explain errors with cited evidence | Change the model or decide |

The copilot and the error report read only stored results, never call the
agent: their explanations always rest on the same, repeatable data.

## Data flows

1. **Labeling:** guidelines → generator → `data/generated/{train,dev,test}.jsonl`
2. **Training (planned):** train split → fine-tuning → model adapters
3. **Inference:** user query → agent (prompt + model) → tool call → calendar
4. **Evaluation:** dev or test split → agent → scoring → `results/`
5. **Analysis:** `results/` + dataset → error report (and later the copilot) → engineer

## Contracts

Every component reads and writes these shapes (`evalcopilot/contracts.py`):

```json
// Example: one labeled request
{"id": "gen_019_tr", "group_id": "gen_019", "language": "tr",
 "query": "Yarın toplantı ekle",
 "expected": {"tool": "ask_clarification", "arguments": {"missing": ["time"]}},
 "rules": ["R8"]}

// PredictionRecord: what qwen3.5:4b did with it (abbreviated)
{"example_id": "gen_019_tr", "model_id": "qwen3.5:4b", "language": "tr",
 "raw_output": "{\"tool\": \"create_event\", \"arguments\": {\"title\": \"Toplantı\", ...",
 "predicted": {"tool": "create_event", "arguments": {"title": "Toplantı", "date": "tomorrow", "...": "..."}},
 "valid_json": true, "tool_correct": false,
 "latency_ms": 924.0, "error_tags": ["wrong_tool"]}
```

- `group_id` keeps translations of one request in the same split (no
  paraphrase leakage).
- `rules` links each example to the guideline it tests, so errors can be
  counted by rule.
- `raw_output` is kept even when parsing fails, for later inspection.
- `model_id` lets the baseline and later models be compared in one place.

## Why these choices

| Choice | Reason | Trade-off |
|---|---|---|
| JSONL files, not a database | Simple for one developer, readable, tracked in git | No queries or concurrency; fine at this size |
| Any model is a function `query -> text` | Rules and LLMs plug into the same evaluation | Multi-turn dialogue needs a richer interface later |
| Local model through Ollama | Free, offline, private, runs on a Mac | Limited to small models |
| Simulated calendar | Fast, deterministic tests | Does not test real calendar edge cases |
| Synthetic data from templates | Consistent labels, every rule covered | Less varied than real users; checked by a native speaker |
| Test set locked until the end | Honest final numbers | Fewer examples to iterate on |
