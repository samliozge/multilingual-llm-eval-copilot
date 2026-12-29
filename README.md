# Multilingual LLM Evaluation Copilot

A calendar and reminder agent for **English, Turkish and code-switched
Turkish-English** requests, and the tooling to measure, explain and improve
its errors across languages.

> **Status:** work in progress (Sprint 1 of 4 done). The evaluation pipeline and a
> local LLM baseline work today. Fine-tuning and the RAG copilot are planned.

## The problem

A voice assistant that works well in English often does worse in other
languages, and the reason is rarely obvious. This project builds the loop an
ML engineer needs to find out why:

1. **Task agent** turns a request into a tool call:
   `"Cuma günü ne var?"` → `{"tool": "list_events", "arguments": {"date": "friday"}}`
2. **Evaluation** scores every output and reports by language and by
   labeling rule.
3. **Fine-tuning** (planned) teaches the model what prompting could not.
4. **Evaluation copilot** (planned) explains errors with evidence retrieved
   from the annotation guidelines and past results (RAG).

## Use cases

Who uses the finished system, where, and how. Everything below runs on one
laptop: a local model, local files, no cloud service. Status tags show what
works today and what is still planned.

### 1. An ML engineer asks why the assistant is worse in one language

**Who:** an ML engineer on a team that ships a multilingual assistant.
**Where:** at their desk, after a nightly evaluation run.

They ask the evaluation copilot: *"Why do Turkish reminders score lower
than English ones?"* The copilot computes the numbers with tools, retrieves
the matching guideline rule and past error examples, and answers with
evidence:

> Turkish and mixed reminders usually get the right tool but the wrong
> `text`. Some are translated into English ("Yarın sabah süt almayı
> hatırlat" → "Milk to buy tomorrow morning"); others copy the whole
> command ("Kirayı ödemeyi hatırlat"). Rule R4 says the text is a short
> phrase in the query's language. [R4; examples gen_026_tr, gen_024_mixed,
> gen_027_tr]

The engineer decides the fix, for example adding Turkish reminder examples
to the training data. The copilot suggests; it never changes the model.

*Today: the error report gives the counts by rule and language. The copilot
that writes the explanation is planned (Sprint 3).*

### 2. A language engineer changes a labeling rule

**Who:** a language engineer or linguist who owns the labeling rules.
**Where:** reviewing model errors with a native speaker's eye.

They notice that "saat üçte" (at three) is not ambiguous in Turkish: it means
15:00. They update rule R5 in the guidelines and record why in the decision
log. The generator rebuilds the dataset from the new rule, and the error
report shows which rule and language each remaining error belongs to.

*Today: works end to end. This exact change was made during development
(guidelines v0.3).*

### 3. A model owner decides whether a new model can ship

**Who:** the person who approves a model before release.
**Where:** a release review, before the fine-tuned model replaces the
baseline.

They run the baseline and the fine-tuned model on the locked test set, with
the same scoring code, and compare them side by side: tool accuracy, valid
JSON, latency, and errors by rule × language. The question is not only
"is the average better?" but "did any language or rule get worse?"

*Today: the comparison runs for the baseline models. Fine-tuning and the
locked-test comparison are planned (Sprint 2).*

### And the end user

The person on the other side types or says *"Yarın saat üçe toplantı ekle"*
and the task agent creates the event at 15:00, or asks back when the time is
truly unclear ("at eight": morning or evening?). In this project their
calendar is simulated, so the agent can be tested safely.

## What works now

| Component | File |
|---|---|
| Data contracts (pydantic) | `evalcopilot/contracts.py` |
| Annotation guidelines, rules R1–R14 | `docs/annotation_guidelines.md` |
| Template-based dataset generator, 297 examples in 3 languages (v2) | `scripts/generate_dataset.py` |
| Group-aware train / dev / test split (no paraphrase leakage) | `scripts/generate_dataset.py`, `evalcopilot/split.py` |
| Output scoring with error tags | `evalcopilot/scoring.py` |
| Keyword-rule baseline | `evalcopilot/baselines.py` |
| LLM agent on a local model (Ollama, `qwen3.5:4b`) | `evalcopilot/llm_agent.py` |
| Per-language report with median latency | `evalcopilot/evaluate.py` |
| Error report by guideline rule × language | `evalcopilot/error_report.py` |
| Per-argument metric, format vs content errors | `evalcopilot/argument_metrics.py` |
| Baseline report | `docs/baseline_report.md` |
| Simulated calendar that executes tool calls | `evalcopilot/calendar_tools.py` |

## First results

These are the Sprint 1 numbers, measured on **dataset v1** (git tag `sprint-1`).
Dataset v2 is larger and has stricter splits; the baseline will be measured
again on it before fine-tuning.

Tool-selection accuracy on the generated **train** (63 examples) and **dev**
(15 examples) sets. The **test** set is locked until the final comparison.

| System | train | dev | Median latency |
|---|---|---|---|
| Keyword rules | 0.81 | 0.80 | < 1 ms |
| qwen3.5:4b (prompted) | 0.81 | 0.93 | ~0.86 s |

What the errors show (train set):

- **8 of the LLM's 12 tool errors break one rule (R5):** for a bare hour
  from 1 to 6 ("at three", "saat üçte") it asks "AM or PM?" instead of
  assuming the afternoon, even though the prompt states the rule. The errors
  are spread evenly across languages.
- **Turkish reminder text is often translated into English**
  ("Yarın sabah süt almayı hatırlat" → `"Milk to buy tomorrow morning"`).
  The per-argument metric shows it: reminder text is right in 3 of 3 English
  requests but 1 of 8 Turkish and mixed ones, while `time` is right in 33 of 33.
- With only 4 examples per language, an early run suggested the model was
  worse in Turkish. With 21 per language, that finding did not hold.

These numbers come from small synthetic sets and describe the pipeline, not
the model's general quality. Full analysis:
[docs/baseline_report.md](docs/baseline_report.md).

## Quickstart

Requires Python 3.11+ and, for the LLM agent, [Ollama](https://ollama.com).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q

# Regenerate the dataset (deterministic, seed 13)
python scripts/generate_dataset.py

# Keyword baseline
python -m evalcopilot.evaluate data/generated/dev.jsonl

# LLM agent (run `ollama serve` in another terminal first)
ollama pull qwen3.5:4b
python -m evalcopilot.run_llm data/generated/dev.jsonl qwen3.5:4b

# Errors by guideline rule and language
python -m evalcopilot.error_report data/generated/dev.jsonl results/dev_qwen3.5_4b.jsonl

# Accuracy per argument and language
python -m evalcopilot.argument_metrics data/generated/dev.jsonl results/dev_qwen3.5_4b.jsonl
```

## Architecture

Three parts, training, inference and evaluation, connected only through
files with fixed formats. Solid boxes exist today; dashed boxes are planned.

```mermaid
flowchart LR
    G[Annotation guidelines] --> GEN[Dataset generator]
    GEN --> D[(Dataset<br/>train / dev / test)]
    D -- train --> T[Fine-tuning<br/>Sprint 2]
    T -.-> AG
    U[User query] --> AG[Task agent]
    AG --> CAL[Simulated calendar]
    D -- dev / test --> EV[Evaluation + scoring]
    AG --> EV
    EV --> R[(Results store)]
    R --> ER[Error report]
    R --> CP[Evaluation copilot<br/>Sprint 3]
    G --> CP
    ER --> ENG[ML engineer]
    CP --> ENG
    ENG -. changes data or rules .-> G

    classDef planned stroke-dasharray: 5 5
    class T,CP planned

    click G "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/docs/annotation_guidelines.md"
    click GEN "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/scripts/generate_dataset.py"
    click AG "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/llm_agent.py"
    click CAL "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/calendar_tools.py"
    click EV "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/evaluate.py"
    click ER "https://github.com/samliozge/multilingual-llm-eval-copilot/blob/main/evalcopilot/error_report.py"
```

**Click a component** to open its code:

| Component | What it does | Code |
|---|---|---|
| Annotation guidelines | Define the correct answer, rule by rule (R1–R14) | [annotation_guidelines.md](docs/annotation_guidelines.md) |
| Data contracts | The shared formats every part reads and writes | [contracts.py](evalcopilot/contracts.py) |
| Dataset generator | Turns rules and templates into labeled, split examples | [generate_dataset.py](scripts/generate_dataset.py) |
| Dataset loader | Validates every line; reports the bad line number | [dataset.py](evalcopilot/dataset.py) |
| Group split | Keeps translations of one request in one split | [split.py](evalcopilot/split.py) |
| Keyword baseline | Simple rules: the bar the LLM must beat | [baselines.py](evalcopilot/baselines.py) |
| Task agent | Query → tool call, on a local model via Ollama | [llm_agent.py](evalcopilot/llm_agent.py) |
| Simulated calendar | Executes tool calls; refuses invalid ones | [calendar_tools.py](evalcopilot/calendar_tools.py) |
| Scoring | Grades one output and tags its errors | [scoring.py](evalcopilot/scoring.py) |
| Evaluation | Runs a model, times it, reports by language | [evaluate.py](evalcopilot/evaluate.py), [run_llm.py](evalcopilot/run_llm.py) |
| Error report | Counts errors by guideline rule × language | [error_report.py](evalcopilot/error_report.py) |
| Argument metric | Scores time, date, title and text separately | [argument_metrics.py](evalcopilot/argument_metrics.py) |
| Fine-tuning | Planned, Sprint 2 | — |
| Evaluation copilot | Planned, Sprint 3 | — |

Responsibilities, data flows, contracts and the trade-off behind each choice:
[docs/architecture.md](docs/architecture.md).

## Project structure

```
evalcopilot/   the package: contracts, data, agent, scoring, evaluation
scripts/       dataset generator
data/          hand-written dev set and generated train/dev/test splits
docs/          annotation guidelines
results/       saved predictions, one file per dataset and model
tests/         unit tests
learning/      small study examples (reinforcement learning basics)
```

## Design decisions

- **Labels follow written rules.** Every rule has an id (R5, R6, …), every
  example records the rules it tests, and a decision log records changes.
- **Split by group, not by row.** Translations of one request share a
  `group_id` and always land in the same split.
- **A baseline before the model.** Keyword rules set the bar the LLM must
  beat.
- **Reproducible runs.** Fixed seeds, `temperature: 0`, and every prediction
  saved with its raw output.
- **Latency matters.** The model's reasoning mode is off: a reasoning model
  took 12–33 s per request, far too slow for a voice assistant.

## Roadmap

- [x] Sprint 0 — architecture and setup
- [x] Sprint 1 — dataset, baseline agent and [baseline report](docs/baseline_report.md)
- [ ] Sprint 2 — LoRA fine-tuning on Apple silicon (MLX), baseline vs fine-tuned
- [ ] Sprint 3 — RAG evaluation copilot with cited explanations
- [ ] Sprint 4 — API, demo and documentation

## Data

All data is synthetic, generated from templates in this repository, and the
Turkish sentences were reviewed by a native speaker. No proprietary data is
used.
