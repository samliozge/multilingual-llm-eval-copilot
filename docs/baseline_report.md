# Baseline report (Sprint 1)

How well do keyword rules and a prompted local LLM handle calendar and
reminder requests in English, Turkish and mixed Turkish-English, before any
fine-tuning? This report sets the numbers Sprint 2 has to beat.

> Measured on dataset v1 (`git checkout sprint-1`). Dataset v2 fixes a leak found
> afterwards: the same reminder task could appear in train and dev. It did not
> affect these numbers, because no model was trained yet.

## Summary

- **Tool choice is a tie on train.** Keyword rules and `qwen3.5:4b` both pick
  the right tool in 51 of 63 requests.
- **The LLM's value is in the arguments.** It gets the tool and every
  argument right in 42 of 63 requests. The rules extract no arguments, so
  they get 0.
- **Two problems explain 15 of the LLM's 21 failures:** it asks "AM or PM?"
  when rule R5 says to assume the afternoon (8), and it writes the wrong
  reminder text in Turkish and mixed requests (7).

## Setup

| | |
|---|---|
| Models | Keyword rules; `qwen3.5:4b` through Ollama, prompted, `temperature: 0`, reasoning off |
| Data | Synthetic, guidelines v0.3. Train: 63 examples, dev: 15, each split evenly over the three languages |
| Test set | 21 examples, **locked**. Not used here |
| Hardware | One Apple silicon Mac |

Nothing was trained yet, so train is used here only as a larger sample.

## Results

**Tool accuracy** (is the right tool chosen?)

| System | Set | en | tr | mixed | all |
|---|---|---|---|---|---|
| Keyword rules | train | 17/21 | 17/21 | 17/21 | 51/63 (0.81) |
| qwen3.5:4b | train | 16/21 | 17/21 | 18/21 | 51/63 (0.81) |
| Keyword rules | dev | 4/5 | 4/5 | 4/5 | 12/15 (0.80) |
| qwen3.5:4b | dev | 5/5 | 5/5 | 4/5 | 14/15 (0.93) |

**Fully correct** (right tool and every argument right, ignoring letter case)

| System | Set | en | tr | mixed | all |
|---|---|---|---|---|---|
| Keyword rules | train | 0/21 | 0/21 | 0/21 | 0/63 |
| qwen3.5:4b | train | 16/21 | 13/21 | 13/21 | 42/63 (0.67) |
| qwen3.5:4b | dev | 5/5 | 4/5 | 3/5 | 12/15 (0.80) |

Other LLM metrics on train: valid JSON 62/63, median latency 857 ms.

**Arguments** (LLM, train, only the 51 requests with the right tool)

| Argument | Exact | Ignoring case |
|---|---|---|
| `time` | 33/33 | 33/33 |
| `date` | 41/42 | 41/42 |
| `title` | 2/22 | 21/22 |
| `missing` | 9/9 | 9/9 |
| `text`, English | 3/3 | 3/3 |
| `text`, Turkish + mixed | 0/8 | 1/8 |

`title` is a formatting problem: the model writes "Meeting" where the
guidelines ask for "meeting". `text` is a content problem.

## Where the LLM fails (train, 21 requests)

| Failure | Count | Example |
|---|---|---|
| Asks about a bare hour from 1 to 6 (R5) | 8 | "saat üçte" → asks AM or PM |
| Wrong reminder text (R4) | 7 | "süt almayı hatırlat" → "Milk to buy tomorrow morning" |
| Does not ask when the time is missing (R8, R14) | 3 | "Yarın toplantı ekle" → invents `00:00` |
| JSON wrapped in a code block | 1 | an English reminder |
| Other argument errors | 2 | `tonight` instead of `today`; "bir call" instead of "call" |

- **R5 is not a language problem.** The errors are spread over English (3),
  Turkish (3) and mixed (2). The prompt states the rule and the model still
  does not follow it reliably.
- **Reminder text is a language problem.** All 7 errors are in Turkish and
  mixed requests. In 4 the text was translated into English. In 3 it stayed
  Turkish but not in the short form the guidelines ask for.

## Limits

- **Small samples.** On dev, one request is about 7 points. The Turkish and
  mixed reminder result comes from 8 requests built from 3 phrases: a strong
  hint, not proof.
- **Synthetic, template-based data.** Real users write less regularly.
- **Strict text matching.** "Kirayı ödemek" counts as wrong although a user
  would understand it.

## What Sprint 2 should do

1. Add more reminder phrases and bare-hour examples, and enlarge dev, before
   training. New data must stay in separate groups from dev and test.
2. Fine-tune with LoRA on train and choose the checkpoint on dev.
3. Compare baseline and fine-tuned model **on dev, then once on test**. Train
   scores stop being a fair comparison once the model has learned from train.
4. Success means fewer R5 and reminder-text errors, with no language or rule
   getting worse and latency still under 1 second.

## Reproduce

```bash
python -m evalcopilot.evaluate data/generated/train.jsonl
python -m evalcopilot.run_llm data/generated/train.jsonl qwen3.5:4b
python -m evalcopilot.error_report data/generated/train.jsonl results/train_qwen3.5_4b.jsonl
python -m evalcopilot.argument_metrics data/generated/train.jsonl results/train_qwen3.5_4b.jsonl
```
