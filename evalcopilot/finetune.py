"""Fine-tune the task agent with LoRA on Apple silicon and compare it.

One command does everything:

    1. score the original model on dev (long prompt with all the rules)
    2. train a small LoRA adapter on train
    3. keep the adapter with the lowest loss on dev
    4. score the fine-tuned model on dev and print both side by side

The test set is never read here.

Usage:
    python -m evalcopilot.finetune
"""

import json
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import generate, load
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.datasets import CacheDataset
from mlx_lm.tuner.trainer import TrainingArgs, train
from mlx_lm.tuner.utils import linear_to_lora_layers

from evalcopilot.argument_metrics import score_arguments
from evalcopilot.contracts import Example, PredictionRecord
from evalcopilot.dataset import load_examples
from evalcopilot.evaluate import Model, run_model
from evalcopilot.llm_agent import SYSTEM_PROMPT, strip_thinking

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
TRAIN_PATH = "data/generated/train.jsonl"
DEV_PATH = "data/generated/dev.jsonl"
ADAPTER_DIR = Path("adapters")
RESULTS_DIR = Path("results")
SEED = 13

# The fine-tuned model learns the rules from the examples, so its prompt does
# not repeat them. A short prompt also makes training and answering faster.
SHORT_PROMPT = (
    "Turn the calendar request (English, Turkish or mixed) into one JSON tool call. "
    "Tools: create_event, create_reminder, list_events, ask_clarification."
)

NUM_LAYERS = 16  # train adapters on the last 16 layers
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
BATCH_SIZE = 2  # small, to stay well within a laptop's memory
ITERS = 300  # about 4 passes over the 141 train examples
EVAL_EVERY = 50
LEARNING_RATE = 2e-5


def encode_prompt(tokenizer, system: str, query: str) -> list[int]:
    """Turn one request into tokens. Training and answering both use this."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": query}]
    # Thinking is off, as in the Ollama agent.
    return list(
        tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=False, enable_thinking=False,
        )
    )


class ToolCallDataset:
    """Labeled examples as (tokens, prompt length) pairs for the trainer.

    The trainer uses the prompt length to skip the prompt: the model is only
    graded on the answer, not on repeating the question.
    """

    def __init__(self, examples: list[Example], tokenizer) -> None:
        self.items = []
        for ex in examples:
            prompt = encode_prompt(tokenizer, SHORT_PROMPT, ex.query)
            answer = json.dumps(ex.expected.model_dump(), ensure_ascii=False)
            tokens = tokenizer.encode(answer, add_special_tokens=False)
            # The end token teaches the model to stop after the JSON.
            self.items.append((prompt + tokens + [tokenizer.eos_token_id], len(prompt)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[list[int], int]:
        return self.items[i]

    def process(self, item: tuple[list[int], int]) -> tuple[list[int], int]:
        """Required by CacheDataset; the items are already tokenized."""
        return item


class KeepBest(TrainingCallback):
    """Save the adapter each time the dev loss reaches a new low."""

    def __init__(self, model, path: Path) -> None:
        self.model, self.path = model, path
        self.best_loss, self.best_iter = float("inf"), 0

    def on_val_loss_report(self, val_info: dict) -> None:
        if val_info["val_loss"] < self.best_loss:
            self.best_loss, self.best_iter = val_info["val_loss"], val_info["iteration"]
            weights = dict(tree_flatten(self.model.trainable_parameters()))
            mx.save_safetensors(str(self.path), weights)


def make_mlx_agent(model, tokenizer, system: str) -> Model:
    """Build a query -> raw text function, the same shape as the other agents."""

    def agent(query: str) -> str:
        """Answer one request. generate() always takes the likeliest token."""
        prompt = encode_prompt(tokenizer, system, query)
        return strip_thinking(generate(model, tokenizer, prompt, max_tokens=150))

    return agent


def fully_correct(example: Example, record: PredictionRecord) -> bool:
    """Right tool and every argument right, ignoring letter case."""
    return record.tool_correct and all(s.normalized for s in score_arguments(example, record))


def evaluate_and_save(examples: list[Example], agent: Model, name: str) -> list[PredictionRecord]:
    """Run the agent on dev and save its predictions to results/."""
    records = run_model(examples, agent, model_id=name)
    RESULTS_DIR.mkdir(exist_ok=True)
    text = "\n".join(r.model_dump_json() for r in records) + "\n"
    (RESULTS_DIR / f"dev_{name}.jsonl").write_text(text, encoding="utf-8")
    return records


def print_comparison(
    examples: list[Example], before: list[PredictionRecord], after: list[PredictionRecord]
) -> None:
    """Print fully correct answers per language, before and after training."""
    print(f"\nFully correct on dev\n{'language':<10}{'before':>10}{'after':>10}")
    for language in ("en", "tr", "mixed", "all"):
        rows = [i for i, ex in enumerate(examples) if language in (ex.language, "all")]
        counts = [sum(fully_correct(examples[i], r[i]) for i in rows) for r in (before, after)]
        print(f"{language:<10}" + "".join(f"{f'{c}/{len(rows)}':>10}" for c in counts))


def main() -> None:
    """Score, train, score again, compare."""
    mx.random.seed(SEED)
    train_examples, dev_examples = load_examples(TRAIN_PATH), load_examples(DEV_PATH)
    model, tokenizer = load(MODEL)

    print("1/3 Scoring the original model on dev")
    before = evaluate_and_save(
        dev_examples, make_mlx_agent(model, tokenizer, SYSTEM_PROMPT), "qwen3.5_4b_mlx"
    )

    print("2/3 Training the LoRA adapter")
    model.freeze()  # only the new LoRA weights will change
    linear_to_lora_layers(model, NUM_LAYERS, LORA)
    ADAPTER_DIR.mkdir(exist_ok=True)
    config = {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA}
    (ADAPTER_DIR / "adapter_config.json").write_text(json.dumps(config, indent=2))
    best = KeepBest(model, ADAPTER_DIR / "adapters.safetensors")
    train(
        model=model,
        optimizer=optim.Adam(learning_rate=LEARNING_RATE),
        train_dataset=CacheDataset(ToolCallDataset(train_examples, tokenizer)),
        val_dataset=CacheDataset(ToolCallDataset(dev_examples, tokenizer)),
        args=TrainingArgs(
            batch_size=BATCH_SIZE, iters=ITERS, val_batches=-1,
            steps_per_eval=EVAL_EVERY, steps_per_save=ITERS,
            adapter_file=str(ADAPTER_DIR / "last.safetensors"),
            # Recomputes activations instead of storing them: slower, but
            # needs far less memory.
            grad_checkpoint=True,
        ),
        training_callback=best,
    )
    model.load_weights(str(best.path), strict=False)
    model.eval()
    print(f"Best adapter: step {best.best_iter}, dev loss {best.best_loss:.3f}")

    print("3/3 Scoring the fine-tuned model on dev")
    after = evaluate_and_save(
        dev_examples, make_mlx_agent(model, tokenizer, SHORT_PROMPT), "qwen3.5_4b_lora"
    )
    print_comparison(dev_examples, before, after)


if __name__ == "__main__":
    main()
