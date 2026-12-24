"""Sprint 0.0.1 - RL fundamentals on a toy tool-selection task.

The agent sees a user query (state), picks a tool (action), and the
environment returns a reward. Each episode is a single step, so this is a
contextual bandit: the simplest RL setting, and the same shape as one LLM
response scored by a reward function.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

ACTIONS = ["create_event", "create_reminder", "list_events", "ask_clarification"]


@dataclass(frozen=True)
class State:
    query: str
    language: str  # "en", "tr" or "mixed"
    correct_tool: str  # used only by the environment, never by the policy


STATES = [
    State("Schedule a meeting tomorrow at 3 PM", "en", "create_event"),
    State("Yarın saat 15.00 için toplantı oluştur", "tr", "create_event"),
    State("Remind me to call mom tonight", "en", "create_reminder"),
    State("Bu akşam annemi aramayı hatırlat", "tr", "create_reminder"),
    State("What do I have on Friday?", "en", "list_events"),
    State("Cuma günü ne var?", "tr", "list_events"),
    State("Yarın saat üçe meeting ekle", "mixed", "ask_clarification"),
]


class ToolSelectionEnv:
    """Environment: serves a state, then scores the chosen action."""

    def __init__(self, states: list[State], seed: int = 0) -> None:
        self.states = states
        self.rng = random.Random(seed)
        self.current: State | None = None

    def reset(self) -> State:
        self.current = self.rng.choice(self.states)
        return self.current

    def step(self, action: str) -> float:
        if self.current is None:
            raise RuntimeError("Call reset() before step().")
        return 1.0 if action == self.current.correct_tool else 0.0


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    total = sum(exps)
    return [e / total for e in exps]


class SoftmaxPolicy:
    """Tabular policy pi(a|s): one preference score per (query, tool)."""

    def __init__(self, actions: list[str], seed: int = 0) -> None:
        self.actions = actions
        self.prefs: dict[str, list[float]] = {}
        self.rng = random.Random(seed)

    def _h(self, state: State) -> list[float]:
        return self.prefs.setdefault(state.query, [0.0] * len(self.actions))

    def probs(self, state: State) -> list[float]:
        return softmax(self._h(state))

    def sample(self, state: State) -> int:
        """Stochastic action: used during training (exploration)."""
        return self.rng.choices(range(len(self.actions)), weights=self.probs(state))[0]

    def greedy(self, state: State) -> int:
        """Most likely action: used during evaluation."""
        p = self.probs(state)
        return max(range(len(p)), key=p.__getitem__)

    def rl_update(self, state: State, action_idx: int, advantage: float, lr: float) -> None:
        """Policy gradient (REINFORCE): h += lr * advantage * grad log pi(a|s)."""
        p = self.probs(state)
        h = self._h(state)
        for b in range(len(h)):
            grad_log_pi = (1.0 if b == action_idx else 0.0) - p[b]
            h[b] += lr * advantage * grad_log_pi

    def supervised_update(self, state: State, correct_idx: int, lr: float) -> None:
        """Cross-entropy step: always pushes toward the labeled answer."""
        p = self.probs(state)
        h = self._h(state)
        for b in range(len(h)):
            h[b] += lr * ((1.0 if b == correct_idx else 0.0) - p[b])


def train_rl(
    env: ToolSelectionEnv, policy: SoftmaxPolicy, episodes: int = 3000, lr: float = 0.5
) -> list[float]:
    """Train with reward only. A running-average baseline reduces variance."""
    rewards: list[float] = []
    baseline = 0.0
    for t in range(1, episodes + 1):
        state = env.reset()
        a = policy.sample(state)
        r = env.step(policy.actions[a])
        policy.rl_update(state, a, advantage=r - baseline, lr=lr)
        baseline += (r - baseline) / t
        rewards.append(r)
    return rewards


def accuracy_by_language(policy: SoftmaxPolicy, states: list[State]) -> dict[str, float]:
    totals: dict[str, list[int]] = {}
    for s in states:
        hit = policy.actions[policy.greedy(s)] == s.correct_tool
        totals.setdefault(s.language, []).append(int(hit))
    return {lang: sum(v) / len(v) for lang, v in totals.items()}


if __name__ == "__main__":
    env = ToolSelectionEnv(STATES, seed=0)
    policy = SoftmaxPolicy(ACTIONS, seed=0)
    print("Before training:", accuracy_by_language(policy, STATES))
    rewards = train_rl(env, policy)
    first, last = rewards[:300], rewards[-300:]
    print(f"Mean reward, first 300 episodes: {sum(first) / len(first):.2f}")
    print(f"Mean reward, last 300 episodes:  {sum(last) / len(last):.2f}")
    print("After training: ", accuracy_by_language(policy, STATES))
