import math

import pytest

from rl_basics import (
    ACTIONS,
    STATES,
    SoftmaxPolicy,
    ToolSelectionEnv,
    accuracy_by_language,
    train_rl,
)

TR_EVENT = STATES[1]  # "Yarın saat 15.00 için toplantı oluştur"


def test_reward_is_one_only_for_correct_tool():
    env = ToolSelectionEnv([TR_EVENT])
    env.reset()
    assert env.step("create_event") == 1.0
    assert env.step("list_events") == 0.0


def test_step_before_reset_fails():
    with pytest.raises(RuntimeError):
        ToolSelectionEnv(STATES).step("create_event")


def test_untrained_policy_is_uniform():
    p = SoftmaxPolicy(ACTIONS).probs(TR_EVENT)
    assert math.isclose(sum(p), 1.0)
    assert all(math.isclose(x, 1 / len(ACTIONS)) for x in p)


def test_positive_advantage_increases_action_probability():
    policy = SoftmaxPolicy(ACTIONS)
    before = policy.probs(TR_EVENT)[0]
    policy.rl_update(TR_EVENT, action_idx=0, advantage=1.0, lr=0.5)
    assert policy.probs(TR_EVENT)[0] > before


def test_negative_advantage_decreases_action_probability():
    policy = SoftmaxPolicy(ACTIONS)
    before = policy.probs(TR_EVENT)[2]
    policy.rl_update(TR_EVENT, action_idx=2, advantage=-1.0, lr=0.5)
    assert policy.probs(TR_EVENT)[2] < before


def test_supervised_and_rl_match_when_correct_action_gets_advantage_one():
    sup, rl = SoftmaxPolicy(ACTIONS), SoftmaxPolicy(ACTIONS)
    sup.supervised_update(TR_EVENT, correct_idx=0, lr=0.5)
    rl.rl_update(TR_EVENT, action_idx=0, advantage=1.0, lr=0.5)
    assert sup.probs(TR_EVENT) == pytest.approx(rl.probs(TR_EVENT))


def test_rl_training_learns_every_language():
    env = ToolSelectionEnv(STATES, seed=0)
    policy = SoftmaxPolicy(ACTIONS, seed=0)
    rewards = train_rl(env, policy, episodes=3000, lr=0.5)
    assert sum(rewards[-300:]) / 300 > sum(rewards[:300]) / 300
    assert accuracy_by_language(policy, STATES) == {"en": 1.0, "tr": 1.0, "mixed": 1.0}
