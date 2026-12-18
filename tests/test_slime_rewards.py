import math
from types import SimpleNamespace

import pytest
from slime.utils.types import Sample
from rollout_environment.slime_rewards import post_process_rewards


def args(**kwargs):
    return SimpleNamespace(**dict(dict(rewards_normalization=True, advantage_estimator="grpo",
        grpo_std_normalization=True, reward_key=None), **kwargs))


def test_prompt_groups_and_episode_lengths_do_not_bias_rewards():
    ordinary = [Sample(index=0, group_index=10, reward=10), Sample(index=1, group_index=10, reward=20)]
    episodes = [Sample(index=2, group_index=11, rollout_id=2, reward=0)] * 3 + [
        Sample(index=3, group_index=11, rollout_id=3, reward=1)] * 2
    raw, normalized = post_process_rewards(args(), ordinary + episodes)
    assert raw == [10, 20, 0, 0, 0, 1, 1]
    assert normalized[:2] == pytest.approx([-5 / (math.sqrt(50) + 1e-6), 5 / (math.sqrt(50) + 1e-6)])
    scale = math.sqrt(0.5) + 1e-6
    assert normalized[2:] == pytest.approx([-0.5 / scale] * 3 + [0.5 / scale] * 2)
    _, centered = post_process_rewards(args(grpo_std_normalization=False), ordinary + episodes)
    assert centered == [-5, 5, -0.5, -0.5, -0.5, 0.5, 0.5]


@pytest.mark.parametrize("options", [{"rewards_normalization": False}, {"advantage_estimator": "ppo"}])
def test_non_group_normalization_is_unchanged(options):
    assert post_process_rewards(args(**options), [Sample(reward=4)]) == ([4], [4])


def test_single_rollout_and_inconsistent_rewards():
    s = Sample(index=1, group_index=2, rollout_id=1, reward=1)
    assert post_process_rewards(args(), [s, s]) == ([1, 1], [0, 0])
    with pytest.raises(ValueError, match="different_final_rewards"):
        post_process_rewards(args(), [s, Sample(index=1, group_index=2, rollout_id=1, reward=0)])
    with pytest.raises(ValueError, match="requires_group_index"):
        post_process_rewards(args(), [Sample(reward=1)])
