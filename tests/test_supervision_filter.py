from types import SimpleNamespace

import pytest

from rollout_environment.supervision import keep_trainable_group


def valid():
    return SimpleNamespace(remove_sample=False, status=SimpleNamespace(value="completed"),
                           response_length=1, tokens=[100, 7], reward=0.0)


def test_mixed_zero_reward_and_nested_segments_are_retained():
    assert keep_trainable_group(None, [valid(), [valid(), valid()]])


@pytest.mark.parametrize("failure", ["removed", "aborted", "empty_response", "no_prompt", "empty_episode"])
def test_invalid_episode_rejects_whole_group(failure):
    bad = valid()
    if failure == "removed":
        bad.remove_sample = True
    elif failure == "aborted":
        bad.status.value = "aborted"
    elif failure == "empty_response":
        bad.response_length = 0
    elif failure == "no_prompt":
        bad.tokens = [7]
    bad_episode = [] if failure == "empty_episode" else [valid(), bad]
    assert not keep_trainable_group(None, [valid(), bad_episode])
