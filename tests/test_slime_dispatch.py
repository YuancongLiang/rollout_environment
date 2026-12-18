"""CPU checks of routing and Slime's real generation/reward/hook lifecycle."""
import asyncio
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from slime.utils.types import Sample
import rollout_environment.slime as integration


@pytest.mark.parametrize("metadata,interactive", [
    ({}, False),
    (None, False),
    ({"rollout_mode": "single"}, False),
    ({"rollout_mode": None}, False),
    ({"rollout_mode": "unknown"}, False),
    ({"rollout_mode": "Interactive"}, False),
    ({"rollout_mode": "interactive"}, True),
    ({"rollout_task": {"adapter": "tau_bench"}}, False),
    ({"rollout_task": {"row": {"rollout_mode": "interactive"}}}, True),
    ({"rollout_mode": "interactive", "rollout_task": {"row": {"rollout_mode": "single"}}}, False),
    ({"rollout_mode": "interactive", "rollout_task": {"row": {"rollout_mode": None}}}, False),
    ({"rollout_mode": "single", "rollout_task": {"row": {"rollout_mode": "interactive"}}}, True),
])
def test_dispatch_exact_mode_and_preserves_arguments(monkeypatch, metadata, interactive):
    import slime.rollout.sglang_rollout as default
    monkeypatch.delenv("ROLLOUT_ENV_CONFIG", raising=False)
    args = SimpleNamespace(partial_rollout=True, use_rollout_routing_replay=True)
    sample = Sample(metadata=metadata)
    params = {"max_new_tokens": 10}
    before = copy.deepcopy(sample)
    calls = []
    result = object()

    async def ordinary(a, s, p):
        assert a is args and s is sample and p is params
        calls.append("default")
        return result

    async def episode(a, s, p, evaluation=False):
        assert a is args and s is sample and p is params and evaluation
        calls.append("interactive")
        return result

    monkeypatch.setattr(default, "generate", ordinary)
    monkeypatch.setattr(integration, "_generate_interactive", episode)
    assert asyncio.run(integration.generate(args, sample, params, evaluation=True)) is result
    assert calls == ["interactive" if interactive else "default"]
    assert sample == before


def test_default_exception_is_not_reclassified(monkeypatch):
    import slime.rollout.sglang_rollout as default
    error = ValueError("default generation failed")

    async def fail(*args):
        raise error

    monkeypatch.setattr(default, "generate", fail)
    sample = Sample(metadata={"rollout_task": {"adapter": "tau_bench"}})
    with pytest.raises(ValueError) as caught:
        asyncio.run(integration.generate(SimpleNamespace(), sample, {}))
    assert caught.value is error
    assert not sample.remove_sample and sample.reward is None


def test_agentic_preparation_skips_other_samples_without_deployment(monkeypatch):
    from rollout_environment.agentic_slime import prepare_agentic_samples
    monkeypatch.delenv("ROLLOUT_ENV_CONFIG", raising=False)
    samples = [Sample(metadata=None), Sample(metadata={}),
               Sample(metadata={"rollout_mode": "single", "rollout_task": {"adapter": "bfcl_v4_agentic"}}),
               Sample(metadata={"rollout_mode": "interactive", "rollout_task": {"adapter": "tau_bench"}})]
    before = copy.deepcopy(samples)
    assert asyncio.run(prepare_agentic_samples(SimpleNamespace(), samples, {})) == {}
    assert samples == before


@pytest.mark.parametrize("interactive_first", [False, True])
def test_mixed_real_slime_generation_rewards_hooks_and_collection(monkeypatch, interactive_first):
    import slime.rollout.sglang_rollout as default
    import slime.rollout.sample_hooks as hooks
    from slime.observability.rollout_data_utils import flatten_rollout_samples, validate_rollout_id_annotated

    args = SimpleNamespace(ci_test=True, partial_rollout=False, group_rm=False,
        use_rollout_routing_replay=False, sglang_router_ip="127.0.0.1", sglang_router_port=1,
        custom_generate_function_path="rollout_environment.slime.generate",
        rollout_sample_hook_path=["fixture_hook"])
    state = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **k: [10, 11]),
        processor=None, generation_pacer=SimpleNamespace(wait=lambda: asyncio.sleep(0)), active_server_generations=0, semaphore=asyncio.Semaphore(4), aborted=False,
        dp_rank_context=lambda: nullcontext(0))
    monkeypatch.setattr(default, "GenerateState", lambda args: state)
    monkeypatch.delenv("ROLLOUT_ENV_CONFIG", raising=False)
    calls = {"post": [], "rm": [], "hook": [], "interactive": []}

    async def post(url, payload, headers=None, **kwargs):
        calls["post"].append(payload)
        return {"text": "ordinary answer", "meta_info": {
            "output_token_logprobs": [[-0.1, 20, None], [-0.2, 21, None]],
            "finish_reason": {"type": "stop"}}}

    async def episode(a, s, p, evaluation=False):
        calls["interactive"].append(s.index)
        children = []
        for i in range(2):
            child = copy.deepcopy(s)
            child.rollout_id = s.index
            child.tokens = [100, i, 30]
            child.response_length = 1
            child.response = "episode step"
            child.loss_mask = [1]
            child.rollout_log_probs = [-0.3]
            child.reward = 1.0
            child.status = Sample.Status.COMPLETED
            children.append(child)
        return children

    async def reward(a, s):
        calls["rm"].append(s.index)
        return 0.5

    async def batch_reward(a, samples):
        # Episode scores must not be sent to the ordinary RM a second time.
        assert samples == []
        return []

    def hook(a, s, evaluation=False):
        calls["hook"].append(s.index)
        s.metadata["hook_count"] = s.metadata.get("hook_count", 0) + 1

    monkeypatch.setattr(default, "post", post)
    monkeypatch.setattr(default, "async_rm", reward)
    monkeypatch.setattr(default, "batched_async_rm", batch_reward)
    monkeypatch.setattr(hooks, "load_function", lambda path: hook)
    monkeypatch.setattr(integration, "_generate_interactive", episode)
    ordinary = Sample(index=10, group_index=0, prompt="question", metadata={"rollout_mode": "single"})
    interactive = Sample(index=11, group_index=1, metadata={"rollout_mode": "interactive"})
    inputs = [interactive, ordinary] if interactive_first else [ordinary, interactive]

    async def run():
        # Different prompt groups may produce Sample or list[Sample].
        return await asyncio.gather(*(default.generate_and_rm_group(args, [s], {"max_new_tokens": 8}) for s in inputs))

    nested = asyncio.run(run())
    validate_rollout_id_annotated(nested)
    flat = flatten_rollout_samples(nested)
    assert [s.index for s in flat] == ([11, 11, 10] if interactive_first else [10, 11, 11])
    assert len(calls["post"]) == 1 and calls["post"][0]["input_ids"][:2] == [10, 11]
    assert calls["rm"] == [10] and calls["interactive"] == [11]
    assert sorted(calls["hook"]) == [10, 11, 11]
    assert all(s.metadata["hook_count"] == 1 for s in flat)
    assert ordinary.tokens == [10, 11, 20, 21] and ordinary.reward == 0.5
    assert ordinary.rollout_log_probs == [-0.1, -0.2] and ordinary.loss_mask == [1, 1]
    assert all(s.reward == 1.0 and s.rollout_id == 11 for s in flat if s is not ordinary)

    # Exercise the actual Ray actor methods without starting Ray or any servers.
    from slime.ray.rollout import RolloutManager
    from slime.rollout.base_types import RolloutFnTrainOutput
    from rollout_environment.slime_rewards import post_process_rewards
    cls = RolloutManager.__ray_metadata__.modified_class
    manager = cls.__new__(cls)
    args.load_debug_rollout_data = None
    args.rewards_normalization = True
    args.advantage_estimator = "grpo"
    args.grpo_std_normalization = True
    args.reward_key = None
    args.use_opd = False
    manager.args = args
    manager.data_source = None
    manager.generate_rollout = lambda *a, **k: RolloutFnTrainOutput(samples=nested, metrics={"fixture": 1})
    from slime.data.batch_builder import BatchBuilder
    args.rollout_data_transport = "object-store"
    args.custom_convert_samples_to_train_data_path = None
    args.custom_reward_post_process_path = getattr(args, "custom_reward_post_process_path", None)
    manager.batch_builder = BatchBuilder(args)
    manager.batch_builder.custom_reward_post_process_func = post_process_rewards
    collected, metrics = manager._get_rollout_data(0)
    assert [id(s) for s in collected] == [id(s) for s in flat] and metrics == {"fixture": 1}
    train = manager.batch_builder.convert(collected)
    assert len(set(train["rollout_ids"])) == 2
    assert train["rewards"] == [0.0] * 3  # one rollout in each fixture prompt group
    assert train["raw_reward"] == [s.reward for s in flat]
    assert train["rollout_mask_sums"] == [2, 2, 2]
    assert train["loss_masks"] == [s.loss_mask for s in flat]
    assert train["rollout_log_probs"] == [s.rollout_log_probs for s in flat]
