"""CPU comparison using the real Slime evaluation loop and batch conversion."""

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import slime.observability.rollout_metrics as metrics
import slime.rollout.sglang_rollout as outer
from bfcl_fixtures import row, scripted_agent
from slime.data.batch_builder import BatchBuilder
from slime.rollout.filter_hub.base_types import call_dynamic_filter
from slime.utils.types import Sample

import rollout_environment.slime as adapter
from rollout_environment.config import RuntimeConfig
from rollout_environment.errors import EnvironmentError
from rollout_environment.supervision import keep_trainable_group
from rollout_environment.tokens import Generation


def test_real_eval_denominator_and_invalid_grpo_attempt(monkeypatch, tmp_path):
    config = RuntimeConfig(
        python="/mnt/nfs_shared/miniconda3/envs/data/bin/python",
        artifact_root=str(tmp_path),
    )
    d = {
        "bfcl_v4": {"runtime": config.as_dict()},
        "tau_bench": {"runtime": config.as_dict()},
        "bfcl_v4_agentic": {"runtime": config.as_dict()},
    }
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(d))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    args = NS(
        group_rm=False,
        custom_rm_path=None,
        partial_rollout=False,
        multimodal_keys=None,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        hf_checkpoint="dummy",
        rollout_stop=None,
        rollout_stop_token_ids=None,
        rollout_skip_special_tokens=True,
        custom_generate_function_path="rollout_environment.slime.generate",
        rollout_sample_hook_path=[],
        rollout_top_p=1.0,
        eval_reward_key=None,
        reward_key=None,
        custom_eval_rollout_log_function_path=None,
        log_passrate=False,
        use_opd=False,
        rewards_normalization=True,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        custom_reward_post_process_path="rollout_environment.slime_rewards.post_process_rewards",
        custom_convert_samples_to_train_data_path=None,
        rollout_data_transport="object-store",
    )
    cfg = NS(
        multimodal_keys=None,
        apply_chat_template=None,
        apply_chat_template_kwargs=None,
        cache_key=("probe",),
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_response_len=32,
        stop=None,
        stop_token_ids=None,
        skip_special_tokens=None,
        no_stop_trim=True,
        repetition_penalty=None,
        min_new_tokens=None,
        n_samples_per_eval_prompt=1,
        inject_metadata=lambda md: md,
        custom_rm_path=None,
        name="bfcl",
    )

    def sample(index, kind="bfcl_v4"):
        return Sample(
            index=index,
            group_index=0,
            metadata={
                "rollout_task": {
                    "adapter": kind,
                    "row": row("multi_turn_base") | {"training_ready": True},
                }
            },
        )

    def model_factory(a, d, params):
        mode = params["sampling_seed"]
        script = scripted_agent("multi_turn_base")

        async def generate(q):
            if mode == 2:
                raise EnvironmentError("model_timeout")
            answer = script(q) if mode == 0 else "Done."
            return Generation(
                response=answer,
                raw_text=answer,
                prompt_token_ids=[1],
                output_token_ids=[3],
                output_log_probs=[-0.2],
            )

        return generate

    async def main():
        state = NS(
            aborted=False,
            dp_rank_context=lambda: nullcontext(0),
            semaphore=asyncio.Semaphore(4),
            generation_pacer=NS(wait=lambda: asyncio.sleep(0)),
            active_server_generations=0,
        )
        cfg.n_samples_per_eval_prompt = 2
        args.sglang_enable_deterministic_inference = True
        args.rollout_seed = 0
        monkeypatch.setitem(
            outer.EVAL_PROMPT_DATASET,
            cfg.cache_key + ("dummy", False, None, None),
            NS(samples=[sample(0)]),
        )
        monkeypatch.setattr(adapter, "build_generation_backend", model_factory)
        monkeypatch.setattr(outer, "GenerateState", lambda a: state)
        data = await outer.eval_rollout_single_dataset(args, 0, cfg)
        samples = sorted(data["bfcl"]["samples"], key=lambda s: s.index)
        assert [s.reward for s in samples] == [1, 0]
        assert [s.metadata["episode_segments"] for s in samples] == [8, 4]
        stable_id = json.loads(row("multi_turn_base")["audit"])["sample_id"]
        assert len({s.rollout_id for s in samples}) == 2
        for s in samples:
            record = json.loads(Path(s.metadata["rollout_record"]).read_text())
            assert record["sample_id"] == stable_id
            assert len(record["segments"]) == s.metadata["episode_output_tokens"]
        monkeypatch.setattr(metrics, "compute_rollout_step", lambda *a: 0)
        monkeypatch.setattr(metrics.logging_utils, "log", lambda *a, **kw: None)
        monkeypatch.setattr(metrics, "compute_metrics_from_samples", lambda *a: {})
        assert metrics.log_eval_rollout_data(0, args, data)["eval/bfcl"] == 0.5
        with pytest.raises(EnvironmentError, match="model_timeout"):
            await adapter.generate(args, sample(2), {"sampling_seed": 2})
        args.dynamic_sampling_filter_path = (
            "rollout_environment.supervision.keep_trainable_group"
        )
        bad = await adapter.generate(args, sample(2), {"sampling_seed": 2})
        assert bad.status == Sample.Status.ABORTED and bad.remove_sample
        assert not call_dynamic_filter(
            keep_trainable_group, args, [[samples[0]], bad]
        ).keep
        assert call_dynamic_filter(keep_trainable_group, args, samples).keep
        assert BatchBuilder(args).convert(samples[:1])["rewards"] == [0]
        with pytest.raises(ValueError, match="invalid_rollout_before_normalization"):
            BatchBuilder(args).convert([samples[0], bad])
        with pytest.raises(EnvironmentError, match="model_timeout"):
            await adapter.generate(
                args, sample(2), {"sampling_seed": 2}, evaluation=True
            )
        args.partial_rollout = True
        for kind in ("bfcl_v4", "tau_bench", "bfcl_v4_agentic"):
            with pytest.raises(ValueError, match="partial_rollout_not_supported"):
                await adapter.generate(args, sample(3, kind), {})

    asyncio.run(main())


def test_legacy_bfcl_route_requires_explicit_mode_and_consistent_adapter():
    r = row("multi_turn_base") | {
        "rollout_mode": "interactive",
        "tool_schema_format": "bfcl_v4",
        "training_ready": False,
    }
    r.pop("rollout_adapter", None)
    assert adapter.interactive_metadata(r) == {
        "rollout_task": {"adapter": "bfcl_v4", "row": r}
    }
    assert not r["training_ready"] and "rollout_adapter" not in r
    with pytest.raises(ValueError, match="interactive_row_required"):
        adapter.interactive_metadata(r | {"rollout_mode": "single"})
    with pytest.raises(ValueError, match="unsupported_task_adapter"):
        adapter.interactive_metadata(r | {"tool_schema_format": "unknown"})
    with pytest.raises(ValueError, match="task_adapter_route_mismatch"):
        adapter.resolve_adapter(
            {"row": r | {"rollout_adapter": "tau_bench"}, "adapter": "bfcl_v4"}
        )


def test_deployment_failure_is_fatal_even_with_group_filter(tmp_path, monkeypatch):
    cfg = RuntimeConfig(
        python=str(tmp_path / "missing_python"), artifact_root=str(tmp_path / "runs")
    )
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps({"bfcl_v4": {"runtime": cfg.as_dict()}}))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    monkeypatch.setattr(adapter, "build_generation_backend", lambda *a: None)
    args = NS(
        dynamic_sampling_filter_path="rollout_environment.supervision.keep_trainable_group"
    )
    r = row("multi_turn_base") | {"training_ready": True}
    s = Sample(index=1, metadata={"rollout_task": {"adapter": "bfcl_v4", "row": r}})
    with pytest.raises(EnvironmentError, match="backend_unavailable"):
        asyncio.run(adapter.generate(args, s, {}))
    assert (
        json.loads(Path(s.metadata["rollout_record"]).read_text())["status"] == "error"
    )
