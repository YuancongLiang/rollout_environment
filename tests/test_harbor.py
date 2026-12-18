"""Harbor MCP simulation, actual Slime samples, and training admission checks (CPU)."""

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from slime.utils.types import Sample

from rollout_environment import harbor
from rollout_environment import slime as integration
from rollout_environment.supervision import keep_trainable_group


def config(tmp_path):
    return {
        "base_url": "http://127.0.0.1:1",
        "llm_url": "http://student:18000/v1",
        "model": "student",
        "datasets": ["fixture@1"],
        "harness": "opencode",
        "sandbox": "docker",
        "max_output_tokens": 8,
        "artifact_root": str(tmp_path),
        "timeout_seconds": 2,
        "cleanup_timeout_seconds": 1,
    }


def sample():
    return Sample(
        index=7,
        group_index=2,
        metadata={
            "rollout_task": {
                "adapter": "harbor",
                "row": {
                    "rollout_mode": "interactive",
                    "rollout_adapter": "harbor",
                    "training_ready": True,
                    "environment": {
                        "split": "fixture@1",
                        "task_index": 0,
                        "task_id": "task-0",
                    },
                    "ground_truth": "DO NOT SEND THIS",
                    "prompt": "DO NOT USE THIS AS INSTRUCTION",
                },
            }
        },
    )


def params():
    return {
        "temperature": 0.8,
        "top_p": 1.0,
        "top_k": -1,
        "max_new_tokens": 8,
        "stop": None,
        "stop_token_ids": None,
        "skip_special_tokens": True,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }


def turn(node="a", **overrides):
    return dict(
        turn=0,
        role="agent",
        node_id=node,
        discarded=False,
        trainable=True,
        prompt_token_ids=[1, 2],
        completion_token_ids=[3, 4],
        per_token_logps=[-0.2, -0.3],
        loss_mask=[0, 0, 1, 0],
        finish_reason="tool_calls",
        text="run command",
        sampling_params={"temperature": 0.8, "top_p": 1.0, "top_k": -1},
        **overrides,
    )


def result():
    first = turn()
    second = turn("b")
    second.update(
        prompt_token_ids=[1, 2, 3, 4, 90, 91],
        loss_mask=[0] * 6 + [1, 1],
        text="answer",
        finish_reason="length",
    )
    auxiliary = turn("aux")
    auxiliary["role"] = "auxiliary"
    discarded = turn("retry")
    discarded["discarded"] = True
    bad_logps = turn("bad")
    bad_logps.update(trainable=False, per_token_logps=[])
    return {
        "ok": True,
        "reward": 0.0,
        "task_id": "task-0",
        "dataset": "fixture@1",
        "harness": "opencode",
        "sandbox": "docker",
        "rollout_type": "train",
        "capture_level": "tokens",
        "turns": [first, second, copy.deepcopy(first), auxiliary, discarded, bad_logps],
    }


async def with_server(cfg, handler, run):
    app = web.Application()
    app.router.add_post("/mcp", handler)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    cfg["base_url"] = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    try:
        return await run()
    finally:
        await runner.cleanup()


def test_http_dispatch_masks_rewards_and_cleanup(tmp_path, monkeypatch):
    cfg, s = config(tmp_path), sample()
    calls = []
    monkeypatch.setattr(
        integration, "BwrapBackend", lambda *a: pytest.fail("Harbor started bwrap")
    )
    monkeypatch.setattr(
        integration,
        "build_generation_backend",
        lambda *a: pytest.fail("Harbor started local generation"),
    )
    monkeypatch.setenv("TEST_HARBOR_KEY", "fixture-secret")
    cfg["api_key_env"] = "TEST_HARBOR_KEY"

    async def handler(req):
        body = await req.json()
        calls.append(body)
        if body["method"] == "openenv/session/create":
            value = {"session_id": "session-1"}
        elif body["method"] == "tools/call":
            assert body["params"]["session_id"] == "session-1"
            arguments = body["params"]["arguments"]
            assert (
                arguments["api_key"] == "fixture-secret"
                and arguments["purpose"] == "train"
            )
            assert "DO NOT" not in json.dumps(arguments)
            assert arguments["sampling"]["temperature"] == 0.8
            assert arguments["keep_sandbox"] is False
            value = {"content": [{"type": "text", "text": json.dumps(result())}]}
        else:
            value = {"closed": True}
        return web.json_response({"jsonrpc": "2.0", "id": body["id"], "result": value})

    async def run():
        path = tmp_path / "deployment.json"
        path.write_text(json.dumps({"harbor": cfg}))
        monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
        # The row rollout_adapter can route without duplicating adapter at task level.
        del s.metadata["rollout_task"]["adapter"]
        return await integration.generate(SimpleNamespace(), s, params())

    children = asyncio.run(with_server(cfg, handler, run))
    assert [c["method"] for c in calls] == [
        "openenv/session/create",
        "tools/call",
        "openenv/session/close",
    ]
    assert len(children) == 2
    assert children[0].loss_mask == [1, 0] and children[1].loss_mask == [1, 1]
    assert children[1].tokens == [1, 2, 3, 4, 90, 91, 3, 4]
    assert (
        children[0].status == Sample.Status.COMPLETED
        and children[1].status == Sample.Status.TRUNCATED
    )
    assert all(
        c.reward == 0 and c.rollout_id == 7 and c.response_length == 2 for c in children
    )
    assert all(
        c.teacher_log_probs is None and c.opd_target is None and c.weight_versions == []
        for c in children
    )
    assert keep_trainable_group(SimpleNamespace(), children)
    artifact = Path(s.metadata["rollout_record"]).read_text()
    assert "fixture-secret" not in artifact and "DO NOT" not in artifact
    assert json.loads(artifact)["trainable"] is True


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda r: r.update(rollout_type="eval"), "exact_training"),
        (lambda r: r.update(reward=None), "not_graded"),
        (lambda r: r.update(reward=float("nan")), "not_graded"),
        (lambda r: r.update(ok=False), "not_graded"),
        (lambda r: r.update(task_id="other"), "identity"),
        (lambda r: r["turns"][0].update(loss_mask=None), "explicit"),
        (lambda r: r["turns"][0].update(loss_mask=[1, 0, 1, 0]), "loss_mask"),
        (lambda r: r["turns"][0].update(per_token_logps=[-0.2]), "alignment"),
        (lambda r: r["turns"][0].update(per_token_logps=[0.2, -0.1]), "probability"),
        (lambda r: r["turns"][0].update(completion_token_ids=[True, 4]), "token_id"),
        (
            lambda r: r["turns"][0].update(sampling_params={"temperature": 1.0}),
            "sampling_policy",
        ),
        (
            lambda r: r["turns"][0].update(
                sampling_params={"temperature": 0.8, "top_p": 0.9}
            ),
            "sampling_policy",
        ),
        (lambda r: r["turns"][0].update(finish_reason="error"), "finish_reason"),
        (lambda r: r["turns"][2].update(loss_mask=[0, 0, 1, 1]), "duplicate_node"),
        (lambda r: r.update(turns=[]), "no_trainable"),
    ],
)
def test_reject_corrupt_or_untrainable_capture(tmp_path, change, match):
    cfg, s, r = config(tmp_path), sample(), result()
    request = harbor.prepare_request(
        SimpleNamespace(), s.metadata["rollout_task"], params(), cfg
    )
    change(r)
    with pytest.raises((ValueError, TypeError), match=match):
        harbor.normalize_result(
            r,
            request,
            s.metadata["rollout_task"]["row"]["environment"],
            max_output_tokens=8,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"top_p": 0.9},
        {"top_k": 4},
        {"temperature": 0},
        {"sampling_seed": 42},
        {"stop": ["end"]},
        {"max_new_tokens": 2},
        {"frequency_penalty": 0.2},
    ],
)
def test_sampling_options_fail_before_remote_execution(tmp_path, changes):
    p = params() | changes
    with pytest.raises(ValueError):
        harbor.prepare_request(
            SimpleNamespace(), sample().metadata["rollout_task"], p, config(tmp_path)
        )


def test_readiness_identity_and_mopd_preflight(tmp_path):
    cfg, task = config(tmp_path), sample().metadata["rollout_task"]
    task["row"]["training_ready"] = False
    with pytest.raises(ValueError, match="training_not_enabled"):
        harbor.prepare_request(SimpleNamespace(), task, params(), cfg)
    assert (
        harbor.prepare_request(SimpleNamespace(), task, params(), cfg, evaluation=True)[
            "purpose"
        ]
        == "eval"
    )
    task["row"]["training_ready"] = True
    with pytest.raises(ValueError, match="actual_weight_version"):
        harbor.prepare_request(
            SimpleNamespace(use_opd=True, opd_objective="full_vocab_reverse_kl"),
            task,
            params(),
            cfg,
        )
    task["row"]["environment"]["llm_url"] = "http://wrong"
    with pytest.raises(ValueError, match="requires_only"):
        harbor.prepare_request(SimpleNamespace(), task, params(), cfg)


@pytest.mark.parametrize(
    "r", [{"ok": False, "reward": None}, {"ok": True, "reward": None}]
)
def test_environment_failure_is_excluded(tmp_path, monkeypatch, r):
    async def remote(*args):
        return r

    monkeypatch.setattr(harbor, "run_rollout", remote)
    s = sample()
    out = asyncio.run(
        harbor.generate_episode(SimpleNamespace(), s, params(), config(tmp_path))
    )
    assert out is s and s.remove_sample and s.status == Sample.Status.ABORTED
    assert not keep_trainable_group(SimpleNamespace(), [s])
    assert (
        json.loads(Path(s.metadata["rollout_record"]).read_text())["trainable"] is False
    )


def test_text_only_eval_is_one_task_result(tmp_path, monkeypatch):
    async def remote(cfg, request):
        assert request["purpose"] == "eval" and "sampling" not in request
        r = result()
        r.update(
            rollout_type="eval",
            capture_level="text",
            reward=1.0,
            turns=[{"role": "agent", "text": "final answer"}],
        )
        return r

    monkeypatch.setattr(harbor, "run_rollout", remote)
    s = sample()
    out = asyncio.run(
        harbor.generate_episode(
            SimpleNamespace(), s, params(), config(tmp_path), evaluation=True
        )
    )
    assert (
        out is s
        and s.reward == 1
        and s.response == "final answer"
        and s.response_length == 0
    )
    assert not json.loads(Path(s.metadata["rollout_record"]).read_text())["trainable"]


@pytest.mark.parametrize("mode", ["timeout", "cancel", "rpc_error"])
def test_remote_failure_closes_session(tmp_path, mode):
    cfg, calls = config(tmp_path), []
    cfg["timeout_seconds"] = 0.05
    called = asyncio.Event()

    async def handler(req):
        body = await req.json()
        calls.append(body["method"])
        if body["method"] == "openenv/session/create":
            value = {"session_id": "s"}
        elif body["method"] == "tools/call":
            called.set()
            if mode == "rpc_error":
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "error": {"message": "secret upstream error"},
                    }
                )
            await asyncio.sleep(0.2)
            value = {}
        else:
            value = {"closed": True}
        return web.json_response({"jsonrpc": "2.0", "id": body["id"], "result": value})

    async def run():
        pending = asyncio.create_task(harbor.run_rollout(cfg, {}))
        await called.wait()
        if mode == "cancel":
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            with pytest.raises(harbor.EnvironmentError) as exc:
                await pending
            assert "secret" not in str(exc.value)

    asyncio.run(with_server(cfg, handler, run))
    assert calls[-1] == "openenv/session/close"


def test_mcp_envelopes_reject_tool_error():
    r = result()
    for raw in (
        r,
        json.dumps(r),
        {"data": r},
        {"content": [{"type": "text", "text": json.dumps(r)}]},
    ):
        assert harbor.unwrap_result(raw) == r
    with pytest.raises(harbor.EnvironmentError):
        harbor.unwrap_result(
            {"isError": True, "content": [{"type": "text", "text": "secret"}]}
        )


def test_real_slime_outer_hooks_megatron_supervision_and_group_reward(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext

    import slime.rollout.sglang_rollout as default

    from rollout_environment.slime_rewards import post_process_rewards
    from rollout_environment.supervision import HOOK, REWARD_POSTPROCESSOR

    cfg = config(tmp_path)
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps({"harbor": cfg}))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    args = SimpleNamespace(
        partial_rollout=False,
        group_rm=False,
        use_opd=True,
        opd_type="megatron",
        opd_objective="sampled",
        opd_teacher_load="/teacher",
        rollout_temperature=0.8,
        rollout_sample_hook_path=[HOOK],
        custom_reward_post_process_path=REWARD_POSTPROCESSOR,
        custom_generate_function_path="rollout_environment.slime.generate",
        custom_rm_path=None,
        rewards_normalization=True,
        advantage_estimator="grpo",
        grpo_std_normalization=True,
        reward_key=None,
    )
    state = SimpleNamespace(
        generation_pacer=SimpleNamespace(wait=lambda: asyncio.sleep(0)), active_server_generations=0, semaphore=asyncio.Semaphore(4),
        aborted=False,
        dp_rank_context=lambda: nullcontext(0),
    )
    monkeypatch.setattr(default, "GenerateState", lambda a: state)

    async def remote(*a):
        return result()

    async def no_second_reward(a, samples):
        assert samples == []
        return []

    monkeypatch.setattr(harbor, "run_rollout", remote)
    monkeypatch.setattr(default, "batched_async_rm", no_second_reward)
    children = asyncio.run(default.generate_and_rm(args, sample(), params()))
    assert len(children) == 2
    assert all(c.metadata["distillation"]["kind"] == "learner" for c in children)
    assert all(
        c.loss_mask == expected
        for c, expected in zip(children, [[1, 0], [1, 1]], strict=True)
    )
    raw, rewards = post_process_rewards(args, children)
    assert raw == [0.0, 0.0] and rewards == [0.0, 0.0]


@pytest.mark.parametrize("field,value", [("top_k", False), ("temperature", True)])
def test_reject_boolean_sampling_values(tmp_path, field, value):
    with pytest.raises(ValueError):
        harbor.prepare_request(
            SimpleNamespace(),
            sample().metadata["rollout_task"],
            params() | {field: value},
            config(tmp_path),
        )


def test_group_reward_and_context_budget_guards(tmp_path):
    cfg, s = config(tmp_path), sample()
    task = s.metadata["rollout_task"]
    with pytest.raises(ValueError, match="group_rm"):
        harbor.prepare_request(SimpleNamespace(group_rm=True), task, params(), cfg)
    request = harbor.prepare_request(SimpleNamespace(), task, params(), cfg)
    with pytest.raises(ValueError, match="budget"):
        harbor.normalize_result(
            result(),
            request,
            task["row"]["environment"],
            max_output_tokens=8,
            max_context_tokens=4,
        )
