import asyncio
import copy
import json
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest
from slime.utils.types import Sample

from rollout_environment.slime_rewards import post_process_rewards
from rollout_environment.supervision import (
    HOOK,
    REWARD_POSTPROCESSOR,
    prepare_supervision,
)


@pytest.fixture
def teacher():
    calls = []
    control = {"bad_token": False, "fail": False, "deferred": False}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == "/info"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"features":["row_selection"]}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path == "/generate":
                entries = [[None if i == 0 else -0.1 * i, t, None] for i, t in enumerate(body["input_ids"])]
                if control["bad_token"]:
                    entries[-1][1] += 1
                response = {"meta_info": {"input_token_logprobs": entries}}
            else:
                response = {"request_id": body["request_id"]}
            self.send_response(503 if control["fail"] else 429 if control["deferred"] else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", calls, control
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.fixture
def args(monkeypatch, teacher):
    monkeypatch.delenv("ROLLOUT_ENV_CONFIG", raising=False)
    return SimpleNamespace(use_opd=True, opd_objective="sampled", opd_type="sglang", group_rm=False,
                           rollout_sample_hook_path=[HOOK], custom_reward_post_process_path=REWARD_POSTPROCESSOR,
                           custom_rm_path="rollout_environment.supervision.sampled_task_reward",
                           rm_url=teacher[0] + "/generate", rollout_temperature=1.0,
                           rewards_normalization=True, advantage_estimator="grpo", grpo_std_normalization=True,
                           reward_key=None)


def sample(index=1, reward=1.0):
    return Sample(index=index, group_index=1, rollout_id=index, tokens=[100, 101, 5, 6],
                  response="answer", response_length=2, loss_mask=[1, 0], rollout_log_probs=[-0.4, -0.5],
                  weight_versions=["v3"], reward=reward, status=Sample.Status.COMPLETED,
                  metadata={"domain": "code", "rollout_task": {"ground_truth": "PRIVATE_SENTINEL"}})


def full_vocab(args, endpoint):
    args.opd_objective = "full_vocab_reverse_kl"
    args.opd_type = None
    args.custom_reward_post_process_path = None
    args.custom_rm_path = "slime.opd.rollout.reward_func"
    args.rewards_normalization = False
    args.opd_resolved = {"domain_key": "domain", "domains": {"code": {"teacher": "code_teacher"}},
                         "teachers": {"code_teacher": {"version": "teacher-v2", "endpoints": [endpoint]}},
                         "max_context_tokens": 32, "timeout_seconds": 5}


def test_existing_environment_reward_does_not_skip_teacher(args, teacher):
    s = sample()
    s.metadata["opd_metrics"] = {"generation_s": 1.25}
    before = copy.deepcopy(s)
    asyncio.run(prepare_supervision(args, s))
    assert s.reward == before.reward and s.tokens == before.tokens and s.loss_mask == [1, 0]
    assert s.teacher_log_probs.tolist() == pytest.approx([-0.2, -0.3])
    assert teacher[1][0][1]["input_ids"] == before.tokens
    assert "PRIVATE_SENTINEL" not in json.dumps(teacher[1])
    assert s.opd_target is None
    assert s.metadata["opd_metrics"]["generation_s"] == 1.25
    assert "target_wait_s" in s.metadata["opd_metrics"]
    asyncio.run(prepare_supervision(args, s))
    assert len(teacher[1]) == 1
    s.tokens[-1] = 8
    asyncio.run(prepare_supervision(args, s))
    assert len(teacher[1]) == 2  # Copied/stale targets cannot be reused on new tokens.


def test_real_slime_mixed_sample_hooks_reward_and_training_conversion(args, teacher, monkeypatch):
    import slime.rollout.sglang_rollout as slime
    from slime.ray.rollout import RolloutManager

    args.partial_rollout = False
    args.custom_generate_function_path = "test.fake"
    args.rollout_top_p = 1.0
    state = SimpleNamespace(generation_pacer=SimpleNamespace(wait=lambda: asyncio.sleep(0)), active_server_generations=0, semaphore=asyncio.Semaphore(2), aborted=False, dp_rank_context=lambda: nullcontext(0))
    monkeypatch.setattr(slime, "GenerateState", lambda a: state)
    ordinary = sample(10, None)
    ordinary.rollout_id = None
    first, second = sample(11), sample(11)
    second.tokens = [100, 101, 5, 6, 200, 8, 9]  # Includes tool/customer context.

    async def generate(a, incoming, params, evaluation=False):
        return [first, second] if incoming.index == 11 else ordinary

    monkeypatch.setattr(slime, "load_function", lambda path: generate)

    async def no_reward(*unused):
        pytest.fail("Teacher must not be queried again through the old reward path")

    monkeypatch.setattr(slime, "async_rm", no_reward)

    async def run():
        plain = await slime.generate_and_rm(args, Sample(index=10), {})
        episode = await slime.generate_and_rm(args, Sample(index=11), {})
        return [plain, *episode]

    samples = asyncio.run(run())
    assert len(teacher[1]) == 3
    assert [s.reward for s in samples] == [0.0, 1.0, 1.0]
    assert all(len(s.teacher_log_probs) == 2 for s in samples)
    manager = RolloutManager.__ray_metadata__.modified_class.__new__(RolloutManager.__ray_metadata__.modified_class)
    manager.args = args
    from slime.data.batch_builder import BatchBuilder
    args.rollout_data_transport = "object-store"
    args.custom_convert_samples_to_train_data_path = None
    args.custom_reward_post_process_path = getattr(args, "custom_reward_post_process_path", None)
    manager.batch_builder = BatchBuilder(args)
    manager.batch_builder.custom_reward_post_process_func = post_process_rewards
    train = manager.batch_builder.convert(samples)
    assert len(train["teacher_log_probs"]) == 3
    assert train["rollout_mask_sums"] == [1, 2, 2]
    assert train["rewards"][1] == train["rewards"][2] > train["rewards"][0]


def test_teacher_failure_and_wrong_token_are_not_zero_rewards(args, teacher):
    s = sample()
    teacher[2]["bad_token"] = True
    with pytest.raises(ValueError, match="token_mismatch"):
        asyncio.run(prepare_supervision(args, s))
    assert s.teacher_log_probs is None and s.reward == 1.0
    teacher[2]["fail"] = True
    import aiohttp
    with pytest.raises(aiohttp.ClientResponseError):
        asyncio.run(prepare_supervision(args, s))
    assert s.reward == 1.0 and "distillation" not in s.metadata


def test_megatron_teacher_is_deferred_without_network(args, teacher):
    args.opd_type = "megatron"
    args.opd_teacher_load = "/checkpoints/teacher"
    args.custom_rm_path = None
    s = sample()
    asyncio.run(prepare_supervision(args, s))
    assert teacher[1] == [] and s.reward == 1.0
    assert s.teacher_log_probs is None and s.metadata["distillation"]["kind"] == "learner"


@pytest.mark.parametrize("deferred", [False, True])
def test_full_vocab_megatron_hidden_targets_keep_reward_and_versions(args, teacher, deferred):
    full_vocab(args, teacher[0])
    teacher[2]["deferred"] = deferred
    s = sample()
    asyncio.run(prepare_supervision(args, s))
    assert s.reward == 1.0 and s.weight_versions == ["v3"]
    assert s.opd_target["teacher_id"] == "code_teacher"
    assert s.opd_target["rows"] == [[0, 1]]
    assert s.opd_target["request_id"] == teacher[1][0][1]["request_id"]
    assert s.teacher_log_probs is None and s.metadata["opd_metrics"]["teacher_deferred"] == int(deferred)
    assert "PRIVATE_SENTINEL" not in json.dumps(teacher[1])
    from slime.ray.rollout import RolloutManager
    cls = RolloutManager.__ray_metadata__.modified_class
    manager = cls.__new__(cls)
    manager.args = args
    from slime.data.batch_builder import BatchBuilder
    args.rollout_data_transport = "object-store"
    args.custom_convert_samples_to_train_data_path = None
    args.custom_reward_post_process_path = getattr(args, "custom_reward_post_process_path", None)
    manager.batch_builder = BatchBuilder(args)
    manager.batch_builder.custom_reward_post_process_func = None
    train = manager.batch_builder.convert([s])
    assert train["weight_versions"] == [["v3"]]
    assert train["opd_targets"] == [s.opd_target]
    s.tokens[-1] = 22
    old = s.opd_target["request_id"]
    asyncio.run(prepare_supervision(args, s))
    assert s.opd_target["request_id"] != old


def test_full_vocab_missing_policy_version_fails_before_teacher(args, teacher):
    full_vocab(args, teacher[0])
    s = sample()
    s.weight_versions = []
    with pytest.raises(ValueError, match="weight_version"):
        asyncio.run(prepare_supervision(args, s))
    assert teacher[1] == []


@pytest.mark.parametrize("mode", ["evaluation", "disabled", "aborted", "removed"])
def test_no_supervision_for_evaluation_or_untrainable_samples(args, teacher, mode):
    s = sample()
    if mode == "disabled":
        args.use_opd = False
    elif mode == "aborted":
        s.status = Sample.Status.ABORTED
    elif mode == "removed":
        s.remove_sample = True
    asyncio.run(prepare_supervision(args, s, evaluation=mode == "evaluation"))
    assert teacher[1] == [] and s.teacher_log_probs is None


def test_preserve_ordinary_task_rm_and_explicit_pure_distillation(args, teacher, monkeypatch, tmp_path):
    args.custom_rm_path = "site.task_reward"
    s = sample(reward=None)
    asyncio.run(prepare_supervision(args, s))
    assert s.reward is None  # Slime still computes the independent task reward.
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"supervision": {"task_reward": "zero"}}))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(p))
    s = sample(reward=0.75)
    asyncio.run(prepare_supervision(args, s))
    assert s.reward == 0 and s.metadata["environment_reward"] == 0.75


def test_interactive_opd_requires_explicit_supervision_hook(args, monkeypatch):
    from rollout_environment.slime import generate
    args.rollout_sample_hook_path = []
    monkeypatch.delenv("ROLLOUT_ENV_CONFIG", raising=False)
    with pytest.raises(ValueError, match="requires_sample_hook"):
        asyncio.run(generate(args, Sample(metadata={"rollout_mode": "interactive"}), {}))


def test_old_reward_postprocessor_rejected_and_incomplete_targets_rejected(args):
    args.custom_reward_post_process_path = "slime.rollout.on_policy_distillation.post_process_rewards"
    with pytest.raises(ValueError, match="not_rewards"):
        asyncio.run(prepare_supervision(args, sample()))
    with pytest.raises(ValueError, match="every_sample"):
        post_process_rewards(args, [sample()])


def test_domain_config_keeps_independent_postprocessor(args, monkeypatch):
    from slime.opd import sampled
    args.opd_domain_config = "unused.yaml"
    monkeypatch.setattr(sampled, "load_config", lambda path: {"fixture": True})
    sampled.configure(args)
    assert args.custom_reward_post_process_path == REWARD_POSTPROCESSOR
    args.custom_reward_post_process_path = None
    sampled.configure(args)
    assert args.custom_reward_post_process_path == "slime.rollout.on_policy_distillation.post_process_rewards"


def test_teacher_endpoint_is_independent_of_task_reward_endpoint(args, teacher, tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"supervision": {"teacher_url": teacher[0] + "/generate"}}))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    args.rm_url = "http://task-reward.invalid/score"
    args.custom_rm_path = "site.task_reward"
    s = sample(reward=None)
    asyncio.run(prepare_supervision(args, s))
    assert len(teacher[1]) == 1 and s.teacher_log_probs is not None
    assert args.rm_url == "http://task-reward.invalid/score" and s.reward is None


def test_domain_teacher_routing_and_version_invalidate_cache(args, teacher):
    args.opd_domain_config = "configured.yaml"
    args.opd_resolved = {"domain_key": "domain", "domains": {"code": {"teacher": "code_teacher"}},
                         "teachers": {"code_teacher": {"version": "v1", "endpoints": [teacher[0]]}}}
    s = sample()
    asyncio.run(prepare_supervision(args, s))
    assert s.metadata["opd_teacher_id"] == "code_teacher" and s.metadata["opd_teacher_version"] == "v1"
    args.opd_resolved["teachers"]["code_teacher"]["version"] = "v2"
    asyncio.run(prepare_supervision(args, s))
    assert len(teacher[1]) == 2 and s.metadata["opd_teacher_version"] == "v2"


def test_custom_supervisor_receives_only_token_contract(args, teacher, tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    from rollout_environment.supervision import DistillationTarget
    plugin = ModuleType("test_supervision_plugin")
    calls = []

    class Supervisor:
        async def prepare(self, request):
            calls.append(request)
            assert request.tokens == (100, 101, 5, 6) and request.loss_mask == (1, 0)
            assert request.metadata == {"domain": "code"}
            return DistillationTarget("sampled", teacher_log_probs=[-0.7, -0.8])

    def build(*, args, config):
        assert config == {"version": "test-v1"}
        return Supervisor()

    plugin.build = build
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"supervision": {"backend": "custom", "factory": plugin.__name__ + ".build",
                                               "config": {"version": "test-v1"}}}))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    s = sample()
    asyncio.run(prepare_supervision(args, s))
    assert s.teacher_log_probs.tolist() == pytest.approx([-0.7, -0.8]) and s.reward == 1.0
    assert len(calls) == 1 and teacher[1] == []
    s.teacher_log_probs = None
    asyncio.run(prepare_supervision(args, s))
    assert len(calls) == 2  # Rebuild lost fields even if metadata survived serialization.


def test_single_teacher_rm_rejected_before_generation(args):
    from rollout_environment.supervision import validate_slime_supervision
    args.custom_rm_path = "slime.rollout.on_policy_distillation.reward_func"
    with pytest.raises(ValueError, match="sampled_task_reward"):
        validate_slime_supervision(args)


@pytest.mark.parametrize("mode", ["off", "auto", "required"])
@pytest.mark.parametrize("mask", [[0, 0], [0, 1], [1, 1]])
def test_full_vocab_row_selection_identity(args, teacher, mode, mask):
    from slime.opd.protocol import encode_rows, request_id

    full_vocab(args, teacher[0])
    args.opd_resolved["row_selection"] = mode
    s = sample()
    s.loss_mask = mask
    asyncio.run(prepare_supervision(args, s))
    target = s.opd_target
    rows = None if mode == "off" else encode_rows(bytes(mask))
    assert target.get("rows") == rows
    assert target["request_id"] == request_id("code_teacher", "teacher-v2", s.tokens, 2, rows)
    assert len(teacher[1]) == int(rows != [])
    assert s.reward == 1.0


@pytest.mark.parametrize("tamper", ["rows", "request_id"])
def test_full_vocab_rejects_changed_target(args, teacher, monkeypatch, tamper):
    from slime.opd import rollout
    from slime.opd.protocol import request_id

    full_vocab(args, teacher[0])
    original = rollout.reward_func

    async def altered(args, proxy):
        await original(args, proxy)
        target = proxy.opd_target
        if tamper == "rows":
            target["rows"] = [[1, 2]]
            target["request_id"] = request_id(
                target["teacher_id"], target["version"], proxy.tokens, proxy.response_length, target["rows"]
            )
        else:
            target["request_id"] = "x" * 64

    monkeypatch.setattr(rollout, "reward_func", altered)
    with pytest.raises(ValueError, match="hidden_target_(token|rows)_mismatch"):
        asyncio.run(prepare_supervision(args, sample()))
