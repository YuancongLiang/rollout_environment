"""CPU integration of coordinator-owned versions, Harbor, and full-vocab targets."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from slime.opd.synchronous_policy import (
    published_version,
    require_binding,
)
from test_harbor import config, params, result, sample, with_server

from rollout_environment import harbor
from rollout_environment.supervision import HOOK, prepare_supervision


class Remote:
    def __init__(self, fn):
        self.remote = fn


class Engine:
    def __init__(self, version="7", url="http://student:18000"):
        self.version, self.url = version, url
        self.get_url = Remote(lambda: self.url)
        self.get_weight_version = Remote(lambda: self.version)


def args():
    return SimpleNamespace(
        use_opd=True,
        opd_objective="full_vocab_reverse_kl",
        group_rm=False,
        rollout_sample_hook_path=[HOOK],
        custom_reward_post_process_path=None,
        rollout_temperature=0.8,
        custom_rm_path="slime.opd.rollout.reward_func",
        opd_resolved={
            "sync_policy_binding": True,
            "prefetch_rollouts": False,
            "max_policy_lag_optimizer_steps": 1,
            "domain_key": "domain",
            "domains": {"code": {"teacher": "teacher"}},
            "teachers": {"teacher": {"version": "teacher-v2", "endpoints": []}},
            "timeout_seconds": 2,
            "max_context_tokens": 32,
        },
    )


def manager(monkeypatch, a=None):
    import ray
    from slime.ray.rollout import RolloutManager

    monkeypatch.setattr(ray, "get", lambda value: value)
    cls = RolloutManager.__ray_metadata__.modified_class
    m = cls.__new__(cls)
    m.args = a or args()
    m.servers = {
        "student": SimpleNamespace(
            update_weights=True,
            engines=[Engine(), Engine(url="http://student2:18000")],
            num_new_engines=0,
        )
    }
    return m


def test_bound_harbor_to_real_teacher_hook_and_learner_guard(tmp_path, monkeypatch):
    from slime.opd.megatron import validate_policy_versions

    cfg = config(tmp_path) | {"llm_url": "managed", "policy_binding": "slime_sync"}
    m = manager(monkeypatch)
    calls, retained = [], []
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps({"harbor": cfg}))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))

    async def handler(req):
        body = await req.json()
        calls.append(body)
        if body["method"] == "openenv/session/create":
            value = {"session_id": "session-1"}
        elif body["method"] == "tools/call":
            assert body["params"]["arguments"]["llm_url"] == "http://student2:18000/v1"
            assert "weight_version" not in body["params"]["arguments"]
            value = {"data": result()}
        else:
            value = {"closed": True}
        return web.json_response({"jsonrpc": "2.0", "id": body["id"], "result": value})

    # Independent teacher server: actual HTTP /submit contract, frozen teacher version.
    async def episode():
        teacher_calls = []

        async def submit(req):
            body = await req.json()
            teacher_calls.append(body)
            return web.json_response({"request_id": body["request_id"]})

        app = web.Application()
        async def info(req):
            return web.json_response({"features": ["row_selection"]})

        app.router.add_get("/info", info)
        app.router.add_post("/submit", submit)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        m.args.opd_resolved["teachers"]["teacher"]["endpoints"] = [
            f"http://127.0.0.1:{port}"
        ]
        try:
            s = sample()
            s.metadata["domain"] = "code"
            # A task row's forged version must have no effect.
            s.metadata["rollout_task"]["row"]["weight_version"] = "999"
            children = await harbor.generate_episode(m.args, s, params(), cfg)
            for child in children:
                await prepare_supervision(m.args, child)
            assert all(
                c.weight_versions == ["7"] and c.opd_target["version"] == "teacher-v2"
                for c in children
            )
            assert [c.loss_mask for c in children] == [[1, 0], [1, 1]]
            assert all(c.reward == 0 for c in children)
            assert [body["rows"] for body in teacher_calls] == [[[0, 1]], [[0, 2]]]
            assert len(teacher_calls) == 2 and "DO NOT" not in json.dumps(teacher_calls)
            record = json.loads(Path(s.metadata["rollout_record"]).read_text())
            assert record["student_policy"]["version"] == "7"
            assert record["student_policy"]["batch_id"] == 42
            validate_policy_versions(
                [c.weight_versions for c in children], {"7": 12}, 12, 1
            )
            return children
        finally:
            await runner.cleanup()

    def generate(batch):
        assert batch == 42
        retained.append(require_binding(m.args))
        return asyncio.run(with_server(cfg, handler, episode))

    m.generate = generate
    children = m.generate_sync_mopd(42, "7")
    assert len(children) == 2 and len(calls) == 3
    assert not retained[0].active and not hasattr(m.args, "_opd_sync_policy_binding")
    with pytest.raises(ValueError, match="expired"):
        retained[0].endpoint("managed")


@pytest.mark.parametrize("mutation", ["version", "membership", "endpoint"])
def test_post_batch_mutation_rejects_output_and_expires_binding(monkeypatch, mutation):
    m, retained = manager(monkeypatch), []
    server = m.servers["student"]

    def generate(batch):
        retained.append(require_binding(m.args))
        if mutation == "version":
            server.engines[0].version = "8"
        elif mutation == "membership":
            server.engines.append(Engine(url="http://new:18000"))
        else:
            server.engines[0].url = "http://new:18000"
        return "must not reach learner"

    m.generate = generate
    with pytest.raises(ValueError):
        m.generate_sync_mopd(0, "7")
    assert not retained[0].active and not hasattr(m.args, "_opd_sync_policy_binding")


@pytest.mark.parametrize(
    "mode", ["stale_all", "mixed", "missing", "unpublished", "duplicate", "frozen_only"]
)
def test_bad_engine_pool_never_runs_harbor(monkeypatch, mode):
    m = manager(monkeypatch)
    server = m.servers["student"]
    m.generate = lambda _: pytest.fail("generation must not start")
    if mode == "stale_all":
        for e in server.engines:
            e.version = "6"
    elif mode == "mixed":
        server.engines[1].version = "6"
    elif mode == "missing":
        server.engines[0] = None
    elif mode == "unpublished":
        server.num_new_engines = 1
    elif mode == "duplicate":
        server.engines[1].url = server.engines[0].url
    else:
        server.update_weights = False
    with pytest.raises(ValueError):
        m.generate_sync_mopd(0, "7")
    assert not hasattr(m.args, "_opd_sync_policy_binding")


@pytest.mark.parametrize(
    "option",
    [
        "use_fault_tolerance",
        "rollout_external",
        "load_debug_rollout_data",
        "release_train",
    ],
)
def test_unsupported_runtime_fails_before_generation(monkeypatch, option):
    m = manager(monkeypatch)
    setattr(m.args, option, True)
    with pytest.raises(ValueError, match=option):
        m.generate_sync_mopd(0, "7")


def test_prefetch_missing_context_and_explicit_router_rejected(tmp_path, monkeypatch):
    a = args()
    cfg = config(tmp_path) | {"policy_binding": "slime_sync"}
    task = sample().metadata["rollout_task"]
    a.opd_resolved["prefetch_rollouts"] = True
    with pytest.raises(ValueError, match="prefetch"):
        harbor.prepare_request(a, task, params(), cfg)
    a.opd_resolved["prefetch_rollouts"] = False
    with pytest.raises(ValueError, match="active coordinator"):
        harbor.prepare_request(a, task, params(), cfg)
    # A dict copied from a row/deployment is not a coordinator-issued live binding.
    a._opd_sync_policy_binding = {"version": "7", "active": True}
    with pytest.raises(ValueError, match="active coordinator"):
        harbor.prepare_request(a, task, params(), cfg)
    del a._opd_sync_policy_binding
    m = manager(monkeypatch, a)

    def generate(_):
        harbor.prepare_request(
            a, task, params(), cfg | {"llm_url": "http://router:8000/v1"}
        )

    m.generate = generate
    with pytest.raises(ValueError, match="not a verified managed engine"):
        m.generate_sync_mopd(1, "7")
    assert not hasattr(a, "_opd_sync_policy_binding")


def test_exception_and_evaluation_scope(monkeypatch):
    m = manager(monkeypatch)
    saved = []

    def fail(_):
        saved.append(require_binding(m.args))
        raise RuntimeError("episode failed")

    m.generate = fail
    with pytest.raises(RuntimeError, match="episode failed"):
        m.generate_sync_mopd(0, "7")
    assert not saved[0].active
    m.eval = lambda _: require_binding(m.args).endpoint("http://student:18000/v1")
    assert m.generate_sync_mopd(1, "7", evaluation=True) == "http://student:18000/v1"
    assert not hasattr(m.args, "_opd_sync_policy_binding")


def test_publication_clock_and_rank_agreement(monkeypatch):
    import ray
    from slime.ray.actor_group import RayTrainGroup

    actor = SimpleNamespace(
        weight_updater=SimpleNamespace(weight_version=7),
        args=SimpleNamespace(_opd_version_steps={"7": 15}),
    )
    assert published_version(actor) == "7"
    actor.weight_updater.weight_version = 8
    with pytest.raises(ValueError, match="not been published"):
        published_version(actor)
    monkeypatch.setattr(ray, "get", lambda x: x)
    group = RayTrainGroup.__new__(RayTrainGroup)
    group._actor_handlers = [
        SimpleNamespace(get_opd_policy_version=Remote(lambda: "7"))
    ]
    assert group.get_opd_policy_version() == "7"
    group._actor_handlers.append(
        SimpleNamespace(get_opd_policy_version=Remote(lambda: "8"))
    )
    with pytest.raises(ValueError, match="disagree"):
        group.get_opd_policy_version()


def test_coordinator_uses_confirmed_version_for_train_and_eval():
    from train_mopd import submit_rollout

    calls = []
    m = SimpleNamespace(
        generate_sync_mopd=Remote(lambda *a, **kw: calls.append((a, kw)))
    )
    actor = SimpleNamespace(get_opd_policy_version=lambda: "17")
    for evaluation in (False, True):
        submit_rollout(
            m, actor, {"sync_policy_binding": True}, 203, evaluation=evaluation
        )
    assert calls == [
        ((203, "17"), {"evaluation": False}),
        ((203, "17"), {"evaluation": True}),
    ]


def test_config_rejects_prefetch_with_binding(tmp_path):
    import yaml
    from slime.opd.config import load_config

    raw = {
        "schema_version": 1,
        "opd": {
            "sync_policy_binding": True,
            "prefetch_rollouts": True,
            "teachers": {"t": {"version": "v1", "endpoints": ["http://teacher"]}},
            "domains": {"code": {"teacher": "t", "sampling_weight": 1}},
        },
    }
    path = tmp_path / "opd.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="prefetch_rollouts=false"):
        load_config(path)
    raw["opd"]["prefetch_rollouts"] = False
    path.write_text(yaml.safe_dump(raw))
    assert load_config(path)["sync_policy_binding"] is True


def test_sync_coordinator_publication_order_and_new_version_each_batch(monkeypatch):
    import train_mopd as coordinator

    events = []
    a = args()
    a.offload_train = a.offload_rollout = a.release_train = False
    a.update_weights_interval = 1
    a.rollout_function_path = "slime.rollout.sglang_rollout.generate_rollout"
    a.eval_interval, a.skip_eval_before_train = 1, False
    a.start_rollout_id, a.num_rollout, a.save_interval = 0, 2, None
    m = manager(monkeypatch, a)
    version = [6]
    m.generate = lambda i: (
        events.append(("generate", i, require_binding(a).version)) or "batch"
    )
    m.eval = lambda i: events.append(("eval", i, require_binding(a).version))
    m.pop_opd_metrics = Remote(lambda i: {})
    m.dispose = Remote(lambda: events.append(("dispose",)))
    bound = m.generate_sync_mopd
    m.generate_sync_mopd = Remote(bound)

    def publish():
        assert not hasattr(a, "_opd_sync_policy_binding")
        version[0] += 1
        for engine in m.servers["student"].engines:
            engine.version = str(version[0])
        events.append(("publish", str(version[0])))

    def train_batch(i, data):
        assert data == "batch" and not hasattr(a, "_opd_sync_policy_binding")
        events.append(("train", i))
        return []

    actor = SimpleNamespace(
        update_weights=publish,
        async_train=train_batch,
        get_opd_policy_version=lambda: str(version[0]),
    )
    monkeypatch.setattr(coordinator, "configure_logger", lambda: None)
    m.training_ready = Remote(lambda: None)
    m.training_completed = Remote(lambda i: None)
    monkeypatch.setattr(
        coordinator,
        "PipelineMetrics",
        lambda args: SimpleNamespace(begin=lambda: None, finish=lambda *a: None),
    )
    monkeypatch.setattr(
        coordinator, "create_training_models", lambda *args: (actor, None)
    )

    monkeypatch.setattr(
        coordinator,
        "should_run_periodic_action",
        lambda i, interval, *rest: interval is not None,
    )
    coordinator.validate_coordinator(a)
    coordinator.train_loop(a, {}, m, 1)
    assert events == [
        ("publish", "7"),
        ("eval", 0, "7"),
        ("generate", 0, "7"),
        ("train", 0),
        ("publish", "8"),
        ("eval", 0, "8"),
        ("generate", 1, "8"),
        ("train", 1),
        ("publish", "9"),
        ("eval", 1, "9"),
    ]
