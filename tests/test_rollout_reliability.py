"""CPU regression tests with real BFCL workers and the public verifier."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from bfcl_fixtures import row, scripted_agent
from rlvr_verifier import bfcl_metadata

from rollout_environment.adapters.bfcl import BFCLAdapter
from rollout_environment.backends import BwrapBackend
from rollout_environment.config import Limits, RuntimeConfig
from rollout_environment.runner import EpisodeRunner
from rollout_environment.tokens import Generation
from rollout_environment.verifier import score_record


def config(tmp_path, **limits):
    return RuntimeConfig(
        python="/mnt/nfs_shared/miniconda3/envs/data/bin/python",
        artifact_root=str(tmp_path),
        limits=Limits(**limits),
    )


def case():
    r = row("multi_turn_base")
    kwargs = dict(prompt=r["prompt"], verifier=r["verifier"], metadata=bfcl_metadata(r))
    script = scripted_agent("multi_turn_base")

    async def generate(q):
        text = script(q)
        return Generation(
            response=text,
            raw_text=text,
            prompt_token_ids=[1],
            output_token_ids=[3],
            output_log_probs=[-0.2],
        )

    return kwargs, r["ground_truth"], generate


@pytest.mark.parametrize("limit", [7, 8, 9])
def test_last_step_and_verifier_thread_starvation(tmp_path, limit):
    async def main():
        # A verifier blocking this executor would also block its own sandbox startup.
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=1)
        )
        cfg = config(tmp_path, max_agent_steps=limit, startup_seconds=10)
        backend = BwrapBackend(cfg)
        kwargs, gt, generate = case()
        record = await EpisodeRunner(backend).run(
            BFCLAdapter(**kwargs), generate, sample_id="limit", require_tokens=True
        )
        await score_record(record, gt, config=cfg, backend=backend, **kwargs)
        assert record["status"] == ("completed" if limit >= 8 else "truncated"), record[
            "error"
        ]
        assert record["truncated"] == (limit < 8)
        assert record["score"]["status"] == ("pass" if limit >= 8 else "fail")
        assert record["score"]["score"] == int(limit >= 8)
        assert len(record["segments"]) == min(8, limit)
        assert not Path(record["artifact"]).with_name("partial.jsonl").exists()

    asyncio.run(main())


def test_error_keeps_step_deltas(tmp_path):
    async def main():
        kwargs, _, generate = case()
        calls = 0

        async def interrupted(q):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise ConnectionError("simulated outage")
            return await generate(q)

        record = await EpisodeRunner(BwrapBackend(config(tmp_path))).run(
            BFCLAdapter(**kwargs), interrupted, sample_id="outage", require_tokens=True
        )
        assert (
            record["error"]["code"] == "model_service_error" and not record["trainable"]
        )
        steps = [
            json.loads(s)
            for s in Path(record["artifact"])
            .with_name("partial.jsonl")
            .read_text()
            .splitlines()
        ]
        assert [s["step"] for s in steps] == [0, 1]
        for key in ("segments", "model_calls", "events", "external_calls"):
            assert [item for s in steps for item in s[key]] == record[key]

    asyncio.run(main())


def test_close_failure_releases_slot_and_files(monkeypatch, tmp_path):
    async def main():
        backend = BwrapBackend(config(tmp_path, max_concurrency=1, queue_seconds=0.5))
        session = await backend.open_session("diagnostic")

        def failed():
            raise OSError("simulated write failure")

        monkeypatch.setattr(session, "_save_session", failed)
        with pytest.raises(OSError, match="simulated"):
            await session.close_session()
        await session.close_session()
        assert (
            session.rpc.closed and session.stderr.closed and not session.work.exists()
        )
        other = await backend.open_session("diagnostic")
        await other.close_session()

    asyncio.run(main())


def test_asset_checks_only_shared_in_flight(monkeypatch, tmp_path):
    import threading

    from rollout_environment import assets

    started, release = threading.Event(), threading.Event()
    calls = []

    def verify(config, adapter):
        calls.append(adapter)
        started.set()
        assert release.wait(5)
        return {"version": len(calls)}

    monkeypatch.setattr(assets, "verify_assets", verify)

    async def main():
        backend = BwrapBackend(config(tmp_path))
        first = asyncio.create_task(backend.verify_assets("bfcl_v4"))
        assert await asyncio.to_thread(started.wait, 3)
        other = asyncio.create_task(backend.verify_assets("bfcl_v4"))
        await asyncio.sleep(0)
        first.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await other == {"version": 1}
        assert await backend.verify_assets("bfcl_v4") == {"version": 2}

    asyncio.run(main())


def test_cancel_during_score_waits_for_verifier_and_invalidates_artifact(
    monkeypatch, tmp_path
):
    import threading
    from rollout_environment import verifier

    async def main():
        entered, finished = asyncio.Event(), asyncio.Event()
        resume = threading.Event()
        loop = asyncio.get_running_loop()

        class Engine:
            def verify(self, *args, **kwargs):
                loop.call_soon_threadsafe(entered.set)
                assert resume.wait(5)
                asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(
                    timeout=5
                )
                loop.call_soon_threadsafe(finished.set)
                raise RuntimeError("late failure")

        monkeypatch.setattr(verifier, "create_verifier", lambda *a, **kw: Engine())
        path = tmp_path / "record.json"
        rec = dict(
            status="completed", artifact=str(path), trainable=True, trajectory={}
        )
        task = asyncio.create_task(
            score_record(rec, {}, config=config(tmp_path), verifier={})
        )
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
        assert rec["status"] == "cancelled" and not rec["trainable"]
        assert json.loads(path.read_text()) == rec

    asyncio.run(main())


def test_concurrent_signers_publish_one_complete_key(tmp_path):
    from rollout_environment.evidence import EvidenceSigner

    with ThreadPoolExecutor(max_workers=8) as pool:
        signers = list(pool.map(EvidenceSigner, [tmp_path] * 24))
    assert len({s.key for s in signers}) == 1
    assert signers[-1].verify(signers[0].sign({"id": 7})) == {"id": 7}


@pytest.mark.parametrize("status", ["error", "unknown", "judge_error", "partial"])
def test_unexpected_interactive_verdicts_are_not_losses(monkeypatch, tmp_path, status):
    from rlvr_verifier.types import VerificationResult
    from rollout_environment import verifier

    class Engine:
        def verify(self, *a, **kw):
            return VerificationResult(False, 0.0, status, "fixture", "unavailable")

    monkeypatch.setattr(verifier, "create_verifier", lambda *a, **kw: Engine())
    rec = dict(status="completed", trainable=True, trajectory={})
    asyncio.run(score_record(rec, {}, config=config(tmp_path), verifier={}))
    assert rec["status"] == "error" and not rec["trainable"]
    assert (
        rec["score"]["status"] == status
        and rec["error"]["code"] == "verification_error"
    )
