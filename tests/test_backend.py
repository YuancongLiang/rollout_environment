import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from rollout_environment.backends import BwrapBackend
from rollout_environment.config import RuntimeConfig, Limits
from rollout_environment.errors import EnvironmentError

PYTHON = "/mnt/nfs_shared/miniconda3/envs/data/bin/python"


def test_backend_selection():
    with pytest.raises(EnvironmentError, match="unsupported_backend"):
        RuntimeConfig(backend="e2b")


def test_isolation_artifacts_and_close(tmp_path):
    async def main():
        b = BwrapBackend(RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path)))
        s = await b.open_session("diagnostic")
        result = await s.request("isolation", request_id="isolation")
        assert result["uid"] == 65534 and not result["datasets_exists"] and not result["host_home_exists"]
        assert result["net_interfaces"] == [[1, "lo"]]
        await s.request("write", request_id="write", text="persist")
        assert await s.read_artifact("test.txt") == b"persist"
        with pytest.raises(EnvironmentError): await s.read_artifact("../../.evidence-key")
        pid = s.process.pid
        await s.close_session()
        await s.close_session()
        assert not Path(f"/proc/{pid}").exists()
        assert not s.work.exists()
    asyncio.run(main())


@pytest.mark.parametrize("failure", ["sleep", "crash", "cancel", "large"])
def test_fault_cleanup_and_descendants(tmp_path, failure):
    async def main():
        b = BwrapBackend(RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path),
                limits=Limits(request_seconds=0.2, max_message_bytes=4096)))
        s = await b.open_session("diagnostic")
        await s.request("child", request_id="child")
        # Capture host PIDs of descendants, not the namespace-local PID returned by worker.
        def children(pid):
            path = Path(f"/proc/{pid}/task/{pid}/children")
            direct = [int(x) for x in path.read_text().split()] if path.exists() else []
            return direct + [c for p in direct for c in children(p)]
        owned = children(s.process.pid)
        assert len(owned) >= 2
        if failure == "cancel":
            task = asyncio.create_task(s.request("sleep", request_id="fault", seconds=10))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError): await task
        else:
            with pytest.raises(EnvironmentError):
                await s.request(failure, request_id="fault", **({"seconds": 10} if failure == "sleep" else {"size": 8000} if failure == "large" else {}))
        await s.close_session()
        for _ in range(20):
            alive = [p for p in owned if Path(f"/proc/{p}/stat").exists() and Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"]
            if not alive: break
            await asyncio.sleep(0.05)
        assert not alive
        assert not s.work.exists()
    asyncio.run(main())


def test_queue_timeout_no_unisolated_fallback(tmp_path):
    async def main():
        b = BwrapBackend(RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path), limits=Limits(max_concurrency=1, queue_seconds=0.05)))
        s = await b.open_session("diagnostic")
        with pytest.raises(EnvironmentError, match="queue_timeout"):
            await b.open_session("diagnostic")
        await s.close_session()
        broken = BwrapBackend(RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path), bwrap="/missing/bwrap"))
        with pytest.raises(EnvironmentError, match="backend_unavailable"):
            await broken.open_session("diagnostic")
    asyncio.run(main())


def test_request_length_and_episode_idle_budget(tmp_path):
    async def main():
        b = BwrapBackend(RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path),
                    limits=Limits(max_message_bytes=1024, episode_seconds=0.5)))
        s = await b.open_session("diagnostic")
        with pytest.raises(EnvironmentError, match="request_too_large"):
            await s.request("write", request_id="big", text="x" * 2048)
        assert s.closed and not s.work.exists()
        s = await b.open_session("diagnostic")
        await asyncio.sleep(0.8)
        with pytest.raises(EnvironmentError, match="episode_timeout"):
            await s.request("isolation", request_id="late")
        await s.close_session()
    asyncio.run(main())
