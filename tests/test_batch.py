import asyncio
from pathlib import Path

from bfcl_fixtures import row, scripted_agent
from rollout_environment.config import RuntimeConfig
from rollout_environment.tokens import Generation
import rollout_environment.batch as batch


def test_batch_completed_attempt_skips_model_and_environment(monkeypatch, tmp_path):
    count = 0
    script = scripted_agent("multi_turn_base")
    class Model:
        def __init__(self, config): pass
        async def __call__(self, request):
            nonlocal count
            count += 1
            return Generation(response=script(request))
    monkeypatch.setattr(batch, "ChatModel", Model)
    cfg = {"run_version": "fixed-model", "bfcl_v4": {
        "runtime": RuntimeConfig(python="/mnt/nfs_shared/miniconda3/envs/data/bin/python", artifact_root=str(tmp_path / "runs")).as_dict(),
        "agent_model": {"model": "fixture", "base_url": "http://unused"}}}
    items = [{"sample_id": "one", "adapter": "bfcl_v4", "row": row("multi_turn_base")}]
    async def main():
        first = await batch.run_batch(items, cfg, tmp_path / "ledger.sqlite")
        assert first[0]["score"]["score"] == 1 and count == 8
        second = await batch.run_batch(items, cfg, tmp_path / "ledger.sqlite")
        assert second[0]["action"] == "skip" and count == 8
        assert Path(second[0]["artifact"]).is_file()
    asyncio.run(main())


def test_retry_scoring_exception_and_cancelled_sibling(monkeypatch, tmp_path):
    import json
    import pytest

    script = scripted_agent("multi_turn_base")
    async def model(q):
        return Generation(response=script(q))
    monkeypatch.setattr(batch, "ChatModel", lambda cfg: model)
    deployment = {"run_version": "control", "bfcl_v4": {
        "runtime": RuntimeConfig(python="/mnt/nfs_shared/miniconda3/envs/data/bin/python", artifact_root=str(tmp_path / "runs")).as_dict(),
        "agent_model": {"model": "test", "base_url": "http://unused"}}}
    items = [dict(sample_id=name, adapter="bfcl_v4", row=row("multi_turn_base")) for name in ("a","b")]
    ledger_path = tmp_path / "ledger.sqlite"
    def states():
        return [json.loads(s)["state"] for s in (tmp_path / "ledger.sqlite.jsonl").read_text().splitlines()]
    async def main():
        entered = asyncio.Event()
        async def outage(record, *args, **kwargs):
            if record["sample_id"] == "a":
                await asyncio.wait_for(entered.wait(), 20)
                raise OSError("simulated score failure")
            entered.set()
            await asyncio.sleep(60)
        with monkeypatch.context() as patch:
            patch.setattr(batch, "score_record", outage)
            with pytest.raises(OSError, match="score failure"):
                await batch.run_batch(items, deployment, ledger_path)
        assert states() == ["error","interrupted"]
        retried = await batch.run_batch(items, deployment, ledger_path)
        assert len(retried) == 2 and all(r["score"]["score"] == 1 for r in retried)
        assert states() == ["error","completed","interrupted","completed"]
    asyncio.run(main())
