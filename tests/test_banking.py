import asyncio
import copy
from pathlib import Path

import pytest

from rollout_environment.banking_contract import load_task, VERIFIER
from rollout_environment.config import RuntimeConfig, Limits, PROJECT
from rollout_environment.backends import BwrapBackend
from rollout_environment.adapters.banking import BankingAdapter
from rollout_environment.runner import EpisodeRunner
from rollout_environment.verifier import score_record, create_verifier

BANK_PYTHON = str(PROJECT / ".venv-banking/bin/python")


def native(name, arguments, call_id):
    return dict(role="assistant", content=None, tool_calls=[dict(id=call_id, type="function", function=dict(name=name, arguments=__import__("json").dumps(arguments)))])


@pytest.mark.skipif(not Path(BANK_PYTHON).exists(), reason="requires provisioned official Banking environment")
@pytest.mark.parametrize("card,expected", [("Gold Rewards Card", 1), ("Bronze Rewards Card", 0)])
def test_official_banking_business_retrieval_user_tools_and_scoring(tmp_path, card, expected):
    async def main():
        cfg = RuntimeConfig(python=BANK_PYTHON, artifact_root=str(tmp_path), limits=Limits(memory_mb=2048, address_space_mb=65536))
        task, gt = load_task(cfg.tau_source, "task_001", "bm25")
        assert "evaluation_criteria" not in str(task) and "required_documents" not in task
        user_steps = iter([
            {"role": "assistant", "content": "I need a cashback card. I have a Rho-Bank+ subscription."},
            native("apply_for_credit_card", dict(card_type=card, customer_name="Sarah Bosch", annual_income=100000, rho_bank_subscription=True), "application"),
            {"role": "assistant", "content": "###STOP###"},
        ])
        async def broker(purpose, request):
            assert purpose == "user"
            assert "evaluation_criteria" not in str(request)
            assert "Sarah Bosch" in request["messages"][0]["content"]
            return next(user_steps)
        count = 0
        async def agent(request):
            nonlocal count
            count += 1
            assert "Sarah Bosch" not in request["messages"][0]["content"]
            if count == 1:
                return native("KB_search", {"query": "Gold Rewards Card cashback annual fee Rho-Bank+"}, "search")
            assert any(m["role"] == "tool" and "Gold" in m["content"] for m in request["messages"])
            return {"role": "assistant", "content": f"You can apply for the {card}."}
        record = await EpisodeRunner(BwrapBackend(cfg)).run(BankingAdapter(task), agent, sample_id="official-control", broker=broker)
        assert record["status"] == "completed", record["error"]
        assert record["terminated"] and not record["truncated"]
        trajectory = record["trajectory"]
        assert trajectory["initial_db_hash"] != trajectory["final_db_hash"]
        assert any(m.get("requestor") == "user" and m["role"] == "tool" for m in trajectory["simulation"]["messages"])
        await score_record(record, gt, config=cfg, verifier=VERIFIER, metadata={"tau3_banking": {"task": task}})
        assert record["score"]["score"] == expected and record["score"]["status"] != "error", record["score"]
        forged = copy.deepcopy(trajectory)
        forged["simulation"]["messages"][-1]["content"] = "forged success"
        verifier = create_verifier(cfg)
        result = await asyncio.to_thread(verifier.verify, forged, gt, verifier=VERIFIER, metadata={"tau3_banking": {"task": task}})
        assert result.status == "error" and "untrusted_banking_evidence" in result.reason
        # Initial state must be rebuilt for the next sampling of the same question.
        async def stop(purpose, request):return {"role": "assistant", "content": "###STOP###"}
        second = await EpisodeRunner(BwrapBackend(cfg)).run(BankingAdapter(task), agent, sample_id="independence", broker=stop)
        assert second["trajectory"]["initial_db_hash"] == trajectory["initial_db_hash"]
        assert second["trajectory"]["final_db_hash"] == trajectory["initial_db_hash"]
    asyncio.run(main())


def test_banking_requires_simulator(tmp_path):
    async def main():
        cfg = RuntimeConfig(python=BANK_PYTHON, artifact_root=str(tmp_path), limits=Limits(memory_mb=2048, address_space_mb=65536))
        task, _ = load_task(cfg.tau_source, "task_001", "bm25")
        async def agent(q):raise AssertionError("must not reach agent")
        record = await EpisodeRunner(BwrapBackend(cfg)).run(BankingAdapter(task), agent, sample_id="no-user")
        assert record["status"] == "error" and record["error"]["code"] == "model_broker_unavailable"
    asyncio.run(main())


def test_banking_concurrent_initial_states_are_independent(tmp_path):
    async def main():
        cfg = RuntimeConfig(python=BANK_PYTHON, artifact_root=str(tmp_path), limits=Limits(max_concurrency=2, memory_mb=2048, address_space_mb=65536))
        backend = BwrapBackend(cfg)
        task, _ = load_task(cfg.tau_source, "task_001", "bm25")
        async def episode(modify):
            responses = iter(([native("apply_for_credit_card", dict(card_type="Gold Rewards Card", customer_name="Sarah Bosch", annual_income=100000, rho_bank_subscription=True), "application")] if modify else []) + [{"role": "assistant", "content": "###STOP###"}])
            async def broker(purpose, request):return next(responses)
            s = await backend.open_session("tau3_banking", broker=broker)
            try:
                await s.request("initialize", request_id="initialize", task=task, episode_id=s.episode_id)
                result = await s.request("finalize", request_id="finalize")
                return result, s.process.pid
            finally:
                await s.close_session()
        (changed, pid1), (untouched, pid2) = await asyncio.gather(episode(True), episode(False))
        assert pid1 != pid2
        assert changed["initial_db_hash"] == untouched["initial_db_hash"] == untouched["final_db_hash"]
        assert changed["final_db_hash"] != untouched["final_db_hash"]
    asyncio.run(main())
