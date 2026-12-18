import asyncio
import copy
from dataclasses import replace

import pytest
from bfcl_fixtures import row, scripted_agent
from rlvr_verifier import bfcl_metadata, RLVRVerifier, BFCLEpisodeRunner, BFCLRuntime

from rollout_environment.config import RuntimeConfig, Limits
from rollout_environment.backends import BwrapBackend
from rollout_environment.adapters.bfcl import BFCLAdapter
from rollout_environment.runner import EpisodeRunner
from rollout_environment.verifier import score_record
from rollout_environment.errors import EnvironmentError

PYTHON = "/mnt/nfs_shared/miniconda3/envs/data/bin/python"


@pytest.mark.parametrize("category", ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"])
@pytest.mark.parametrize("wrong", [False, True])
def test_four_official_categories_and_baseline(tmp_path, category, wrong):
    async def main():
        cfg = RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path))
        r = row(category)
        script = scripted_agent(category, wrong=wrong)
        captures = []
        async def generate(q):
            captures.append(copy.deepcopy(q))
            assert "ground_truth" not in q and "environment" not in q
            return script(q)
        adapter = BFCLAdapter(prompt=r["prompt"], verifier=r["verifier"], metadata=bfcl_metadata(r))
        record = await EpisodeRunner(BwrapBackend(cfg)).run(adapter, generate, sample_id=category)
        assert record["status"] == "completed", record["error"]
        await score_record(record, r["ground_truth"], config=cfg, verifier=r["verifier"], prompt=r["prompt"], metadata=bfcl_metadata(r))
        assert record["score"]["score"] == (0 if wrong else 1), record["score"]
        assert record["score"]["status"] == ("fail" if wrong else "pass")
        original = BFCLEpisodeRunner(BFCLRuntime(python=PYTHON)).run(scripted_agent(category, wrong=wrong), prompt=r["prompt"], verifier=r["verifier"], metadata=bfcl_metadata(r))
        new = record["trajectory"]
        assert {k:v for k,v in new.items() if k != "episode_id"} == {k:v for k,v in original.items() if k != "episode_id"}
        if category == "multi_turn_miss_func":
            assert len(captures[0]["tools"]) < max(len(q["tools"]) for q in captures)
        engine = RLVRVerifier(bfcl_runtime=BFCLRuntime(python=PYTHON))
        for mutation in ["feedback", "history"]:
            forged = copy.deepcopy(new)
            if mutation == "feedback":
                forged["turns"][0]["steps"][0]["tool_results"][0] = "forged"
            else:
                forged["messages"] = list(reversed(forged["messages"]))
            assert engine.verify(forged, r["ground_truth"], prompt=r["prompt"], verifier=r["verifier"], metadata=bfcl_metadata(r)).status == "error"
    asyncio.run(main())


def test_step_idempotency_and_concurrent_state(tmp_path):
    async def main():
        backend = BwrapBackend(RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path)))
        r = row("multi_turn_base")
        async def episode():
            a = BFCLAdapter(prompt=r["prompt"], verifier=r["verifier"], metadata=bfcl_metadata(r))
            s = await backend.open_session("bfcl_v4")
            try:
                q = await a.initialize(s)
                response = scripted_agent("multi_turn_base")(q)
                first = await a.step(response, request_id="modify")
                same = await a.step(response, request_id="modify")
                assert first == same and len(a.trajectory["turns"][0]["steps"]) == 1
                with pytest.raises(EnvironmentError, match="request_id_conflict"):
                    await a.step("different", request_id="modify")
                return first, s.process.pid
            finally:
                await s.close_session()
        results = await asyncio.gather(*(episode() for _ in range(4)))
        assert len({p for _, p in results}) == 4
        assert all(q == results[0][0] for q, _ in results)
    asyncio.run(main())


def test_twenty_assistant_budget_and_generation_failure(tmp_path):
    async def main():
        cfg = RuntimeConfig(python=PYTHON, artifact_root=str(tmp_path))
        r = row("multi_turn_base")
        def adapter(): return BFCLAdapter(prompt=r["prompt"], verifier=r["verifier"], metadata=bfcl_metadata(r))
        async def endless(q): return "[pwd(), pwd()]"
        record = await EpisodeRunner(BwrapBackend(cfg)).run(adapter(), endless, sample_id="budget")
        assert record["truncated"] and not record["terminated"]
        assert len(record["trajectory"]["turns"]) == 1
        assert len(record["trajectory"]["turns"][0]["steps"]) == 20
        async def broken(q): raise ConnectionError("not logged")
        record = await EpisodeRunner(BwrapBackend(cfg)).run(adapter(), broken, sample_id="broken")
        assert record["status"] == "error" and record["error"]["code"] == "model_service_error"
        assert not record["trainable"]
    asyncio.run(main())


@pytest.mark.parametrize('category', ['memory_kv','memory_vector','memory_rec_sum','web_search_base','web_search_no_snippet'])
def test_v2_agentic_protocol_is_not_a_generation_capability(category):
    # Fixtures come directly from the frozen 2026-11-03 real release.
    r=row(category)
    with pytest.raises(ValueError,match='unsupported_bfcl_agentic_environment'):
        BFCLAdapter(prompt=r['prompt'],verifier=r['verifier'],metadata=bfcl_metadata(r))


def test_v2_kind_required_before_initialization():
    import json
    r=row('multi_turn_base');spec=json.loads(r['verifier'])
    assert spec['version']=='2' and spec['params']['kind']=='multi_turn'
    assert set(json.loads(r['ground_truth']))=={'ground_truth'}
    spec['params'].pop('kind')
    with pytest.raises(ValueError,match='bfcl_kind_required'):
        BFCLAdapter(prompt=r['prompt'],verifier=spec,metadata=bfcl_metadata(r))
    spec=json.loads(r['verifier']);spec['version']='1'
    with pytest.raises(ValueError,match='unsupported_bfcl_protocol'):
        BFCLAdapter(prompt=r['prompt'],verifier=spec,metadata=bfcl_metadata(r))


def test_v2_answer_on_official_tool_episode_uses_explicit_kind(tmp_path):
    import json
    async def main():
        cfg=RuntimeConfig(python=PYTHON,artifact_root=str(tmp_path))
        r=row('multi_turn_base');spec=json.loads(r['verifier']);spec['params']['kind']='answer'
        metadata=bfcl_metadata(r)
        adapter=BFCLAdapter(prompt=r['prompt'],verifier=spec,metadata=metadata)
        async def generate(q):return scripted_agent('multi_turn_base')(q)
        backend=BwrapBackend(cfg)
        record=await EpisodeRunner(backend).run(adapter,generate,sample_id='v2-answer-on-regular-tools')
        await score_record(record,{'ground_truth':['Done']},config=cfg,verifier=spec,prompt=r['prompt'],metadata=metadata,backend=backend)
        assert record['score']['score']==1,record['score']
        assert record['score']['route']=='bfcl:answer'
        assert record['score']['details']['bfcl']['scoring_scope']=='replayed_episode_final_answer'
    asyncio.run(main())
