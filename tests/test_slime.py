"""Use slime's real Sample and parser, with explicit transport fixtures (no GPU)."""
import asyncio
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import pytest

from rollout_environment.models import SGLangModel


def test_sglang_native_tool_parser():
    model = SGLangModel(None, "unused", {}, tool_parser="qwen25")
    tools = [{"type": "function", "function": {"name": "f", "description": "test", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}}}]
    result = model.parse('<tool_call>\n{"name":"f","arguments":{"x":2}}\n</tool_call>', tools)
    assert result["tool_calls"][0]["function"]["name"] == "f"
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"x": 2}


def test_real_slime_sample_segments(monkeypatch, tmp_path):
    from slime.utils.types import Sample
    from bfcl_fixtures import row, scripted_agent
    import rollout_environment.slime as integration
    from rollout_environment.config import RuntimeConfig
    from rollout_environment.tokens import Generation
    # Avoid constructing slime's distributed generation state in a unit test.
    import types
    fake_state_module = types.ModuleType("slime.rollout.sglang_rollout")
    fake_state_module.GenerateState = lambda args: SimpleNamespace(tokenizer=None)
    monkeypatch.setitem(sys.modules, "slime.rollout.sglang_rollout", fake_state_module)
    script = scripted_agent("multi_turn_base")
    counter = 0
    class ActualIdsModel:
        def __init__(self, *args, **kwargs): pass
        async def __call__(self, q):
            nonlocal counter
            counter += 1
            return Generation(response=script(q), prompt_token_ids=[100, counter], output_token_ids=[7, 8],
                              output_log_probs=[-0.1, -0.2], raw_text=script(q), weight_version="student-v1")
    monkeypatch.setattr(integration, "build_generation_backend", lambda *a: ActualIdsModel())
    config = {"tool_parser": "qwen25", "bfcl_v4": {"runtime": RuntimeConfig(python="/mnt/nfs_shared/miniconda3/envs/data/bin/python", artifact_root=str(tmp_path / "runs")).as_dict()}}
    path = tmp_path / "config.json";path.write_text(json.dumps(config))
    monkeypatch.setenv("ROLLOUT_ENV_CONFIG", str(path))
    r = row("multi_turn_base");r["training_ready"] = True
    sample = Sample(index=91, group_index=3, metadata={"rollout_task": {"adapter": "bfcl_v4", "row": r}})
    args = SimpleNamespace(partial_rollout=False, sglang_router_ip="127.0.0.1", sglang_router_port=1)
    children = asyncio.run(integration.generate(args, sample, {"max_new_tokens": 20}))
    assert len(children) == 8
    assert all(isinstance(s, Sample) and s.rollout_id == 91 and s.group_index == 3 and s.reward == 1 for s in children)
    for i, s in enumerate(children):
        assert s.tokens == [100, i + 1, 7, 8]
        assert s.response_length == 2 and s.loss_mask == [1, 1]
        assert s.rollout_log_probs == [-0.1, -0.2]
        assert s.weight_versions == ["student-v1"]
        assert s.status == Sample.Status.COMPLETED
    r["training_ready"] = False
    with pytest.raises(ValueError, match="training_not_enabled"):
        asyncio.run(integration.generate(args, sample, {}))


def test_agentic_explicit_bootstrap_and_query_segments(monkeypatch,tmp_path):
    from slime.utils.types import Sample
    import types
    from rollout_environment.tokens import Generation
    from rollout_environment.config import RuntimeConfig
    from rollout_environment.release_io import ReleaseReader
    import rollout_environment.slime as integration
    import rollout_environment.agentic_slime as preparation
    fake=types.ModuleType('slime.rollout.sglang_rollout')
    fake.GenerateState=lambda args:SimpleNamespace(tokenizer=SimpleNamespace(chat_template='test-template'))
    monkeypatch.setitem(sys.modules,'slime.rollout.sglang_rollout',fake)
    reader=ReleaseReader('/mnt/nfs_shared/datasets/rl-all-version1/current')
    r=reader.read(reader.locate('memory_kv_0-customer-0'))
    r['audit']=json.loads(r['audit']);r['audit']['source_answer_record']='FORBIDDEN_SENTINEL'
    config={'run_version':'evaluation-v1','tool_parser':'qwen25','bfcl_v4_agentic':{
        'runtime':RuntimeConfig(python='/mnt/nfs_shared/milu/rollout_environment/.venv-agentic/bin/python',artifact_root=str(tmp_path/'runs')).as_dict(),
        'release_root':'/mnt/nfs_shared/datasets/rl-all-version1/current'}}
    p=tmp_path/'config.json';p.write_text(json.dumps(config));monkeypatch.setenv('ROLLOUT_ENV_CONFIG',str(p))
    args=SimpleNamespace(partial_rollout=False,sglang_router_ip='127.0.0.1',sglang_router_port=1,rollout_environment_run_version='weights-v1',hf_checkpoint='scripted-base-checkpoint')
    bootstrap_calls=[];query_calls=[]
    class Bootstrap:
        def __init__(self,*a,**k):pass
        async def __call__(self,q):
            assert 'FORBIDDEN_SENTINEL' not in json.dumps(q)
            bootstrap_calls.append(q)
            return Generation(response='Done.',prompt_token_ids=[1],output_token_ids=[2],output_log_probs=[-.2],raw_text='Done.')
    class Query:
        def __init__(self,*a,**k):pass
        async def __call__(self,q):
            assert 'FORBIDDEN_SENTINEL' not in json.dumps(q)
            query_calls.append(q)
            response='[core_memory_retrieve_all()]' if q['step_index']==0 else 'Michael'
            return Generation(response=response,prompt_token_ids=[31,q['step_index']],output_token_ids=[71,72],output_log_probs=[-.3,-.4],raw_text=response)
    monkeypatch.setattr(preparation,'build_generation_backend',lambda *a: Bootstrap());monkeypatch.setattr(integration,'build_generation_backend',lambda *a: Query())
    def sample():return Sample(index=191,group_index=3,metadata={'rollout_task':{'adapter':'bfcl_v4_agentic','row':r}})
    async def main():
        from rollout_environment.errors import EnvironmentError
        args.sglang_enable_deterministic_inference=True
        args.rollout_seed=17
        with pytest.raises(ValueError, match='explicit_current_weight_bootstrap_stage_required'):
            await integration.generate(args,sample(),{'max_new_tokens':20},evaluation=True)
        s=sample()
        ordinary=Sample(index=192,metadata={'rollout_mode':'single'})
        baselines=await preparation.prepare_agentic_samples(args,[ordinary,s,Sample(metadata={})],{'max_new_tokens':20},evaluation=True)
        assert ordinary.metadata=={'rollout_mode':'single'}
        assert len(baselines)==1 and len(bootstrap_calls)>10
        assert s.metadata['agentic_model_identity']['weights']=='scripted-base-checkpoint'
        assert s.metadata['agentic_model_identity']['generation']['sampling_params']['sampling_seed']==17
        result=await integration.generate(args,s,{'max_new_tokens':20,'sampling_seed':18},evaluation=True)
        assert result.metadata['episode_segments']==2 and len(query_calls)==2
        assert result.reward==1 and result.tokens[-2:]==[71,72] and result.loss_mask==[1,1] and result.rollout_log_probs==[-.3,-.4]
        record=json.loads(Path(s.metadata['rollout_record']).read_text())
        assert record['sample_id']==r['audit']['sample_id'] and len(record['segments'])==2
        assert record['trajectory']['query_sampling_seed']==18
        with pytest.raises(ValueError, match='explicit_current_weight_bootstrap_stage_required'):
            await integration.generate(args,s,{'max_new_tokens':21,'sampling_seed':18},evaluation=True)
        # Same weight/settings stage hits the immutable cache; no bootstrap reward or tokens duplicated.
        n=len(bootstrap_calls)
        await preparation.prepare_agentic_samples(args,[s],{'max_new_tokens':20},evaluation=True)
        assert len(bootstrap_calls)==n
        args.rollout_environment_run_version='weights-v2'
        with pytest.raises(ValueError, match='explicit_current_weight_bootstrap_stage_required'):
            await integration.generate(args,s,{'max_new_tokens':20,'sampling_seed':18},evaluation=True)
        r['training_ready']=False
        with pytest.raises(ValueError, match='training_not_enabled'):
            await integration.generate(args,sample(),{'max_new_tokens':20},evaluation=False)
        class FailedBootstrap:
            def __init__(self,*a,**k):pass
            async def __call__(self,q):raise ConnectionError('simulated model outage')
        monkeypatch.setattr(preparation,'build_generation_backend',lambda *a: FailedBootstrap())
        failed=sample()
        assert await preparation.prepare_agentic_samples(args,[failed],{'max_new_tokens':20},evaluation=True)=={}
        assert failed.metadata['agentic_bootstrap_error']['code']=='memory_bootstrap_failed'
        with pytest.raises(EnvironmentError, match='memory_bootstrap_failed'):
            await integration.generate(args,failed,{'max_new_tokens':20},evaluation=True)
    asyncio.run(main())
