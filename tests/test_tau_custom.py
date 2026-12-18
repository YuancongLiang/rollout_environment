"""Custom Banking release admission, real isolated tools and scoring (CPU only)."""
import asyncio
import copy
from dataclasses import replace
import hashlib
import json
import os
import subprocess

import pytest

from rollout_environment.adapters.tau import TauAdapter
from rollout_environment.backends import BwrapBackend
from rollout_environment.config import PROJECT, RuntimeConfig
from rollout_environment.release_io import ReleaseReader
from rollout_environment.runner import EpisodeRunner
from rollout_environment.tau_contract import project, validate_gold, official_hash, verifier_spec
from rollout_environment.tau_custom import build_registry, read_registry, registered_task
from rollout_environment.util import atomic_json, digest
from rollout_environment.verifier import score_record
from test_tau import config, message, native


@pytest.fixture(scope='module')
def custom(tmp_path_factory):
    reader = ReleaseReader('/mnt/nfs_shared/datasets/rl-all-version1/current',
                           index_key='tau_banking_selfmade_current_index')
    rows = [reader.read(loc) for loc in reader.index]
    registry = build_registry(reader.root, PROJECT / 'vendor/tau2-bench-v2.0.0')
    path = tmp_path_factory.mktemp('custom-registry') / 'registry.json'
    atomic_json(path, registry)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows, registry, path, sha


def custom_config(custom, tmp_path):
    return replace(config(tmp_path), tau_custom_registry=str(custom[2]), tau_custom_registry_sha256=custom[3])


def test_all_custom_rows_registered_and_resolve_with_pinned_runtime(custom):
    rows, registry, path, sha = custom
    assert len(rows) == len(registry['tasks']) == 99
    assert len(registry['documents']) == 218
    for row in rows:
        env = project(row)
        gt = validate_gold(row['ground_truth'], env)
        assert registered_task(env, registry) == gt['task']
        assert type(row['training_ready']) is bool
        assert 'language_context' not in env and 'binding_revision' not in env
    program = '''
from rollout_environment.tau_custom import read_registry
from rollout_environment.tau_service import TauService
import os
r=read_registry(os.environ['TAU_CUSTOM_REGISTRY'],os.environ['TAU_CUSTOM_REGISTRY_SHA256'])
s=TauService(None)
for entry in r['tasks'].values():
    env=dict(entry['environment'],seed=300)
    e,loaded,task,context,raw=s._load(env)
    assert context.canonical_task_id == task.id
    assert raw == entry['ground_truth']['task']
print(len(r['tasks']))
'''
    result = subprocess.run([str(PROJECT / '.venv-tau-v2/bin/python'), '-c', program],
        env=dict(os.environ, PYTHONPATH=str(PROJECT)+':'+str(PROJECT/'vendor/tau2-bench-v2.0.0/src'),
                 TAU2_DATA_DIR=str(PROJECT/'vendor/tau2-bench-v2.0.0/data'),
                 TAU_CUSTOM_REGISTRY=str(path), TAU_CUSTOM_REGISTRY_SHA256=sha,
                 LITELLM_LOCAL_MODEL_COST_MAP='True', CUDA_VISIBLE_DEVICES=''),
        capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '99'


def test_custom_rejects_tampering_and_bad_config(custom, tmp_path):
    rows, registry, path, sha = custom
    env = project(rows[0])
    assert read_registry(path, sha) == registry
    with pytest.raises(ValueError, match='integrity_error'):
        read_registry(path, '0'*64)
    with pytest.raises(ValueError, match='required_together'):
        RuntimeConfig(tau_custom_registry=str(path))
    for mutate in ('source_revision', 'projection', 'unknown', 'initial_state'):
        bad = copy.deepcopy(env)
        if mutate == 'source_revision':
            bad['task_source']['source_revision'] = '0'*64
        elif mutate == 'unknown':
            bad['task']['id'] = bad['task_source']['task_id'] = 'unregistered'
        elif mutate == 'initial_state':
            bad['task']['initial_state'] = None
        else:
            bad['task']['user_scenario']['instructions'] = 'Forged scenario'
        bad['generation_task_sha256'] = digest(bad['task'])
        with pytest.raises(ValueError, match='not_registered|binding_mismatch'):
            registered_task(bad, registry)
    bad_gt = json.loads(rows[0]['ground_truth'])
    bad_gt['source_revision'] = '0'*64
    with pytest.raises(ValueError, match='ground_truth_mismatch'):
        validate_gold(bad_gt, env)
    async def main():
        async def agent(q):
            raise AssertionError('must reject before candidate generation')
        rec = await EpisodeRunner(BwrapBackend(config(tmp_path))).run(TauAdapter(env), agent, sample_id='unregistered')
        assert rec['status'] == 'error' and 'registry_not_configured' in rec['error']['detail']
    asyncio.run(main())


@pytest.mark.parametrize('task_id,correct,verdict,expected', [
    ('train_banking_001', True, True, 1),
    ('train_banking_001', False, True, 0),
    ('train_banking_001', True, False, 0),
    ('train_banking_001', True, None, None),
    ('train_banking_004', True, True, 1),
    ('train_banking_004', False, True, 0),
])
def test_real_custom_tools_and_public_scoring(custom, tmp_path, task_id, correct, verdict, expected):
    async def main():
        row = next(r for r in custom[0] if project(r)['task']['id'] == task_id)
        env = project(row)
        gt = json.loads(row['ground_truth'])
        cfg = custom_config(custom, tmp_path)
        user_calls = 0
        steps = 0
        judges = []
        async def broker(p, q):
            nonlocal user_calls
            if p == 'evaluator':
                assert q['response_format'] == {'type': 'json_object'}
                judges.append(q)
                checks = [] if verdict is None else [dict(expectedOutcome=x, metExpectation=verdict,
                    reasoning='scripted transport control') for x in gt['task']['evaluation_criteria']['nl_assertions']]
                return message(json.dumps(dict(results=checks)))
            assert 'evaluation_criteria' not in json.dumps(q) and 'response_format' not in q
            user_calls += 1
            if user_calls == 1:
                assert any(' '.join(env['task']['user_scenario']['instructions'].split()) in ' '.join((m.get('content') or '').split())
                           for m in q['messages'])
                return message('Please help me with my banking request.')
            if task_id == 'train_banking_001' and user_calls == 2:
                args = copy.deepcopy(gt['task']['evaluation_criteria']['actions'][0]['arguments'])
                if not correct:
                    args['card_type'] = 'Bronze Rewards Card'
                return native('apply_for_credit_card', args, 'application')
            return message('###STOP###')
        async def agent(q):
            nonlocal steps
            steps += 1
            serialized = json.dumps(q, ensure_ascii=False)
            assert 'evaluation_criteria' not in serialized and 'annotations' not in serialized
            assert not any(' '.join(env['task']['user_scenario']['instructions'].split()) in ' '.join((m.get('content') or '').split())
                           for m in q['messages'])
            assert gt['task']['evaluation_criteria']['nl_assertions'][0] not in serialized
            if task_id == 'train_banking_004':
                if correct and steps == 1:
                    a = gt['task']['evaluation_criteria']['actions'][0]
                    return native(a['name'], a['arguments'], 'transfer')
                return message('Please continue.')
            if steps == 1:
                return native('KB_search', {'query': 'Gold Rewards Card cashback annual fee'}, 'search')
            assert any(m['role'] == 'tool' and 'Gold' in m['content'] for m in q['messages'])
            return message('Please apply for the recommended card.')
        backend = BwrapBackend(cfg)
        rec = await EpisodeRunner(backend).run(TauAdapter(env), agent, sample_id='custom-control', broker=broker)
        assert rec['status'] == 'completed', rec['error']
        await score_record(rec, gt, config=cfg, verifier=verifier_spec(env),
                           metadata={'tau_bench': {'environment': env}}, broker=broker)
        if expected is None:
            assert rec['status'] == 'error' and not rec['trainable'], rec['score']
        else:
            assert rec['score']['status'] != 'error', rec['score']
            assert rec['score']['score'] == expected, rec['score']
            assert rec['score']['details']['task_source'] == env['task_source']
        assert judges
        if task_id == 'train_banking_001' and correct and verdict is True:
            # Rehashing forged evaluation criteria must not replace registered GT.
            forged = copy.deepcopy(gt)
            forged['task']['evaluation_criteria']['actions'] = []
            forged['task_sha256'] = official_hash(forged['task'])
            session = await backend.open_session('tau_bench', broker=broker)
            try:
                with pytest.raises(Exception, match='ground_truth_not_registered_task'):
                    await session.request('score', request_id='forged-gt', trajectory=rec['trajectory'], ground_truth=forged)
            finally:
                await session.close_session()
            session = await backend.open_session('tau_bench', broker=broker)
            try:
                trajectory = copy.deepcopy(rec['trajectory'])
                trajectory['simulation']['language_context']['task_sha256'] = '0'*64
                with pytest.raises(Exception, match='language_context_binding_mismatch'):
                    await session.request('score', request_id='forged-context', trajectory=trajectory, ground_truth=gt)
            finally:
                await session.close_session()
    asyncio.run(main())


def test_custom_slime_route_tokens_and_readiness(custom, tmp_path, monkeypatch):
    import sys
    import types
    from types import SimpleNamespace
    from rollout_environment.tokens import Generation
    import rollout_environment.slime as integration
    from slime.utils.types import Sample
    fake = types.ModuleType('slime.rollout.sglang_rollout')
    fake.GenerateState = lambda args: SimpleNamespace(tokenizer=None)
    monkeypatch.setitem(sys.modules, 'slime.rollout.sglang_rollout', fake)
    row = copy.deepcopy(custom[0][0])
    gt = json.loads(row['ground_truth'])
    class Candidate:
        def __init__(self, *args, **kwargs):
            pass
        async def __call__(self, q):
            return Generation(response=message('Please apply for the Gold Rewards Card.'), raw_text='Apply for Gold.',
                              prompt_token_ids=[11, 12], output_token_ids=[21, 22], output_log_probs=[-.1, -.2])
    class Broker:
        def __init__(self, **kwargs):
            self.n = 0
        async def __call__(self, purpose, q):
            if purpose == 'evaluator':
                return message(json.dumps({'results': [dict(expectedOutcome=x, metExpectation=True, reasoning='control')
                    for x in gt['task']['evaluation_criteria']['nl_assertions']]}))
            self.n += 1
            if self.n == 1:
                return message('Please help me choose a credit card.')
            if self.n == 2:
                return native('apply_for_credit_card', gt['task']['evaluation_criteria']['actions'][0]['arguments'])
            return message('###STOP###')
    monkeypatch.setattr(integration, 'build_generation_backend', lambda *a, **kw: Candidate())
    monkeypatch.setattr(integration, 'ModelBroker', Broker)
    cfg = custom_config(custom, tmp_path / 'runs')
    path = tmp_path / 'deployment.json'
    atomic_json(path, {'tool_parser': 'qwen25', 'tau_bench': {'runtime': cfg.as_dict(),
        'user_model': {'base_url': 'http://unused', 'model': 'simulated'},
        'evaluator_model': {'base_url': 'http://unused', 'model': 'simulated'}}})
    monkeypatch.setenv('ROLLOUT_ENV_CONFIG', str(path))
    args = SimpleNamespace(partial_rollout=False, sglang_router_ip='localhost', sglang_router_port=1)
    def sample():
        return Sample(index=22, group_index=3, metadata={'rollout_task': {'adapter': 'tau_bench', 'row': row}})
    async def main():
        row['training_ready'] = False
        with pytest.raises(ValueError, match="training_not_enabled"):
            await integration.generate(args, sample(), {}, evaluation=False)
        # Explicit test-only admission; never rewrite the published Parquet.
        row['training_ready'] = True
        children = await integration.generate(args, sample(), {}, evaluation=False)
        assert isinstance(children, list) and children
        for child in children:
            assert child.tokens == [11, 12, 21, 22]
            assert child.loss_mask == [1, 1] and child.rollout_log_probs == [-.1, -.2]
            assert child.reward == 1
    asyncio.run(main())
