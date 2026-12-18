"""Real CPU/bwrap v2 orchestration with explicit scripted model callbacks."""
import asyncio
import copy
import json
from pathlib import Path
import pytest
from rollout_environment.config import RuntimeConfig, Limits, PROJECT
from rollout_environment.release_io import ReleaseReader
from rollout_environment.tau_contract import project, validate_gold, verifier_spec, COMMIT
from rollout_environment.adapters.tau import TauAdapter
from rollout_environment.backends import BwrapBackend
from rollout_environment.runner import EpisodeRunner
from rollout_environment.verifier import score_record, create_verifier

@pytest.fixture(scope='module')
def rows():
    r = ReleaseReader('/mnt/nfs_shared/datasets/rl-all-version1/current', index_key='tau_bench_current_index')
    return [r.read(loc) for loc in r.index]


def config(tmp_path, **limits):
    return RuntimeConfig(python=str(PROJECT/'.venv-tau-v2/bin/python'), artifact_root=str(tmp_path),
        limits=Limits(memory_mb=3072, address_space_mb=65536, request_seconds=120, **limits))


def select(rows, language, domain, task_id=None):
    return next(r for r in rows if (e := json.loads(r['environment']))['language']==language and
                e['domain']==domain and (task_id is None or e['task']['id']==task_id))


def message(content):
    return dict(role='assistant',content=content)


def native(name, args, ident='tool'):
    return dict(role='assistant', content=None, tool_calls=[dict(id=ident,type='function',
        function=dict(name=name,arguments=json.dumps(args)))])


def test_all_current_rows_and_cross_checks(rows):
    from collections import Counter
    assert len(rows)==622
    counts=Counter()
    for row in rows:
        env=project(row);validate_gold(row['ground_truth'],env)
        counts[env['language']]+=1
        assert type(row['training_ready']) is bool
        alternate=copy.deepcopy(row);alternate['source']='tau1/tau3'
        assert project(alternate)==env
    assert counts=={'en':375,'zh':247}
    row=copy.deepcopy(rows[0]);row['sub-domain']='telecom'
    with pytest.raises(ValueError,match='domain_mismatch'):project(row)
    row=copy.deepcopy(rows[0]);env=json.loads(row['environment']);env['task']['evaluation_criteria']={};row['environment']=env
    with pytest.raises(ValueError,match='generation_task'):project(row)
    row=copy.deepcopy(rows[0]);row['prompt']=[{'role':'user','content':row['dedup_prompt']}]
    with pytest.raises(ValueError,match='dynamic_prompt'):project(row)


@pytest.mark.parametrize('language',['en','zh'])
@pytest.mark.parametrize('domain',['airline','retail','telecom','banking_knowledge'])
def test_eight_official_cells(rows,tmp_path,language,domain):
    async def main():
        env=project(select(rows,language,domain));calls=[];observations=[]
        async def broker(p,q):
            assert p=='user';calls.append(q)
            assert 'evaluation_criteria' not in json.dumps(q)
            return message(('你好，我需要帮助。' if language=='zh' else 'Hello, I need help.') if len(calls)==1 else '###STOP###')
        async def agent(q):
            observations.append(q)
            assert 'evaluation_criteria' not in json.dumps(q)
            assert env['task']['user_scenario'] not in q['messages']
            return message('好的。' if language=='zh' else 'Okay.')
        backend=BwrapBackend(config(tmp_path))
        rec=await EpisodeRunner(backend).run(TauAdapter(env),agent,sample_id='cells',broker=broker)
        assert rec['status']=='completed',rec['error']
        assert rec['source_commit']==COMMIT and rec['terminated']
        assert observations and observations[0]['tools']
        assert rec['trajectory']['initial_db_hash']==rec['trajectory']['final_db_hash']
        if domain=='telecom':assert calls[0]['tools'] and rec['trajectory']['final_user_state'] is not None
        if domain=='banking_knowledge':assert any(t['function']['name']=='KB_search' for t in observations[0]['tools'])
        assert not any(t['function']['name']=='run' for t in observations[0]['tools'])
    asyncio.run(main())


@pytest.mark.parametrize('card,expected',[('Gold Rewards Card',1),('Bronze Rewards Card',0)])
def test_banking_v2_real_tools_and_public_score(rows,tmp_path,card,expected):
    from rollout_environment.models import SGLangModel
    from rollout_environment.tau_verifier import validate_trajectory
    async def main():
        row=select(rows,'en','banking_knowledge','task_001');env=project(row);cfg=config(tmp_path)
        user=iter([message('I need a cashback card and have a Rho-Bank+ subscription.'),
            native('apply_for_credit_card',dict(card_type=card,customer_name='Sarah Bosch',annual_income=100000,rho_bank_subscription=True),'application'),message('###STOP###')])
        async def broker(p,q):
            assert p=='user';return next(user)
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [11, 12]
            def encode(self, *args, **kwargs):
                raise AssertionError('Generated targets must not be re-tokenized')
        steps=0
        async def post(url, payload):
            nonlocal steps
            steps+=1
            text = ('<tool_call>\n' + json.dumps({'name':'KB_search','arguments':{
                'query':'Gold Rewards Card cashback annual fee Rho-Bank+'}}) + '\n</tool_call>'
                if steps <= 2 else 'Apply for '+card)
            return {'text':text,'meta_info':{'output_token_logprobs':[[-.1,21,None],[-.2,22,None]],
                'completion_tokens':2,'finish_reason':{'type':'stop'},'weight_version':17}}
        agent=SGLangModel(Tokenizer(),'unused',{'max_new_tokens':32},tool_parser='qwen25',post=post)
        rec=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(env),agent,sample_id='banking-control',broker=broker)
        assert rec['status']=='completed',rec['error']
        assert steps==3
        messages=rec['trajectory']['simulation']['messages']
        calls=[c for m in messages if m['role']=='assistant' for c in m.get('tool_calls') or []]
        assert len(calls)==2 and calls[0]['id']!=calls[1]['id']
        for c in calls:
            assert any(m['role']=='tool' and m['id']==c['id'] and 'Gold' in m['content'] for m in messages)
        assert all(s['output_token_ids']==[21,22] and s['output_log_probs']==[-.1,-.2]
                   and s['loss_mask']==[1,1] and s['weight_version']=='17' for s in rec['segments'])
        assert rec['trajectory']['initial_db_hash']!=rec['trajectory']['final_db_hash']
        await score_record(rec,row['ground_truth'],config=cfg,verifier=verifier_spec(env),metadata={'tau_bench':{'environment':env}})
        assert rec['score']['status']!='error',rec['score']
        assert rec['score']['score']==expected
        duplicate=copy.deepcopy(rec['trajectory'])
        for m in duplicate['simulation']['messages']:
            for c in m.get('tool_calls') or []:
                if c['id']==calls[1]['id']:c['id']=calls[0]['id']
            if m['role']=='tool' and m['id']==calls[1]['id']:m['id']=calls[0]['id']
        with pytest.raises(ValueError,match='invalid_tau_tool_call'):
            validate_trajectory(duplicate,env)
        engine=create_verifier(cfg)
        forged=copy.deepcopy(rec['trajectory']);forged['simulation']['messages'][-1]['content']='forged'
        result=await asyncio.to_thread(engine.verify,forged,row['ground_truth'],verifier=verifier_spec(env),metadata={'tau_bench':{'environment':env}})
        assert result.status=='error'
    asyncio.run(main())


@pytest.mark.parametrize('verdict',[True,False,None,'fenced','http_error'])
def test_nl_judge_positive_negative_malformed(rows,tmp_path,verdict):
    from aiohttp import web
    from rollout_environment.models import ChatConfig, ChatModel, ModelBroker
    async def main():
        row=select(rows,'en','retail','24');env=project(row);cfg=config(tmp_path)
        gt=json.loads(row['ground_truth']);n=0;requests=[]
        async def completion(request):
            nonlocal n
            q=await request.json();requests.append(q)
            if q['model']=='evaluator':
                assert q['response_format']=={'type':'json_object'}
                if verdict=='http_error':
                    return web.json_response({'error':'Unsupported response_format'},status=400)
                results=[] if verdict is None else [dict(expectedOutcome=x,metExpectation=True if isinstance(verdict,str) else verdict,reasoning='scripted transport control') for x in gt['task']['evaluation_criteria']['nl_assertions']]
                content=json.dumps({'results':results})
                if verdict=='fenced':content='```json\n'+content+'\n```'
            else:
                assert q['model']=='user' and 'response_format' not in q
                n+=1
                content='What materials are the two t-shirts made of?' if n==1 else '###STOP###'
            return web.json_response({'model':q['model'],'choices':[{'index':0,'message':message(content),'finish_reason':'stop'}],
                                      'usage':{'prompt_tokens':0,'completion_tokens':0,'total_tokens':0}})
        app=web.Application();app.router.add_post('/v1/chat/completions',completion)
        server=web.AppRunner(app);await server.setup()
        site=web.TCPSite(server,'127.0.0.1',0);await site.start()
        url=f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1'
        broker=ModelBroker(user=ChatModel(ChatConfig(base_url=url,model='user')),
                           evaluator=ChatModel(ChatConfig(base_url=url,model='evaluator')))
        async def agent(q):return message('The two t-shirts are made of polyester and cotton.')
        try:
            rec=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(env),agent,sample_id='nl-control',broker=broker)
            assert rec['status']=='completed',rec['error']
            await score_record(rec,gt,config=cfg,verifier=verifier_spec(env),metadata={'tau_bench':{'environment':env}},broker=broker)
        finally:
            await server.cleanup()
        judges=[r for r in requests if r['model']=='evaluator']
        assert len(judges)==1  # No silent fallback or retry without JSON mode.
        if verdict is None or isinstance(verdict,str):
            assert rec['status']=='error' and not rec['trainable'],rec['score']
        else:
            assert rec['score']['status']!='error',rec['score']
            assert rec['score']['score']==int(verdict)
            recorded=rec['score']['details']['tau_bench']['judge_calls'][0]['request']
            assert recorded['response_format']=={'type':'json_object'}
            assert judges[0]['messages']==recorded['messages']
    asyncio.run(main())


def test_reject_binding_and_missing_simulator(rows,tmp_path):
    async def main():
        env=project(rows[0]);cfg=config(tmp_path)
        async def agent(q):raise AssertionError('no candidate invocation expected')
        bad=copy.deepcopy(env);bad['binding_revision']='invalid'
        rec=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(bad),agent,sample_id='bad-binding')
        assert rec['status']=='error' and 'binding_revision' in rec['error']['detail']
        rec=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(env),agent,sample_id='no-user')
        assert rec['status']=='error' and rec['error']['code']=='model_broker_unavailable'
    asyncio.run(main())


@pytest.mark.parametrize('domain,task_id',[('airline','11'),('telecom',None)])
@pytest.mark.parametrize('correct',[True,False])
def test_official_reference_controls(rows,tmp_path,domain,task_id,correct):
    """GT is used only by this explicit offline test oracle, never production generation."""
    async def main():
        row=select(rows,'en',domain,task_id);env=project(row);gt=json.loads(row['ground_truth']);cfg=config(tmp_path)
        actions=gt['task']['evaluation_criteria']['actions'];position=0;judges=[]
        assert actions
        async def broker(p,q):
            nonlocal position
            if p=='evaluator':
                judges.append(q)
                return message(json.dumps({'reasoning':'scripted semantic transport control','met':correct}))
            if correct and position<len(actions) and actions[position]['requestor']=='user':
                a=actions[position];position+=1;return native(a['name'],a['arguments'],'user-'+str(position))
            return message('###STOP###' if position>=len(actions) or not correct else 'Please help with this request.')
        async def agent(q):
            nonlocal position
            if correct and position<len(actions) and actions[position]['requestor']=='assistant':
                a=actions[position];position+=1;return native(a['name'],a['arguments'],'agent-'+str(position))
            return message('Please continue.')
        rec=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(env),agent,sample_id='reference-control',broker=broker)
        assert rec['status']=='completed',rec['error']
        await score_record(rec,gt,config=cfg,verifier=verifier_spec(env),metadata={'tau_bench':{'environment':env}},broker=broker)
        assert rec['score']['status']!='error',rec['score']
        assert rec['score']['score']==int(correct),rec['score']
        if domain=='airline':assert judges  # actual official semantic-judge transport
        if domain=='telecom' and correct:
            tr=rec['trajectory'];assert tr['initial_user_db_hash']!=tr['final_user_db_hash']
            assert any(m.get('requestor')=='user' and m['role']=='tool' for m in tr['simulation']['messages'])
    asyncio.run(main())


def test_tau_slime_segments_admission_and_evaluator_outage(rows,tmp_path,monkeypatch):
    import sys,types
    from types import SimpleNamespace
    from rollout_environment.tokens import Generation
    import rollout_environment.slime as integration
    from slime.utils.types import Sample
    fake=types.ModuleType('slime.rollout.sglang_rollout')
    fake.GenerateState=lambda args:SimpleNamespace(tokenizer=None)
    monkeypatch.setitem(sys.modules,'slime.rollout.sglang_rollout',fake)
    class Candidate:
        def __init__(self,*a,**kw):pass
        async def __call__(self,q):
            return Generation(response=message('The shirts use polyester and cotton.'),raw_text='The shirts use polyester and cotton.',
                prompt_token_ids=[11,12],output_token_ids=[21,22],output_log_probs=[-.1,-.2])
    monkeypatch.setattr(integration,'build_generation_backend',lambda *a, **kw: Candidate())
    row=copy.deepcopy(select(rows,'en','retail','24'));outage=False
    row['training_ready']=False
    class Broker:
        def __init__(self,**kw):self.n=0
        async def __call__(self,p,q):
            if p=='evaluator':
                if outage:raise ConnectionError('simulated unavailable judge')
                gt=json.loads(row['ground_truth'])
                return message(json.dumps({'results':[dict(expectedOutcome=x,metExpectation=True,reasoning='control') for x in gt['task']['evaluation_criteria']['nl_assertions']]}))
            self.n+=1;return message('What are the materials?' if self.n==1 else '###STOP###')
    monkeypatch.setattr(integration,'ModelBroker',Broker)
    cfg=config(tmp_path/'runs');deployment={'tool_parser':'qwen25','tau_bench':{'runtime':cfg.as_dict(),'user_model':dict(base_url='http://unused',model='simulated'),'evaluator_model':dict(base_url='http://unused',model='simulated')}}
    path=tmp_path/'deployment.json';path.write_text(json.dumps(deployment));monkeypatch.setenv('ROLLOUT_ENV_CONFIG',str(path))
    args=SimpleNamespace(partial_rollout=False,sglang_router_ip='localhost',sglang_router_port=1)
    def sample():return Sample(index=22,group_index=3,metadata={'rollout_task':{'adapter':'tau_bench','row':row}})
    async def main():
        nonlocal outage
        from rollout_environment.errors import EnvironmentError
        s=sample()
        result=await integration.generate(args,s,{},evaluation=True)
        assert result.metadata['episode_segments']==1 and result.tokens==[11,12,21,22]
        assert result.loss_mask==[1,1] and result.rollout_log_probs==[-.1,-.2] and result.reward==1
        record=json.loads(Path(s.metadata['rollout_record']).read_text());assert record['sample_id']==json.loads(row['audit'])['sample_id']
        with pytest.raises(ValueError, match="training_not_enabled"):
            await integration.generate(args,sample(),{},evaluation=False)
        outage=True
        failed=sample()
        with pytest.raises(EnvironmentError, match='verification_error'):
            await integration.generate(args,failed,{},evaluation=True)
        assert failed.remove_sample and failed.status==Sample.Status.ABORTED
        assert json.loads(Path(failed.metadata['rollout_record']).read_text())['score']['status']=='error'
    asyncio.run(main())


def test_tau_truncation_and_concurrent_user_state(rows,tmp_path):
    async def main():
        env=project(select(rows,'en','telecom'));cfg=config(tmp_path/'truncated',max_agent_steps=1)
        async def user(p,q):return message('Please continue helping.')
        async def agent(q):return message('Please continue.')
        rec=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(env),agent,sample_id='truncated',broker=user)
        assert rec['status']=='truncated' and rec['truncated'],rec['error']
        row=select(rows,'en','telecom')
        await score_record(rec,row['ground_truth'],config=cfg,verifier=verifier_spec(env),metadata={'tau_bench':{'environment':env}})
        assert rec['score']['score']==0 and rec['score']['status']=='fail'
        backend=BwrapBackend(config(tmp_path/'concurrent',max_concurrency=2))
        async def episode(change):
            n=0
            async def broker(p,q):
                nonlocal n
                n+=1
                if change and n==1:return native('toggle_airplane_mode',{},'toggle')
                return message('###STOP###')
            rec=await EpisodeRunner(backend).run(TauAdapter(env),agent,sample_id='independent',broker=broker)
            assert rec['status']=='completed',rec['error']
            return rec
        changed,untouched=await asyncio.gather(episode(True),episode(False))
        a,b=changed['trajectory'],untouched['trajectory']
        assert changed['runtime']['pid']!=untouched['runtime']['pid']
        assert a['initial_user_db_hash']==b['initial_user_db_hash']==b['final_user_db_hash']
        assert a['final_user_db_hash']!=b['final_user_db_hash']
    asyncio.run(main())


def test_nl_truncation_does_not_require_judge(rows,tmp_path):
    async def main():
        row=select(rows,'en','retail','24');env=project(row);cfg=config(tmp_path,max_agent_steps=1)
        async def user(p,q):
            assert p=='user';return message('What material are the shirts made of?')
        async def agent(q):return message('I will check.')
        record=await EpisodeRunner(BwrapBackend(cfg)).run(TauAdapter(env),agent,sample_id='nl-truncated',broker=user)
        assert record['status']=='truncated',record['error']
        await score_record(record,row['ground_truth'],config=cfg,verifier=verifier_spec(env),metadata={'tau_bench':{'environment':env}})
        assert record['score']['status']=='fail' and record['score']['score']==0,record['score']
    asyncio.run(main())
