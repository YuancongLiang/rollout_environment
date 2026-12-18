"""Real local HTTP provider transports; public Internet is a separate acceptance."""
import asyncio
import copy
import json
import os
from pathlib import Path

import pytest
from aiohttp import web

from rollout_environment.search import SearchBroker, SearchConfig, public_addresses
from rollout_environment.errors import EnvironmentError
from rollout_environment.agentic_contract import project
from rollout_environment.adapters.agentic import AgenticAdapter
from rollout_environment.backends import BwrapBackend
from rollout_environment.config import RuntimeConfig
from rollout_environment.runner import EpisodeRunner
from rollout_environment.verifier import score_record,create_verifier
from rlvr_verifier import bfcl_metadata
from bfcl_fixtures import row

PYTHON='/mnt/nfs_shared/milu/rollout_environment/.venv-agentic/bin/python'


def call(name,**args):
    return dict(role='assistant',content=None,tool_calls=[dict(id='c',type='function',function=dict(name=name,arguments=json.dumps(args)))])


async def serve(handler):
    app=web.Application();app.router.add_route('*','/search',handler)
    runner=web.AppRunner(app);await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
    return runner,'http://127.0.0.1:'+str(site._server.sockets[0].getsockname()[1])+'/search'


@pytest.mark.parametrize('provider',['serpapi','json_http'])
@pytest.mark.parametrize('category',['web_search_base','web_search_no_snippet'])
def test_provider_real_http_worker_formatter_and_score(tmp_path,monkeypatch,provider,category):
    monkeypatch.setenv('TEST_SEARCH_KEY','secret-not-for-worker')
    async def main():
        requests=[]
        async def handler(request):
            if provider=='serpapi':
                values=dict(request.query);assert values.pop('api_key')=='secret-not-for-worker';assert values['engine']=='duckduckgo'
                requests.append(values)
                return web.json_response({'organic_results':[{'title':'First','link':'https://example.com','snippet':'private snippet'},{'title':'Second','link':'https://python.org','snippet':'second'}]})
            assert request.headers['Authorization']=='Bearer secret-not-for-worker'
            values=await request.json();requests.append(values)
            return web.json_response({'data':{'results':[{'heading':'First','url':'https://example.com','description':'private snippet'},{'heading':'Second','url':'https://python.org','description':'second'}]}})
        server,url=await serve(handler)
        config=dict(provider=provider,endpoint=url,api_key_env='TEST_SEARCH_KEY',allow_private_endpoint=True,requests_per_second=100)
        if provider=='json_http':
            config.update(method='POST',auth_mode='bearer',request_fields=dict(keywords='query',max_results='limit',region='locale'),results_path='data.results',result_fields=dict(title='heading',link='url',snippet='description'))
        broker=SearchBroker(config)
        # Only fetch transport is simulated here; search uses a real local HTTP server.
        async def combined(purpose,payload):
            if purpose=='fetch': return {'content':'<h1>Public title</h1><script>private_script</script><style>hide</style><p>Text</p>'}
            return await broker(purpose,payload)
        r=row(category);r['rollout_adapter']='bfcl_v4_agentic';task=project(r)
        cfg=RuntimeConfig(python=PYTHON,artifact_root=str(tmp_path/'runs'))
        async def model(obs):
            step=obs['step_index']
            if step==0:return call('search_engine_query',keywords='fixture query',max_results=1,region='wt-wt')
            if step in [1,2,3]:return call('fetch_url_content',url='https://example.com',mode=['raw','markdown','truncate'][step-1])
            return 'Zhang Yiming'
        try:
            record=await EpisodeRunner(BwrapBackend(cfg)).run(AgenticAdapter(task,model_identity={'run_version':'fixture-v1'},search_identity=broker.identity),model,sample_id='test-search',broker=combined)
            assert record['status']=='completed',record['error']
            steps=record['trajectory']['turns'][0]['steps']
            found=json.loads(steps[0]['tool_results'][0]);assert len(found)==1 and found[0]['title']=='First'
            assert ('body' in found[0])==(category=='web_search_base')
            assert '<h1>' in json.loads(steps[1]['tool_results'][0])['content']
            assert '# Public title' in json.loads(steps[2]['tool_results'][0])['content']
            assert json.loads(steps[3]['tool_results'][0])['content']=='Public title\nText'
            assert len(record['external_calls'])==4
            assert 'secret-not-for-worker' not in json.dumps(record)
            await score_record(record,r['ground_truth'],config=cfg,verifier=r['verifier'],prompt=r['prompt'],metadata=bfcl_metadata(r))
            assert record['score']['score']==1 and record['score']['details']['bfcl']['environment_evaluated'] is True
            assert len(requests)==1  # scoring never re-searches
            forged=copy.deepcopy(record['trajectory']);forged['external_calls'][0]['response']={'organic_results':[]}
            v=await asyncio.to_thread(create_verifier(cfg).verify,forged,r['ground_truth'],verifier=r['verifier'],prompt=r['prompt'],metadata=bfcl_metadata(r))
            assert v.status=='error'
        finally:await server.cleanup()
    asyncio.run(main())


def test_errors_no_results_budgets_and_auth(monkeypatch):
    async def main():
        attempts=0;mode='retry'
        async def handler(request):
            nonlocal attempts
            attempts+=1
            if mode=='retry' and attempts==1 or mode=='always429':return web.Response(status=429)
            if mode=='auth':return web.Response(status=401)
            if mode=='bad':return web.json_response({'organic_results':'wrong'})
            if mode=='error':return web.json_response({'error':'quota'})
            if mode=='payload429':return web.json_response({'error':'429 hourly quota'})
            if mode=='timeout':await asyncio.sleep(.2)
            return web.json_response({'organic_results':[]})
        server,url=await serve(handler)
        config=dict(endpoint=url,allow_private_endpoint=True,auth_mode='none',requests_per_second=10000,retries=1)
        payload=dict(keywords='q',region='wt-wt',max_results=10)
        try:
            b=SearchBroker(config);assert await b('search',payload)=={'organic_results':[]};assert attempts==2
            for mode,code in [('auth','search_auth_error'),('bad','search_response_schema_error'),('error','search_provider_error'),('always429','search_rate_limited'),('payload429','search_rate_limited')]:
                with pytest.raises(EnvironmentError,match=code):await SearchBroker(config)('search',payload)
            mode='timeout'
            with pytest.raises(EnvironmentError,match='search_timeout'):
                await SearchBroker({**config,'timeout_seconds':.03,'retries':0})('search',payload)
            mode='empty';b=SearchBroker({**config,'max_search_requests':1})
            assert await b('search',payload)=={'organic_results':[]}
            with pytest.raises(EnvironmentError,match='budget'):await b('search',payload)
            monkeypatch.delenv('MISSING_SEARCH_CREDENTIAL',raising=False)
            with pytest.raises(EnvironmentError,match='credentials_unavailable'):
                await SearchBroker({**config,'auth_mode':'bearer','api_key_env':'MISSING_SEARCH_CREDENTIAL'})('search',payload)
        finally:await server.cleanup()
    asyncio.run(main())


def test_ssrf_redirects_size_and_timeout(monkeypatch):
    async def main():
        for url in ['http://127.0.0.1','http://169.254.169.254','http://[::1]','http://10.0.0.1','file:///etc/passwd','http://user:pass@example.com','http://example.com:8080']:
            with pytest.raises(ValueError):await public_addresses(url)
        async def mixed(*args,**kwargs):return [(2,1,6,'',('8.8.8.8',80)),(2,1,6,'',('10.0.0.1',80))]
        loop=asyncio.get_running_loop();monkeypatch.setattr(loop,'getaddrinfo',mixed)
        with pytest.raises(ValueError):await public_addresses('http://rebind.example')
        monkeypatch.undo()
        b=SearchBroker(SearchConfig(auth_mode='none',requests_per_second=10000))
        called=[]
        async def redirect(url,**kwargs):
            called.append(url)
            if len(called)==1:return 302,{'Location':'http://127.0.0.1/admin'},b'','utf-8'
            await public_addresses(url)
        monkeypatch.setattr(b,'retry',redirect)
        assert 'error' in await b('fetch',{'url':'https://example.com'})
        assert len(called)==2
        async def huge(request):return web.Response(body=b'x'*10000)
        server,url=await serve(huge)
        try:
            b=SearchBroker(SearchConfig(auth_mode='none',max_bytes=100))
            with pytest.raises(EnvironmentError,match='response_too_large'):
                await b.request(url,purpose='fetch',allow_private=True)
        finally:await server.cleanup()
    asyncio.run(main())
