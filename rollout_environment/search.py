"""Host-only search providers and bounded public-web transport; no worker keys."""
import asyncio
from dataclasses import asdict, dataclass, field
import ipaddress
import json
import os
import socket
import ssl
from pathlib import Path
import time
from urllib.parse import urlsplit, urljoin

from .errors import EnvironmentError
from .util import digest


@dataclass(frozen=True)
class SearchConfig:
    provider: str = 'serpapi'
    endpoint: str = 'https://serpapi.com/search.json'
    version: str = '1'
    engine: str = 'duckduckgo'
    api_key_env: str | None = 'SERPAPI_API_KEY'
    auth_mode: str = 'query'  # query, bearer, header, none; deployment only
    auth_name: str = 'api_key'
    method: str = 'GET'
    request_fields: dict = field(default_factory=lambda: {'keywords':'q','region':'kl','max_results':'num'})
    static_parameters: dict = field(default_factory=dict)
    results_path: str = 'organic_results'
    result_fields: dict = field(default_factory=lambda: {'title':'title','link':'link','snippet':'snippet'})
    tls_ca_file: str | None = '/etc/ssl/certs/ca-certificates.crt'
    allow_private_endpoint: bool = False  # only the fixed configured provider endpoint
    concurrency: int = 4
    requests_per_second: float = 2
    max_search_requests: int = 1000
    max_fetch_requests: int = 2000
    cost_per_search: float = 0.01
    max_cost: float = 10
    timeout_seconds: float = 20
    retries: int = 2
    max_bytes: int = 2 * 1024 * 1024
    max_redirects: int = 4

    def __post_init__(self):
        if self.provider not in {'serpapi','json_http'} or self.method not in {'GET','POST'}:
            raise ValueError('unsupported_search_provider_or_method')
        if self.auth_mode not in {'query','bearer','header','none'}:
            raise ValueError('invalid_search_auth_mode')
        if self.provider == 'serpapi' and (self.engine != 'duckduckgo' or self.method != 'GET'):
            raise ValueError('serpapi_reference_requires_duckduckgo_get')
        if set(self.request_fields) != {'keywords','region','max_results'} or set(self.result_fields) != {'title','link','snippet'}:
            raise ValueError('invalid_search_field_mapping')
        for n in ['concurrency','max_search_requests','max_fetch_requests','max_bytes']:
            if type(getattr(self,n)) is not int or getattr(self,n) < 1:
                raise ValueError('invalid_search_limit:' + n)
        for n in ['requests_per_second','timeout_seconds','max_cost']:
            if not isinstance(getattr(self,n),(int,float)) or not 0 < getattr(self,n) < float('inf'):
                raise ValueError('invalid_search_limit:' + n)
        if not 0 <= self.retries <= 5 or not 0 <= self.max_redirects <= 10 or not 0 <= self.cost_per_search < float('inf'):
            raise ValueError('invalid_search_budget')
        parsed=urlsplit(self.endpoint)
        if parsed.scheme not in {'https','http'} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('search_endpoint_must_not_contain_credentials_or_query')

    def identity(self):
        body=asdict(self)
        return dict(configuration=body,fingerprint=digest(body),equivalence='official_reference_transport' if self.provider=='serpapi' else 'alternative_provider_not_official_equivalent')


def field_at(value,path):
    for key in path.split('.') if path else []:
        value=value[key]
    return value


async def public_addresses(url,*,allow_private=False):
    parsed=urlsplit(url)
    if parsed.scheme not in {'http','https'} or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError('web_url_not_allowed')
    port=parsed.port or (443 if parsed.scheme=='https' else 80)
    if not allow_private and port not in {80,443}:
        raise ValueError('web_port_not_allowed')
    answers=await asyncio.get_running_loop().getaddrinfo(parsed.hostname,port,type=socket.SOCK_STREAM)
    addresses=list(dict.fromkeys(item[4][0] for item in answers))
    if not addresses or (not allow_private and any(not ipaddress.ip_address(ip).is_global for ip in addresses)):
        raise ValueError('web_address_not_public')
    return parsed.hostname,port,addresses


class SearchBroker:
    def __init__(self,config):
        self.config=config if isinstance(config,SearchConfig) else SearchConfig(**config)
        self.slots=asyncio.Semaphore(self.config.concurrency)
        self.rate_lock=asyncio.Lock()
        self.next_request=0.0
        self.counts={'search':0,'fetch':0}
        self.cost=0.0

    @property
    def identity(self):
        return self.config.identity()

    def request_payload(self,purpose,payload):
        if purpose == 'fetch':
            return dict(method='GET',url=payload['url'],credentials='none')
        cfg=self.config
        parameters={**cfg.static_parameters,**{cfg.request_fields[k]:v for k,v in payload.items()}}
        if cfg.provider == 'serpapi':
            parameters.pop(cfg.request_fields['max_results'],None)
            parameters['engine']='duckduckgo'
        return dict(method=cfg.method,url=cfg.endpoint,
                    parameters={k:v for k,v in parameters.items() if v is not None},
                    authentication=dict(mode=cfg.auth_mode,environment_variable=cfg.api_key_env))

    async def __call__(self,purpose,payload):
        if purpose not in {'search','fetch'}:
            raise EnvironmentError('unsupported_external_purpose',purpose)
        async with self.slots:
            try:
                return await asyncio.wait_for(self.search(payload) if purpose=='search' else self.fetch(payload),
                                              self.config.timeout_seconds*(self.config.retries+1)+8)
            except EnvironmentError:
                raise
            except asyncio.TimeoutError as exc:
                raise EnvironmentError('search_timeout',purpose) from exc
            except Exception as exc:
                raise EnvironmentError('search_service_error',type(exc).__name__) from exc

    async def reserve(self,purpose):
        async with self.rate_lock:
            cfg=self.config
            limit=cfg.max_search_requests if purpose=='search' else cfg.max_fetch_requests
            if self.counts[purpose] >= limit or (purpose=='search' and self.cost+cfg.cost_per_search > cfg.max_cost+1e-9):
                raise EnvironmentError('search_cost_or_request_budget_exceeded',purpose)
            delay=max(0,self.next_request-time.monotonic())
            if delay:
                await asyncio.sleep(delay)
            self.next_request=time.monotonic()+1/cfg.requests_per_second
            self.counts[purpose]+=1
            if purpose=='search':
                self.cost+=cfg.cost_per_search

    async def request(self,url,*,purpose,method='GET',params=None,body=None,headers=None,allow_private=False):
        import aiohttp
        host,port,addresses=await public_addresses(url,allow_private=allow_private)
        class PinnedResolver(aiohttp.abc.AbstractResolver):
            async def resolve(self,hostname,port=0,family=socket.AF_UNSPEC):
                if hostname != host:
                    raise ValueError('unvalidated_redirect_host')
                return [dict(hostname=host,host=ip,port=port,family=socket.AF_INET6 if ':' in ip else socket.AF_INET,
                             proto=0,flags=socket.AI_NUMERICHOST) for ip in addresses]
            async def close(self):
                pass
        await self.reserve(purpose)
        context=ssl.create_default_context(cafile=self.config.tls_ca_file)
        connector=aiohttp.TCPConnector(resolver=PinnedResolver(),use_dns_cache=False,ssl=context)
        try:
            async with aiohttp.ClientSession(connector=connector,trust_env=False,
                    timeout=aiohttp.ClientTimeout(total=self.config.timeout_seconds)) as session:
                async with session.request(method,url,params=params,json=body,headers=headers,allow_redirects=False) as reply:
                    chunks=[]; size=0
                    async for chunk in reply.content.iter_chunked(65536):
                        size+=len(chunk)
                        if size>self.config.max_bytes:
                            raise EnvironmentError('web_response_too_large')
                        chunks.append(chunk)
                    return reply.status,dict(reply.headers),b''.join(chunks),reply.charset or 'utf-8'
        except EnvironmentError:
            raise
        except asyncio.TimeoutError as exc:
            raise EnvironmentError('search_timeout',purpose) from exc
        except Exception as exc:
            raise EnvironmentError('search_network_error',type(exc).__name__) from exc

    async def retry(self,url,**kwargs):
        for attempt in range(self.config.retries+1):
            reply=await self.request(url,**kwargs)
            if reply[0] not in {429,500,502,503,504}:
                return reply
            if attempt==self.config.retries:
                raise EnvironmentError('search_rate_limited' if reply[0]==429 else 'search_unavailable',str(reply[0]))
            await asyncio.sleep(min(2**attempt,4))

    async def search(self,payload):
        if set(payload) != {'keywords','region','max_results'}:
            raise EnvironmentError('invalid_search_broker_request')
        cfg=self.config
        parameters={**cfg.static_parameters,**{cfg.request_fields[k]:v for k,v in payload.items()}}
        if cfg.provider=='serpapi':
            parameters.pop(cfg.request_fields['max_results'],None)
            parameters['engine']='duckduckgo'
        parameters={k:v for k,v in parameters.items() if v is not None}
        headers={}
        if cfg.auth_mode != 'none':
            key=os.environ.get(cfg.api_key_env or '')
            if not key:
                raise EnvironmentError('search_credentials_unavailable',cfg.api_key_env or '')
            if cfg.auth_mode=='query': parameters[cfg.auth_name]=key
            elif cfg.auth_mode=='bearer': headers['Authorization']='Bearer '+key
            else: headers[cfg.auth_name]=key
        for attempt in range(cfg.retries+1):
            status,_,data,_=await self.request(cfg.endpoint,purpose='search',method=cfg.method,headers=headers,
                            params=parameters if cfg.method=='GET' else None,body=parameters if cfg.method=='POST' else None,
                            allow_private=cfg.allow_private_endpoint)
            try:
                result=json.loads(data) if status==200 else None
            except (ValueError,UnicodeError) as exc:
                raise EnvironmentError('search_response_schema_error') from exc
            payload_429=isinstance(result,dict) and '429' in str(result.get('error',''))
            if status in {429,500,502,503,504} or payload_429:
                if attempt==cfg.retries:
                    raise EnvironmentError('search_rate_limited' if status==429 or payload_429 else 'search_unavailable',str(status))
                await asyncio.sleep(min(2**attempt,4))
                continue
            break
        if status != 200:
            raise EnvironmentError('search_auth_error' if status in {401,403} else 'search_http_error',str(status))
        try:
            if isinstance(result,dict) and result.get('error'):
                raise EnvironmentError('search_provider_error')  # never leak provider/auth error bodies
            rows=field_at(result,cfg.results_path)
            if not isinstance(rows,list): raise ValueError()
            normalized=[]
            for row in rows:
                value={k:field_at(row,v) for k,v in cfg.result_fields.items()}
                if not all(isinstance(v,str) for v in value.values()): raise ValueError()
                normalized.append(value)
            return {'organic_results':normalized}
        except EnvironmentError:
            raise
        except (ValueError,KeyError,TypeError) as exc:
            raise EnvironmentError('search_response_schema_error') from exc

    async def fetch(self,payload):
        if set(payload) != {'url'} or not isinstance(payload['url'],str):
            raise EnvironmentError('invalid_fetch_broker_request')
        url=payload['url']
        for redirect in range(self.config.max_redirects+1):
            try:
                status,headers,data,encoding=await self.retry(url,purpose='fetch',headers={'User-Agent':'Mozilla/5.0','Accept':'text/html,text/plain,application/xhtml+xml'})
            except ValueError:
                return {'error':'URL blocked by public-web policy'}
            headers = {k.lower():v for k,v in headers.items()}
            if status in {301,302,303,307,308}:
                if redirect==self.config.max_redirects or not headers.get('location'):
                    return {'error':'Redirect limit exceeded or invalid redirect'}
                url=urljoin(url,headers['location'])
                continue
            if status in {400,403,404,410}:
                return {'error':f'HTTP {status} while fetching URL'}
            if status != 200:
                raise EnvironmentError('web_http_error',str(status))
            content_type=headers.get('content-type','').split(';')[0].strip().lower()
            if content_type not in {'text/html','text/plain','application/xhtml+xml','application/xml','text/xml'}:
                return {'error':'Unsupported public web content type'}
            return {'content':data.decode(encoding,errors='replace')}
