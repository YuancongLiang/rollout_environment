"""Explicit candidate bootstrap scheduling; immutable application snapshots."""
import asyncio
import copy
import fcntl
import json
import os
from pathlib import Path
import time

from .agentic_contract import dependencies
from .config import BFCL_COMMIT
from .evidence import EvidenceSigner
from .errors import EnvironmentError
from .util import atomic_json, digest


def memory_identity(task,model_identity,embedding_identity):
    dependencies_lock=json.loads(Path(__file__).with_name('agentic-dependencies.lock.json').read_text())
    return dict(source_commit=BFCL_COMMIT, runtime_dependencies_sha256=digest(dependencies_lock),
                backend=task['environment']['memory_backend'],
                scenario=task['environment']['scenario'],
                chain_sha256=task['interaction']['memory_prerequisites']['ordered_chain_sha256'],
                model=copy.deepcopy(model_identity),embedding=embedding_identity,
                prompt_protocol='official_add_memory_instruction_system_prompt_v1')


def validate_baseline(baseline,task,model_identity):
    if not isinstance(baseline,dict) or baseline.get('schema') != 'bfcl_memory_baseline_v1' or baseline.get('complete') is not True:
        raise ValueError('memory_baseline_missing_or_incomplete')
    identity=baseline['identity']
    if identity != memory_identity(task,model_identity,identity.get('embedding')):
        raise ValueError('memory_baseline_identity_mismatch')
    if baseline.get('cache_key') != digest(identity) or digest(baseline['snapshot']) != baseline['snapshot_sha256']:
        raise ValueError('memory_baseline_hash_mismatch')


class MemoryPreparer:
    """Call once per batch/run; repeated same-chain requests coalesce under flock.

    Bootstrap records have no score. Only a completed full chain is published.
    All model calls use the caller's current candidate, with fresh session history.
    """
    def __init__(self,backend,reader,*,cache_root=None):
        self.backend,self.reader=backend,reader
        self.root=Path(cache_root or Path(backend.config.artifact_root)/'memory-cache')
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.signer=EvidenceSigner(backend.config.artifact_root)

    def embedding_identity(self,task):
        if task['environment']['memory_backend'] != 'vector':
            return None
        from .assets import embedding_lock
        return embedding_lock(self.backend.config)

    async def prepare(self,task,generate,*,model_identity,require_tokens=False):
        from .adapters.agentic import AgenticAdapter
        from .runner import EpisodeRunner
        if not all(k in model_identity for k in ('run_version','weights','generation')) or not model_identity['run_version']:
            raise ValueError('bootstrap_model_generation_identity_required')
        chain=dependencies(self.reader,task)
        identity=memory_identity(task,model_identity,self.embedding_identity(task))
        key=digest(identity); path=self.root/(key+'.json')
        lock=os.open(self.root/(key+'.lock'),os.O_CREAT|os.O_RDWR,0o600)
        started=time.monotonic()
        try:
            while True:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); break
                except BlockingIOError:
                    if time.monotonic()-started > self.backend.config.limits.episode_seconds*len(chain):
                        raise EnvironmentError('memory_preparation_queue_timeout')
                    await asyncio.sleep(0.1)
            if path.exists():
                value=json.loads(path.read_text())
                self.signer.verify(value)
                validate_baseline(value,task,model_identity)
                if value['identity'] != identity:
                    raise ValueError('memory_cache_configuration_mismatch')
                return value
            snapshot=None; records=[]
            for i,entry in enumerate(chain):
                bootstrap=copy.deepcopy(task)
                bootstrap['source_id']=entry['id']
                bootstrap['prompt']=copy.deepcopy(entry['turns'][0])
                bootstrap['tools']=copy.deepcopy(entry['tools'])
                bootstrap['interaction']['turns']=copy.deepcopy(entry['turns'])
                bootstrap['task_hash']=digest(dict(chain=identity,entry=entry))
                adapter=AgenticAdapter(bootstrap,model_identity=model_identity,bootstrap=True,
                                      baseline=None if i==0 else {'snapshot':snapshot})
                record=await EpisodeRunner(self.backend).run(adapter,generate,sample_id=entry['id'],require_tokens=require_tokens)
                records.append(dict(id=entry['id'],artifact=record['artifact'],status=record['status'],
                                    elapsed_seconds=record['elapsed_seconds'],model_calls=len(record['model_calls']),
                                    output_tokens=sum(len(s['output_token_ids']) for s in record['segments'])))
                if record['status'] != 'completed' or not record['trajectory']['completed']:
                    raise EnvironmentError('memory_bootstrap_failed',record['artifact'])
                snapshot=record['trajectory']['snapshot']
            value=self.signer.sign(dict(schema='bfcl_memory_baseline_v1',complete=True,identity=identity,
                cache_key=key,snapshot=snapshot,snapshot_sha256=digest(snapshot),checkpoints=records,
                elapsed_seconds=time.monotonic()-started,bootstrap_reward_policy='no_query_reward'))
            atomic_json(path,value)
            path.chmod(0o400)
            return value
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
            os.close(lock)

    async def prepare_many(self,tasks,generate,*,model_identity,require_tokens=False):
        groups={}
        for task in tasks:
            if task['category'].startswith('memory_'):
                key=(task['category'],task['environment']['scenario'],task['interaction']['memory_prerequisites']['ordered_chain_sha256'])
                groups[key]=task
        # Bound preparation chains too: no thousands of workers waiting for slots.
        slots=asyncio.Semaphore(self.backend.config.limits.max_concurrency)
        async def one(task):
            async with slots:
                baseline=await self.prepare(task,generate,model_identity=model_identity,require_tokens=require_tokens)
                return baseline['identity']['chain_sha256'],baseline
        return dict(await asyncio.gather(*(one(t) for t in groups.values())))
