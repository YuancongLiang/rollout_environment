"""Explicit pre-rollout stage for slime; bootstrap tokens never become Samples."""
import asyncio
import copy
import json
from pathlib import Path

from .agentic_contract import project
from .config import RuntimeConfig
from .memory import MemoryPreparer
from .generation import build_generation_backend
from .release_io import ReleaseReader
from .util import digest


def model_identity(args,sampling_params,deployment,tokenizer,*,evaluation=False):
    version=getattr(args,'rollout_environment_run_version',None)
    if not version:
        if not evaluation:
            raise ValueError('fresh_candidate_weight_run_version_required_each_iteration')
        version=deployment['run_version']
    return dict(run_version=str(version),weights=str(getattr(args,'hf_checkpoint',None) or getattr(args,'model_name_or_path','candidate')),
        generation=dict(sampling_params=copy.deepcopy(sampling_params),tool_parser=deployment.get('tool_parser'),
            backend_config_sha256=digest(deployment.get('generation', {'backend':'sglang'})),
            template_kwargs=deployment.get('chat_template_kwargs',{}),
            context_length=getattr(args,'rollout_max_context_len',None),
            chat_template_sha256=digest(getattr(tokenizer,"chat_template",None))))


def with_bootstrap_seed(args, params):
    seed = getattr(args, "rollout_seed", None)
    if (getattr(args, "sglang_enable_deterministic_inference", False)
            and seed is not None and "sampling_seed" not in params):
        return dict(params, sampling_seed=seed)
    return params


def memory_query_identity(args, sample, identity):
    """One signed bootstrap per chain. Slime seeds individual queries after preparation."""
    prepared = sample.metadata.get("agentic_model_identity")
    if prepared and getattr(args, "sglang_enable_deterministic_inference", False):
        params = identity["generation"]["sampling_params"]
        bootstrap_params = prepared["generation"]["sampling_params"]
        if "sampling_seed" in params:
            params.pop("sampling_seed")
            if "sampling_seed" in bootstrap_params:
                params["sampling_seed"] = bootstrap_params["sampling_seed"]
    if prepared != identity:
        raise ValueError("explicit_current_weight_bootstrap_stage_required")
    return identity


async def prepare_agentic_samples(args,samples,sampling_params,*,evaluation=False,deployment=None):
    """Call after synchronizing each new weight version, before dispatching queries.

    Mutates only sample metadata with a host cache path and weight fingerprint.
    Complete task rows/GT are never supplied to MemoryPreparer or model callbacks.
    """
    from .slime import get_backend, rollout_mode
    selected=[]
    for sample in samples:
        if rollout_mode(sample) != 'interactive':
            continue
        item=sample.metadata.get('rollout_task',{})
        if (item.get('adapter') or item.get('row', {}).get('rollout_adapter')) != 'bfcl_v4_agentic':
            continue
        row=item['row']
        if not evaluation and row.get('training_ready') is not True:
            raise ValueError('training_not_enabled_for_this_record')
        selected.append((sample,project(row)))
    if not selected:
        return {}
    if deployment is None:
        import os
        deployment=json.loads(Path(os.environ['ROLLOUT_ENV_CONFIG']).read_text())
    sampling_params = with_bootstrap_seed(args, sampling_params)
    model=build_generation_backend(args,deployment,sampling_params)
    identity=model_identity(args,sampling_params,deployment,getattr(model,'tokenizer',None),evaluation=evaluation)
    section=deployment['bfcl_v4_agentic']; config=RuntimeConfig.from_dict(section['runtime'])
    backend=get_backend(config)
    preparer=MemoryPreparer(backend,ReleaseReader(section['release_root']))
    from .errors import EnvironmentError
    groups={t['interaction']['memory_prerequisites']['ordered_chain_sha256']:t for _,t in selected if t['category'].startswith('memory_')}
    slots=asyncio.Semaphore(config.limits.max_concurrency)
    async def one(key,task):
        async with slots:
            try:
                value=await preparer.prepare(task,model,model_identity=identity,require_tokens=True)
                return key,value,None
            except (EnvironmentError,ValueError,KeyError,OSError) as exc:
                error=exc.as_dict() if isinstance(exc,EnvironmentError) else dict(code='memory_preparation_error',detail=str(exc))
                return key,None,error
    prepared=await asyncio.gather(*(one(k,t) for k,t in groups.items()))
    baselines={k:v for k,v,e in prepared if e is None}
    errors={k:e for k,v,e in prepared if e is not None}
    for sample,task in selected:
        sample.metadata['agentic_model_identity']=identity
        sample.metadata.pop('agentic_bootstrap_error',None)
        if task['category'].startswith('memory_'):
            chain_key=task['interaction']['memory_prerequisites']['ordered_chain_sha256']
            if chain_key in errors:
                sample.metadata['agentic_bootstrap_error']=errors[chain_key]
                sample.metadata.pop('agentic_baseline_path',None)
                continue
            baseline=baselines[chain_key]
            sample.metadata['agentic_baseline_path']=str(preparer.root/(baseline['cache_key']+'.json'))
    return baselines
