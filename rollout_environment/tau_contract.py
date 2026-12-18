"""Unified v2 text admission. Scope memberships never select execution code."""
import copy
import hashlib
import json
from .util import digest

COMMIT = '989d3285ae669e49503324bdb9981bf14fccedeb'
DOMAINS = {'airline', 'retail', 'telecom', 'banking_knowledge'}
PROJECTION = {'id', 'user_scenario', 'initial_state', 'user_tools'}
CUSTOM_SCHEMA = 'rl_tau_bench_custom_environment_storage_v1'


def is_custom(env):
    return isinstance(env, dict) and env.get('schema') == CUSTOM_SCHEMA


def decoded(value):
    if isinstance(value, str):
        if len(value.encode('utf-8')) > 32 * 1024 * 1024:
            raise ValueError('tau_json_too_large')
        def pairs(items):
            result = {}
            for key, item in items:
                if key in result:
                    raise ValueError('duplicate_tau_json_key:' + key)
                result[key] = item
            return result
        return json.loads(value, object_pairs_hook=pairs,
            parse_constant=lambda v: (_ for _ in ()).throw(ValueError('invalid_json_constant:' + v)))
    return copy.deepcopy(value)


def official_hash(task):
    return hashlib.sha256(json.dumps(task, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verifier_spec(env):
    return dict(id='tau_bench', version='1', params=dict(kind='environment', evaluation_type='all',
        source_version='2.0.0', domain=env['domain'], language=env['language'], mode='text'))


def validate_environment(value):
    env = decoded(value)
    required = {'assets', 'binding_revision', 'domain', 'generation_task_sha256', 'id', 'language',
        'language_context', 'localize_db', 'mode', 'retrieval_config', 'schema', 'seed', 'solo_mode',
        'source_commit', 'task', 'version'}
    custom = is_custom(env)
    if custom:
        required = required - {'binding_revision', 'language_context'} | {'task_source'}
    if not isinstance(env, dict) or set(env) != required:
        raise ValueError('invalid_tau_environment_fields')
    if (env['schema'] not in {'rl_tau_bench_environment_v1', CUSTOM_SCHEMA} or env['id'] != 'tau_bench'
            or env['version'] != '2.0.0' or env['source_commit'] != COMMIT
            or env['domain'] not in DOMAINS or env['language'] not in {'en', 'zh'}
            or env['mode'] != 'text' or env['solo_mode'] is not False
            or env['localize_db'] is not True or type(env['seed']) is not int):
        raise ValueError('unsupported_tau_environment')
    if env['retrieval_config'] != ('bm25' if env['domain'] == 'banking_knowledge' else None):
        raise ValueError('unsupported_tau_retrieval')
    registry = 'metadata/tau_banking_selfmade_assets.json' if custom else 'metadata/tau_bench_assets.json'
    if env['assets'] != dict(cell=env['language']+'/'+env['domain'], registry=registry):
        raise ValueError('tau_asset_cell_mismatch')
    if not isinstance(env['task'], dict) or set(env['task']) != PROJECTION or digest(env['task']) != env['generation_task_sha256']:
        raise ValueError('tau_generation_task_mismatch')
    if custom:
        source = env['task_source']
        if (env['domain'] != 'banking_knowledge' or env['language'] != 'en'
                or not isinstance(source, dict)
                or set(source) != {'dataset', 'registry', 'source_revision', 'task_id'}
                or source['dataset'] != 'tau-banking-selfmade'
                or source['registry'] != 'metadata/tau_banking_selfmade_current_index.json'
                or source['task_id'] != env['task']['id']
                or not isinstance(source['source_revision'], str)
                or len(source['source_revision']) != 64
                or any(c not in '0123456789abcdef' for c in source['source_revision'])):
            raise ValueError('invalid_tau_custom_task_source')
    else:
        context = env['language_context']
        if not isinstance(context, dict) or context.get('language') != env['language'] or context.get('mode') != 'text':
            raise ValueError('tau_language_context_mismatch')
    return env


def project(row):
    if row.get('rollout_adapter') != 'tau_bench' or row.get('rollout_mode') != 'interactive':
        raise ValueError('task_adapter_route_mismatch')
    env = validate_environment(row['environment'])
    if row.get('domain') != 'agentic' or row.get('sub-domain') != env['domain']:
        raise ValueError('tau_domain_mismatch')
    if decoded(row['verifier']) != verifier_spec(env):
        raise ValueError('unsupported_tau_verifier')
    if row.get('prompt') != [] or row.get('training_prompt') != [] or row.get('tools') is not None:
        raise ValueError('tau_dynamic_prompt_required')
    return env


def validate_gold(value, env):
    gt = decoded(value)
    custom = is_custom(env)
    source_key = 'source_revision' if custom else 'source_commit'
    source_value = env['task_source']['source_revision'] if custom else COMMIT
    if (not isinstance(gt, dict) or set(gt) != {'task', 'task_sha256', 'generation_task_sha256', source_key}
            or not isinstance(gt.get('task'), dict) or gt[source_key] != source_value or official_hash(gt['task']) != gt['task_sha256']
            or (not custom and gt['task_sha256'] != env['language_context']['task_sha256'])
            or gt['generation_task_sha256'] != env['generation_task_sha256']
            or {k: gt['task'].get(k) for k in PROJECTION} != env['task']):
        raise ValueError('tau_ground_truth_mismatch')
    criteria = gt['task'].get('evaluation_criteria')
    if (not isinstance(criteria, dict) or not isinstance(criteria.get('reward_basis'), list)
            or not criteria['reward_basis'] or not all(isinstance(b, str) and b in
                {'DB', 'ENV_ASSERTION', 'ACTION', 'COMMUNICATE', 'NL_ASSERTION'} for b in criteria['reward_basis'])
            or len(set(criteria['reward_basis'])) != len(criteria['reward_basis'])):
        raise ValueError('invalid_tau_reward_basis')
    return gt
