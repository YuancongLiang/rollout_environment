"""Generation-only Agentic projection and release dependency validation."""
import copy
import json
from collections import Counter

from rlvr_verifier.bfcl_contract import bfcl_metadata, json_value, messages, validate_context
from .config import BFCL_COMMIT
from .util import digest

SCHEMA = 'bfcl_v4_agentic_trajectory_v1'
CATEGORIES = ('memory_kv', 'memory_vector', 'memory_rec_sum', 'web_search_base', 'web_search_no_snippet')


def project(row):
    if row.get('rollout_adapter') != 'bfcl_v4_agentic':
        raise ValueError('agentic_adapter_route_mismatch')
    task = validate_context(json_value(row['verifier']), row['prompt'], bfcl_metadata(row), check_gold=False)
    if task['category'] not in CATEGORIES or task['kind'] != 'answer':
        raise ValueError('agentic_answer_task_required')
    if task['category'].startswith('memory_'):
        if task['category'] != 'memory_' + task['environment'].get('memory_backend',''):
            raise ValueError('agentic_memory_category_mismatch')
    elif task['environment']['initial_config']['WebSearchAPI']['show_snippet'] != (task['category']=='web_search_base'):
        raise ValueError('agentic_snippet_category_mismatch')
    return task


def dependencies(reader, task):
    spec = task['interaction']['memory_prerequisites']
    if spec['registry'] != 'metadata/bfcl_agentic_dependencies.json':
        raise ValueError('unexpected_dependency_registry')
    registry = json.loads(reader.release_path(spec['registry']).read_text())
    if registry['source_commit'] != BFCL_COMMIT or registry['schema'] != 'bfcl_v4_memory_prerequisites_v1':
        raise ValueError('dependency_registry_version_mismatch')
    ids = spec['depends_on']
    chain = []
    for i, source_id in enumerate(ids):
        entry = registry['entries'][source_id]
        if (entry['id'] != source_id or entry['depends_on'] != ids[:i]
                or entry['scenario'] != task['environment']['scenario']
                or entry['involved_classes'] != task['environment']['involved_classes']
                or not source_id.startswith(task['category'] + '_prereq_')):
            raise ValueError('dependency_chain_order_or_backend_mismatch')
        chain.append(dict(id=source_id, turns=[messages(t) for t in entry['question']],
                          tools=copy.deepcopy(entry['function']), scenario=entry['scenario']))
    identity = [{k:v for k,v in e.items() if k != 'id'} for e in chain]
    if len(chain) != spec['sessions'] or digest(identity) != spec['ordered_chain_sha256']:
        raise ValueError('dependency_chain_hash_mismatch')
    return chain


def audit_release(reader):
    locators, chains, counts, entries = [], {}, Counter(), set()
    for loc in reader.index:
        if loc['category'] not in CATEGORIES:
            continue
        row = reader.read(loc)
        task = project(row)
        validate_context(json_value(row['verifier']), row['prompt'], bfcl_metadata(row), row['ground_truth'])
        if type(row['training_ready']) is not bool:
            raise ValueError('invalid_training_admission_flag')
        counts[task['category']] += 1
        result = dict(locator=loc, task_hash=task['task_hash'], training_ready=row['training_ready'], valid=True)
        if task['category'].startswith('memory_'):
            chain = dependencies(reader, task)
            key = task['category'] + '/' + task['environment']['scenario']
            chains[key] = dict(ids=[e['id'] for e in chain], sha256=task['interaction']['memory_prerequisites']['ordered_chain_sha256'])
            entries.update(e['id'] for e in chain)
            result['chain'] = key
        locators.append(result)
    expected = dict(zip(CATEGORIES, (155,155,155,100,100)))
    if dict(counts) != expected or len(chains) != 15 or len(entries) != 111:
        raise ValueError('agentic_release_counts_mismatch')
    registry = json.loads(reader.release_path('metadata/bfcl_agentic_dependencies.json').read_text())
    if set(registry['entries']) != entries or registry['entries_count'] != 111:
        raise ValueError('unreferenced_or_missing_dependencies')
    original={}
    for source_id in entries:
        entry=registry['entries'][source_id]
        backend,original_id=source_id.split('_prereq_',1)
        identity=digest(dict(turns=[messages(t) for t in entry['question']],scenario=entry['scenario']))
        original.setdefault(original_id,[]).append((backend,identity))
    for variants in original.values():
        if {b for b,_ in variants} != {'memory_kv','memory_vector','memory_rec_sum'} or len({h for _,h in variants}) != 1:
            raise ValueError('original_session_backend_variants_mismatch')
    source_sessions = {e.split('_prereq_',1)[1] for e in entries}
    if len(source_sessions) != 37:
        raise ValueError('source_session_count_mismatch')
    return dict(schema='bfcl_agentic_static_audit_v1', release=str(reader.root), source_commit=BFCL_COMMIT,
                counts=dict(counts), rows=len(locators), dependency_entries=len(entries),
                original_sessions=len(source_sessions), chains=chains, locators=locators)
