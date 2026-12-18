"""Register release-owned custom tasks; workers never trust inline scoring tasks.

Run ``python -m rollout_environment.tau_custom --help`` to build a deployment
snapshot. Only the trusted worker mounts it, read-only and pinned by SHA256.
"""
import argparse
import hashlib
import os
from pathlib import Path

from .tau_contract import COMMIT, decoded, is_custom, project, validate_gold
from .util import atomic_json, canonical, digest

REGISTRY_SCHEMA = 'rl_tau_custom_runtime_registry_v1'


def read_registry(path, expected_sha256):
    if not path or not expected_sha256:
        raise ValueError('tau_custom_registry_not_configured')
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError('tau_custom_registry_integrity_error')
    registry = decoded(data.decode('utf-8'))
    if (not isinstance(registry, dict) or registry.get('schema') != REGISTRY_SCHEMA
            or registry.get('source_commit') != COMMIT or not isinstance(registry.get('tasks'), dict)):
        raise ValueError('invalid_tau_custom_registry')
    return registry


def registered_task(env, registry=None):
    if registry is None:
        registry = read_registry(os.environ.get('TAU_CUSTOM_REGISTRY'), os.environ.get('TAU_CUSTOM_REGISTRY_SHA256'))
    entry = registry['tasks'].get(env['task']['id'])
    if entry is None:
        raise ValueError('tau_custom_task_not_registered')
    # Seed is a sampling choice, not part of task authorship. All other fields
    # (including initial state, source revision and generation hash) are bound.
    if {k: v for k, v in env.items() if k != 'seed'} != entry['environment']:
        raise ValueError('tau_custom_task_binding_mismatch')
    return validate_gold(entry['ground_truth'], env)['task']


def build_registry(release_root, tau_source):
    from .release_io import ReleaseReader
    reader = ReleaseReader(release_root, index_key='tau_banking_selfmade_current_index')
    assets_path = 'metadata/tau_banking_selfmade_assets.json'
    assets = decoded(reader.release_path(assets_path).read_text())
    if (assets['schema'] != 'rl_tau_bench_custom_assets_storage_v1'
            or assets['base_environment_commit'] != COMMIT or assets['base_environment_version'] != '2.0.0'
            or assets['base_environment_assets'] != 'metadata/tau_bench_assets.json'
            or assets['task_registry'] != reader.report['tau_banking_selfmade_current_index']):
        raise ValueError('tau_custom_release_assets_mismatch')
    manifest = decoded(reader.release_path(assets['source_manifest']).read_text())
    files = manifest['files']
    revision = digest(files)
    if (revision != manifest['source_revision'] or revision != assets['source_revision']
            or files != sorted(files, key=lambda f: f['file'])
            or len({f['file'] for f in files}) != len(files)):
        raise ValueError('tau_custom_source_manifest_mismatch')
    sources = {}
    for item in files:
        if Path(item['file']).name != item['file']:
            raise ValueError('invalid_tau_custom_source_filename')
        raw = (Path(manifest['source']) / item['file']).read_bytes()
        if len(raw) != item['bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('tau_custom_source_file_mismatch:' + item['file'])
        sources[item['file']] = (decoded(raw.decode('utf-8')), item['sha256'])
    validation = decoded(reader.release_path(assets['required_documents_manifest']).read_text())
    lock = decoded(Path(__file__).with_name('tau-v2-assets.lock.json').read_text())
    documents = {}
    for item in validation['documents']:
        relative = 'data/tau2/domains/banking_knowledge/documents/' + item['id'] + '.json'
        if (Path(item['id']).name != item['id'] or lock['files'].get(relative) != item['sha256']
                or hashlib.sha256((Path(tau_source) / relative).read_bytes()).hexdigest() != item['sha256']):
            raise ValueError('tau_custom_document_mismatch:' + item['id'])
        documents[item['id']] = item['sha256']
    tasks = {}
    used_sources = set()
    for locator in reader.index:
        row = reader.read(locator)
        env = project(row)
        gt = validate_gold(row['ground_truth'], env)
        name = Path(row['original_input_file']).name
        source_task, source_hash = sources[name]
        ident = env['task']['id']
        if (not is_custom(env) or ident in tasks or ident != locator['source_id']
                or env['task_source']['source_revision'] != revision
                or env['task_source']['registry'] != assets['task_registry']
                or env['task_source']['dataset'] != assets['dataset']
                or env['assets'] != dict(cell=assets['cell'], registry=assets_path)
                or row['source'] != assets['dataset'] or source_task != gt['task']
                or locator['source_revision'] != revision or locator['source_file_sha256'] != source_hash
                or locator['task_sha256'] != gt['task_sha256']
                or locator['generation_task_sha256'] != gt['generation_task_sha256']
                or not set(gt['task'].get('required_documents') or []) <= documents.keys()):
            raise ValueError('tau_custom_release_task_mismatch:' + ident)
        used_sources.add(name)
        tasks[ident] = dict(environment={k: v for k, v in env.items() if k != 'seed'}, ground_truth=gt)
    if not tasks or used_sources != sources.keys() or len(tasks) != len(files):
        raise ValueError('tau_custom_release_incomplete')
    return dict(schema=REGISTRY_SCHEMA, source_commit=COMMIT, dataset=assets['dataset'],
                source_revision=revision, source_manifest=files, documents=documents, tasks=tasks)


def main():
    from .config import PROJECT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-root', required=True)
    parser.add_argument('--tau-source', default=str(PROJECT / 'vendor/tau2-bench-v2.0.0'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    registry = build_registry(args.release_root, args.tau_source)
    atomic_json(args.output, registry)
    print(canonical(dict(tau_custom_registry=str(Path(args.output).resolve()),
                         tau_custom_registry_sha256=hashlib.sha256(Path(args.output).read_bytes()).hexdigest(),
                         tasks=len(registry['tasks']), source_revision=registry['source_revision'])))


if __name__ == '__main__':
    main()
