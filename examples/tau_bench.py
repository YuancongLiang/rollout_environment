"""Evaluate a uniquely selected current v2 task; never filter source by equality."""
import argparse
import asyncio
import json
from pathlib import Path
from rollout_environment.release_io import ReleaseReader
from rollout_environment.batch import run_batch
from rollout_environment.tau_contract import DOMAINS


async def main():
    p = argparse.ArgumentParser()
    p.add_argument('--current', default='/mnt/nfs_shared/datasets/rl-all-version1/current')
    p.add_argument('--domain', required=True, choices=sorted(DOMAINS))
    p.add_argument('--language', required=True, choices=['en', 'zh'])
    p.add_argument('--task-id', required=True)
    p.add_argument('--source', choices=['tau1', 'tau2', 'tau3'])
    p.add_argument('--config', default='configs/local.json')
    p.add_argument('--ledger', required=True)
    args = p.parse_args()
    reader = ReleaseReader(args.current, index_key='tau_bench_current_index')
    matches = [loc for loc in reader.index if loc['domain'] == args.domain
               and loc['language_code'] == args.language and loc['source_id'] == args.task_id
               and (not args.source or args.source in loc['source'].split('/'))]
    if len(matches) != 1:
        raise ValueError('ambiguous_or_missing_tau_task')
    loc = matches[0]
    item = dict(adapter='tau_bench', sample_id=loc['sample_id'], row=reader.read(loc))
    result = await run_batch([item], json.loads(Path(args.config).read_text()), args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
