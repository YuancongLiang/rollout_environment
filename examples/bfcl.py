"""Evaluate one explicitly chosen current BFCL interactive source ID."""
import argparse
import asyncio
import json
from pathlib import Path

from rollout_environment.release_io import ReleaseReader
from rollout_environment.batch import run_batch


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--current", default="/mnt/nfs_shared/datasets/rl-all-version1/current")
    p.add_argument("--source-id", default="multi_turn_base_0")
    p.add_argument("--config", default="configs/local.json")
    p.add_argument("--ledger", required=True)
    args = p.parse_args()
    reader = ReleaseReader(args.current)
    locator = reader.locate(args.source_id)
    if locator["pool"] != "interactive-data":
        raise ValueError("example_requires_interactive_pool")
    item = dict(adapter="bfcl_v4", sample_id=locator["sample_id"], row=reader.read(locator))
    result = await run_batch([item], json.loads(Path(args.config).read_text()), args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
