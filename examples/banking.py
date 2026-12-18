"""Text Banking evaluation. Retrieval config is explicit; never a fallback."""
import argparse
import asyncio
import json
from pathlib import Path

from rollout_environment.banking_contract import load_task
from rollout_environment.batch import run_batch


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-id", default="task_001")
    p.add_argument("--retrieval", required=True, choices=["bm25", "bm25_grep", "grep_only", "terminal_use"])
    p.add_argument("--config", default="configs/local.json")
    p.add_argument("--ledger", required=True)
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    task, gt = load_task(config["tau3_banking"]["runtime"]["tau_source"], args.task_id, args.retrieval)
    item = dict(adapter="tau3_banking", sample_id=args.task_id, task=task, ground_truth=gt)
    result = await run_batch([item], config, args.ledger)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
