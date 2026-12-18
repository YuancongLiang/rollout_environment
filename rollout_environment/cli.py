import argparse
import asyncio
import json
from pathlib import Path

from .config import RuntimeConfig
from .backends import BwrapBackend
from .util import atomic_json


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("doctor")
    probe.add_argument("--config", required=True)
    probe.add_argument("--adapter", choices=["bfcl_v4", "bfcl_v4_agentic", "tau3_banking", "tau_bench"], default="bfcl_v4")
    batch = sub.add_parser("batch")
    batch.add_argument("--config", required=True)
    batch.add_argument("--input", required=True)
    batch.add_argument("--ledger", required=True)
    batch.add_argument("--output", required=True)
    args = parser.parse_args()
    deployment = json.loads(Path(args.config).read_text())
    if args.command == "batch":
        from .batch import run_batch
        items = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
        result = asyncio.run(run_batch(items, deployment, args.ledger))
        atomic_json(args.output, result)
    else:
        async def check():
            b = BwrapBackend(RuntimeConfig.from_dict(deployment[args.adapter]["runtime"]))
            s = await b.open_session(args.adapter)
            try:
                return dict(startup="passed", adapter=args.adapter, capabilities=b.capabilities(), evidence=str(s.root),
                            note="Startup probe only; task/retrieval/model acceptance is separate.")
            finally:
                await s.close_session()
        print(json.dumps(asyncio.run(check()), indent=2))


if __name__ == "__main__":
    main()
