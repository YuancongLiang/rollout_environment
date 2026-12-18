import asyncio
import json
from . import __version__

from .adapters.bfcl import BFCLAdapter
from .adapters.banking import BankingAdapter
from .backends import BwrapBackend
from .banking_contract import VERIFIER
from .config import RuntimeConfig
from .ledger import Ledger
from .models import ChatConfig, ChatModel, ModelBroker
from .runner import EpisodeRunner
from .util import digest
from .verifier import score_record


def prepare(item):
    if item["adapter"] == "bfcl_v4":
        from rlvr_verifier import bfcl_metadata
        row = item["row"]
        meta = bfcl_metadata(row)
        return BFCLAdapter(prompt=row["prompt"], verifier=row["verifier"], metadata=meta), row["ground_truth"], row["verifier"], row["prompt"], meta
    if item["adapter"] == "tau_bench":
        from .adapters.tau import TauAdapter
        from .tau_contract import project, verifier_spec
        row = item['row']
        env = project(row)
        return TauAdapter(env), row['ground_truth'], verifier_spec(env), [], {'tau_bench': {'environment': env}}
    if item["adapter"] == "tau3_banking":
        return BankingAdapter(item["task"]), item["ground_truth"], VERIFIER, None, {"tau3_banking": {"task": item["task"]}}
    raise ValueError("unsupported_task_adapter")


async def run_batch(items, deployment, ledger_path):
    ledger = Ledger(ledger_path)
    backends = {}
    output = []
    agentic_context = {}
    if any(item['adapter'] == 'bfcl_v4_agentic' for item in items):
        from dataclasses import asdict
        from rlvr_verifier import bfcl_metadata
        from .agentic_contract import project
        from .adapters.agentic import AgenticAdapter
        from .memory import MemoryPreparer
        from .release_io import ReleaseReader
        from .search import SearchBroker
        section = deployment['bfcl_v4_agentic']
        cfg = RuntimeConfig.from_dict(section['runtime'])
        b = backends.setdefault('bfcl_v4_agentic', BwrapBackend(cfg))
        candidate = ChatModel(ChatConfig(**section['agent_model']))
        identity = dict(run_version=deployment['run_version'], weights=candidate.config.model,
                        generation=asdict(candidate.config), prompt_protocol='official_agentic_v1')
        tasks = [project(i['row']) for i in items if i['adapter'] == 'bfcl_v4_agentic']
        preparer = MemoryPreparer(b, ReleaseReader(section['release_root']))
        baselines = await preparer.prepare_many(tasks, candidate, model_identity=identity)
        agentic_context = dict(identity=identity, baselines=baselines, broker=SearchBroker(section['search']))
    async def one(item):
        if item['adapter'] == 'bfcl_v4_agentic':
            row = item['row']; task = project(row)
            audit = json.loads(row['audit']) if isinstance(row['audit'],str) else row['audit']
            if item['sample_id'] != audit['sample_id']:
                raise ValueError('agentic_batch_sample_id_mismatch')
            baseline = agentic_context['baselines'].get(task['interaction'].get('memory_prerequisites',{}).get('ordered_chain_sha256'))
            search = agentic_context['broker'] if task['category'].startswith('web_search') else None
            adapter = AgenticAdapter(task,model_identity=agentic_context['identity'],baseline=baseline,
                                     search_identity=search.identity if search else None)
            gt, spec, prompt, meta = row['ground_truth'], row['verifier'], row['prompt'], bfcl_metadata(row)
        else:
            adapter, gt, spec, prompt, meta = prepare(item)
        section = deployment[item["adapter"]]
        config = RuntimeConfig.from_dict(section["runtime"])
        model = ChatModel(ChatConfig(**section["agent_model"]))
        broker = agentic_context.get('broker') if item['adapter'] == 'bfcl_v4_agentic' else None
        if item["adapter"] in {"tau3_banking", "tau_bench"}:
            broker = ModelBroker(user=ChatModel(ChatConfig(**section["user_model"])),
                        evaluator=ChatModel(ChatConfig(**section["evaluator_model"])) if section.get("evaluator_model") else None)
        config_hash = digest({"deployment": section, "scoring_context": gt, "run_version": deployment["run_version"],
                              "rollout_environment": __version__})
        claim = ledger.claim(item["sample_id"], adapter.task_hash, config_hash)
        if claim["action"] != "run":
            output.append(claim)
            return
        record = None
        try:
            if item["adapter"] not in backends:
                backends[item["adapter"]] = BwrapBackend(config)
            backend = backends[item["adapter"]]
            record = await EpisodeRunner(backend).run(adapter, model, sample_id=item["sample_id"], attempt=claim["attempt"], broker=broker)
            await score_record(record, gt, config=config, verifier=spec, prompt=prompt, metadata=meta, broker=broker, backend=backend)
            ledger.finish(claim, record)
        except BaseException as exc:
            ledger.abandon(claim, cancelled=isinstance(exc, asyncio.CancelledError), record=record)
            raise
        output.append(dict(sample_id=item["sample_id"], status=record["status"], score=record["score"], artifact=record["artifact"]))
    # Bound queued tasks as well as workers; large input lists do not open thousands of requests.
    concurrency = max(RuntimeConfig.from_dict(v["runtime"]).limits.max_concurrency
                      for k, v in deployment.items() if k in {"bfcl_v4", "bfcl_v4_agentic", "tau3_banking", "tau_bench"})
    pending = iter(items)
    async def worker():
        for item in pending:
            await one(item)
    workers = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(items)))]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        ledger.export(str(ledger_path) + ".jsonl")
    return output
