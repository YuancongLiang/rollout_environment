"""Read-only release evaluation. --scripted requires no candidate model or GPU."""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path

from rlvr_verifier import bfcl_metadata
from rollout_environment.agentic_contract import project,audit_release
from rollout_environment.adapters.agentic import AgenticAdapter
from rollout_environment.backends import BwrapBackend
from rollout_environment.config import RuntimeConfig
from rollout_environment.memory import MemoryPreparer
from rollout_environment.models import ChatConfig,ChatModel
from rollout_environment.release_io import ReleaseReader
from rollout_environment.runner import EpisodeRunner
from rollout_environment.search import SearchBroker
from rollout_environment.util import atomic_json
from rollout_environment.verifier import score_record


async def scripted(observation):
    """Interface-only control; reads no GT and makes no claim about task success."""
    category=observation['category'];step=observation['step_index']
    if category.startswith('web_search'):
        if step==0:
            user=next(m['content'] for m in reversed(observation['messages']) if m['role']=='user')
            return '[search_engine_query(keywords='+repr(user)+', max_results=1)]'
        if step==1:
            for message in reversed(observation['messages']):
                if message['role']=='tool':
                    value=json.loads(message['content'])
                    if isinstance(value,list) and value:
                        return '[fetch_url_content(url='+repr(value[0]['href'])+", mode='truncate')]"
    elif step==0:
        return '[memory_retrieve()]' if category=='memory_rec_sum' else '[core_memory_retrieve_all()]'
    return 'I do not know.'


async def main(args):
    deployment=json.loads(Path(args.deployment).read_text())
    section=deployment['bfcl_v4_agentic'];config=RuntimeConfig.from_dict(section['runtime'])
    reader=ReleaseReader(section['release_root'])
    if args.audit:
        out=Path(config.artifact_root).parent/'static-audit.json';atomic_json(out,audit_release(reader));print(out);return
    locator=reader.locate(args.source_id);row=reader.read(locator);task=project(row)
    model=scripted if args.scripted else ChatModel(ChatConfig(**section['agent_model']))
    identity=dict(run_version=deployment['run_version']+(':scripted' if args.scripted else ''),
                  weights='scripted-no-model' if args.scripted else model.config.model,
                  generation={'mode':'scripted'} if args.scripted else asdict(model.config))
    backend=BwrapBackend(config);baseline=None;broker=None
    if task['category'].startswith('memory_'):
        baseline=await MemoryPreparer(backend,reader).prepare(task,model,model_identity=identity)
    else:
        broker=SearchBroker(section['search'])
    adapter=AgenticAdapter(task,model_identity=identity,baseline=baseline,search_identity=broker.identity if broker else None)
    record=await EpisodeRunner(backend).run(adapter,model,sample_id=locator['sample_id'],broker=broker)
    await score_record(record,row['ground_truth'],config=config,verifier=row['verifier'],prompt=row['prompt'],metadata=bfcl_metadata(row),backend=backend)
    print(json.dumps(dict(status=record['status'],score=record['score'],error=record['error'],artifact=record['artifact']),ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--deployment',default='configs/local.json')
    parser.add_argument('--source-id',default='memory_kv_0-customer-0');parser.add_argument('--scripted',action='store_true');parser.add_argument('--audit',action='store_true')
    asyncio.run(main(parser.parse_args()))
