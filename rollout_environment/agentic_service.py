"""Isolated official memory tools and broker-backed official web formatting."""
import copy
import importlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

from rlvr_verifier import bfcl_worker as w


def initialize_official():
    w.LANGUAGE, w.RETURN_FORMAT, w.MODEL_STYLE, w.DECODER, w.UTILS, w.RELEVANCE = w.initialize_official()
    names = ['extract_test_category_from_id', 'extract_memory_backend_type', 'is_memory',
             'is_first_memory_prereq_entry', 'is_memory_prereq', 'is_format_sensitivity',
             'is_web_search', 'is_agentic', 'is_multi_turn', 'is_live', 'is_non_live',
             'get_general_grouping', 'get_directory_structure_by_id']
    extra = w.load_definitions('_agentic_utils', 'bfcl_eval/utils.py', names, dict(os=os))
    w.UTILS.__dict__.update({n: getattr(extra,n) for n in names})
    from bfcl_eval.constants import default_prompts
    return w.load_definitions('_agentic_prompts', 'bfcl_eval/model_handler/utils.py',
                             ['add_memory_instruction_system_prompt'], vars(default_prompts).copy())


class AgenticService:
    def __init__(self, broker):
        self.broker = broker
        self.prompts = initialize_official()
        self.instance = None

    def initialize(self, task, snapshot=None, bootstrap=False):
        self.task = copy.deepcopy(task)
        self.memory = task['category'].startswith('memory_')
        turns = copy.deepcopy(task['interaction']['turns'])
        if self.memory:
            backend = task['environment']['memory_backend']
            scenario = task['environment']['scenario']
            test_id = task['source_id']
            if not re.fullmatch(r'[a-z0-9_-]+', test_id) or not re.fullmatch(r'[a-z0-9_-]+', scenario):
                raise ValueError('unsafe_memory_identity')
            first = bootstrap and w.UTILS.is_first_memory_prereq_entry(test_id)
            if (snapshot is None) != first:
                raise ValueError('missing_or_unexpected_memory_snapshot')
            if backend == 'vector' and not Path('/work/all-MiniLM-L6-v2').is_dir():
                raise ValueError('offline_embedding_asset_required')
            module = importlib.import_module('bfcl_eval.eval_checker.multi_turn_eval.func_source_code.memory_' + backend)
            self.instance = getattr(module, 'MemoryAPI_' + backend)()
            folder = Path('/work/state') / w.UTILS.get_directory_structure_by_id(test_id) / 'memory_snapshot'
            folder.mkdir(parents=True, exist_ok=True)
            if snapshot is not None:
                (folder / f'{scenario}_final.json').write_text(json.dumps(snapshot, allow_nan=False))
            self.instance._load_scenario(dict(model_result_dir=Path('/work/state'), test_id=test_id, scenario=scenario))
            turns = self.prompts.add_memory_instruction_system_prompt(turns, task['category'], scenario, self.instance)
        else:
            self.web = importlib.import_module('bfcl_eval.eval_checker.multi_turn_eval.func_source_code.web_search')
            self.instance = self.web.WebSearchAPI()
            self.instance._load_scenario(task['environment']['initial_config']['WebSearchAPI'])
        converted, mapping = w.adapted_tools(task['tools'], task['category'])
        return dict(tools=converted, tool_name_map=mapping, turns=turns)

    def execute(self, name, args):
        available = {f['name'] for f in self.task['tools']}
        if name not in available or name.startswith('_') or not hasattr(self.instance, name):
            return 'Error during execution: tool_not_available:' + name
        # Validate Python binding before external I/O. All candidate values remain data.
        import inspect
        try:
            inspect.signature(getattr(self.instance,name)).bind(**args)
        except TypeError as exc:
            return 'Error during execution: ' + str(exc)
        if not self.memory and name == 'search_engine_query':
            params = dict(keywords=args.get('keywords'), max_results=args.get('max_results',10), region=args.get('region','wt-wt'))
            if not isinstance(params['keywords'],str) or (params['max_results'] is not None and type(params['max_results']) is not int) or (params['region'] is not None and not isinstance(params['region'],str)):
                return 'Error during execution: invalid_search_arguments'
            # Transport finishes (or raises an environment error) BEFORE entering
            # the official infinite-retry wrapper. It receives only successful data.
            raw = self.broker('search',params)
            if not isinstance(raw,dict) or set(raw) != {'organic_results'} or not isinstance(raw['organic_results'],list):
                raise ValueError('invalid_successful_search_broker_response')
            self.web.GoogleSearch = lambda _: SimpleNamespace(get_dict=lambda: raw)
        elif not self.memory and name == 'fetch_url_content':
            if not isinstance(args.get('url'),str) or args.get('mode','raw') not in {'raw','markdown','truncate'}:
                return 'Error during execution: invalid_fetch_arguments'
            raw = self.broker('fetch',dict(url=args['url']))
            if 'error' in raw:
                return json.dumps(raw)
            self.web.requests = SimpleNamespace(get=lambda *a,**kw: SimpleNamespace(text=raw['content'],raise_for_status=lambda:None))
        try:
            result = getattr(self.instance, name)(**args)
            return result if isinstance(result,str) else json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            return 'Error during execution: ' + str(exc)

    def handle(self, action, payload):
        if action == 'init':
            return self.initialize(**payload)
        if action == 'step':
            trace = w.decode_response(payload['response'], self.task['category'], self.task['tools'])
            if trace['source'] == 'native_tool_calls' and trace['status'] == 'parse_error':
                raise ValueError('invalid_native_tool_call:' + str(trace['error']))
            results = []
            for call in trace['decoded'] if trace['has_calls'] else []:
                name,args = next(iter(call.items()))
                results.append(self.execute(name,args))
            return dict(parsing=trace, tool_results=results)
        if action == 'snapshot':
            if not self.memory:
                return None
            self.instance._flush_memory_to_local_file()
            return json.loads(self.instance.latest_snapshot_file.read_text())
        raise ValueError('unknown_agentic_action')
