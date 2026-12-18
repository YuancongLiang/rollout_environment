"""Agentic lifecycle using the existing runner and model-facing BFCL history."""
import copy
from rlvr_verifier.bfcl_trajectory import append_step
from ..agentic_contract import SCHEMA
from ..config import BFCL_COMMIT
from ..errors import EnvironmentError
from ..util import digest


class AgenticAdapter:
    name = 'bfcl_v4_agentic'

    def __init__(self, task, *, model_identity, baseline=None, bootstrap=False, search_identity=None):
        if not bootstrap:
            from ..agentic_contract import project
            check = project(dict(rollout_adapter=self.name, prompt=task['prompt'],tools=task['tools'],
                tool_schema_format='bfcl_v4',rollout_mode=task['rollout_mode'],
                environment=task['environment'],interaction=task['interaction'],bfcl_source_id=task['source_id'],
                verifier=dict(id='bfcl',version='2',params=dict(category=task['category'],kind='answer'))))
            if check != task:
                raise ValueError('agentic_generation_projection_mismatch')
        self.task = copy.deepcopy(task)
        if 'ground_truth' in task:
            raise ValueError('ground_truth_forbidden_in_generation')
        if not model_identity.get('run_version'):
            raise ValueError('model_run_version_required')
        self.baseline = copy.deepcopy(baseline)
        self.bootstrap = bootstrap
        if task['category'].startswith('memory_') and not bootstrap:
            from ..memory import validate_baseline
            validate_baseline(baseline, task, model_identity)
        self.terminated = self.truncated = False
        self.turn_index = self.step_index = 0
        self.events, self.requests = [], {}
        self.trajectory = dict(schema=SCHEMA, source_commit=BFCL_COMMIT, protocol_version='2', kind='answer',
            category=task['category'], task_hash=task['task_hash'], source_id=task['source_id'],
            bootstrap=bootstrap, model_identity=copy.deepcopy(model_identity),
            baseline_fingerprint=digest(baseline) if baseline else None, search_identity=search_identity,
            turns=[], messages=[], final_response=None, completed=False, termination_reason='not_started')

    @property
    def task_hash(self):
        return self.task['task_hash']

    async def initialize(self, session):
        self.session = session
        self.trajectory['episode_id'] = session.episode_id
        snapshot = self.baseline.get('snapshot') if self.baseline else None
        self.adapted = await session.request('init',request_id='initialize',task=self.task,snapshot=snapshot,bootstrap=self.bootstrap)
        self._release()
        return self.observe()

    def _release(self):
        new = copy.deepcopy(self.adapted['turns'][self.turn_index])
        self.trajectory['messages'].extend(new)
        self.trajectory['turns'].append(dict(turn_index=self.turn_index,steps=[]))
        self.events.append(dict(type='turn_start',turn_index=self.turn_index,messages=new))

    def observe(self):
        return dict(messages=copy.deepcopy(self.trajectory['messages']), tools=copy.deepcopy(self.adapted['tools']),
                    tool_name_map=copy.deepcopy(self.adapted['tool_name_map']), category=self.task['category'],
                    turn_index=self.turn_index,step_index=self.step_index)

    async def step(self,response,*,request_id):
        fp = digest(response)
        if request_id in self.requests:
            old,result = self.requests[request_id]
            if old != fp:
                raise EnvironmentError('request_id_conflict')
            return copy.deepcopy(result)
        if self.terminated or self.truncated:
            raise ValueError('episode_already_ended')
        result = await self.session.request('step',request_id=request_id,response=response)
        trace = result['parsing']
        self.trajectory['turns'][-1]['steps'].append(dict(response=copy.deepcopy(response),**result))
        history=self.trajectory['messages']; before=len(history)
        append_step(history,response,trace,result['tool_results'],self.adapted['tool_name_map'],self.turn_index,self.step_index)
        self.events.extend(copy.deepcopy(history[before:]))
        self.step_index += 1
        if trace['status'] in {'blocked','incomplete'}:
            self.truncated = trace['status'] == 'incomplete'
            self.terminated = not self.truncated
            self.trajectory['termination_reason'] = 'response_' + trace['status']
        elif not trace['has_calls']:
            self.trajectory['final_response'] = copy.deepcopy(response)
            self.turn_index += 1
            self.step_index = 0
            if self.turn_index == len(self.adapted['turns']):
                self.terminated = True
                self.trajectory.update(completed=True,termination_reason='completed')
            else:
                self._release()
        elif self.step_index == 20:
            self.truncated = True
            self.trajectory['termination_reason'] = 'maximum_steps_per_turn_exceeded'
        observation=self.observe()
        self.requests[request_id]=(fp,observation)
        return copy.deepcopy(observation)

    async def finish(self,reason=None):
        if self.task['category'].startswith('memory_') and self.trajectory['completed'] and not reason:
            self.trajectory['snapshot'] = await self.session.request('snapshot',request_id='snapshot')

    def finalize(self,reason=None):
        if reason:
            self.trajectory.update(completed=False,termination_reason=reason)
        return copy.deepcopy(self.trajectory)
