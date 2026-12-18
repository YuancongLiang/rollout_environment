import copy

from ..banking_contract import validate_task
from ..util import digest
from ..errors import EnvironmentError


class BankingAdapter:
    name = "tau3_banking"

    def __init__(self, task):
        self.task = validate_task(task)
        self.terminated = self.truncated = False
        self.events = []
        self.trajectory = None
        self.requests = {}

    @property
    def task_hash(self):
        return digest(self.task)

    async def initialize(self, session):
        self.session = session
        observation = await session.request("initialize", request_id="initialize", task=self.task,
                    episode_id=session.episode_id, max_steps=session.config.limits.max_agent_steps)
        return self._update(observation)

    def _update(self, observation):
        self.terminated, self.truncated = observation["terminated"], observation["truncated"]
        self.events = observation["events"]
        self.observation = {k: v for k, v in observation.items() if k in {"messages", "tools", "step_index"}}
        return copy.deepcopy(self.observation)

    async def step(self, response, *, request_id):
        fingerprint = digest(response)
        if request_id in self.requests:
            old_hash, observation = self.requests[request_id]
            if old_hash != fingerprint:
                raise EnvironmentError("request_id_conflict")
            return copy.deepcopy(observation)
        observation = self._update(await self.session.request("step", request_id=request_id, response=response))
        self.requests[request_id] = (fingerprint, observation)
        return copy.deepcopy(observation)

    async def finish(self, reason=None):
        self.trajectory = await self.session.request("finalize", request_id="finalize", reason=reason)
        return self.trajectory

    def finalize(self, reason=None):
        return copy.deepcopy(self.trajectory)
