"""Incremental facade preserving the existing strict BFCL trajectory verbatim."""
import copy

from ..util import digest
from ..errors import EnvironmentError

from rlvr_verifier.bfcl_contract import json_value, validate_context, validate_runner_context
from rlvr_verifier.bfcl_trajectory import append_step, new_trajectory, release_turn


class BFCLAdapter:
    name = "bfcl_v4"

    def __init__(self, *, prompt, verifier, metadata):
        self.task = validate_context(json_value(verifier), prompt, metadata, check_gold=False)
        validate_runner_context(self.task)
        self.trajectory = new_trajectory(self.task)
        self.tools = copy.deepcopy(self.task["tools"])
        self.turn_index = self.step_index = 0
        self.terminated = self.truncated = False
        self.events = []
        self.requests = {}

    @property
    def task_hash(self):
        return self.task["task_hash"]

    async def initialize(self, session):
        self.session = session
        self.trajectory["episode_id"] = session.episode_id
        self.adapted = await session.request("init", request_id="initialize", task=self.task)
        await self._release()
        return self.observe()

    async def _release(self):
        history = self.trajectory["messages"]
        before = len(history)
        release_turn(self.task, self.turn_index, self.tools, history, self.trajectory["tool_updates_applied"])
        if self.turn_index:
            self.adapted = await self.session.request("adapt", request_id=f"adapt-{self.turn_index}",
                                                      tools=self.tools, category=self.task["category"])
        self.trajectory["turns"].append(dict(turn_index=self.turn_index, steps=[]))
        self.events.append(dict(type="turn_start", turn_index=self.turn_index, messages=copy.deepcopy(history[before:]),
                                tools=copy.deepcopy(self.adapted["tools"])))

    def observe(self):
        return dict(messages=copy.deepcopy(self.trajectory["messages"]), tools=copy.deepcopy(self.adapted["tools"]),
                    bfcl_tools=copy.deepcopy(self.tools), tool_name_map=copy.deepcopy(self.adapted["tool_name_map"]),
                    category=self.task["category"], turn_index=self.turn_index, step_index=self.step_index)

    async def step(self, response, *, request_id):
        fingerprint = digest(response)
        if request_id in self.requests:
            old_hash, observation = self.requests[request_id]
            if old_hash != fingerprint:
                raise EnvironmentError("request_id_conflict")
            return copy.deepcopy(observation)
        if self.terminated or self.truncated:
            raise ValueError("episode_already_ended")
        result = await self.session.request("step", request_id=request_id, response=response, tools=self.tools)
        trace = result["parsing"]
        self.trajectory["turns"][-1]["steps"].append(dict(response=copy.deepcopy(response), tool_results=result["tool_results"]))
        history = self.trajectory["messages"]
        before = len(history)
        append_step(history, response, trace, result["tool_results"], self.adapted["tool_name_map"], self.turn_index, self.step_index)
        self.events.extend(copy.deepcopy(history[before:]))
        self.step_index += 1
        if trace["status"] in {"incomplete", "blocked"}:
            self.truncated = trace["status"] == "incomplete"
            self.terminated = not self.truncated
            self.trajectory["termination_reason"] = "response_" + trace["status"]
        elif not trace["has_calls"]:
            self.events.append(dict(type="turn_end", turn_index=self.turn_index))
            self.turn_index += 1
            self.step_index = 0
            if self.turn_index == len(self.task["interaction"]["turns"]):
                self.terminated = True
                self.trajectory.update(completed=True, termination_reason="completed")
            else:
                await self._release()
        elif self.step_index == 20:
            self.truncated = True
            self.trajectory["termination_reason"] = "maximum_steps_per_turn_exceeded"
        observation = self.observe()
        self.requests[request_id] = (fingerprint, observation)
        return copy.deepcopy(observation)

    def finalize(self, reason=None):
        if reason:
            self.trajectory.update(completed=False, termination_reason=reason)
        return copy.deepcopy(self.trajectory)
