"""Official tau2 v1.0.1 Banking orchestration, with model transport on the host."""
import copy
import json
import time

from .banking_contract import validate_task
from .config import TAU_COMMIT
from .util import digest


class BankingService:
    def __init__(self, broker):
        self.broker = broker
        self.orch = None
        self.pending_response = None
        self.model_calls = []

    def _install_model_transport(self):
        import tau2.utils.llm_utils as llm
        from litellm import ModelResponse

        def completion(**kwargs):
            model = kwargs.pop("model")
            if model == "openai/rollout-agent":
                if self.pending_response is None:
                    raise RuntimeError("agent_response_not_supplied")
                response, self.pending_response = self.pending_response, None
            else:
                purpose = "user" if model == "openai/rollout-user" else "evaluator"
                # Official judges expect JSON, but the NL assertion evaluator
                # only asks for it in its prompt. Constrain the API response
                # without changing that prompt or weakening result validation.
                if purpose == "evaluator" and kwargs.get("response_format") is None:
                    kwargs["response_format"] = {"type": "json_object"}
                response = self.broker(purpose, kwargs)
                self.model_calls.append(dict(purpose=purpose, request=kwargs, response=response))
            if "choices" not in response:
                response = dict(model=model, choices=[dict(index=0, message=response, finish_reason="tool_calls" if response.get("tool_calls") else "stop")], usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            if len(response["choices"]) != 1 or response["choices"][0].get("finish_reason") not in {"stop", "tool_calls"}:
                raise RuntimeError("incomplete_model_response")
            return ModelResponse(**response)

        llm.completion = completion

    def initialize(self, payload):
        from tau2.data_model.tasks import Task
        from tau2.domains.banking_knowledge.environment import get_environment
        from tau2.agent.llm_agent import LLMAgent
        from tau2.user.user_simulator import UserSimulator
        from tau2.orchestrator.orchestrator import Orchestrator
        from tau2.utils.utils import get_now
        from loguru import logger
        logger.remove()
        logger.add(__import__("sys").stderr, level="WARNING")
        self.task = validate_task(payload["task"])
        self._install_model_transport()
        self._restrict_shell_reads()
        task = Task.model_validate({k: self.task[k] for k in ["id", "user_scenario", "initial_state", "user_tools"]})
        self.env = get_environment(retrieval_variant=self.task["retrieval_config"])
        if self.task["retrieval_config"] == "terminal_use":
            self._shell_probe()
        agent = LLMAgent(tools=self.env.get_tools(), domain_policy=self.env.get_policy(), llm="openai/rollout-agent")
        user = UserSimulator(llm="openai/rollout-user", instructions=str(task.user_scenario),
                             tools=self.env.get_user_tools(include=task.user_tools) or None,
                             llm_args={"temperature": 0.0})
        self.orch = Orchestrator(domain="banking_knowledge", agent=agent, user=user, environment=self.env,
                                 task=task, seed=self.task["seed"], simulation_id=payload["episode_id"],
                                 max_steps=payload.get("max_steps", 200), max_errors=10)
        self.orch._run_start_time = get_now()
        self.orch._run_start_perf = time.perf_counter()
        self.orch.initialize()
        self.initial_hash = self.env.get_db_hash()
        self._advance()
        return self.observe()

    def _restrict_shell_reads(self):
        # Tighten only the official srt configuration; never disable inner isolation.
        from tau2.knowledge.sandbox_manager import SandboxManager
        original = SandboxManager._create_srt_settings
        def settings(manager):
            original(manager)
            value = json.loads(manager.settings_path.read_text())
            value["filesystem"]["denyRead"].extend(["/assets", "/app", "/work", "/proc", "/mnt"])
            manager.settings_path.write_text(json.dumps(value))
        SandboxManager._create_srt_settings = settings

    def _shell_probe(self):
        # Test the exact official nested SandboxManager before accepting an episode.
        from tau2.knowledge.sandbox_manager import SandboxManager
        with SandboxManager() as sandbox:
            (sandbox.kb_dir / "probe.txt").write_text("rollout-shell-ok")
            code, out, err = sandbox.run_command("cat probe.txt")
            if code or "rollout-shell-ok" not in out:
                raise RuntimeError("nested_srt_unavailable:" + err[:1000] + out[:500])
        self.shell_verified = True

    def _advance(self):
        from tau2.orchestrator.orchestrator import Role
        while not self.orch.done and self.orch.to_role != Role.AGENT:
            self.orch.step()
            self.orch._check_termination()

    def observe(self):
        from tau2.data_model.message import MultiToolMessage
        from tau2.utils.llm_utils import to_litellm_messages
        o = self.orch
        messages = list(o.agent_state.system_messages) + list(o.agent_state.messages)
        if not o.done:
            messages += o.message.tool_messages if isinstance(o.message, MultiToolMessage) else [o.message]
        return dict(messages=to_litellm_messages(messages), tools=[t.openai_schema for t in o.agent.tools],
                    terminated=o.done and o.termination_reason.value in {"agent_stop", "user_stop"},
                    truncated=o.done and o.termination_reason.value not in {"agent_stop", "user_stop"},
                    done=o.done, termination_reason=o.termination_reason.value if o.done else None,
                    step_index=o.step_count,
                    events=[m.model_dump(mode="json") for m in o.trajectory])

    def step(self, response):
        if self.orch is None or self.orch.done:
            raise ValueError("banking_episode_not_active")
        self.pending_response = response
        self.orch.step()
        self.orch._check_termination()
        self._advance()
        return self.observe()

    def finalize(self, reason=None):
        from tau2.data_model.simulation import TerminationReason
        o = self.orch
        if not o.done:
            o.done = True
            o.termination_reason = TerminationReason.MAX_STEPS
        sim = o._finalize().model_dump(mode="json")
        return dict(schema="tau3_banking_trajectory_v1", source_commit=TAU_COMMIT,
                    task_hash=digest(self.task), retrieval_config=self.task["retrieval_config"],
                    simulation=sim, initial_db_hash=self.initial_hash, final_db_hash=self.env.get_db_hash(),
                    final_state=self.env.tools.db.model_dump(mode="json"),
                    shell_verified=getattr(self, "shell_verified", False), external_termination=reason,
                    model_calls=self.model_calls)

    def score(self, payload):
        from tau2.data_model.tasks import Task
        from tau2.data_model.simulation import SimulationRun
        from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
        from tau2.domains.banking_knowledge.environment import get_environment
        from tau2.registry import registry
        from tau2.runner.build import _derive_read_log_allowlist
        self._install_model_transport()
        task = Task.model_validate(payload["ground_truth"]["task"])
        trajectory = payload["trajectory"]
        # Fresh official environments, strict replay of mutating agent AND user tools.
        result = evaluate_simulation(SimulationRun.model_validate(trajectory["simulation"]), task,
                    EvaluationType.ALL, False, "banking_knowledge",
                    env_kwargs=dict(retrieval_variant=trajectory["retrieval_config"],
                                    read_log_allowlist=_derive_read_log_allowlist(task)), strict_replay=True)
        return result.model_dump(mode="json")

    def handle(self, action, payload):
        if action == "initialize":
            return self.initialize(payload)
        if action == "step":
            return self.step(payload["response"])
        if action == "finalize":
            return self.finalize(payload.get("reason"))
        if action == "score":
            return self.score(payload)
        raise ValueError("unknown_banking_action")
