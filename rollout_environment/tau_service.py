"""Pinned official v2 loader, text orchestrator and ALL evaluator in a trusted worker.

Only validated native tools are exposed; this route never enables shell retrieval.
The registered full task is resolved privately for binding checks and scoring settings.
Neither goals nor the source data tree enter candidate model observations.
"""
import time
from .banking_service import BankingService
from .tau_contract import COMMIT, PROJECTION, is_custom, validate_environment, validate_gold
from .util import digest


class TauService(BankingService):
    def _load(self, value):
        from tau2.multilingual.runtime import load_language, extension_for_domain, resolve_task, task_payload
        from tau2.runner.presets import binding_revision
        env = validate_environment(value)
        loaded = load_language(env['language'], env['domain'], mode='text',
            pack_extension=extension_for_domain(env['language'], env['domain']))
        if is_custom(env):
            from tau2.data_model.tasks import Task
            from .tau_custom import registered_task
            raw = registered_task(env)
            task = Task.model_validate(raw)
            # The pinned English registry binding supports caller-provided
            # Tasks. Its language/document pins remain official; task identity
            # is independently bound to our registered source revision.
            context = resolve_task(loaded, task, seed=env['seed'])
            return env, loaded, task, context, raw
        if binding_revision(loaded) != env['binding_revision']:
            raise ValueError('tau_binding_revision_mismatch')
        task = loaded.task_index.get(env['task']['id'])
        if task is None:
            raise ValueError('tau_task_not_in_official_binding')
        raw = task_payload(task)
        if {k: raw.get(k) for k in PROJECTION} != env['task']:
            raise ValueError('tau_projection_not_official')
        context = resolve_task(loaded, task, seed=env['seed'])
        if context.model_dump(mode='json') != env['language_context']:
            raise ValueError('tau_language_context_not_official')
        return env, loaded, task, context, raw

    def initialize(self, payload):
        from tau2.data_model.simulation import TextRunConfig
        from tau2.runner.build import build_text_orchestrator
        from tau2.utils.utils import get_now
        from loguru import logger
        logger.remove()
        logger.add(__import__('sys').stderr, level='WARNING')
        self.task, loaded, task, context, raw = self._load(payload['task'])
        self.language_context = context.model_dump(mode='json')
        self._install_model_transport()
        config = TextRunConfig(domain=self.task['domain'], language=self.task['language'],
            agent='llm_agent', user='user_simulator', llm_agent='openai/rollout-agent',
            llm_user='openai/rollout-user', llm_args_user={'temperature': 0.0},
            seed=self.task['seed'], max_steps=payload.get('max_steps', 200), max_errors=10,
            retrieval_config=self.task['retrieval_config'], localize_db=True,
            task_set_name=context.task_selection.task_set_name,
            task_split_name=context.task_selection.task_split_name, pack_extension=loaded.pack_extension)
        self.orch = build_text_orchestrator(config, task, simulation_id=payload['episode_id'], language_context=context)
        # The builder uses the registered full task for read-log policy and binding
        # validation. Runtime interaction needs only the generation projection.
        from tau2.data_model.tasks import Task
        self.orch.task = Task.model_validate(self.task['task'])
        self.env = self.orch.environment
        self.orch._run_start_time = get_now()
        self.orch._run_start_perf = time.perf_counter()
        self.orch.initialize()
        self.initial_hash = self.env.get_db_hash()
        self.initial_user_hash = self.env.get_user_db_hash()
        self._advance()
        return self.observe()

    def finalize(self, reason=None):
        from tau2.data_model.simulation import TerminationReason
        o = self.orch
        if not o.done:
            o.done = True
            o.termination_reason = TerminationReason.MAX_STEPS
        sim = o._finalize().model_dump(mode='json')
        # Official outer runner normally attaches this after orchestrator.run().
        sim['language_context'] = self.language_context
        return dict(schema='tau_bench_trajectory_v1', source_commit=COMMIT, task_hash=digest(self.task),
            environment=self.task, simulation=sim, initial_db_hash=self.initial_hash,
            initial_user_db_hash=self.initial_user_hash, final_user_db_hash=self.env.get_user_db_hash(),
            final_db_hash=self.env.get_db_hash(), final_state=self.env.tools.db.model_dump(mode='json'),
            final_user_state=self.env.user_tools.db.model_dump(mode='json') if self.env.user_tools else None,
            external_termination=reason, model_calls=self.model_calls)

    def score(self, payload):
        from tau2.data_model.simulation import SimulationRun
        from tau2.data_model.semantic_communication import CommunicateScoring
        from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
        from tau2.multilingual.runtime import language_environment_kwargs
        from tau2.runner.build import _derive_read_log_allowlist
        from tau2.registry import registry
        from tau2.orchestrator.modes import CommunicationMode
        from .tau_verifier import validate_trajectory
        from copy import deepcopy
        env, loaded, task, context, raw = self._load(payload['trajectory']['environment'])
        gt = validate_gold(payload['ground_truth'], env)
        if gt['task'] != raw:
            raise ValueError('tau_ground_truth_not_registered_task' if is_custom(env)
                             else 'tau_ground_truth_not_pinned_official_task')
        validate_trajectory(payload['trajectory'], env)
        if payload['trajectory']['simulation']['language_context'] != context.model_dump(mode='json'):
            raise ValueError('tau_language_context_binding_mismatch')
        self._install_model_transport()
        kwargs = language_environment_kwargs(loaded)
        if env['domain'] == 'banking_knowledge':
            kwargs.update(retrieval_variant='bm25', task=task, read_log_allowlist=_derive_read_log_allowlist(task))
        if env['domain'] == 'telecom':
            kwargs['policy_type'] = 'manual'
        # Self-reported rewards are not input to scoring, including malformed ones.
        simulation_payload = dict(payload['trajectory']['simulation'])
        simulation_payload.pop('reward_info', None)
        simulation = SimulationRun.model_validate(simulation_payload)
        constructor = registry.get_env_constructor(env['domain'])
        initial = task.initial_state
        init = dict(initialization_data=initial.initialization_data if initial else None,
                    initialization_actions=initial.initialization_actions if initial else None)
        history = initial.message_history if initial and initial.message_history else []
        predicted = constructor(solo_mode=False, **deepcopy(kwargs))
        predicted.set_state(**init, message_history=history, strict=True)
        evidence = payload['trajectory']
        if (predicted.get_db_hash() != evidence['initial_db_hash']
                or predicted.get_user_db_hash() != evidence['initial_user_db_hash']):
            raise ValueError('tau_initial_state_evidence_mismatch')
        predicted = constructor(solo_mode=False, **deepcopy(kwargs))
        predicted.set_state(**init, message_history=list(simulation.messages), strict=True)
        if (predicted.get_db_hash() != evidence['final_db_hash']
                or predicted.get_user_db_hash() != evidence['final_user_db_hash']
                or predicted.tools.db.model_dump(mode='json') != evidence['final_state']
                or (predicted.user_tools.db.model_dump(mode='json') if predicted.user_tools else None) != evidence['final_user_state']):
            raise ValueError('tau_final_state_evidence_mismatch')
        # Upstream logs and swallows exceptions in golden actions. Fail explicitly
        # for broken pinned fixtures instead of accepting an accidental no-op DB.
        golden = constructor(solo_mode=False, **deepcopy(kwargs))
        golden.set_state(**init, message_history=history, strict=True)
        for action in task.evaluation_criteria.actions or []:
            golden.make_tool_call(tool_name=action.name, requestor=action.requestor, **action.arguments)
        result = evaluate_simulation(simulation, task,
            EvaluationType.ALL, False, env['domain'], mode=CommunicationMode.HALF_DUPLEX, env_kwargs=kwargs, strict_replay=True,
            communicate_scoring=CommunicateScoring(scorer='semantic'), customer_language=env['language'])
        # The upstream NL judge accepts an empty results array as all([]). A
        # malformed judge response is an infrastructure failure, never a reward.
        expected = task.evaluation_criteria.nl_assertions or []
        checks = result.nl_assertions or []
        if (simulation.termination_reason.value in {'agent_stop', 'user_stop'}
                and 'NL_ASSERTION' in [b.value for b in task.evaluation_criteria.reward_basis]
                and expected and sorted(c.nl_assertion for c in checks) != sorted(expected)):
            raise ValueError('incomplete_nl_assertion_judge_result')
        output = result.model_dump(mode='json')
        output['evaluator'] = 'tau2.evaluator.evaluator.evaluate_simulation'
        output['strict_replay'] = True
        output['communication_mode'] = 'half_duplex'
        output['judge_calls'] = [c for c in self.model_calls if c['purpose'] == 'evaluator']
        return output
