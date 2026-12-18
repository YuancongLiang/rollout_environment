"""Public RLVRVerifier for attested v2 evidence, with official or registered tasks."""
import asyncio
import math
import time
from dataclasses import asdict, is_dataclass
from .backends import BwrapBackend
from .evidence import EvidenceSigner
from .tau_contract import COMMIT, decoded, is_custom, validate_environment, validate_gold, verifier_spec
from .util import digest

MODEL_TERMINATIONS = {'agent_stop', 'user_stop', 'max_steps', 'too_many_errors',
                      'agent_error', 'context_window_exceeded'}
MODEL_EXTERNAL = {None, 'maximum_agent_steps_exceeded', 'response_incomplete'}
BASES = ('DB', 'ENV_ASSERTION', 'ACTION', 'COMMUNICATE', 'NL_ASSERTION')


def judge_description(broker):
    """Deployment identity only; never copy credentials or arbitrary broker state."""
    models = getattr(broker, 'models', None)
    model = models.get('evaluator') if isinstance(models, dict) else None
    cfg = getattr(model, 'config', None)
    if not is_dataclass(cfg):
        return {'transport': 'injected_callback' if broker else 'unconfigured'}
    return {k: v for k, v in asdict(cfg).items() if k in {
        'base_url', 'model', 'max_tokens', 'temperature', 'timeout_seconds', 'enable_thinking'}}


def validate_trajectory(trajectory, env):
    required = {'schema', 'source_commit', 'task_hash', 'environment', 'simulation',
                'initial_db_hash', 'final_db_hash', 'initial_user_db_hash', 'final_user_db_hash',
                'final_state', 'final_user_state',
                'external_termination', 'model_calls'}
    if not isinstance(trajectory, dict) or not required <= trajectory.keys():
        raise ValueError('incomplete_tau_trajectory')
    if (trajectory['schema'] != 'tau_bench_trajectory_v1' or trajectory['source_commit'] != COMMIT
            or trajectory['task_hash'] != digest(env) or trajectory['environment'] != env):
        raise ValueError('tau_trajectory_identity_mismatch')
    sim = trajectory['simulation']
    if (not isinstance(sim, dict) or sim.get('task_id') != env['task']['id']
            or sim.get('seed') != env['seed'] or sim.get('mode') != 'half_duplex'
            or (not is_custom(env) and sim.get('language_context') != env['language_context'])):
        raise ValueError('tau_simulation_binding_mismatch')
    if is_custom(env):
        context = sim.get('language_context')
        if (not isinstance(context, dict) or context.get('language') != env['language']
                or context.get('mode') != 'text' or context.get('canonical_task_id') != env['task']['id']):
            raise ValueError('tau_custom_simulation_binding_mismatch')
        # The scoring worker reconstructs and compares the complete context,
        # including the normalized Task digest and pinned language artifacts.
    messages = sim.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError('missing_tau_messages')
    # Check ALL events, including reads and user tools. Official DB replay can
    # short circuit for empty criteria and skips reads; neither permits holes.
    pending = []
    seen = set()
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError('invalid_tau_message')
        if message.get('role') == 'tool':
            if not pending or message.get('id') != pending.pop(0) or 'content' not in message:
                raise ValueError('tau_tool_evidence_mismatch')
        else:
            if pending:
                raise ValueError('missing_tau_tool_result')
            if message.get('role') not in {'system', 'assistant', 'user'}:
                raise ValueError('invalid_tau_message_role')
            for call in message.get('tool_calls') or []:
                if (not isinstance(call, dict) or not isinstance(call.get('id'), str)
                        or call['id'] in seen or not isinstance(call.get('name'), str)
                        or not isinstance(call.get('arguments'), dict)
                        or call.get('requestor') != message['role']):
                    raise ValueError('invalid_tau_tool_call')
                seen.add(call['id']); pending.append(call['id'])
    if pending:
        raise ValueError('missing_tau_tool_result')
    if trajectory['external_termination'] not in MODEL_EXTERNAL:
        raise ValueError('tau_system_interruption:' + str(trajectory['external_termination']))
    if sim.get('termination_reason') not in MODEL_TERMINATIONS:
        raise ValueError('tau_system_termination:' + str(sim.get('termination_reason')))


class TauVerifier:
    def __init__(self, config, *, broker=None, backend=None, loop=None):
        if backend is not None and loop is None:
            raise ValueError('tau_backend_requires_owner_loop')
        self.config, self.broker, self.backend, self.loop = config, broker, backend, loop

    def verify(self, response, ground_truth, spec, *, prompt=None, metadata=None, answer_format=None):
        from rlvr_verifier.types import VerificationResult
        started = time.perf_counter()
        details = {'source_version': '2.0.0', 'source_commit': COMMIT,
                   'judge': judge_description(self.broker), 'trainable': False}
        try:
            if (not isinstance(metadata, dict) or not isinstance(metadata.get('tau_bench'), dict)
                    or set(metadata['tau_bench']) != {'environment'}):
                raise ValueError('missing_or_invalid_tau_metadata')
            env = validate_environment(metadata['tau_bench']['environment'])
            if spec != verifier_spec(env) or answer_format not in (None, 'auto') or prompt not in (None, []):
                raise ValueError('unsupported_tau_verifier')
            gt = validate_gold(ground_truth, env)
            basis = gt['task']['evaluation_criteria']['reward_basis']
            details.update(domain=env['domain'], language=env['language'], task_id=env['task']['id'],
                task_sha256=gt['task_sha256'], generation_task_sha256=gt['generation_task_sha256'],
                binding_revision=env.get('binding_revision'), task_source=env.get('task_source'),
                seed=env['seed'], reward_basis=basis,
                components={b: {'in_basis': b in basis, 'status': 'pending' if b in basis else 'not_in_basis'} for b in BASES})
            trajectory = EvidenceSigner(self.config.artifact_root).verify(decoded(response))
            validate_trajectory(trajectory, env)
            details['termination_reason'] = trajectory['simulation']['termination_reason']
            details['evidence_complete'] = trajectory['external_termination'] is None and details['termination_reason'] in {'agent_stop', 'user_stop'}
            details['external_termination'] = trajectory['external_termination']
            async def score():
                backend = self.backend or BwrapBackend(self.config)
                session = await backend.open_session('tau_bench', broker=self.broker)
                details['scoring_artifact'] = str(session.root)
                try:
                    return await session.request('score', request_id='score', trajectory=trajectory, ground_truth=gt)
                finally:
                    await session.close_session()
            try:
                caller_loop = asyncio.get_running_loop()
            except RuntimeError:
                caller_loop = None
            if self.backend:
                if self.loop.is_closed() or not self.loop.is_running() or caller_loop is self.loop:
                    raise ValueError('tau_backend_loop_unavailable_or_blocked')
                future = asyncio.run_coroutine_threadsafe(score(), self.loop)
                try:
                    raw = future.result(timeout=self.config.limits.episode_seconds + self.config.limits.queue_seconds + 10)
                except BaseException:
                    future.cancel()
                    raise
            else:
                if caller_loop is not None:
                    raise ValueError('tau_sync_verify_requires_worker_thread')
                raw = asyncio.run(score())
            reward = raw['reward']
            if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError('invalid_tau_reward')
            details['tau_bench'] = raw
            details['reward_breakdown'] = raw.get('reward_breakdown')
            stopped = details['termination_reason'] in {'agent_stop', 'user_stop'} and trajectory['external_termination'] is None
            check_keys = dict(DB='db_check', ENV_ASSERTION='env_assertions', ACTION='action_checks',
                              COMMUNICATE='communicate_checks', NL_ASSERTION='nl_assertions')
            for b, component in details['components'].items():
                component['executed'] = stopped and (component['in_basis'] or b in {'DB', 'ENV_ASSERTION', 'ACTION'})
                component['checks'] = raw.get(check_keys[b])
                if component['in_basis']:
                    component['status'] = 'checked' if stopped else 'not_evaluated_model_termination'
                    component['reward'] = (raw.get('reward_breakdown') or {}).get(b)
            # A model output-budget cutoff is not a host failure, but cannot earn
            # a reward from the previously completed prefix of the simulation.
            if trajectory['external_termination'] is not None:
                reward = 0.0
            details['trainable'] = True
            return VerificationResult(stopped and reward == 1, float(reward), 'pass' if stopped and reward == 1 else 'fail',
                'tau_bench:all', 'custom_tau_bench_v2' if is_custom(env) else 'official_tau_bench_v2', details=details)
        except Exception as exc:
            for component in details.get('components', {}).values():
                if component['status'] == 'pending':
                    component['status'] = 'unavailable_due_to_error'
            details['error_type'] = getattr(exc, 'code', type(exc).__name__)
            details['error'] = str(exc)
            return VerificationResult(False, 0.0, 'error', 'tau_bench:error', str(exc), details=details)
        finally:
            details['scoring_seconds'] = time.perf_counter() - started
