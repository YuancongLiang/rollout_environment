"""Public RLVRVerifier integration, without replacing its existing routes."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from functools import partial
import json
import math
import time

from .backends import BwrapBackend
from .banking_contract import VERIFIER, validate_task, load_task
from .config import TAU_COMMIT
from .errors import EnvironmentError
from .evidence import EvidenceSigner
from .util import atomic_json, digest, write_evidence


# Synchronous verification blocks on the owner loop. That loop needs its default
# executor for worker startup and I/O, even when every scoring thread is busy.
_SCORING = ThreadPoolExecutor(max_workers=32, thread_name_prefix="rollout-score")


class BFCLRuntimeBridge:
    require_attested_agentic = True

    def __init__(self, config, *, backend=None, loop=None):
        self.config, self.backend, self.loop = config, backend, loop

    def validate_agentic(self, value, task):
        from .agentic_contract import SCHEMA
        from .config import BFCL_COMMIT
        body = EvidenceSigner(self.config.artifact_root).verify(value)
        if (body.get('schema') != SCHEMA or body.get('source_commit') != BFCL_COMMIT
                or body.get('task_hash') != task['task_hash'] or body.get('category') != task['category']
                or body.get('source_id') != task['source_id']
                or body.get('kind') != 'answer' or body.get('protocol_version') != '2' or task['kind'] != 'answer'
                or body.get('bootstrap') is not False):
            raise ValueError('agentic_trajectory_identity_mismatch')
        if not body.get('sample_id') or not body.get('model_identity',{}).get('run_version'):
            raise ValueError('agentic_evidence_identity_missing')
        complete = body.get('completed') is True
        if complete:
            turns = body['turns']
            if len(turns) != len(task['interaction']['turns']) or body['termination_reason'] != 'completed':
                raise ValueError('agentic_completion_mismatch')
            last = turns[-1]['steps'][-1]
            if last['parsing']['has_calls'] or last['parsing']['status'] in {'incomplete','blocked'} or body['final_response'] != last['response']:
                raise ValueError('agentic_final_response_mismatch')
        return dict(completed=complete, final_response=body.get('final_response'), details=dict(
            attested=True, sample_id=body['sample_id'], episode_id=body['episode_id'],
            baseline_fingerprint=body['baseline_fingerprint'], search_identity=body['search_identity'],
            model_identity=body['model_identity'], termination_reason=body['termination_reason']))

    @contextmanager
    def worker(self):
        from rlvr_verifier.bfcl_runtime import BFCLBackendError
        loop = None if self.backend else asyncio.new_event_loop()
        def run(coro):
            return asyncio.run_coroutine_threadsafe(coro, self.loop).result() if self.backend else loop.run_until_complete(coro)
        session = None
        try:
            backend = self.backend or BwrapBackend(self.config)
            session = run(backend.open_session("bfcl_v4"))
            class Worker:
                counter = 0
                def request(self, action, **payload):
                    self.counter += 1
                    return run(session.request(action, request_id=str(self.counter), **payload))
            yield Worker()
        except EnvironmentError as exc:
            raise BFCLBackendError(str(exc)) from exc
        finally:
            if session:
                run(session.close_session())
            if loop:
                loop.close()


class BankingVerifier:
    def __init__(self, config, *, broker=None, backend=None, loop=None):
        self.config, self.broker, self.backend, self.loop = config, broker, backend, loop

    def verify(self, response, ground_truth, spec, *, prompt=None, metadata=None, answer_format=None):
        from rlvr_verifier.types import VerificationResult
        try:
            if spec != VERIFIER or answer_format not in (None, "auto"):
                raise ValueError("unsupported_banking_verifier")
            task = validate_task(metadata["tau3_banking"]["task"])
            gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
            _, pinned_gold = load_task(self.config.tau_source, task["id"], task["retrieval_config"], task["seed"])
            if gt != pinned_gold:
                raise ValueError("banking_ground_truth_not_pinned_official_task")
            value = json.loads(response) if isinstance(response, str) else response
            trajectory = EvidenceSigner(self.config.artifact_root).verify(value)
            if set(gt) != {"schema", "source_commit", "task_hash", "task"} or gt["schema"] != "tau3_banking_ground_truth_v1" or gt["source_commit"] != TAU_COMMIT:
                raise ValueError("invalid_banking_ground_truth")
            if trajectory["schema"] != "tau3_banking_trajectory_v1" or trajectory["source_commit"] != TAU_COMMIT or trajectory["task_hash"] != digest(task) or gt["task_hash"] != digest(task):
                raise ValueError("banking_task_hash_mismatch")
            if any(gt["task"].get(k) != task[k] for k in ["id", "user_scenario", "initial_state", "user_tools"]):
                raise ValueError("banking_ground_truth_context_mismatch")
            if trajectory["retrieval_config"] != task["retrieval_config"] or trajectory["simulation"]["task_id"] != task["id"]:
                raise ValueError("banking_trajectory_identity_mismatch")
            if trajectory.get("external_termination"):
                return VerificationResult(False, 0.0, "fail", "tau3_banking:all", "episode_truncated")
            async def score():
                b = self.backend or BwrapBackend(self.config)
                s = await b.open_session("tau3_banking", broker=self.broker)
                try:
                    return await s.request("score", request_id="score", trajectory=trajectory, ground_truth=gt)
                finally:
                    await s.close_session()
            raw = asyncio.run_coroutine_threadsafe(score(), self.loop).result() if self.backend else asyncio.run(score())
            score_value = float(raw["reward"])
            return VerificationResult(score_value == 1.0, score_value, "pass" if score_value == 1 else "fail",
                    "tau3_banking:all", "official_tau3_banking", details={"tau3_banking": raw, "source_commit": TAU_COMMIT})
        except Exception as exc:
            return VerificationResult(False, 0.0, "error", "tau3_banking:error", str(exc),
                                      details={"error_type": type(exc).__name__})


def create_verifier(config, *, broker=None, backend=None, loop=None):
    from rlvr_verifier import RLVRVerifier
    from .tau_verifier import TauVerifier
    return RLVRVerifier(bfcl_runtime=BFCLRuntimeBridge(config, backend=backend, loop=loop),
                        dangerous_log=__import__("pathlib").Path(config.artifact_root) / "dangerous_samples.jsonl",
                        interactive_verifiers={"tau_bench": TauVerifier(config, broker=broker, backend=backend, loop=loop), "tau3_banking": BankingVerifier(config, broker=broker, backend=backend, loop=loop)})


async def verify_async(engine, response, ground_truth, *, verifier, prompt=None, metadata=None):
    """Run a synchronous interactive verifier without blocking worker startup.

    Construct the engine on the owner loop with create_verifier. The result is
    a VerificationResult. The caller owns artifact publication and retry policy.
    """
    verify = partial(engine.verify, response, ground_truth,
                     verifier=verifier, prompt=prompt, metadata=metadata)
    work = _SCORING.submit(copy_context().run, verify)
    future = asyncio.wrap_future(work)
    try:
        result = await asyncio.shield(future)
    except asyncio.CancelledError:
        # A running verifier can still need this loop to close its sandbox.
        # Cancel queued work, drain active work before the caller exits.
        work.cancel()
        await asyncio.gather(future, return_exceptions=True)
        raise
    if type(result.score) not in (int, float) or not math.isfinite(result.score):
        raise ValueError("invalid_interactive_verifier_score")
    return result


async def score_record(record, ground_truth, *, config, verifier, prompt=None, metadata=None, broker=None, backend=None):
    if record["status"] in {"error", "cancelled"}:
        record["trainable"] = False
        return record
    started = time.monotonic()
    try:
        engine = create_verifier(config, broker=broker, backend=backend, loop=asyncio.get_running_loop())
        result = await verify_async(engine, record["trajectory"], ground_truth,
                                    verifier=verifier, prompt=prompt, metadata=metadata)
        record["score"] = result.as_dict()
        if result.status not in {"pass", "fail"}:
            record.update(status="error", trainable=False,
                          error={"code": "verification_error", "detail": result.reason})
    except asyncio.CancelledError:
        record.update(status="cancelled", trainable=False, score=None, error={"code": "verification_cancelled"})
        raise
    except Exception as exc:
        record.update(status="error", trainable=False, score=None,
                      error={"code": "verification_exception", "detail": type(exc).__name__})
        raise
    finally:
        if "runtime" in record:
            record["runtime"].setdefault("timings", {})["scoring_seconds"] = time.monotonic() - started
        if record.get("artifact"):
            await write_evidence(atomic_json, record["artifact"], record)
    return record
