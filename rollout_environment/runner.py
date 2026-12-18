from __future__ import annotations

import asyncio
import copy
import time
import uuid
from pathlib import Path

from .backends import BwrapBackend
from .config import BFCL_COMMIT, TAU_COMMIT
from .tau_contract import COMMIT as TAU_V2_COMMIT
from . import __version__
from .errors import EnvironmentError
from .evidence import EvidenceSigner
from .tokens import Generation
from .util import append_step, atomic_json, write_evidence


class EpisodeRunner:
    """Asynchronous model callback -> official task adapter -> isolated session.

    This generation API deliberately has no ground_truth parameter.
    Call score_record separately with an independent scoring context.
    """
    def __init__(self, backend: BwrapBackend):
        self.backend = backend

    async def run(self, adapter, generate, *, sample_id, attempt=1, broker=None, require_tokens=False):
        episode_id = uuid.uuid4().hex
        record = dict(schema="rollout_record_v1", sample_id=str(sample_id), task_hash=adapter.task_hash,
                      attempt=attempt, episode_id=episode_id, backend="bwrap", adapter=adapter.name,
                      adapter_version=__version__, source_commit=BFCL_COMMIT if adapter.name in {"bfcl_v4", "bfcl_v4_agentic"} else TAU_V2_COMMIT if adapter.name == "tau_bench" else TAU_COMMIT,
                      capabilities=self.backend.capabilities(), model_calls=[], external_calls=[], segments=[], events=[],
                      terminated=False, truncated=False, status="running", error=None, trajectory=None,
                      score=None, trainable=False)
        session = None
        start = time.monotonic()
        async def run_broker(purpose, request):
            if broker is None:
                raise EnvironmentError("model_broker_unavailable", purpose)
            ts = time.monotonic()
            entry = dict(purpose=purpose, request=copy.deepcopy(request),
                         timestamp=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
            try:
                response = await broker(purpose, copy.deepcopy(request))
                entry.update(response=response,
                    http_request=broker.request_payload(purpose, request) if hasattr(broker, "request_payload") else None)
                return response
            except EnvironmentError as exc:
                entry['error'] = exc.as_dict()
                raise
            finally:
                entry['elapsed_seconds'] = time.monotonic() - ts
                record["external_calls" if purpose in {"search", "fetch"} else "model_calls"].append(entry)
        reason = None
        async def body():
            nonlocal session, reason
            session = await self.backend.open_session(adapter.name, episode_id=episode_id, broker=run_broker)
            if adapter.name == "bfcl_v4_agentic" and not adapter.bootstrap and adapter.baseline:
                EvidenceSigner(self.backend.config.artifact_root).verify(adapter.baseline)
                if adapter.task["environment"]["memory_backend"] == "vector":
                    if not session.asset_versions["embedding"]:
                        raise EnvironmentError("offline_embedding_asset_required")
                    if adapter.baseline["identity"]["embedding"] != session.asset_versions["embedding"]:
                        raise ValueError("baseline_embedding_mismatch")
            observation = await adapter.initialize(session)
            offsets = dict(model_calls=0, external_calls=0, events=0, segments=0)
            for i in range(self.backend.config.limits.max_agent_steps):
                if adapter.terminated or adapter.truncated:
                    break
                ts = time.monotonic()
                try:
                    generation = await asyncio.wait_for(generate(copy.deepcopy(observation)), self.backend.config.limits.model_seconds)
                except asyncio.TimeoutError as exc:
                    raise EnvironmentError("model_timeout", "agent") from exc
                except EnvironmentError:
                    raise
                except Exception as exc:
                    raise EnvironmentError("model_service_error", type(exc).__name__) from exc
                if not isinstance(generation, Generation):
                    generation = Generation(response=generation)
                if require_tokens or generation.output_token_ids is not None:
                    record["segments"].append(generation.segment(i))
                record["model_calls"].append(dict(purpose="agent", request=observation,
                    response=generation.response, elapsed_seconds=time.monotonic() - ts,
                    finish_reason=generation.finish_reason, generation_metadata=generation.metadata))
                if generation.finish_reason == "length":
                    reason = "response_incomplete"
                    record["truncated"] = True
                    break
                observation = await adapter.step(generation.response, request_id=f"agent-{i}")
                record["events"] = adapter.events
                # Persist only this step's additions. Await each write for backpressure.
                delta = {k: record[k][offset:] for k, offset in offsets.items()}
                await write_evidence(append_step, session.root / "partial.jsonl",
                                     dict(episode_id=episode_id, step=i, **delta))
                offsets = {k: len(record[k]) for k in offsets}
                if adapter.terminated or adapter.truncated:
                    break
            else:
                reason = "maximum_agent_steps_exceeded"
                record["truncated"] = True
            record["terminated"] = adapter.terminated
            record["truncated"] = record["truncated"] or adapter.truncated
            if hasattr(adapter, "finish"):
                await adapter.finish(reason)
            record["trajectory"] = adapter.finalize(reason)
            if adapter.name == "bfcl_v4_agentic":
                record["trajectory"].update(sample_id=str(sample_id), runtime_config=self.backend.config.as_dict(),
                    external_calls=copy.deepcopy(record["external_calls"]))
            if adapter.name in {"tau3_banking", "tau_bench", "bfcl_v4_agentic"}:
                record["trajectory"] = EvidenceSigner(self.backend.config.artifact_root).sign(record["trajectory"])
            record["status"] = "truncated" if record["truncated"] else "completed"
            record["trainable"] = bool(record["segments"]) and not getattr(adapter, "bootstrap", False)
        try:
            await asyncio.wait_for(body(), self.backend.config.limits.episode_seconds + self.backend.config.limits.queue_seconds)
        except asyncio.CancelledError:
            record.update(status="cancelled", error=dict(code="cancelled"), trainable=False)
            raise
        except Exception as exc:
            err = exc if isinstance(exc, EnvironmentError) else EnvironmentError("episode_timeout" if isinstance(exc, asyncio.TimeoutError) else "invalid_task_or_response", str(exc))
            record.update(status="error", error=err.as_dict(), trainable=False,
                          truncated=err.code in {"episode_timeout", "context_window_exceeded"})
            record["trajectory"] = adapter.finalize("backend_error:" + err.code)
        finally:
            record["events"] = adapter.events
            record["elapsed_seconds"] = time.monotonic() - start
            if session:
                try:
                    await session.close_session()
                except Exception as exc:
                    cleanup_error = dict(code="session_cleanup_failed", detail=str(exc))
                    if record["status"] in {"error", "cancelled"}:
                        record["error"]["cleanup_error"] = cleanup_error
                    else:
                        record.update(status="error", trainable=False, error=cleanup_error)
                record["runtime"] = dict(pid=session.process.pid, process_identity=session.identity,
                                         timings=session.timings, evidence_dir=str(session.root),
                                         environment=session.environment_info, asset_versions=session.asset_versions)
            path = (session.root if session else Path(self.backend.config.artifact_root) / episode_id) / "record.json"
            record["artifact"] = str(path)
            await write_evidence(atomic_json, path, record)
            if record["status"] in {"completed", "truncated"}:
                # The full record supersedes the journal only after atomic publication.
                path.with_name("partial.jsonl").unlink(missing_ok=True)
        return record
