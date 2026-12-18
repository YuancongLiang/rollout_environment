"""OpenEnv Harbor full-episode bridge; the remote Harbor harness owns the loop.

HTTP MCP lifecycle follows openenv.core.mcp_client at the commit in
harbor-dependencies.lock.json. Workers only need aiohttp, not Harbor's sandbox SDKs.
"""

import asyncio
import copy
import json
import logging
import math
import os
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .errors import EnvironmentError
from .tokens import Generation
from .util import atomic_json, write_evidence

_NEUTRAL = {
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
_TEXT_FLAGS = {"skip_special_tokens", "no_stop_trim", "spaces_between_special_tokens"}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _url(value):
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("harbor_requires_http_url_without_embedded_credentials")
    return value.rstrip("/")


def policy_binding(args, config, *, evaluation=False):
    full_vocab = (
        getattr(args, "use_opd", False)
        and getattr(args, "opd_objective", None) == "full_vocab_reverse_kl"
    )
    if not (full_vocab and not evaluation or config.get("llm_url") == "managed"):
        return None
    if config.get("policy_binding") != "slime_sync":
        raise ValueError(
            "harbor_requires_policy_binding_slime_sync_for_actual_weight_version"
        )
    from slime.opd.synchronous_policy import require_binding

    return require_binding(args)


def prepare_request(args, task, params, config, *, evaluation=False, sample_index=0):
    """Project task identity only; model/sandbox/credentials come from deployment."""
    if getattr(args, "group_rm", False):
        raise ValueError("harbor_group_rm_not_supported")
    row = task["row"]
    if (
        task.get("adapter", "harbor") != "harbor"
        or row.get("rollout_adapter") != "harbor"
    ):
        raise ValueError("task_adapter_route_mismatch")
    if not evaluation and row.get("training_ready") is not True:
        raise ValueError("training_not_enabled_for_this_record")
    binding = policy_binding(args, config, evaluation=evaluation)
    llm_url = (
        binding.endpoint(config["llm_url"], sample_index)
        if binding
        else config["llm_url"]
    )
    env = row["environment"]
    if set(env) != {"split", "task_index", "task_id"}:
        raise ValueError("harbor_environment_requires_only_split_task_index_task_id")
    if env["split"] not in config["datasets"] or not isinstance(env["split"], str):
        raise ValueError("harbor_dataset_not_allowed")
    if (
        type(env["task_index"]) is not int
        or env["task_index"] < 0
        or not isinstance(env["task_id"], str)
        or not env["task_id"]
    ):
        raise ValueError("invalid_harbor_task_identity")
    _url(config["base_url"])
    _url(llm_url)
    if not config.get("artifact_root"):
        raise ValueError("harbor_artifact_root_required")
    for key in ("timeout_seconds", "agent_timeout_sec", "cleanup_timeout_seconds"):
        value = config.get(
            key,
            {
                "timeout_seconds": 1800,
                "agent_timeout_sec": 600,
                "cleanup_timeout_seconds": 15,
            }[key],
        )
        if not _finite(value) or value <= 0:
            raise ValueError("invalid_harbor_timeout")
    limit = config.get("agent_step_limit", 100)
    if type(limit) is not int or limit <= 0:
        raise ValueError("harbor_positive_agent_step_limit_required")
    unknown = set(params) - {
        "temperature",
        *_NEUTRAL,
        "max_new_tokens",
        "stop",
        "stop_token_ids",
        *_TEXT_FLAGS,
    }
    if unknown or params.get("stop") or params.get("stop_token_ids"):
        raise ValueError("harbor_sampling_option_not_supported")
    cap = config["max_output_tokens"]
    if type(cap) is not int or cap <= 0 or params.get("max_new_tokens") != cap:
        raise ValueError("harbor_max_new_tokens_must_match_server_max_output_tokens")
    temperature = params.get("temperature", getattr(args, "rollout_temperature", 1.0))
    if (
        not _finite(temperature)
        or temperature < 0
        or (not evaluation and temperature == 0)
    ):
        raise ValueError("invalid_harbor_temperature")
    policy = {"temperature": temperature}
    for key, neutral in _NEUTRAL.items():
        value = params.get(key, neutral)
        if key == "top_k" and type(value) is int and value == 0:
            value = -1
        if not _finite(value) or (key == "top_k" and type(value) is not int):
            raise ValueError("invalid_harbor_sampling_value")
        if (not evaluation or key not in {"top_p", "top_k"}) and value != neutral:
            raise ValueError("harbor_training_requires_full_vocabulary_sampling")
        if (
            key == "top_p"
            and not 0 < value <= 1
            or key == "top_k"
            and value != -1
            and value < 1
        ):
            raise ValueError("invalid_harbor_sampling_value")
        if not evaluation or key in {"top_p", "top_k"}:
            policy[key] = value
    if evaluation and temperature > 2:
        raise ValueError("harbor_eval_temperature_must_not_exceed_two")
    request = {
        "split": env["split"],
        "task_index": env["task_index"],
        "harness": config["harness"],
        "sandbox": config["sandbox"],
        "llm_url": llm_url,
        "model": config.get("model", ""),
        "provider": config.get("provider", "openai"),
        "reward_key": config.get("reward_key", ""),
        "keep_sandbox": False,
        "agent_step_limit": limit,
        "agent_timeout_sec": config.get("agent_timeout_sec", 600),
        "purpose": "eval" if evaluation else "train",
    }
    request["eval_sampling" if evaluation else "sampling"] = policy
    if config.get("api_key_env"):
        request["api_key"] = os.environ[config["api_key_env"]]
        request["auth_header"] = config.get("auth_header", "Authorization")
    return request


def unwrap_result(raw):
    """Accept the official MCP data or text-content envelopes, never error content."""
    for _ in range(6):
        if isinstance(raw, str):
            raw = json.loads(raw)
        elif isinstance(raw, dict):
            if raw.get("isError") or raw.get("is_error"):
                raise EnvironmentError("harbor_mcp_tool_error")
            if "ok" in raw:
                return raw
            if raw.get("data") is not None:
                raw = raw["data"]
            elif isinstance(raw.get("content"), list):
                raw = raw["content"]
            else:
                break
        elif (
            isinstance(raw, list)
            and len(raw) == 1
            and isinstance(raw[0], dict)
            and raw[0].get("type") == "text"
        ):
            raw = raw[0]["text"]
        else:
            break
    raise EnvironmentError("invalid_harbor_result_envelope")


async def run_rollout(config, request):
    """One explicit HTTP MCP session per rollout; no retries on uncertain outcomes."""
    import aiohttp

    headers = {}
    if config.get("server_api_key_env"):
        headers["Authorization"] = "Bearer " + os.environ[config["server_api_key_env"]]
    url = _url(config["base_url"]) + "/mcp"
    timeout = config.get("timeout_seconds", 1800)
    cleanup_timeout = config.get("cleanup_timeout_seconds", 15)
    async with aiohttp.ClientSession(headers=headers, trust_env=False) as client:
        counter = 0

        async def rpc(method, params, seconds):
            nonlocal counter
            counter += 1
            request_id = counter
            async with client.post(
                url,
                json={
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": params,
                },
                timeout=aiohttp.ClientTimeout(total=seconds),
            ) as response:
                if response.status != 200:
                    raise EnvironmentError("harbor_http_error", str(response.status))
                body = await response.json()
            if (
                not isinstance(body, dict)
                or body.get("id") != request_id
                or body.get("jsonrpc") != "2.0"
            ):
                raise EnvironmentError("invalid_harbor_rpc_response")
            if "error" in body:
                raise EnvironmentError("harbor_rpc_error")
            return body["result"]

        session_id = None
        try:
            created = await rpc("openenv/session/create", {}, min(timeout, 60))
            session_id = created["session_id"]
            if not isinstance(session_id, str) or not session_id:
                raise EnvironmentError("invalid_harbor_session")
            raw = await rpc(
                "tools/call",
                {"name": "run_rollout", "arguments": request, "session_id": session_id},
                timeout,
            )
            return unwrap_result(raw)
        except asyncio.CancelledError:
            raise
        except EnvironmentError:
            raise
        except asyncio.TimeoutError as exc:
            raise EnvironmentError("harbor_timeout") from exc
        except Exception as exc:
            # Never copy a provider response or credential-bearing request into artifacts.
            raise EnvironmentError(
                "harbor_transport_error", type(exc).__name__
            ) from exc
        finally:
            if session_id:

                async def close():
                    try:
                        await rpc(
                            "openenv/session/close",
                            {"session_id": session_id},
                            cleanup_timeout,
                        )
                    except Exception as exc:  # noqa: BLE001 - cleanup must not replace rollout outcome
                        # Never log response bodies or auth-bearing URLs.
                        logging.getLogger(__name__).warning(
                            "Harbor session cleanup failed (%s)", type(exc).__name__
                        )

                cleanup = asyncio.create_task(close())
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise


def normalize_result(
    result, request, env, *, max_output_tokens, max_context_tokens=None
):
    """Preserve actual per-call token boundaries and completion masks."""
    if result.get("ok") is not True or not _finite(result.get("reward")):
        raise ValueError("harbor_episode_not_graded")
    for key, expected in (
        ("task_id", env["task_id"]),
        ("harness", request["harness"]),
        ("sandbox", request["sandbox"]),
    ):
        if result.get(key) != expected:
            raise ValueError("harbor_result_identity_mismatch")
    if result.get("rollout_type") != "train" or result.get("capture_level") != "tokens":
        raise ValueError("harbor_exact_training_token_capture_required")
    segments, seen = [], {}
    if not isinstance(result.get("turns"), list):
        raise TypeError("harbor_turns_list_required")
    for turn in result["turns"]:
        if not isinstance(turn, dict):
            raise TypeError("harbor_turn_object_required")
        if (
            turn.get("role") != "agent"
            or turn.get("discarded") is not False
            or turn.get("trainable") is not True
        ):
            continue
        node = turn["node_id"]
        if not isinstance(node, str) or not node:
            raise ValueError("harbor_node_id_required")
        if node in seen:
            if seen[node] != turn:
                raise ValueError("harbor_conflicting_duplicate_node")
            continue
        seen[node] = turn
        prompt, output, logps, mask = (
            turn[k]
            for k in (
                "prompt_token_ids",
                "completion_token_ids",
                "per_token_logps",
                "loss_mask",
            )
        )
        if (
            not all(isinstance(v, list) for v in (prompt, output, logps, mask))
            or not prompt
        ):
            raise ValueError("harbor_explicit_tokens_and_mask_required")
        if (
            len(mask) != len(prompt) + len(output)
            or any(type(m) is not int or m not in (0, 1) for m in mask)
            or any(mask[: len(prompt)])
        ):
            raise ValueError("harbor_invalid_loss_mask")
        if not any(mask[len(prompt) :]):
            continue
        if (
            len(output) > max_output_tokens
            or max_context_tokens
            and len(prompt) + len(output) > max_context_tokens
        ):
            raise ValueError("harbor_token_budget_exceeded")
        policy = turn["sampling_params"]
        if not isinstance(policy, dict) or not isinstance(turn.get("text", ""), str):
            raise TypeError("harbor_invalid_turn_fields")
        for key, expected in request["sampling"].items():
            actual = policy.get(key, _NEUTRAL.get(key))
            if key == "top_k" and type(actual) is int and actual == 0:
                actual = -1
            if not _finite(actual) or actual != expected:
                raise ValueError("harbor_submitted_sampling_policy_mismatch")
        for key in (
            "logit_bias",
            "allowed_token_ids",
            "bad_words",
            "custom_logit_processor",
            "guided_decoding",
        ):
            if policy.get(key):
                raise ValueError("harbor_unreplayable_sampling_policy")
        finish = {
            "tool_calls": "stop",
            "end_turn": "stop",
            "tool_use": "stop",
            "max_tokens": "length",
        }.get(turn.get("finish_reason"), turn.get("finish_reason"))
        if any(not _finite(p) or p > 1e-6 for p in logps):
            raise ValueError("harbor_invalid_log_probability")
        generation = Generation(
            response=turn.get("text", ""),
            prompt_token_ids=prompt,
            output_token_ids=output,
            output_log_probs=logps,
            raw_text=turn.get("text", ""),
            finish_reason=finish,
        )
        segment = generation.segment(len(segments))
        segment["loss_mask"] = mask[len(prompt) :]
        segment["metadata"] = {"harbor_node_id": node, "sampling_params": policy}
        segments.append(segment)
    if not segments:
        raise ValueError("harbor_no_trainable_agent_turns")
    return segments


async def generate_episode(args, sample, params, config, *, evaluation=False):
    from slime.utils.types import Sample

    task = sample.metadata["rollout_task"]
    request = prepare_request(
        args, task, params, config, evaluation=evaluation, sample_index=sample.index
    )
    binding = policy_binding(args, config, evaluation=evaluation)
    path = Path(config["artifact_root"]) / uuid4().hex / "record.json"
    sample.metadata["rollout_record"] = str(path)
    record = {
        "schema": "harbor_episode_v1",
        "adapter": "harbor",
        "sample_id": str(sample.index),
        "task": task["row"]["environment"],
        "evaluation": evaluation,
        "trainable": False,
    }
    if binding:
        record["student_policy"] = {
            "version": binding.version,
            "batch_id": binding.batch_id,
            "binding_id": binding.binding_id,
            "endpoint": request["llm_url"],
            "source": "slime_synchronous_batch",
        }
    try:
        result = await run_rollout(config, request)
        if binding and not binding.active:
            raise ValueError("harbor_synchronous_policy_binding_expired")
        if evaluation:
            if result.get("ok") is not True or not _finite(result.get("reward")):
                raise ValueError("harbor_episode_not_graded")
            for key, expected in (
                ("task_id", task["row"]["environment"]["task_id"]),
                ("harness", request["harness"]),
                ("sandbox", request["sandbox"]),
            ):
                if result.get(key) != expected:
                    raise ValueError("harbor_result_identity_mismatch")
            # Eval has one task result, not one metric observation per assistant turn.
            sample.response = "\n".join(
                t.get("text", "")
                for t in result.get("turns", [])
                if t.get("role") == "agent" and not t.get("discarded")
            )
            sample.tokens, sample.response_length = [], 0
            sample.loss_mask, sample.rollout_log_probs = [], []
            sample.teacher_log_probs, sample.opd_target = None, None
            sample.weight_versions = []
            sample.reward, sample.status = result["reward"], Sample.Status.COMPLETED
            record.update(
                status="completed",
                score={"score": result["reward"]},
                response=sample.response,
            )
            await write_evidence(atomic_json, path, record)
            return sample
        segments = normalize_result(
            result,
            request,
            task["row"]["environment"],
            max_output_tokens=config["max_output_tokens"],
            max_context_tokens=getattr(args, "rollout_max_context_len", None),
        )
        if binding:
            for segment in segments:
                segment["weight_version"] = binding.version
                segment["metadata"]["student_policy"] = record["student_policy"]
        record.update(
            status="completed",
            trainable=True,
            segments=segments,
            score={"score": result["reward"]},
            trial_name=result.get("trial_name"),
            session_id=result.get("session_id"),
            budget_stop_count=result.get("budget_stop_count", 0),
        )
        await write_evidence(atomic_json, path, record)
    except asyncio.CancelledError:
        record.update(status="cancelled")
        await write_evidence(atomic_json, path, record)
        raise
    except (EnvironmentError, ValueError, KeyError, TypeError) as exc:
        error = (
            exc.as_dict()
            if isinstance(exc, EnvironmentError)
            else {"code": "harbor_invalid_result", "detail": str(exc)}
        )
        record.update(status="error", error=error)
        await write_evidence(atomic_json, path, record)
        sample.metadata["rollout_error"] = error["code"]
        sample.status, sample.remove_sample, sample.reward = (
            Sample.Status.ABORTED,
            True,
            0.0,
        )
        return sample
    children = []
    for segment in segments:
        child = copy.deepcopy(sample)
        child.rollout_id = (
            sample.rollout_id if sample.rollout_id is not None else sample.index
        )
        child.tokens = segment["prompt_token_ids"] + segment["output_token_ids"]
        child.response_length = len(segment["output_token_ids"])
        child.loss_mask, child.rollout_log_probs = (
            segment["loss_mask"],
            segment["output_log_probs"],
        )
        child.response, child.reward = segment["text"], result["reward"]
        child.status = (
            Sample.Status.TRUNCATED
            if segment["finish_reason"] == "length"
            else Sample.Status.COMPLETED
        )
        child.weight_versions, child.teacher_log_probs, child.opd_target = (
            [segment["weight_version"]]
            if segment.get("weight_version") is not None
            else [],
            None,
            None,
        )
        child.metadata.update(
            generation_segment=segment["index"], **segment["metadata"]
        )
        children.append(child)
    return children
