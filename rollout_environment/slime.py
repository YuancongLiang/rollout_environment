"""slime --custom-generate-function-path rollout_environment.slime.generate"""
import asyncio
import copy
import json
import os
from pathlib import Path

from .backends import BwrapBackend
from .banking_contract import VERIFIER
from .config import RuntimeConfig
from .models import ChatConfig, ChatModel, ModelBroker
from .generation import build_generation_backend
from .runner import EpisodeRunner
from .verifier import score_record
from .errors import EnvironmentError

# Deployment errors cannot be repaired by drawing more prompts.
_DEPLOYMENT_ERRORS = {
    "asset_missing", "backend_unavailable", "source_integrity_error", "source_version_mismatch",
    "unsupported_srt_version", "offline_embedding_asset_required", "embedding_version_mismatch",
    "embedding_manifest_mismatch", "embedding_integrity_error", "agentic_dependencies_unavailable",
    "agentic_dependency_version_mismatch", "runtime_dependencies_unavailable",
    "runtime_dependency_version_mismatch", "session_cleanup_failed",
}

def load_deployment(path):
    with open(path) as f:
        return json.load(f)


def resolve_adapter(task):
    """Resolve an already-interactive task, including the original BFCL v2 export."""
    row = task.get("row", {})
    explicit, declared = task.get("adapter"), row.get("rollout_adapter")
    if explicit is not None and declared is not None and explicit != declared:
        raise ValueError("task_adapter_route_mismatch")
    name = explicit if explicit is not None else declared
    if name is None and row.get("rollout_mode") == "interactive" and row.get("tool_schema_format") == "bfcl_v4":
        from rlvr_verifier.bfcl_contract import MULTI_CATEGORIES, json_value, validate_spec
        category, kind = validate_spec(json_value(row.get("verifier")))
        if category in MULTI_CATEGORIES and kind in {"multi_turn", "answer"}:
            return "bfcl_v4"
    if name not in {"bfcl_v4", "bfcl_v4_agentic", "tau_bench", "tau3_banking", "harbor"}:
        raise ValueError("unsupported_task_adapter")
    return name


def interactive_metadata(row):
    """Build Slime metadata without altering admission flags or inferring rollout mode."""
    if row.get("rollout_mode") != "interactive":
        raise ValueError("interactive_row_required")
    return {"rollout_task": {"adapter": resolve_adapter({"row": row}), "row": row}}


def loop_resource(kind, config, factory):
    # The loop owns its resources. Never reuse a semaphore across event loops.
    loop = asyncio.get_running_loop()
    cache = getattr(loop, "_milu_rollout_resources", None)
    if cache is None:
        cache = loop._milu_rollout_resources = {}
    key = (kind, json.dumps(config, sort_keys=True))
    if key not in cache:
        cache[key] = factory()
    return cache[key]


def get_backend(cfg):
    return loop_resource("bwrap", cfg.as_dict(), lambda: BwrapBackend(cfg))


async def _generate_episode(args, sample, sampling_params, evaluation=False):
    """Return one Sample per real assistant generation, sharing the rollout ID.

    Task data belongs in sample.metadata['rollout_task']. Runtime/model settings
    belong in ROLLOUT_ENV_CONFIG. No old strict BFCL metadata is extended.
    """
    from slime.utils.types import Sample

    if getattr(args, "partial_rollout", False):
        raise ValueError("partial_rollout_not_supported_restart_new_attempt")
    if getattr(args, "group_rm", False):
        raise ValueError("interactive_group_rm_not_supported")
    if not evaluation and getattr(args, "rollout_top_p", 1.0) != 1.0:
        raise ValueError("interactive_top_p_nucleus_replay_not_supported_use_top_p_1")
    for option in ["use_rollout_routing_replay", "rollout_top_p_replay"]:
        if getattr(args, option, False):
            raise ValueError(f"unsupported_slime_option:{option}")
    task = sample.metadata["rollout_task"]
    adapter_name = resolve_adapter(task)
    row = task if adapter_name == "tau3_banking" else task["row"]
    if not evaluation and row.get("training_ready") is not True:
        raise ValueError("training_not_enabled_for_this_record")
    deployment = load_deployment(os.environ["ROLLOUT_ENV_CONFIG"])
    if adapter_name == "harbor":
        from .harbor import generate_episode
        return await generate_episode(args, sample, sampling_params, deployment["harbor"], evaluation=evaluation)
    from rlvr_verifier import bfcl_metadata
    cfg = RuntimeConfig.from_dict(deployment[adapter_name]["runtime"])
    backend = get_backend(cfg)
    if adapter_name == "bfcl_v4_agentic":
        from .agentic_slime import with_bootstrap_seed
        sampling_params = with_bootstrap_seed(args, sampling_params)
    model = build_generation_backend(args, deployment, sampling_params)
    broker = None
    if adapter_name == "bfcl_v4":
        from .adapters.bfcl import BFCLAdapter
        metadata = bfcl_metadata(row)
        prompt, spec, gt = row["prompt"], row["verifier"], row["ground_truth"]
        adapter = BFCLAdapter(prompt=prompt, verifier=spec, metadata=metadata)
    elif adapter_name == "bfcl_v4_agentic":
        from .adapters.agentic import AgenticAdapter
        from .agentic_contract import project
        from .agentic_slime import model_identity, memory_query_identity
        from .search import SearchBroker
        projected = project(row)
        if sample.metadata.get('agentic_bootstrap_error'):
            raise EnvironmentError('memory_bootstrap_failed',str(sample.metadata['agentic_bootstrap_error']))
        identity = model_identity(args, sampling_params, deployment, getattr(model, "tokenizer", None), evaluation=evaluation)
        baseline = None
        if projected['category'].startswith('memory_'):
            identity = memory_query_identity(args, sample, identity)
            if not sample.metadata.get('agentic_baseline_path'):
                raise ValueError('explicit_current_weight_bootstrap_stage_required')
            baseline = json.loads(await asyncio.to_thread(Path(sample.metadata['agentic_baseline_path']).read_text))
        else:
            search_config = deployment[adapter_name]['search']
            broker = loop_resource("search", search_config, lambda: SearchBroker(search_config))
        metadata = bfcl_metadata(row)
        prompt, spec, gt = row['prompt'], row['verifier'], row['ground_truth']
        adapter = AgenticAdapter(projected,model_identity=identity,baseline=baseline,
                                 search_identity=broker.identity if broker else None)
        if baseline is not None and "sampling_seed" in sampling_params:
            adapter.trajectory["query_sampling_seed"] = sampling_params["sampling_seed"]
    elif adapter_name == "tau_bench":
        from .adapters.tau import TauAdapter
        from .tau_contract import project, verifier_spec
        env = project(row)
        adapter = TauAdapter(env)
        metadata, prompt, spec, gt = {'tau_bench': {'environment': env}}, [], verifier_spec(env), row['ground_truth']
        section = deployment['tau_bench']
        broker = ModelBroker(user=ChatModel(ChatConfig(**section['user_model'])),
            evaluator=ChatModel(ChatConfig(**section['evaluator_model'])) if section.get('evaluator_model') else None)
    elif adapter_name == "tau3_banking":
        from .adapters.banking import BankingAdapter
        adapter = BankingAdapter(task["task"])
        metadata, prompt, spec, gt = {"tau3_banking": {"task": task["task"]}}, None, VERIFIER, task["ground_truth"]
        user = ChatModel(ChatConfig(**deployment["tau3_banking"]["user_model"]))
        eval_cfg = deployment["tau3_banking"].get("evaluator_model")
        broker = ModelBroker(user=user, evaluator=ChatModel(ChatConfig(**eval_cfg)) if eval_cfg else None)
    else:
        raise ValueError("unsupported_task_adapter")
    sample_id = sample.index
    if adapter_name in {"bfcl_v4", "bfcl_v4_agentic", "tau_bench"}:
        # A Slime index identifies an attempt, while evidence follows the dataset row.
        audit = row.get("audit") or {}
        if isinstance(audit, str):
            audit = json.loads(audit)
        if adapter_name == "bfcl_v4":
            # Older hand-built BFCL inputs may lack both forms of the dataset ID.
            sample_id = audit.get("sample_id") or sample.metadata.get("sample_id") or sample.index
        else:
            sample_id = audit["sample_id"]
    record = await EpisodeRunner(backend).run(adapter, model, sample_id=sample_id,
                     attempt=sample.metadata.get("attempt", 1), broker=broker, require_tokens=True)
    record = await score_record(record, gt, config=cfg, verifier=spec, prompt=prompt, metadata=metadata, broker=broker, backend=backend)
    sample.metadata["rollout_record"] = record["artifact"]
    if not record["trainable"]:
        sample.metadata["rollout_error"] = (record.get("error") or {}).get("code", "no_trainable_segments")
        sample.status = Sample.Status.ABORTED
        sample.remove_sample = True
        sample.reward = 0.0
        return sample
    if not evaluation and getattr(args, "use_opd", False) and getattr(args, "opd_objective", "sampled") == "full_vocab_reverse_kl":
        versions = [segment.get("weight_version") for segment in record["segments"]]
        if any(v is None for v in versions) or len(set(versions)) != 1:
            raise ValueError("full_vocab_opd_requires_one_actual_weight_version_per_episode")
    result = []
    # Slime flattens lists before computing eval means and pass@k. Expose
    # only the last real generation for display; keep all turns in the record.
    segments = record["segments"]
    for segment in (segments[-1:] if evaluation else segments):
        child = copy.deepcopy(sample)
        child.rollout_id = sample.rollout_id if sample.rollout_id is not None else sample.index
        child.tokens = segment["prompt_token_ids"] + segment["output_token_ids"]
        child.response_length = len(segment["output_token_ids"])
        child.loss_mask = segment["loss_mask"]
        child.rollout_log_probs = segment["output_log_probs"]
        child.weight_versions = [segment["weight_version"]] if segment.get("weight_version") is not None else []
        child.teacher_log_probs = None
        child.opd_target = None
        child.response = segment["text"]
        child.reward = record["score"]["score"]
        child.status = Sample.Status.TRUNCATED if record["truncated"] else Sample.Status.COMPLETED
        child.metadata["generation_segment"] = segment["index"]
        if evaluation:
            child.metadata["episode_segments"] = len(segments)
            child.metadata["episode_output_tokens"] = sum(len(s["output_token_ids"]) for s in segments)
            return child
        result.append(child)
    return result


async def _generate_interactive(args, sample, sampling_params, evaluation=False):
    """Never convert bad configuration, admission or weight identity into a sampled loss."""
    result = await _generate_episode(args, sample, sampling_params, evaluation=evaluation)
    if not isinstance(result, list) and result.remove_sample:
        # Eval has no group filter. Without a training filter, Slime would
        # normalize the placeholder zero before masking out the failed sample.
        code = result.metadata.get("rollout_error", "interactive_episode_failed")
        if evaluation or code in _DEPLOYMENT_ERRORS or not getattr(args, "dynamic_sampling_filter_path", None):
            raise EnvironmentError(code, result.metadata["rollout_record"])
    return result


def rollout_mode(sample):
    """The original row is authoritative; flat metadata is the fallback.

    Slime does not copy arbitrary dataset columns onto Sample. Export either
    metadata.rollout_task.row.rollout_mode or metadata.rollout_mode explicitly.
    An adapter name alone never opts a sample into interaction.
    """
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    task = metadata.get("rollout_task")
    row = task.get("row") if isinstance(task, dict) else None
    if isinstance(row, dict) and "rollout_mode" in row:
        return row["rollout_mode"]
    return metadata.get("rollout_mode")


async def generate(args, sample, sampling_params, evaluation=False):
    """Dispatch only explicit interactive rows; preserve Slime's default path.

    The surrounding generate_and_rm owns hooks and ordinary reward calculation.
    Calling that wrapper here would recurse through custom_generate_function_path.
    """
    if rollout_mode(sample) == "interactive":
        if not evaluation and getattr(args, "use_opd", False):
            from .supervision import validate_slime_supervision
            validate_slime_supervision(args)
        return await _generate_interactive(args, sample, sampling_params, evaluation=evaluation)
    from slime.rollout.sglang_rollout import generate as default_generate
    return await default_generate(args, sample, sampling_params)
