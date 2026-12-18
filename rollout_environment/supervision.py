"""Teacher targets are independent of environment rewards and student engines.

Use prepare_supervision as a Slime rollout sample hook. It executes after each
generated Sample leaf, even when a custom environment already filled reward.
"""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Protocol

from .generation import load_factory
from .util import digest

HOOK = "rollout_environment.supervision.prepare_supervision"
REWARD_POSTPROCESSOR = "rollout_environment.slime_rewards.post_process_rewards"
LEGACY_POSTPROCESSOR = "slime.rollout.on_policy_distillation.post_process_rewards"
SAMPLED_RM = "rollout_environment.supervision.sampled_task_reward"
TEACHER_REWARD_HOOKS = {
    SAMPLED_RM,
    "slime.rollout.on_policy_distillation.reward_func",
    "slime.opd.sampled.reward_func",
    "slime.opd.rollout.reward_func",
}


async def sampled_task_reward(args, sample, **kwargs):
    """Slime 0.4 calls even an empty RM batch. Teacher work belongs to the sample hook."""
    if isinstance(sample, list):
        return [await sampled_task_reward(args, item, **kwargs) for item in sample]
    if sample.reward is not None:
        return sample.reward
    if sample.teacher_log_probs is None:
        raise ValueError("sampled_task_reward_requires_supervision_or_a_separate_eval_rm")
    return 0.0


def keep_trainable_group(args, group):
    """Slime dynamic filter for ordinary/segmented mixed groups.

    A removed/aborted episode has no teacher target and cannot enter MOPD's
    batch conversion. Reject its whole sampling group so Slime can replenish
    it, preserving group boundaries. A valid zero-reward task is retained.
    Compose this predicate with an existing dynamic filter when necessary.
    """
    if isinstance(group, list):
        return bool(group) and all(keep_trainable_group(args, item) for item in group)
    return (not group.remove_sample
            and getattr(group.status, "value", None) != "aborted"
            and 0 < group.response_length < len(group.tokens))


@dataclass(frozen=True)
class SupervisionRequest:
    tokens: tuple[int, ...]
    response_length: int
    loss_mask: tuple[int, ...]
    index: int | None = None
    metadata: dict = field(default_factory=dict)

    def validate(self):
        if not 0 < self.response_length < len(self.tokens):
            raise ValueError("supervision_requires_prompt_and_response_tokens")
        if any(type(t) is not int or t < 0 for t in self.tokens):
            raise ValueError("invalid_supervision_token_id")
        if len(self.loss_mask) != self.response_length or any(m not in (0, 1) for m in self.loss_mask):
            raise ValueError("supervision_loss_mask_mismatch")


@dataclass
class DistillationTarget:
    kind: str  # sampled: response logprobs; hidden: external descriptor; learner: deferred forward
    teacher_log_probs: list[float] | None = None
    opd_target: dict | None = None
    metadata: dict = field(default_factory=dict)

    def validate(self, request):
        if self.kind == "sampled":
            if self.teacher_log_probs is None or len(self.teacher_log_probs) != request.response_length:
                raise ValueError("teacher_response_alignment_mismatch")
            if not all(math.isfinite(p) for p in self.teacher_log_probs):
                raise ValueError("invalid_teacher_log_probability")
            if self.opd_target is not None:
                raise ValueError("ambiguous_distillation_target")
        elif self.kind == "hidden":
            if not isinstance(self.opd_target, dict) or not self.opd_target or self.teacher_log_probs is not None:
                raise ValueError("invalid_hidden_target")
        elif self.kind == "learner":
            if self.teacher_log_probs is not None or self.opd_target is not None:
                raise ValueError("learner_target_must_be_deferred")
        else:
            raise ValueError("unsupported_distillation_target_kind")


class DistillationSupervisor(Protocol):
    async def prepare(self, request: SupervisionRequest) -> DistillationTarget: ...


class SlimeSupervisor:
    """Bridge existing teacher implementations without using Sample.reward as storage."""
    def __init__(self, args, backend, teacher_url=None):
        self.args, self.backend = copy.copy(args), backend
        if teacher_url is not None:
            self.args.rm_url = teacher_url

    async def prepare(self, request):
        if self.backend == "slime_megatron":
            # Slime's train_actor computes teacher_log_probs on these exact tokens.
            return DistillationTarget("learner")
        proxy = SimpleNamespace(tokens=list(request.tokens), response_length=request.response_length,
                                loss_mask=list(request.loss_mask), index=request.index,
                                metadata=copy.deepcopy(request.metadata), multimodal_inputs=None,
                                multimodal_train_inputs=None, opd_target=None)
        if self.backend == "slime_full_vocab":
            from slime.opd.rollout import reward_func
            await reward_func(self.args, proxy)
            from slime.opd.protocol import request_id
            target = proxy.opd_target
            if not target:
                raise ValueError("hidden_target_token_mismatch")
            identity = target["teacher_id"], target["version"], list(request.tokens), request.response_length
            if "rows" in target:
                from slime.opd.protocol import encode_rows
                expected_rows = encode_rows(bytes(request.loss_mask))
                if target["rows"] != expected_rows:
                    raise ValueError("hidden_target_rows_mismatch")
                expected_id = request_id(*identity, expected_rows)
            else:
                # Retain compatibility with the four-argument legacy digest.
                expected_id = request_id(*identity)
            if target.get("request_id") != expected_id:
                raise ValueError("hidden_target_token_mismatch")
            return DistillationTarget("hidden", opd_target=target, metadata=proxy.metadata)
        if getattr(self.args, "opd_domain_config", None):
            from slime.opd.sampled import reward_func
        else:
            from slime.rollout.on_policy_distillation import reward_func
        response = await reward_func(self.args, proxy)
        entries = response.get("meta_info", {}).get("input_token_logprobs", [])
        if len(entries) != len(request.tokens):
            raise ValueError("teacher_prompt_alignment_mismatch")
        entries = entries[-request.response_length:]
        if any(len(e) < 2 or e[1] != t for e, t in zip(entries, request.tokens[-request.response_length:])):
            raise ValueError("teacher_response_token_mismatch")
        return DistillationTarget("sampled", teacher_log_probs=[e[0] for e in entries], metadata=proxy.metadata)


def supervision_config():
    path = os.environ.get("ROLLOUT_ENV_CONFIG")
    if not path:
        return {}
    with open(path) as stream:
        return json.load(stream).get("supervision", {})


def selected_backend(args, config):
    objective = getattr(args, "opd_objective", "sampled")
    if objective == "full_vocab_reverse_kl":
        expected = "slime_full_vocab"
    elif objective == "sampled" and getattr(args, "opd_type", None) in {"sglang", "megatron"}:
        expected = "slime_sampled" if args.opd_type == "sglang" else "slime_megatron"
    else:
        raise ValueError("unsupported_slime_distillation_objective")
    backend = config.get("backend", "auto")
    if backend == "auto":
        return expected
    if backend not in {expected, "custom"}:
        raise ValueError("supervision_backend_disagrees_with_slime_objective")
    return backend


def validate_slime_supervision(args, config=None):
    """Fail before an expensive interactive episode if supervision would be skipped."""
    if HOOK not in (getattr(args, "rollout_sample_hook_path", None) or []):
        raise ValueError(f"interactive_opd_requires_sample_hook:{HOOK}")
    if getattr(args, "group_rm", False):
        raise ValueError("independent_supervision_requires_group_rm_false")
    config = supervision_config() if config is None else config
    backend = selected_backend(args, config)
    if config.get("teacher_url") is not None and (
            backend != "slime_sampled" or getattr(args, "opd_domain_config", None)):
        raise ValueError("teacher_url_requires_single_sampled_teacher; use the registry for domain routing")
    post = getattr(args, "custom_reward_post_process_path", None)
    if post == LEGACY_POSTPROCESSOR:
        raise ValueError(f"teacher_targets_are_not_rewards; use {REWARD_POSTPROCESSOR}")
    if getattr(args, "custom_rm_path", None) == "slime.rollout.on_policy_distillation.reward_func":
        raise ValueError(f"single_sample_teacher_cannot_handle_slime_rm_batches; use --custom-rm-path {SAMPLED_RM}")
    if getattr(args, "opd_type", None) == "sglang" and post != REWARD_POSTPROCESSOR:
        raise ValueError(f"sampled_external_supervision_requires_postprocessor:{REWARD_POSTPROCESSOR}")
    if config.get("task_reward", "preserve") not in {"preserve", "zero"}:
        raise ValueError("supervision_task_reward_must_be_preserve_or_zero")
    return backend


def build_supervisor(args, config=None) -> DistillationSupervisor:
    config = supervision_config() if config is None else config
    backend = selected_backend(args, config)
    if backend == "custom":
        supervisor = load_factory(config["factory"])(args=args, config=copy.deepcopy(config.get("config", {})))
        if not callable(getattr(supervisor, "prepare", None)):
            raise TypeError("supervision_factory_must_return_a_supervisor")
        return supervisor
    return SlimeSupervisor(args, backend, config.get("teacher_url"))


async def prepare_supervision(args, sample, *, evaluation=False, **kwargs):
    """Slime sample hook; leaves environment rewards intact unless explicitly zeroed.

    Apply to both ordinary samples and every interactive segment. A fingerprint
    prevents duplicate requests on the same tokens/teacher configuration, but
    invalidates copied/stale targets when either changes. Failures propagate;
    a teacher outage must never silently become a zero-reward training sample.
    """
    if evaluation or not getattr(args, "use_opd", False):
        return
    if sample.remove_sample or getattr(sample.status, "value", None) == "aborted":
        return
    config = supervision_config()
    backend = validate_slime_supervision(args, config)
    if sample.multimodal_inputs or sample.multimodal_train_inputs:
        raise ValueError("independent_supervision_currently_supports_text_only")
    metadata = sample.metadata or {}
    domain_key = getattr(args, "opd_resolved", {}).get("domain_key", "domain")
    # Pass routing information, not private task rows, reference answers or rewards.
    routed_metadata = {k: copy.deepcopy(metadata[k]) for k in {domain_key, "source_name"} if k in metadata}
    request = SupervisionRequest(tuple(sample.tokens), sample.response_length,
                                 tuple(sample.loss_mask if sample.loss_mask is not None else [1] * sample.response_length),
                                 sample.index, routed_metadata)
    request.validate()
    if (getattr(args, "opd_objective", "sampled") == "full_vocab_reverse_kl"
            and (not sample.weight_versions or len(set(sample.weight_versions)) != 1)):
        raise ValueError("full_vocab_opd_requires_actual_student_weight_version")
    fingerprint = digest({"request": asdict(request), "backend": backend, "config": config,
                          "teacher_config": getattr(args, "opd_resolved", None),
                          "rm_url": getattr(args, "rm_url", None),
                          "teacher_load": getattr(args, "opd_teacher_load", None),
                          "teacher_step": getattr(args, "opd_teacher_ckpt_step", None),
                          "temperature": getattr(args, "rollout_temperature", None)})
    expected = ("hidden" if getattr(args, "opd_objective", "sampled") == "full_vocab_reverse_kl"
                else "sampled" if getattr(args, "opd_type", None) == "sglang" else "learner")
    cached = metadata.get("distillation", {})
    target_present = (expected == "learner"
                      or expected == "hidden" and sample.opd_target is not None
                      or expected == "sampled" and sample.teacher_log_probs is not None
                      and len(sample.teacher_log_probs) == request.response_length)
    if cached.get("fingerprint") != fingerprint or cached.get("kind") != expected or not target_present:
        target = await build_supervisor(args, config).prepare(request)
        if not isinstance(target, DistillationTarget):
            raise TypeError("supervisor_must_return_DistillationTarget")
        target.validate(request)
        if target.kind != expected:
            raise ValueError("distillation_target_disagrees_with_learner")
        if target.kind == "sampled":
            import torch
            sample.teacher_log_probs = torch.tensor(target.teacher_log_probs, dtype=torch.float32, device="cpu")
        else:
            sample.teacher_log_probs = None
        sample.opd_target = target.opd_target
        sample.metadata = dict(metadata)
        for key, value in target.metadata.items():
            if key == "opd_metrics":
                sample.metadata.setdefault(key, {}).update(value)
            else:
                sample.metadata[key] = value
        sample.metadata["distillation"] = {"fingerprint": fingerprint, "backend": backend, "kind": target.kind}
    if config.get("task_reward", "preserve") == "zero":
        sample.metadata.setdefault("environment_reward", copy.deepcopy(sample.reward))
        sample.reward = 0.0
    elif sample.reward is None:
        rm = getattr(sample, "custom_rm_path", None) or getattr(args, "custom_rm_path", None)
        if rm in TEACHER_REWARD_HOOKS:
            # The teacher was already queried independently; suppress the legacy
            # RM invocation only when it would run this same teacher again.
            sample.reward = 0.0
