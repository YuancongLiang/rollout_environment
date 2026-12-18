"""Student generation contracts. No Slime, SGLang or Megatron import at module load."""
from __future__ import annotations

import copy
import importlib
import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from .errors import EnvironmentError
from .tokens import Generation


class GenerationBackend(Protocol):
    async def __call__(self, observation: dict) -> Generation: ...


@dataclass
class TokenResult:
    """Result of sampling the supplied input IDs, without decoding/re-encoding targets.

    log_probs must use the convention expected by the learner (including its
    temperature/sampling policy). weight_version identifies the sampled snapshot.
    """
    output_token_ids: list[int]
    output_log_probs: list[float]
    text: str
    finish_reason: str = "stop"
    weight_version: str | None = None
    metadata: dict = field(default_factory=dict)


class TokenGenerator(Protocol):
    async def __call__(self, input_ids: list[int], sampling_params: dict) -> TokenResult: ...


class TokenGenerationBackend:
    """Engine-independent chat/template adapter for an async token generator.

    The generator can call a Megatron actor, RPC service, or another inference
    engine. parse_response(text, tools) must return an adapter-compatible action.
    Neither the generator nor the parser receives task GT or deployment secrets
    through the observation.
    """
    def __init__(self, tokenizer, generate_tokens: TokenGenerator, sampling_params,
                 *, parse_response, template_kwargs=None, context_length=None):
        self.tokenizer = tokenizer
        self.generate_tokens = generate_tokens
        self.sampling_params = copy.deepcopy(sampling_params)
        self.parse_response = parse_response
        self.template_kwargs = template_kwargs or {}
        self.context_length = context_length

    async def __call__(self, observation):
        # OpenAI/litellm history carries JSON-string arguments. HF tool
        # templates (including Qwen3.5 XML) iterate arguments as a mapping.
        # Adapt a private copy for rendering; retain the original transcript.
        messages = copy.deepcopy(observation["messages"])
        for message in messages:
            for call in message.get("tool_calls") or []:
                function = call.get("function", call)
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (TypeError, ValueError) as exc:
                        raise EnvironmentError("invalid_history_tool_arguments", "tool arguments must encode a JSON object") from exc
                    if not isinstance(arguments, dict):
                        raise EnvironmentError("invalid_history_tool_arguments", "tool arguments must encode a JSON object")
                    function["arguments"] = arguments
        ids = self.tokenizer.apply_chat_template(
            messages, tools=observation.get("tools") or None,
            tokenize=True, add_generation_prompt=True, **self.template_kwargs)
        # Transformers 5 may return BatchEncoding by default. Iterating that
        # mapping yields field names, not the actual input token IDs.
        if isinstance(ids, Mapping):
            ids = ids.get("input_ids")
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if not isinstance(ids, (list, tuple)) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise EnvironmentError("invalid_prompt_token_ids", "expected a nonempty flat list of integer input_ids")
        ids = list(ids)
        params = copy.deepcopy(self.sampling_params)
        budget = params.get("max_new_tokens")
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("invalid_max_new_tokens")
        if self.context_length is not None:
            remaining = self.context_length - len(ids)
            if remaining <= 0:
                raise EnvironmentError("context_window_exceeded")
            budget = remaining if budget is None else min(budget, remaining)
            params["max_new_tokens"] = budget
        result = await self.generate_tokens(list(ids), params)
        if not isinstance(result, TokenResult):
            raise TypeError("token_generator_must_return_TokenResult")
        if result.finish_reason not in {"stop", "length"}:
            raise EnvironmentError("model_generation_aborted", str(result.finish_reason))
        if budget is not None and len(result.output_token_ids) > budget:
            raise EnvironmentError("generation_token_budget_exceeded")
        response = ({"role": "assistant", "content": result.text} if result.finish_reason == "length"
                    else self.parse_response(result.text, observation.get("tools") or []))
        generation = Generation(
            response=response, prompt_token_ids=ids, output_token_ids=result.output_token_ids,
            output_log_probs=result.output_log_probs, raw_text=result.text,
            finish_reason=result.finish_reason, metadata=result.metadata,
            weight_version=result.weight_version)
        generation.validate_tokens()
        return generation


def load_factory(path):
    """Only deployment configuration may select executable plugins."""
    module, sep, name = path.rpartition(".")
    if not sep:
        raise ValueError("factory_requires_dotted_module_path")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError("configured_factory_is_not_callable")
    return factory


def build_generation_backend(args, deployment, sampling_params) -> GenerationBackend:
    """Build an episode-scoped backend. Omitted configuration retains SGLang.

    Custom factory signature: factory(*, args, config, sampling_params).
    It returns an async callable; a tokenizer attribute is used for memory cache
    identity when present. Custom construction never initializes GenerateState.
    """
    config = copy.deepcopy(deployment.get("generation", {"backend": "sglang"}))
    backend = config.get("backend", "sglang")
    if backend == "custom":
        model = load_factory(config["factory"])(
            args=args, config=config.get("config", {}), sampling_params=copy.deepcopy(sampling_params))
        if inspect.isawaitable(model) or not callable(model):
            raise TypeError("generation_factory_must_return_an_async_callable_synchronously")
        return model
    if backend != "sglang":
        raise ValueError(f"unsupported_generation_backend:{backend}; use a custom factory")
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post

    from .models import SGLangModel

    return SGLangModel(
        GenerateState(args).tokenizer,
        config.get("url") or f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate",
        sampling_params, tool_parser=deployment["tool_parser"], post=post,
        template_kwargs=deployment.get("chat_template_kwargs", {}),
        context_length=getattr(args, "rollout_max_context_len", None))
