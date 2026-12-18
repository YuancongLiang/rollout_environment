"""Model clients live outside the sandbox. Logs contain bodies, never headers."""
import asyncio
from dataclasses import dataclass
import os
import uuid

from .errors import EnvironmentError
from .tokens import Generation
from .generation import TokenGenerationBackend, TokenResult


@dataclass(frozen=True)
class ChatConfig:
    base_url: str
    model: str
    api_key_env: str | None = None
    max_tokens: int = 2048
    temperature: float = 0.0
    timeout_seconds: float = 120
    enable_thinking: bool = False


class ChatModel:
    """Evaluation client. This endpoint does not provide training token alignment."""
    def __init__(self, config: ChatConfig):
        self.config = config

    def request_payload(self, request):
        cfg = self.config
        body = dict(model=cfg.model, messages=request["messages"], temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens, chat_template_kwargs={"enable_thinking": cfg.enable_thinking})
        if request.get("tools"):
            body.update(tools=request["tools"], tool_choice=request.get("tool_choice") or "auto")
        if request.get("response_format"):
            body["response_format"] = request["response_format"]
        # Official UserSimulator.set_seed must survive the broker boundary.
        if "seed" in request:
            if type(request["seed"]) is not int:
                raise EnvironmentError("invalid_model_seed")
            body["seed"] = request["seed"]
        return body

    async def completion(self, request):
        import aiohttp
        cfg = self.config
        url = cfg.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        body = self.request_payload(request)
        headers = {"Content-Type": "application/json"}
        if cfg.api_key_env:
            key = os.environ.get(cfg.api_key_env)
            if not key:
                raise EnvironmentError("model_credentials_unavailable", cfg.api_key_env)
            headers["Authorization"] = "Bearer " + key
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=cfg.timeout_seconds), trust_env=False) as session:
                async with session.post(url, json=body, headers=headers) as reply:
                    if reply.status != 200:
                        # Do not echo arbitrary upstream error bodies (may include auth details).
                        raise EnvironmentError("model_http_error", str(reply.status))
                    result = await reply.json()
        except EnvironmentError:
            raise
        except asyncio.TimeoutError as exc:
            raise EnvironmentError("model_timeout") from exc
        except Exception as exc:
            raise EnvironmentError("model_service_error", type(exc).__name__) from exc
        if len(result.get("choices", [])) != 1:
            raise EnvironmentError("invalid_model_response")
        return result

    async def __call__(self, request):
        response = await self.completion(request)
        choice = response["choices"][0]
        return Generation(response=response, raw_text=choice["message"].get("content") or "",
                          finish_reason=choice.get("finish_reason", "unknown"),
                          metadata={"http_request": self.request_payload(request), "http_response": response})


class ModelBroker:
    def __init__(self, *, user: ChatModel, evaluator: ChatModel | None = None):
        self.models = {"user": user, "evaluator": evaluator}

    def request_payload(self, purpose, request):
        return self.models[purpose].request_payload(request)

    async def __call__(self, purpose, request):
        model = self.models.get(purpose)
        if model is None:
            raise EnvironmentError("model_purpose_unavailable", purpose)
        # No URL, model name, auth or headers supplied by the worker are accepted.
        return await model.completion(request)


class SGLangModel(TokenGenerationBackend):
    """Actual /generate input/output IDs; each generation is a separate loss segment.

    Re-rendering context is permitted because the exact submitted input_ids are
    retained for that segment. Previously generated output is NEVER re-tokenized
    and used as a new loss target.
    """
    def __init__(self, tokenizer, url, sampling_params, *, tool_parser, post=None,
                 template_kwargs=None, context_length=None):
        self.url, self.post, self.tool_parser = url, post, tool_parser
        super().__init__(tokenizer, self._generate_tokens, sampling_params,
                         parse_response=self.parse, template_kwargs=template_kwargs,
                         context_length=context_length)

    async def _generate_tokens(self, ids, params):
        payload = dict(input_ids=ids, sampling_params=params, return_logprob=True)
        if self.post:
            output = await self.post(self.url, payload)
        else:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(self.url, json=payload) as reply:
                    if reply.status != 200:
                        raise EnvironmentError("model_http_error", str(reply.status))
                    output = await reply.json()
        entries = output.get("meta_info", {}).get("output_token_logprobs")
        if not entries:
            raise EnvironmentError("actual_inference_tokens_unavailable")
        tokens = [x[1] for x in entries]
        log_probs = [x[0] for x in entries]
        reported = output["meta_info"].get("completion_tokens")
        if reported is not None and reported != len(tokens):
            raise EnvironmentError("generation_token_alignment_mismatch")
        finish = output["meta_info"].get("finish_reason", {})
        finish = finish.get("type", "unknown") if isinstance(finish, dict) else finish
        if finish not in {"stop", "length"}:
            raise EnvironmentError("model_generation_aborted", str(finish))
        version = output["meta_info"].get("weight_version")
        return TokenResult(
            output_token_ids=tokens, output_log_probs=log_probs, text=output["text"],
            finish_reason=finish, weight_version=str(version) if version is not None else None,
            metadata={"inference_meta": output["meta_info"], "inference_request": payload,
                      "inference_response": output})

    def parse(self, text, tools):
        if not tools:
            return dict(role="assistant", content=text)
        from sglang.srt.function_call.function_call_parser import FunctionCallParser
        from sglang.srt.managers.io_struct import Function, Tool
        definitions = [Tool(type="function", function=Function(**t["function"])) for t in tools]
        parser = FunctionCallParser(tools=definitions, tool_call_parser=self.tool_parser)
        content, calls = parser.parse_non_stream(text)
        result = dict(role="assistant", content=content or None)
        if calls:
            # IDs correlate calls/results across the whole conversation. A
            # per-response namespace also isolates concurrent calls and newly
            # constructed backends, without changing sampled text or tokens.
            prefix = uuid.uuid4().hex
            result["tool_calls"] = [dict(id=f"call_{prefix}_{i}", type="function",
                function={"name": c.name, "arguments": c.parameters}) for i, c in enumerate(calls)]
        else:
            result["content"] = content or text
        return result
