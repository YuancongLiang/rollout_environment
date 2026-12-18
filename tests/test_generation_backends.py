import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from rollout_environment.generation import (
    TokenGenerationBackend,
    TokenResult,
    build_generation_backend,
)
from rollout_environment.models import SGLangModel


class Tokenizer:
    chat_template = "fixture-template"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tokenize"] and kwargs["add_generation_prompt"]
        return [100, 101]

    def encode(self, *args, **kwargs):
        raise AssertionError("Output must not be re-tokenized")


def parse(text, tools):
    return {"role": "assistant", "content": text}


def test_custom_backend_uses_exact_tokens_without_sglang_state(monkeypatch):
    import slime.rollout.sglang_rollout as slime
    monkeypatch.setattr(slime, "GenerateState", lambda *a: pytest.fail("custom backend initialized SGLang"))
    plugin = ModuleType("test_engine_plugin")
    calls = []

    def factory(*, args, config, sampling_params):
        assert config == {"worker": "megatron-rpc"}

        async def generate_tokens(ids, params):
            calls.append((ids[:], params.copy()))
            ids.append(999)  # The transport cannot mutate the recorded prompt.
            return TokenResult([7, 8], [-0.2, -0.3], "display text", weight_version="step-9")

        return TokenGenerationBackend(Tokenizer(), generate_tokens, sampling_params,
                                      parse_response=parse, context_length=5)

    plugin.factory = factory
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    params = {"max_new_tokens": 20}
    model = build_generation_backend(SimpleNamespace(), {"generation": {
        "backend": "custom", "factory": "test_engine_plugin.factory", "config": {"worker": "megatron-rpc"}}}, params)
    result = asyncio.run(model({"messages": [{"role": "user", "content": "question"}]}))
    assert calls == [([100, 101], {"max_new_tokens": 3})]
    assert params == {"max_new_tokens": 20}
    assert result.prompt_token_ids == [100, 101] and result.output_token_ids == [7, 8]
    assert result.segment(0)["weight_version"] == "step-9"


@pytest.mark.parametrize("result,match", [
    (TokenResult([1, 2], [-0.2], "bad"), "alignment"),
    (TokenResult([1], [float("nan")], "bad"), "probability"),
    (TokenResult([1], [True], "bad"), "probability"),
    (TokenResult([1], [0.1], "bad"), "probability"),
    (TokenResult([1], [-0.2], "bad", finish_reason="abort"), "aborted"),
    ("only text", "TokenResult"),
])
def test_engine_contract_rejects_untrainable_results(result, match):
    async def generate(*args):
        return result
    model = TokenGenerationBackend(Tokenizer(), generate, {"max_new_tokens": 8}, parse_response=parse)
    with pytest.raises((ValueError, TypeError, RuntimeError), match=match):
        asyncio.run(model({"messages": []}))


def test_truncation_does_not_parse_incomplete_tool_call():
    async def generate(*args):
        return TokenResult([12], [-0.1], '{"tool":', finish_reason="length")
    model = TokenGenerationBackend(Tokenizer(), generate, {}, parse_response=lambda *a: pytest.fail("parsed truncation"))
    result = asyncio.run(model({"messages": [], "tools": [{"name": "tool"}]}))
    assert result.finish_reason == "length" and result.response["content"] == '{"tool":'


def test_sglang_weight_version_and_default_factory(monkeypatch):
    import slime.rollout.sglang_rollout as slime
    import slime.utils.http_utils as http
    monkeypatch.setattr(slime, "GenerateState", lambda args: SimpleNamespace(tokenizer=Tokenizer()))

    async def post(url, payload):
        assert url == "http://router:123/generate"
        assert payload["input_ids"] == [100, 101] and payload["return_logprob"]
        return {"text": "ok", "meta_info": {"weight_version": 17, "completion_tokens": 1,
                "output_token_logprobs": [[-0.2, 9, None]], "finish_reason": {"type": "stop"}}}

    monkeypatch.setattr(http, "post", post)
    model = build_generation_backend(SimpleNamespace(sglang_router_ip="router", sglang_router_port=123),
                                     {"tool_parser": "unused"}, {"max_new_tokens": 3})
    assert isinstance(model, SGLangModel)
    assert asyncio.run(model({"messages": []})).weight_version == "17"


def test_backend_selection_changes_memory_cache_identity():
    from rollout_environment.agentic_slime import model_identity
    args = SimpleNamespace(rollout_environment_run_version="v1")
    a = model_identity(args, {}, {}, Tokenizer())
    b = model_identity(args, {}, {"generation": {"backend": "custom", "factory": "site.factory"}}, Tokenizer())
    assert a != b


def test_sglang_tool_ids_unique_across_turns_and_instances():
    tools = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'lookup',
              'parameters': {'type': 'object', 'properties': {'key': {'type': 'string'}}}}}]
    text = '\n'.join('<tool_call>\n' + json.dumps({'name': 'lookup', 'arguments': {'key': key}})
                     + '\n</tool_call>' for key in ['first', 'second'])
    model = SGLangModel(None, 'unused', {}, tool_parser='qwen25')
    replies = [model.parse(text, tools), model.parse(text, tools),
               SGLangModel(None, 'unused', {}, tool_parser='qwen25').parse(text, tools)]
    ids = [call['id'] for reply in replies for call in reply['tool_calls']]
    assert len(ids) == len(set(ids)) == 6
    for reply in replies:
        assert [json.loads(c['function']['arguments']) for c in reply['tool_calls']] == [
            {'key': 'first'}, {'key': 'second'}]
    assert model.parse('Plain response', tools) == {'role': 'assistant', 'content': 'Plain response'}
    assert model.parse('No tools', []) == {'role': 'assistant', 'content': 'No tools'}


def test_sglang_concurrent_tool_ids_preserve_training_tokens():
    tools = [{'type': 'function', 'function': {'name': 'lookup', 'description': 'lookup',
              'parameters': {'type': 'object', 'properties': {}}}}]
    text = '<tool_call>\n{"name":"lookup","arguments":{}}\n</tool_call>'
    async def post(url, payload):
        await asyncio.sleep(0)
        return {'text': text, 'meta_info': {'output_token_logprobs': [[-.2, 7, None], [-.3, 8, None]],
                'completion_tokens': 2, 'finish_reason': {'type': 'stop'}, 'weight_version': 17}}
    async def main():
        model = SGLangModel(Tokenizer(), 'unused', {'max_new_tokens': 3}, tool_parser='qwen25', post=post)
        replies = await asyncio.gather(*(model({'messages': [], 'tools': tools}) for _ in range(8)))
        assert len({r.response['tool_calls'][0]['id'] for r in replies}) == 8
        for result in replies:
            assert result.raw_text == text and result.prompt_token_ids == [100, 101]
            assert result.output_token_ids == [7, 8] and result.output_log_probs == [-.2, -.3]
            assert result.weight_version == '17' and result.segment(0)['loss_mask'] == [1, 1]
    asyncio.run(main())


@pytest.mark.parametrize("context,requested", [(3, 8), (10, 1), (3, None)])
def test_custom_backend_must_respect_original_budget(context, requested):
    async def generate(ids, params):
        assert params["max_new_tokens"] == 1
        params["max_new_tokens"] = 10
        return TokenResult([2,3],[-.2,-.3],"too long")
    model = TokenGenerationBackend(Tokenizer(), generate, {"max_new_tokens": requested},
                                   context_length=context, parse_response=parse)
    with pytest.raises(RuntimeError, match="generation_token_budget_exceeded"):
        asyncio.run(model({"messages":[]}))
