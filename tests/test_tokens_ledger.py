import asyncio
import json

import pytest

from rollout_environment.tokens import Generation
from rollout_environment.models import SGLangModel
from rollout_environment.ledger import Ledger


def test_real_server_ids_survive_context_template_rewrites():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):return [900, 901]
        def encode(self, *args, **kwargs):raise AssertionError("no output re-tokenization")
    async def post(url, payload):
        assert payload["input_ids"] == [900, 901]
        return dict(text="different display string", meta_info={"completion_tokens": 2, "output_token_logprobs": [[-0.1, 42, None], [-0.2, 17, None]], "finish_reason": {"type": "stop"}})
    async def run():
        model = SGLangModel(Tokenizer(), "test", {"max_new_tokens": 10}, tool_parser="unused", post=post)
        out = await model({"messages": [{"role": "user", "content": "test"}], "tools": []})
        assert out.output_token_ids == [42, 17]
        assert out.segment(0)["generation_start"] == 2
        assert out.segment(0)["loss_mask"] == [1, 1]
    asyncio.run(run())
    with pytest.raises(ValueError, match="actual_inference_tokens"):
        Generation(response="text").validate_tokens()
    with pytest.raises(ValueError, match="alignment"):
        Generation(response="", prompt_token_ids=[1], output_token_ids=[2], output_log_probs=[]).validate_tokens()


def test_ledger_idempotent_config_bound_and_no_pid_reuse(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    claim = ledger.claim("a", "task", "config")
    assert claim["attempt"] == 1
    assert ledger.claim("a", "task", "config")["action"] == "busy"
    # A PID alone is not a live lease; boot ID + process starttime must also match.
    with ledger.connection() as db:
        db.execute("UPDATE attempts SET identity='old-boot-or-start-time'")
    restart = ledger.claim("a", "task", "config")
    assert restart["attempt"] == 2
    artifact = tmp_path / "record.json"
    artifact.write_text("{}")
    ledger.finish(restart, dict(sample_id="a", task_hash="task", attempt=2, status="completed", score={"status": "fail"}, episode_id="episode", artifact=str(artifact)))
    assert ledger.claim("a", "task", "config")["action"] == "skip"
    assert ledger.claim("a", "task", "new-model-weights")["action"] == "run"


def test_schema_validates_real_bank_record():
    import jsonschema
    from rollout_environment.config import PROJECT
    from rollout_environment.banking_contract import load_task
    task, gt = load_task(PROJECT / "vendor/tau2-bench", "task_001", "bm25")
    for name, value in [("banking_task_v1", task), ("banking_ground_truth_v1", gt)]:
        schema = json.loads((PROJECT / "schemas" / (name + ".schema.json")).read_text())
        jsonschema.validate(value, schema)


def test_broker_preserves_official_seed_and_excludes_transport_overrides():
    from rollout_environment.models import ChatConfig, ChatModel
    model = ChatModel(ChatConfig(base_url="https://configured.example/v1", model="configured-model"))
    payload = model.request_payload({"messages": [{"role": "user", "content": "test"}], "seed": 300,
                                     "model": "untrusted", "api_key": "must-not-pass", "base_url": "https://untrusted"})
    assert payload["seed"] == 300 and payload["model"] == "configured-model"
    assert "api_key" not in payload and "base_url" not in payload


def test_empty_prompt_and_incomplete_score_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty_generation_prompt"):
        Generation("bad", [], [1], [-.1]).validate_tokens()
    ledger = Ledger(tmp_path / "attempts.sqlite")
    claim = ledger.claim("id", "task", "config")
    ledger.finish(claim, dict(claim, status="completed", score=None, episode_id="id", artifact=None))
    assert ledger.claim("id", "task", "config")["attempt"] == 2
