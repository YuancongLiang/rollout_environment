"""Generation tokens are supplied by the inference server, never re-tokenized."""
from dataclasses import dataclass, field
import math
from typing import Any


@dataclass
class Generation:
    response: Any
    prompt_token_ids: list[int] | None = None
    output_token_ids: list[int] | None = None
    output_log_probs: list[float] | None = None
    raw_text: str = ""
    finish_reason: str = "stop"
    metadata: dict = field(default_factory=dict)
    weight_version: str | None = None

    def validate_tokens(self):
        if self.finish_reason not in {"stop", "length"}:
            raise ValueError("invalid_generation_finish_reason")
        if self.weight_version is not None and (not isinstance(self.weight_version, str) or not self.weight_version):
            raise ValueError("invalid_generation_weight_version")
        if self.prompt_token_ids is None or self.output_token_ids is None or self.output_log_probs is None:
            raise ValueError("actual_inference_tokens_required_for_training")
        if not self.output_token_ids or len(self.output_token_ids) != len(self.output_log_probs):
            raise ValueError("generation_token_alignment_mismatch")
        if not self.prompt_token_ids:
            raise ValueError("empty_generation_prompt")
        if any(type(t) is not int or t < 0 for t in self.prompt_token_ids + self.output_token_ids):
            raise ValueError("invalid_token_id")
        if any(type(p) not in (int, float) or not math.isfinite(p) or p > 1e-6
               for p in self.output_log_probs):
            raise ValueError("invalid_log_probability")

    def segment(self, index):
        self.validate_tokens()
        return dict(index=index, prompt_token_ids=self.prompt_token_ids, output_token_ids=self.output_token_ids,
                    output_log_probs=self.output_log_probs, loss_mask=[1] * len(self.output_token_ids),
                    generation_start=len(self.prompt_token_ids), generation_end=len(self.prompt_token_ids) + len(self.output_token_ids),
                    text=self.raw_text, finish_reason=self.finish_reason, metadata=self.metadata,
                    weight_version=self.weight_version)
