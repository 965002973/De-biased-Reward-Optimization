"""CosyVoice3-only prompt validation and rollout sampling policy.

Loaded only by GRPO_Qwen2_5Omni_combined_bash_CV3.sh. CV2 continues to use
VeRL's unmodified single-turn agent and sampling behavior.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from transformers import AutoConfig

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

CV3_INSTRUCTION_PREFIX = "You are a helpful assistant."
CV3_END_OF_PROMPT = "<|endofprompt|>"
CV3_MIN_SPEECH_TO_TEXT_RATIO = 2
CV3_MAX_SPEECH_TO_TEXT_RATIO = 20


@lru_cache(maxsize=4)
def _load_cv3_token_policy(model_path: str) -> tuple[int, int, int]:
    """Return the legal CV3 speech interval and primary EOS."""
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if getattr(config, "cosyvoice_version", None) != "cosyvoice3":
        raise RuntimeError(f"Expected a CosyVoice3 config in {model_path}")

    speech_begin = int(config.speech_token_offset)
    speech_size = int(config.speech_token_size)
    speech_end = speech_begin + speech_size
    eos_token_id = int(config.eos_token_id)
    vocab_size = int(config.vocab_size)
    if not (0 <= speech_begin < speech_end <= eos_token_id < vocab_size):
        raise RuntimeError(
            "Invalid CV3 token layout: "
            f"speech=[{speech_begin}, {speech_end}), eos={eos_token_id}, vocab={vocab_size}"
        )
    if speech_size != 6561:
        raise RuntimeError(f"Unexpected CV3 speech vocabulary size {speech_size}; expected 6561")

    return speech_begin, speech_end, eos_token_id


def extract_cv3_target_text(raw_prompt: Any) -> str:
    """Validate the official CV3 instruct sequence and return its target text."""
    messages = list(raw_prompt)
    if not messages or messages[0].get("role") != "user":
        raise ValueError("CosyVoice3 prompt must start with one user message")
    if len(messages) > 2:
        raise ValueError("CosyVoice3 rollout supports one user turn only")
    if len(messages) == 2 and (
        messages[1].get("role") != "assistant" or str(messages[1].get("content", ""))
    ):
        raise ValueError("CosyVoice3 optional assistant message must be empty")

    content = str(messages[0].get("content", ""))
    if not content.startswith(CV3_INSTRUCTION_PREFIX):
        raise ValueError(
            f"CosyVoice3 prompt must start with {CV3_INSTRUCTION_PREFIX!r}; rerun CV3 stage 0"
        )
    if content.count(CV3_END_OF_PROMPT) != 1:
        raise ValueError("CosyVoice3 prompt must contain exactly one <|endofprompt|> token")

    _, target_text = content.split(CV3_END_OF_PROMPT, 1)
    if target_text != target_text.lstrip():
        raise ValueError("CosyVoice3 target text must directly follow <|endofprompt|>")
    if not target_text:
        raise ValueError("CosyVoice3 target text is empty")
    return target_text


def build_cv3_sampling_params(
    sampling_params: dict[str, Any],
    model_path: str,
    min_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Return official CV3 sampling parameters without mutating the caller."""
    params = dict(sampling_params)
    _, _, eos_token_id = _load_cv3_token_policy(model_path)
    params.update(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        # A repetition penalty is absent from actor/ref recomputation and would
        # therefore make GRPO's importance ratio inconsistent with rollout.
        repetition_penalty=1.0,
        ignore_eos=False,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        stop_token_ids=[eos_token_id],
    )
    return params


class CosyVoice3SingleTurnAgentLoop(SingleTurnAgentLoop):
    """Single-turn rollout with CV3-specific prompt and generation rules."""

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs):
        target_text = extract_cv3_target_text(kwargs["raw_prompt"])
        target_text_tokens = len(self.tokenizer.encode(target_text, add_special_tokens=False))
        max_tokens = min(
            CV3_MAX_SPEECH_TO_TEXT_RATIO * target_text_tokens,
            self.response_length,
        )
        min_tokens = min(
            CV3_MIN_SPEECH_TO_TEXT_RATIO * target_text_tokens,
            max(max_tokens - 1, 1),
        )
        model_path = str(self.config.actor_rollout_ref.model.path)
        cv3_sampling_params = build_cv3_sampling_params(
            sampling_params,
            model_path,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
        )
        return await super().run(cv3_sampling_params, priority=priority, **kwargs)
