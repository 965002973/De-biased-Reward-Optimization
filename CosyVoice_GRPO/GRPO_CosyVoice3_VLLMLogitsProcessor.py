"""vLLM engine-level logits mask for CosyVoice3 speech generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.sample.logits_processor.interface import BatchUpdate, LogitsProcessor

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class CosyVoice3SpeechLogitsProcessor(LogitsProcessor):
    """Allow only the contiguous CV3 speech range and its primary EOS."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        is_pin_memory: bool,
    ) -> None:
        del device, is_pin_memory
        config = vllm_config.model_config.hf_config
        if getattr(config, "cosyvoice_version", None) != "cosyvoice3":
            raise RuntimeError("CosyVoice3 logits processor loaded for a non-CV3 model")

        self.speech_begin = int(config.speech_token_offset)
        self.speech_end = self.speech_begin + int(config.speech_token_size)
        # Packed CV3 output layout: speech tokens, SOS, primary EOS.
        self.eos_token_id = self.speech_end + 1
        vocab_size = int(config.vocab_size)
        if not (
            0
            <= self.speech_begin
            < self.speech_end
            <= self.eos_token_id
            < vocab_size
        ):
            raise RuntimeError(
                "Invalid CV3 token layout: "
                f"speech=[{self.speech_begin}, {self.speech_end}), "
                f"eos={self.eos_token_id}, vocab={vocab_size}"
            )

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] <= self.eos_token_id:
            raise RuntimeError(
                f"CV3 logits vocab {logits.shape[-1]} does not contain EOS "
                f"{self.eos_token_id}"
            )
        logits[..., : self.speech_begin] = -float("inf")
        logits[..., self.speech_end : self.eos_token_id] = -float("inf")
        logits[..., self.eos_token_id + 1 :] = -float("inf")
        return logits

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        del batch_update

