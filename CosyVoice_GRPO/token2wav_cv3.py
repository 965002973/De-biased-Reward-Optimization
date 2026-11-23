"""Public CosyVoice3 token-to-waveform adapter entry point.

This module wires the official CosyVoice3 source tree to the populated
Matcha-TTS checkout already used by the project, then exports the adapter with
the same calling convention as the existing CosyVoice2 implementation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import ruamel.yaml


COSYVOICE3_SOURCE_DIR = Path(
    os.environ.get(
        "COSYVOICE3_SOURCE_DIR",
        "/path/to/RL_Models/CosyVoice3-main",
    )
).resolve()
MATCHA_TTS_SOURCE_DIR = Path(
    os.environ.get(
        "MATCHA_TTS_SOURCE_DIR",
        "/path/to/RL_TTS_Codes/mair-hub-main/rl-tutorial/"
        "cosyvoice_llm/CosyVoice/third_party/Matcha-TTS",
    )
).resolve()

for source_dir, required_child in (
    (COSYVOICE3_SOURCE_DIR, Path("cosyvoice/flow/flow.py")),
    (MATCHA_TTS_SOURCE_DIR, Path("matcha/utils/audio.py")),
):
    if not (source_dir / required_child).is_file():
        raise FileNotFoundError(
            f"Required source file does not exist: {source_dir / required_child}"
        )
    source_dir_str = str(source_dir)
    if source_dir_str not in sys.path:
        sys.path.insert(0, source_dir_str)

# HyperPyYAML 1.2.2 with ruamel.yaml 0.19 expects this Loader attribute.
# Keep the compatibility fix local instead of changing the training environment.
if not hasattr(ruamel.yaml.Loader, "max_depth"):
    ruamel.yaml.Loader.max_depth = 0

from token2wav_cv3_impl import CosyVoice3_Token2Wav  # noqa: E402


__all__ = ["CosyVoice3_Token2Wav"]
