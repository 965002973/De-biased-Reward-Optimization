"""CosyVoice3 speech-token to waveform adapter for the reward server.

The public interface intentionally matches ``CosyVoice2_Token2Wav`` from
``token2wav.py`` so the Triton reward server can switch implementations without
changing its request/response contract.

CosyVoice3 uses a DiT flow model and a causal HiFT vocoder.  The official DiT
``inference`` method only accepts a single sample, therefore a Triton batch is
decoded one item at a time here.
"""

from __future__ import annotations

import os
import sys
from functools import partial
from pathlib import Path
from typing import Sequence

import onnxruntime
import s3tokenizer
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi


DEFAULT_COSYVOICE3_SOURCE_DIR = Path(
    "/path/to/RL_Models/CosyVoice3-main"
)
COSYVOICE3_SOURCE_DIR = Path(
    os.environ.get("COSYVOICE3_SOURCE_DIR", str(DEFAULT_COSYVOICE3_SOURCE_DIR))
).resolve()
MATCHA_SOURCE_DIR = COSYVOICE3_SOURCE_DIR / "third_party" / "Matcha-TTS"

for source_dir in (COSYVOICE3_SOURCE_DIR, MATCHA_SOURCE_DIR):
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Required CosyVoice3 source directory does not exist: {source_dir}"
        )
    source_dir_str = str(source_dir)
    if source_dir_str not in sys.path:
        sys.path.insert(0, source_dir_str)

from hyperpyyaml import load_hyperpyyaml  # noqa: E402
from matcha.utils.audio import mel_spectrogram as matcha_mel_spectrogram  # noqa: E402


# These parameters must match CosyVoice3's cosyvoice3.yaml.  In particular,
# fmax=None differs from the older FlashCosyVoice2 helper.
mel_spectrogram = partial(
    matcha_mel_spectrogram,
    n_fft=1920,
    num_mels=80,
    sampling_rate=24000,
    hop_size=480,
    win_size=1920,
    fmin=0,
    fmax=None,
    center=False,
)


class CosyVoice3_Token2Wav(torch.nn.Module):
    """Decode CosyVoice3 FSQ speech tokens into 24 kHz waveforms."""

    speech_token_size = 6561
    prompt_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(
        self,
        model_dir: str = "./CosyVoice3-0.5B",
        enable_trt: bool = False,
        device_id: int = 0,
    ) -> None:
        super().__init__()

        if enable_trt:
            raise NotImplementedError(
                "token2wav_cv3.py currently implements the PyTorch path only; "
                "construct it with enable_trt=False"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CosyVoice3_Token2Wav requires a CUDA device")
        if device_id < 0 or device_id >= torch.cuda.device_count():
            raise ValueError(
                f"Invalid CUDA device_id={device_id}; "
                f"visible device count is {torch.cuda.device_count()}"
            )

        self.model_dir = Path(model_dir).resolve()
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self._validate_model_files()

        # Construct the exact DiT flow and causal HiFT architectures declared by
        # the checkpoint.  The reward server already receives generated speech
        # tokens, so constructing the CV3 LLM would only waste memory.
        with (self.model_dir / "cosyvoice3.yaml").open("r", encoding="utf-8") as f:
            configs = load_hyperpyyaml(
                f,
                overrides={
                    "qwen_pretrain_path": str(self.model_dir / "CosyVoice-BlankEN"),
                    "llm": None,
                },
            )

        self.flow = configs["flow"]
        self.flow.load_state_dict(
            torch.load(
                self.model_dir / "flow.pt",
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        self.flow.to(self.device).eval()

        self.hift = configs["hift"]
        hift_state_dict = {
            key.replace("generator.", ""): value
            for key, value in torch.load(
                self.model_dir / "hift.pt",
                map_location="cpu",
                weights_only=True,
            ).items()
        }
        self.hift.load_state_dict(hift_state_dict, strict=True)
        self.hift.to(self.device).eval()

        option = onnxruntime.SessionOptions()
        option.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        option.intra_op_num_threads = 1
        self.spk_model = onnxruntime.InferenceSession(
            str(self.model_dir / "campplus.onnx"),
            sess_options=option,
            providers=["CPUExecutionProvider"],
        )

        self.audio_tokenizer = s3tokenizer.load_model(
            str(self.model_dir / "speech_tokenizer_v3.onnx")
        ).to(self.device).eval()

    def _validate_model_files(self) -> None:
        required_files = (
            "cosyvoice3.yaml",
            "flow.pt",
            "hift.pt",
            "campplus.onnx",
            "speech_tokenizer_v3.onnx",
        )
        missing = [
            name for name in required_files if not (self.model_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"CosyVoice3 model directory {self.model_dir} is missing: "
                + ", ".join(missing)
            )

    def forward_spk_embedding(self, spk_feat: torch.Tensor) -> list[float]:
        output = self.spk_model.run(
            None,
            {
                self.spk_model.get_inputs()[0].name: (
                    spk_feat.unsqueeze(dim=0).cpu().numpy()
                )
            },
        )[0]
        return output.flatten().tolist()

    def prompt_audio_tokenization(
        self, prompt_audios_list: Sequence[torch.Tensor]
    ) -> list[list[int]]:
        prompt_speech_mels_list = []
        for audio in prompt_audios_list:
            if audio.ndim != 1:
                raise ValueError(
                    f"Prompt audio must be one-dimensional, got shape {audio.shape}"
                )
            prompt_speech_mels_list.append(
                s3tokenizer.log_mel_spectrogram(audio.float())
            )

        prompt_mels, prompt_mel_lens = s3tokenizer.padding(
            prompt_speech_mels_list
        )
        prompt_tokens, prompt_token_lens = self.audio_tokenizer.quantize(
            prompt_mels.to(self.device), prompt_mel_lens.to(self.device)
        )
        return [
            prompt_tokens[i, : int(prompt_token_lens[i].item())].tolist()
            for i in range(prompt_tokens.shape[0])
        ]

    def get_spk_emb(
        self, prompt_audios_list: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        embeddings = []
        for audio in prompt_audios_list:
            if audio.ndim != 1:
                raise ValueError(
                    f"Prompt audio must be one-dimensional, got shape {audio.shape}"
                )
            spk_feat = kaldi.fbank(
                audio.unsqueeze(0),
                num_mel_bins=80,
                dither=0,
                sample_frequency=self.prompt_sample_rate,
            )
            spk_feat = spk_feat - spk_feat.mean(dim=0, keepdim=True)
            embeddings.append(self.forward_spk_embedding(spk_feat))
        return torch.tensor(embeddings, dtype=torch.float32)

    def get_prompt_mels(
        self,
        prompt_audios_list: Sequence[torch.Tensor],
        prompt_audios_sample_rate: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_mels = []
        prompt_mel_lens = []
        for audio, sample_rate in zip(
            prompt_audios_list, prompt_audios_sample_rate, strict=True
        ):
            if audio.ndim != 1:
                raise ValueError(
                    f"Prompt audio must be one-dimensional, got shape {audio.shape}"
                )
            audio = audio.float().unsqueeze(0)
            if sample_rate != self.output_sample_rate:
                audio = torchaudio.functional.resample(
                    audio,
                    orig_freq=sample_rate,
                    new_freq=self.output_sample_rate,
                )
            mel = mel_spectrogram(audio).transpose(1, 2).squeeze(0)
            prompt_mels.append(mel)
            prompt_mel_lens.append(mel.shape[0])

        padded_mels = torch.nn.utils.rnn.pad_sequence(
            prompt_mels,
            batch_first=True,
            padding_value=0,
        )
        return padded_mels, torch.tensor(prompt_mel_lens, dtype=torch.int32)

    def forward_flow(
        self,
        prompt_speech_tokens_list: Sequence[Sequence[int]],
        generated_speech_tokens_list: Sequence[Sequence[int]],
        prompt_mels_for_flow: torch.Tensor,
        prompt_mels_lens_for_flow: torch.Tensor,
        spk_emb_for_flow: torch.Tensor,
    ) -> list[torch.Tensor]:
        generated_mels = []

        # Official CausalMaskedDiffWithDiT.inference asserts batch_size == 1.
        for index, generated_tokens in enumerate(generated_speech_tokens_list):
            prompt_tokens = prompt_speech_tokens_list[index]
            prompt_mel_len = int(prompt_mels_lens_for_flow[index].item())

            token = torch.tensor(
                [list(generated_tokens)], dtype=torch.int32, device=self.device
            )
            prompt_token = torch.tensor(
                [list(prompt_tokens)], dtype=torch.int32, device=self.device
            )
            prompt_feat = prompt_mels_for_flow[
                index : index + 1, :prompt_mel_len
            ].to(self.device)
            embedding = spk_emb_for_flow[index : index + 1].to(self.device)

            mel, _ = self.flow.inference(
                token=token,
                token_len=torch.tensor(
                    [token.shape[1]], dtype=torch.int32, device=self.device
                ),
                prompt_token=prompt_token,
                prompt_token_len=torch.tensor(
                    [prompt_token.shape[1]],
                    dtype=torch.int32,
                    device=self.device,
                ),
                prompt_feat=prompt_feat,
                prompt_feat_len=torch.tensor(
                    [prompt_mel_len], dtype=torch.int32, device=self.device
                ),
                embedding=embedding,
                streaming=False,
                finalize=True,
            )
            generated_mels.append(mel)

        return generated_mels

    def forward_hift(
        self, generated_mels_list: Sequence[torch.Tensor]
    ) -> list[torch.Tensor]:
        generated_wavs = []
        for mel in generated_mels_list:
            wav, _ = self.hift.inference(speech_feat=mel, finalize=True)
            generated_wavs.append(wav)
        return generated_wavs

    @torch.inference_mode()
    def forward(
        self,
        generated_speech_tokens_list: Sequence[Sequence[int]],
        prompt_audios_list: Sequence[torch.Tensor],
        prompt_audios_sample_rate: Sequence[int],
    ) -> list[torch.Tensor]:
        batch_size = len(generated_speech_tokens_list)
        if batch_size == 0:
            return []
        if not (
            len(prompt_audios_list)
            == len(prompt_audios_sample_rate)
            == batch_size
        ):
            raise ValueError(
                "generated tokens, prompt audios and sample rates must have "
                "the same batch size"
            )
        if any(sr != self.prompt_sample_rate for sr in prompt_audios_sample_rate):
            raise ValueError(
                f"All prompt audios must be {self.prompt_sample_rate} Hz"
            )

        for index, token_ids in enumerate(generated_speech_tokens_list):
            if len(token_ids) == 0:
                raise ValueError(f"Generated speech token list {index} is empty")
            invalid = [
                int(token_id)
                for token_id in token_ids
                if int(token_id) < 0 or int(token_id) >= self.speech_token_size
            ]
            if invalid:
                raise ValueError(
                    f"Generated speech token list {index} contains IDs outside "
                    f"[0, {self.speech_token_size - 1}]: {invalid[:10]}"
                )

        prompt_speech_tokens_list = self.prompt_audio_tokenization(
            prompt_audios_list
        )
        prompt_mels, prompt_mel_lens = self.get_prompt_mels(
            prompt_audios_list, prompt_audios_sample_rate
        )
        spk_embeddings = self.get_spk_emb(prompt_audios_list)

        # CosyVoice3 has an exact 2:1 mel-frame/speech-token ratio.  Mirror the
        # official frontend_zero_shot alignment before calling flow.inference.
        for index, prompt_tokens in enumerate(prompt_speech_tokens_list):
            aligned_token_len = min(
                int(prompt_mel_lens[index].item()) // self.flow.token_mel_ratio,
                len(prompt_tokens),
            )
            if aligned_token_len == 0:
                raise ValueError(f"Prompt audio {index} is too short to tokenize")
            prompt_speech_tokens_list[index] = prompt_tokens[:aligned_token_len]
            prompt_mel_lens[index] = (
                aligned_token_len * self.flow.token_mel_ratio
            )

        generated_mels = self.forward_flow(
            prompt_speech_tokens_list,
            generated_speech_tokens_list,
            prompt_mels,
            prompt_mel_lens,
            spk_embeddings,
        )
        return self.forward_hift(generated_mels)


__all__ = ["CosyVoice3_Token2Wav"]
