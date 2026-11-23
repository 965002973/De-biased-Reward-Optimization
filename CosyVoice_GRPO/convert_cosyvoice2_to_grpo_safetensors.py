#!/usr/bin/env python3
"""Convert the CosyVoice2 LLM checkpoint to the HF layout used by GRPO.

The acoustic decoder is deliberately not packed into the HF checkpoint.  GRPO
and infer_jsonl.py load it separately from ``--token2wav-path``.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from CosyVoice.cosyvoice.llm.llm import Qwen2Encoder, Qwen2LM


SPECIAL_TOKENS = {
    "eos_token": "<|endoftext|>",
    "pad_token": "<|endoftext|>",
    "additional_special_tokens": [
        "<|im_start|>", "<|im_end|>", "<|endofprompt|>",
        "[breath]", "<strong>", "</strong>", "[noise]", "[laughter]",
        "[cough]", "[clucking]", "[accent]", "[quick_breath]",
        "<laughter>", "</laughter>", "[hissing]", "[sigh]",
        "[vocalized-noise]", "[lipsmack]", "[mn]",
    ],
}

CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message['role'] == 'user' %}"
    "{{- '<|sos|>' + message['content'] + '<|task_id|>' }}"
    "{%- elif message['role'] == 'assistant' %}{{- message['content']}}"
    "{%- endif %}{%- endfor %}"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert CosyVoice2 llm.pt to a GRPO-compatible HF safetensors model."
    )
    parser.add_argument("--pretrained-cosyvoice2-path", required=True, type=Path)
    parser.add_argument("--save-path", required=True, type=Path)
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing output directory."
    )
    parser.add_argument(
        "--max-shard-size", default="5GB", help="Passed to save_pretrained."
    )
    return parser.parse_args()


def validate_source(model_dir: Path):
    required = ("cosyvoice2.yaml", "llm.pt", "flow.pt", "hift.pt", "CosyVoice-BlankEN")
    missing = [name for name in required if not (model_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Invalid CosyVoice2 directory; missing: {', '.join(missing)}")


def prepare_output(output_dir: Path, force: bool):
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"Output already exists: {output_dir} (use --force to replace it)")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)


def verify_output(output_dir: Path, expected_vocab: int):
    config = json.loads((output_dir / "config.json").read_text())
    if config["vocab_size"] != expected_vocab or config.get("tie_word_embeddings", True):
        raise RuntimeError("Saved Hugging Face config is inconsistent")

    tensor_files = sorted(output_dir.glob("*.safetensors"))
    if not tensor_files:
        raise RuntimeError("No safetensors weights were produced")
    keys = set()
    shapes = {}
    for tensor_file in tensor_files:
        with safe_open(tensor_file, framework="pt", device="cpu") as handle:
            keys.update(handle.keys())
            for key in ("model.embed_tokens.weight", "lm_head.weight", "lm_head.bias"):
                if key in handle.keys():
                    shapes[key] = handle.get_slice(key).get_shape()
    required = {"model.embed_tokens.weight", "lm_head.weight", "lm_head.bias"}
    if not required.issubset(keys):
        raise RuntimeError(f"Saved weights lack keys: {sorted(required - keys)}")
    if any(shapes[key][0] != expected_vocab for key in required):
        raise RuntimeError(f"Unexpected vocabulary dimensions: {shapes}")


def main():
    args = parse_args()
    validate_source(args.pretrained_cosyvoice2_path)
    prepare_output(args.save_path, args.force)

    # Construct only the language-model branch.  This avoids importing the
    # frontend (Whisper/ONNX) and avoids loading flow.pt and hift.pt.
    qwen = Qwen2Encoder(str(args.pretrained_cosyvoice2_path / "CosyVoice-BlankEN"))
    wrapper = Qwen2LM(
        llm_input_size=896,
        llm_output_size=896,
        speech_token_size=6561,
        llm=qwen,
        sampling=lambda *_args, **_kwargs: None,
        length_normalized_loss=True,
        lsm_weight=0.0,
        mix_ratio=[5, 15],
    )
    state = torch.load(
        args.pretrained_cosyvoice2_path / "llm.pt", map_location="cpu", weights_only=True
    )
    wrapper.load_state_dict(state, strict=True)
    del state
    llm = wrapper.llm.model
    speech_embedding = wrapper.speech_embedding
    llm_decoder = wrapper.llm_decoder
    llm_embedding = wrapper.llm_embedding

    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_cosyvoice2_path / "CosyVoice-BlankEN"
    )
    tokenizer.add_special_tokens(SPECIAL_TOKENS)
    text_vocab_size = len(tokenizer)

    # llm_decoder contains speech tokens followed by eos1/eos2/eos3.
    speech_vocab_size = llm_decoder.out_features - 3
    if speech_vocab_size <= 0:
        raise RuntimeError(f"Invalid llm_decoder size: {llm_decoder.out_features}")
    new_tokens = [f"<|s_{i}|>" for i in range(speech_vocab_size)]
    new_tokens += ["<|eos1|>", "<|eos2|>", "<|eos3|>", "<|sos|>", "<|task_id|>"]
    added = tokenizer.add_tokens(new_tokens)
    if added != len(new_tokens):
        raise RuntimeError(f"Expected to add {len(new_tokens)} tokens, added {added}")

    llm.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=128)
    padded_vocab_size = llm.get_input_embeddings().weight.shape[0]
    hidden_size = speech_embedding.embedding_dim
    new_head = torch.nn.Linear(hidden_size, padded_vocab_size, bias=True)
    with torch.no_grad():
        new_head.weight.zero_()
        new_head.bias.zero_()
        decoder_end = text_vocab_size + llm_decoder.out_features
        new_head.weight[text_vocab_size:decoder_end].copy_(llm_decoder.weight)
        new_head.bias[text_vocab_size:decoder_end].copy_(llm_decoder.bias)
        embeddings = llm.get_input_embeddings().weight
        embeddings[text_vocab_size:decoder_end].copy_(speech_embedding.weight)
        embeddings[decoder_end:decoder_end + llm_embedding.num_embeddings].copy_(
            llm_embedding.weight
        )
    llm.lm_head = new_head

    eos_ids = list(range(text_vocab_size + speech_vocab_size,
                         text_vocab_size + speech_vocab_size + 3))
    llm.generation_config.eos_token_id = eos_ids
    llm.generation_config.temperature = 1.0
    llm.generation_config.top_p = 0.8
    llm.generation_config.top_k = 25
    llm.config.eos_token_id = eos_ids[0]
    llm.config.vocab_size = padded_vocab_size
    llm.config.tie_word_embeddings = False
    llm.config.use_bias = True
    llm.to(getattr(torch, args.dtype))
    llm.save_pretrained(
        args.save_path, safe_serialization=True, max_shard_size=args.max_shard_size
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(args.save_path)
    verify_output(args.save_path, padded_vocab_size)

    print(f"Converted HF LLM: {args.save_path}")
    print(f"Separate token2wav: {args.pretrained_cosyvoice2_path}")
    print(f"text_vocab={text_vocab_size}, speech_vocab={speech_vocab_size}, padded_vocab={padded_vocab_size}")


if __name__ == "__main__":
    main()
