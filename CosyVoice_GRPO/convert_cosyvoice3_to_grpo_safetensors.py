import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from CosyVoice.cosyvoice.llm.llm import Qwen2Encoder


SPECIAL_TOKENS = {
    "eos_token": "<|endoftext|>",
    "pad_token": "<|endoftext|>",
    "additional_special_tokens": [
        "<|im_start|>",
        "<|im_end|>",
        "<|endofprompt|>",
        "[breath]",
        "<strong>",
        "</strong>",
        "[noise]",
        "[laughter]",
        "[cough]",
        "[clucking]",
        "[accent]",
        "[quick_breath]",
        "<laughter>",
        "</laughter>",
        "[hissing]",
        "[sigh]",
        "[vocalized-noise]",
        "[lipsmack]",
        "[mn]",
    ],
}


CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{%- if message['role'] == 'system' %}"
    "{{- message['content'] }}"
    "{%- elif message['role'] == 'user' %}"
    "{{- '<|sos|>' + message['content'] + '<|task_id|>' }}"
    "{%- elif message['role'] == 'assistant' %}"
    "{{- message['content'] }}"
    "{%- endif %}"
    "{%- endfor %}"
)


DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CosyVoice3 llm.pt to HF safetensors."
    )

    parser.add_argument(
        "--pretrained-cosyvoice3-path",
        required=True,
        type=Path,
        help="Original CosyVoice3 model root directory.",
    )

    parser.add_argument(
        "--save-path",
        required=True,
        type=Path,
        help="Output Hugging Face model directory.",
    )

    parser.add_argument(
        "--dtype",
        choices=tuple(DTYPE_MAP),
        default="bfloat16",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing output directory.",
    )

    parser.add_argument(
        "--max-shard-size",
        default="5GB",
    )

    parser.add_argument(
        "--speech-token-size",
        type=int,
        default=6561,
        help="Number of actual CosyVoice acoustic tokens.",
    )

    parser.add_argument(
        "--pad-to-multiple-of",
        type=int,
        default=128,
    )

    return parser.parse_args()


def validate_source(model_dir: Path) -> None:
    required = [
        model_dir / "llm.pt",
        model_dir / "CosyVoice-BlankEN",
        model_dir / "CosyVoice-BlankEN" / "config.json",
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Invalid CosyVoice3 model directory. Missing:\n  "
            + "\n  ".join(missing)
        )


def prepare_output(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not force:
            raise FileExistsError(
                f"Output already exists: {output_dir}. "
                "Use --force to replace it."
            )

        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=False)


def load_checkpoint(path: Path) -> Dict[str, torch.Tensor]:
    state = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(state, dict):
        raise TypeError(
            f"Expected llm.pt to contain a dict, got {type(state).__name__}"
        )

    for container_key in (
        "state_dict",
        "model_state_dict",
        "model",
        "module",
    ):
        nested = state.get(container_key)

        if isinstance(nested, dict) and nested:
            state = nested
            break

    for prefix in ("module.", "_orig_mod."):
        if state and all(key.startswith(prefix) for key in state):
            state = {
                key[len(prefix):]: value
                for key, value in state.items()
            }

    return state


def find_tensor(
    state: Dict[str, torch.Tensor],
    suffix: str,
    required: bool = True,
) -> Tuple[Optional[str], Optional[torch.Tensor]]:
    matches = [
        (key, value)
        for key, value in state.items()
        if key == suffix or key.endswith("." + suffix)
    ]

    if not matches:
        if required:
            raise KeyError(
                f"Cannot find tensor ending with '{suffix}' in llm.pt"
            )

        return None, None

    if len(matches) > 1:
        print(f"Warning: multiple matches for {suffix}:")

        for key, value in matches:
            print(f"  {key}: {tuple(value.shape)}")

        exact = [
            item
            for item in matches
            if item[0] == suffix
        ]

        if exact:
            return exact[0]

    return matches[0]


def print_relevant_checkpoint_keys(
    state: Dict[str, torch.Tensor],
) -> None:
    print("=" * 80)
    print("Relevant checkpoint tensors")
    print("=" * 80)

    keywords = (
        "speech_embedding",
        "llm_decoder",
        "llm_embedding",
    )

    for key, value in state.items():
        if any(keyword in key for keyword in keywords):
            print(f"{key}: {tuple(value.shape)}")

    print("=" * 80)


def get_hf_model(qwen_encoder):
    """Return Qwen2ForCausalLM from the local Qwen2Encoder wrapper."""

    candidates = []

    if hasattr(qwen_encoder, "model"):
        candidates.append(
            ("qwen_encoder.model", qwen_encoder.model)
        )

    if hasattr(qwen_encoder, "llm"):
        candidates.append(
            ("qwen_encoder.llm", qwen_encoder.llm)
        )

    candidates.append(
        ("qwen_encoder", qwen_encoder)
    )

    for description, model in candidates:
        if (
            hasattr(model, "save_pretrained")
            and hasattr(model, "resize_token_embeddings")
            and hasattr(model, "get_input_embeddings")
        ):
            print(f"Using Hugging Face model from {description}")
            return model

    raise RuntimeError(
        "Could not find Qwen Hugging Face causal LM inside Qwen2Encoder."
    )


def generate_key_candidates(checkpoint_key: str):
    """Generate possible Qwen-side names for a checkpoint tensor."""

    prefixes = (
        "llm.",
        "llm.model.",
        "model.",
        "qwen.",
        "qwen.model.",
    )

    candidates = [checkpoint_key]

    changed = True
    current = checkpoint_key

    while changed:
        changed = False

        for prefix in prefixes:
            if current.startswith(prefix):
                current = current[len(prefix):]
                candidates.append(current)
                changed = True
                break

    original_candidates = list(candidates)

    for candidate in original_candidates:
        candidates.extend(
            [
                "model." + candidate,
                "llm." + candidate,
                "llm.model." + candidate,
            ]
        )

    result = []

    for candidate in candidates:
        if candidate not in result:
            result.append(candidate)

    return result


def load_qwen_weights_by_name_and_shape(
    qwen_encoder,
    checkpoint_state: Dict[str, torch.Tensor],
) -> None:
    """Load Qwen tensors without loading CosyVoice speech-side modules.

    The function matches checkpoint and target tensors using:

    1. normalized key names;
    2. suffix matching;
    3. exact tensor shape.

    Speech-side tensors such as speech_embedding and llm_decoder are skipped.
    """

    target_state = qwen_encoder.state_dict()

    excluded_keywords = (
        "speech_embedding",
        "llm_decoder",
        "llm_embedding",
        "speech_encoder",
    )

    matched = {}
    used_checkpoint_keys = set()

    # First pass: direct normalized-name matching.
    for checkpoint_key, checkpoint_tensor in checkpoint_state.items():
        if any(
            keyword in checkpoint_key
            for keyword in excluded_keywords
        ):
            continue

        for candidate in generate_key_candidates(checkpoint_key):
            if candidate not in target_state:
                continue

            if target_state[candidate].shape != checkpoint_tensor.shape:
                continue

            matched[candidate] = checkpoint_tensor
            used_checkpoint_keys.add(checkpoint_key)
            break

    # Second pass: unique suffix and shape matching.
    unmatched_target_keys = [
        key
        for key in target_state
        if key not in matched
    ]

    for target_key in unmatched_target_keys:
        target_tensor = target_state[target_key]

        suffix_matches = []

        for checkpoint_key, checkpoint_tensor in checkpoint_state.items():
            if checkpoint_key in used_checkpoint_keys:
                continue

            if any(
                keyword in checkpoint_key
                for keyword in excluded_keywords
            ):
                continue

            if checkpoint_tensor.shape != target_tensor.shape:
                continue

            normalized_checkpoint_key = checkpoint_key

            for prefix in (
                "llm.",
                "llm.model.",
                "model.",
            ):
                if normalized_checkpoint_key.startswith(prefix):
                    normalized_checkpoint_key = (
                        normalized_checkpoint_key[len(prefix):]
                    )

            normalized_target_key = target_key

            for prefix in (
                "llm.",
                "llm.model.",
                "model.",
            ):
                if normalized_target_key.startswith(prefix):
                    normalized_target_key = (
                        normalized_target_key[len(prefix):]
                    )

            if (
                normalized_checkpoint_key == normalized_target_key
                or normalized_checkpoint_key.endswith(
                    "." + normalized_target_key
                )
                or normalized_target_key.endswith(
                    "." + normalized_checkpoint_key
                )
            ):
                suffix_matches.append(
                    (checkpoint_key, checkpoint_tensor)
                )

        if len(suffix_matches) == 1:
            checkpoint_key, checkpoint_tensor = suffix_matches[0]
            matched[target_key] = checkpoint_tensor
            used_checkpoint_keys.add(checkpoint_key)

    if not matched:
        raise RuntimeError(
            "No Qwen backbone tensors from llm.pt matched the local "
            "Qwen2Encoder. Check the checkpoint key layout."
        )

    result = qwen_encoder.load_state_dict(
        matched,
        strict=False,
    )

    total_target_tensors = len(target_state)
    matched_tensors = len(matched)

    print("=" * 80)
    print("Qwen checkpoint loading")
    print("=" * 80)
    print(f"Matched tensors: {matched_tensors}/{total_target_tensors}")
    print(f"Missing target tensors: {len(result.missing_keys)}")
    print(f"Unexpected tensors: {len(result.unexpected_keys)}")

    important_missing = [
        key
        for key in result.missing_keys
        if not any(
            ignored in key
            for ignored in (
                "lm_head",
                "embed_tokens",
            )
        )
    ]

    if important_missing:
        print("First unmatched Qwen tensors:")

        for key in important_missing[:20]:
            print(f"  {key}")

    print("=" * 80)

    # Most Qwen backbone tensors should match. Reject clearly incorrect
    # mappings instead of silently saving a mostly base model.
    match_ratio = matched_tensors / max(total_target_tensors, 1)

    if match_ratio < 0.80:
        raise RuntimeError(
            f"Only {match_ratio:.1%} of Qwen tensors matched. "
            "The checkpoint and local Qwen implementation are likely "
            "incompatible."
        )


def build_packed_tokens(
    speech_token_size: int,
    control_token_size: int,
):
    tokens = [
        f"<|s_{index}|>"
        for index in range(speech_token_size)
    ]

    # According to the checkpoint layout, the first control positions are
    # represented using the conventional CosyVoice names.
    conventional_control_tokens = [
        "<|sos|>",
        "<|eos|>",
        "<|task_id|>",
        "<|fill|>",
    ]

    for index in range(control_token_size):
        if index < len(conventional_control_tokens):
            tokens.append(
                conventional_control_tokens[index]
            )
        else:
            tokens.append(
                f"<|cv3_control_{index}|>"
            )

    return tokens


def add_packed_tokens(tokenizer, packed_tokens) -> None:
    existing_vocab = tokenizer.get_vocab()

    collisions = [
        token
        for token in packed_tokens
        if token in existing_vocab
    ]

    if collisions:
        raise RuntimeError(
            "The source tokenizer already contains speech-side packed "
            "tokens. Use the original CosyVoice-BlankEN tokenizer. "
            f"First collisions: {collisions[:20]}"
        )

    added = tokenizer.add_tokens(
        packed_tokens,
        special_tokens=True,
    )

    if added != len(packed_tokens):
        raise RuntimeError(
            f"Expected to add {len(packed_tokens)} tokens, "
            f"but tokenizer added {added}."
        )


def verify_token_ids(
    tokenizer,
    text_vocab_size: int,
    speech_token_size: int,
    control_token_size: int,
) -> None:
    expected = {
        "<|s_0|>": text_vocab_size,
        f"<|s_{speech_token_size - 1}|>":
            text_vocab_size + speech_token_size - 1,
    }

    control_begin = text_vocab_size + speech_token_size

    if control_token_size >= 1:
        expected["<|sos|>"] = control_begin

    if control_token_size >= 2:
        expected["<|eos|>"] = control_begin + 1

    if control_token_size >= 3:
        expected["<|task_id|>"] = control_begin + 2

    if control_token_size >= 4:
        expected["<|fill|>"] = control_begin + 3

    errors = {}

    for token, expected_id in expected.items():
        actual_id = tokenizer.convert_tokens_to_ids(token)

        if actual_id != expected_id:
            errors[token] = {
                "expected": expected_id,
                "actual": actual_id,
            }

    if errors:
        raise RuntimeError(
            f"Incorrect tokenizer layout: {errors}"
        )


def verify_output(
    output_dir: Path,
    expected_vocab_size: int,
) -> None:
    config_path = output_dir / "config.json"

    if not config_path.exists():
        raise RuntimeError("Missing config.json.")

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    if config.get("vocab_size") != expected_vocab_size:
        raise RuntimeError(
            f"config vocab_size={config.get('vocab_size')}, "
            f"expected {expected_vocab_size}"
        )

    if config.get("tie_word_embeddings", True):
        raise RuntimeError(
            "tie_word_embeddings must be false."
        )

    safetensor_files = sorted(
        output_dir.glob("*.safetensors")
    )

    if not safetensor_files:
        raise RuntimeError(
            "No safetensors weights were produced."
        )

    all_keys = set()
    shapes = {}

    inspected = (
        "model.embed_tokens.weight",
        "lm_head.weight",
        "lm_head.bias",
    )

    for tensor_file in safetensor_files:
        with safe_open(
            tensor_file,
            framework="pt",
            device="cpu",
        ) as handle:
            keys = set(handle.keys())
            all_keys.update(keys)

            for key in inspected:
                if key in keys:
                    shapes[key] = tuple(
                        handle.get_slice(key).get_shape()
                    )

    required = {
        "model.embed_tokens.weight",
        "lm_head.weight",
    }

    missing = required - all_keys

    if missing:
        raise RuntimeError(
            f"Missing converted tensors: {sorted(missing)}"
        )

    if "lm_head.bias" in all_keys:
        raise RuntimeError(
            "Unexpected lm_head.bias. The CosyVoice3 checkpoint "
            "decoder has no bias."
        )

    for key in required:
        if shapes[key][0] != expected_vocab_size:
            raise RuntimeError(
                f"Unexpected {key} shape: {shapes[key]}"
            )


def main() -> None:
    args = parse_args()

    source_dir = args.pretrained_cosyvoice3_path.resolve()
    output_dir = args.save_path.resolve()
    tokenizer_dir = source_dir / "CosyVoice-BlankEN"

    validate_source(source_dir)
    prepare_output(output_dir, args.force)

    try:
        state = load_checkpoint(
            source_dir / "llm.pt"
        )

        print_relevant_checkpoint_keys(state)

        speech_embedding_key, speech_embedding_weight = find_tensor(
            state,
            "speech_embedding.weight",
        )

        decoder_weight_key, decoder_weight = find_tensor(
            state,
            "llm_decoder.weight",
        )

        decoder_bias_key, decoder_bias = find_tensor(
            state,
            "llm_decoder.bias",
            required=False,
        )

        if speech_embedding_weight.ndim != 2:
            raise RuntimeError(
                f"{speech_embedding_key} must be two-dimensional."
            )

        if decoder_weight.ndim != 2:
            raise RuntimeError(
                f"{decoder_weight_key} must be two-dimensional."
            )

        local_vocab_size = speech_embedding_weight.shape[0]
        embedding_dim = speech_embedding_weight.shape[1]

        decoder_vocab_size = decoder_weight.shape[0]
        decoder_hidden_size = decoder_weight.shape[1]

        if local_vocab_size != decoder_vocab_size:
            raise RuntimeError(
                "speech_embedding and llm_decoder vocabulary sizes differ: "
                f"{local_vocab_size} vs {decoder_vocab_size}"
            )

        if embedding_dim != decoder_hidden_size:
            raise RuntimeError(
                "speech_embedding and llm_decoder hidden dimensions differ: "
                f"{embedding_dim} vs {decoder_hidden_size}"
            )

        if decoder_bias is not None:
            raise RuntimeError(
                "This checkpoint unexpectedly contains llm_decoder.bias. "
                "The detected CosyVoice3 structure should be bias-free."
            )

        speech_token_size = args.speech_token_size
        control_token_size = local_vocab_size - speech_token_size

        if control_token_size <= 0:
            raise RuntimeError(
                f"Invalid layout: local_vocab_size={local_vocab_size}, "
                f"speech_token_size={speech_token_size}"
            )

        print("=" * 80)
        print("Detected CosyVoice3 checkpoint layout")
        print("=" * 80)
        print(f"speech_embedding_key: {speech_embedding_key}")
        print(f"decoder_weight_key:   {decoder_weight_key}")
        print(f"local_vocab_size:     {local_vocab_size}")
        print(f"speech_token_size:    {speech_token_size}")
        print(f"control_token_size:   {control_token_size}")
        print(f"hidden_size:          {embedding_dim}")
        print(f"decoder_has_bias:     False")
        print("=" * 80)

        # Qwen2Encoder loads the Qwen architecture and initial pretrained
        # weights from CosyVoice-BlankEN.
        qwen_encoder = Qwen2Encoder(
            str(tokenizer_dir)
        )

        # Overlay the fine-tuned Qwen backbone tensors from llm.pt.
        load_qwen_weights_by_name_and_shape(
            qwen_encoder=qwen_encoder,
            checkpoint_state=state,
        )

        hf_model = get_hf_model(qwen_encoder)

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            trust_remote_code=False,
        )

        tokenizer.add_special_tokens(
            SPECIAL_TOKENS
        )

        text_vocab_size = len(tokenizer)

        packed_tokens = build_packed_tokens(
            speech_token_size=speech_token_size,
            control_token_size=control_token_size,
        )

        add_packed_tokens(
            tokenizer,
            packed_tokens,
        )

        verify_token_ids(
            tokenizer=tokenizer,
            text_vocab_size=text_vocab_size,
            speech_token_size=speech_token_size,
            control_token_size=control_token_size,
        )

        hf_model.resize_token_embeddings(
            len(tokenizer),
            pad_to_multiple_of=args.pad_to_multiple_of,
        )

        input_embedding_module = (
            hf_model.get_input_embeddings()
        )
        input_embedding_weight = (
            input_embedding_module.weight
        )

        padded_vocab_size = input_embedding_weight.shape[0]
        hf_hidden_size = input_embedding_weight.shape[1]

        if hf_hidden_size != embedding_dim:
            raise RuntimeError(
                f"Qwen hidden size {hf_hidden_size} does not match "
                f"CosyVoice speech embedding size {embedding_dim}."
            )

        packed_begin = text_vocab_size
        packed_end = packed_begin + local_vocab_size

        if packed_end > padded_vocab_size:
            raise RuntimeError(
                f"Packed range [{packed_begin}, {packed_end}) exceeds "
                f"padded vocab size {padded_vocab_size}."
            )

        # CosyVoice3 decoder is bias-free.
        new_lm_head = torch.nn.Linear(
            hf_hidden_size,
            padded_vocab_size,
            bias=False,
        )

        with torch.no_grad():
            # Text/control outputs are illegal for CV3 speech generation.
            new_lm_head.weight.zero_()

            # Copy CosyVoice3 speech/control embedding rows.
            input_embedding_weight[
                packed_begin:packed_end
            ].copy_(
                speech_embedding_weight.to(
                    dtype=input_embedding_weight.dtype
                )
            )

            # Copy CosyVoice3 speech/control decoder rows.
            new_lm_head.weight[
                packed_begin:packed_end
            ].copy_(
                decoder_weight.to(
                    dtype=new_lm_head.weight.dtype
                )
            )

        hf_model.set_output_embeddings(
            new_lm_head
        )

        control_begin = (
            text_vocab_size + speech_token_size
        )

        global_sos_id = (
            control_begin
            if control_token_size >= 1
            else None
        )

        global_eos_id = (
            control_begin + 1
            if control_token_size >= 2
            else None
        )

        global_task_id = (
            control_begin + 2
            if control_token_size >= 3
            else None
        )

        global_fill_id = (
            control_begin + 3
            if control_token_size >= 4
            else None
        )

        # The checkpoint reserves all 200 positions after the 6561 speech
        # tokens. Keep all of them as stop IDs, matching the detected CV3
        # output layout.
        stop_token_ids = list(
            range(
                control_begin,
                control_begin + control_token_size,
            )
        )

        hf_model.config.vocab_size = padded_vocab_size
        hf_model.config.tie_word_embeddings = False

        hf_model.config.cosyvoice_version = "cosyvoice3"
        hf_model.config.text_vocab_size = text_vocab_size
        hf_model.config.speech_token_size = speech_token_size
        hf_model.config.control_token_size = control_token_size
        hf_model.config.local_speech_vocab_size = local_vocab_size
        hf_model.config.speech_token_offset = text_vocab_size
        hf_model.config.decoder_has_bias = False
        hf_model.config.stop_token_ids = stop_token_ids

        if global_sos_id is not None:
            hf_model.config.sos_token_id = global_sos_id

        if global_eos_id is not None:
            hf_model.config.eos_token_id = global_eos_id

        if global_task_id is not None:
            hf_model.config.task_id_token_id = global_task_id

        if global_fill_id is not None:
            hf_model.config.fill_token_id = global_fill_id

        hf_model.generation_config.eos_token_id = global_eos_id
        hf_model.generation_config.pad_token_id = tokenizer.pad_token_id
        hf_model.generation_config.temperature = 1.0
        hf_model.generation_config.top_p = 1.0
        hf_model.generation_config.top_k = -1
        hf_model.generation_config.repetition_penalty = 1.0
        hf_model.generation_config.do_sample = True

        output_dtype = DTYPE_MAP[args.dtype]

        hf_model.to(dtype=output_dtype)

        hf_model.save_pretrained(
            output_dir,
            safe_serialization=True,
            max_shard_size=args.max_shard_size,
        )

        tokenizer.chat_template = CHAT_TEMPLATE

        tokenizer.save_pretrained(
            output_dir
        )

        verify_output(
            output_dir=output_dir,
            expected_vocab_size=padded_vocab_size,
        )

        # Store conversion metadata independently for easier debugging.
        conversion_info = {
            "source_model": str(source_dir),
            "text_vocab_size": text_vocab_size,
            "speech_token_size": speech_token_size,
            "control_token_size": control_token_size,
            "local_speech_vocab_size": local_vocab_size,
            "unpadded_vocab_size": len(tokenizer),
            "padded_vocab_size": padded_vocab_size,
            "speech_token_offset": text_vocab_size,
            "sos_token_id": global_sos_id,
            "eos_token_id": global_eos_id,
            "task_id_token_id": global_task_id,
            "fill_token_id": global_fill_id,
            "stop_token_ids": stop_token_ids,
            "decoder_has_bias": False,
            "dtype": args.dtype,
        }

        (
            output_dir / "cosyvoice_conversion.json"
        ).write_text(
            json.dumps(
                conversion_info,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    except Exception:
        if output_dir.exists():
            shutil.rmtree(output_dir)

        raise

    print()
    print("=" * 80)
    print("CosyVoice3 conversion completed successfully")
    print("=" * 80)
    print(f"Source model:           {source_dir}")
    print(f"Converted HF model:     {output_dir}")
    print(f"Separate token2wav:     {source_dir}")
    print(f"Text vocabulary:        {text_vocab_size}")
    print(f"Speech vocabulary:      {speech_token_size}")
    print(f"Control vocabulary:     {control_token_size}")
    print(f"Local CV3 vocabulary:   {local_vocab_size}")
    print(f"Unpadded HF vocabulary: {len(tokenizer)}")
    print(f"Padded HF vocabulary:   {padded_vocab_size}")
    print(f"Speech token offset:    {text_vocab_size}")
    print(f"SOS token ID:           {global_sos_id}")
    print(f"EOS token ID:           {global_eos_id}")
    print(f"Task token ID:          {global_task_id}")
    print(f"Fill token ID:          {global_fill_id}")
    print(f"Number of stop IDs:     {len(stop_token_ids)}")
    print(f"Decoder has bias:       False")
    print("=" * 80)


if __name__ == "__main__":
    main()
