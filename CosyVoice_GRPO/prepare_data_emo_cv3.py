"""Build VeRL parquet data using CosyVoice3's official instruct input layout."""

from __future__ import annotations

import argparse
import os

import datasets

from verl.utils.hdfs_io import copy, makedirs

CV3_ASSISTANT_PREFIX = "You are a helpful assistant."
CV3_END_OF_PROMPT = "<|endofprompt|>"


def build_cv3_prompt(text: str, emotion: str) -> str:
    """Return: instruction + <|endofprompt|> + target text, with no separator."""
    target_text = str(text).strip()
    emotion_name = str(emotion).strip().lower() or "neutral"
    if not target_text:
        raise ValueError("CosyVoice3 target text is empty")
    if CV3_END_OF_PROMPT in target_text:
        raise ValueError("Target text must not contain <|endofprompt|>")
    article = "an" if emotion_name[0] in "aeiou" else "a"
    instruction = (
        f"{CV3_ASSISTANT_PREFIX} "
        f"Speak the following sentence in {article} {emotion_name} tone."
    )
    return f"{instruction}{CV3_END_OF_PROMPT}{target_text}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True, help="Path to training JSON/JSONL file")
    parser.add_argument("--test_file", required=True, help="Path to test JSON/JSONL file")
    parser.add_argument("--local_dir", required=True)
    parser.add_argument("--hdfs_dir", default=None)
    args = parser.parse_args()

    train_dataset = datasets.load_dataset("json", data_files=args.train_file)["train"]
    test_dataset = datasets.load_dataset("json", data_files=args.test_file)["train"]

    def make_map_fn(split: str):
        def process_fn(example: dict, idx: int) -> dict:
            text = str(example["text"]).strip()
            emotion = str(example.get("emotion", "NEUTRAL"))
            duration = float(example.get("speech_duration", example.get("duration", 2.0)))
            return {
                "data_source": f"{args.train_file}_{args.test_file}",
                "prompt": [
                    {
                        "role": "user",
                        "content": build_cv3_prompt(text, emotion),
                    }
                ],
                "ability": "text-to-speech",
                "reward_model": {
                    "style": "model",
                    "ground_truth": text,
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "text": text,
                    "emotion": emotion,
                    "speech_duration": duration,
                },
            }

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    os.makedirs(args.local_dir, exist_ok=True)
    train_dataset.to_parquet(os.path.join(args.local_dir, "libritts_train.parquet"))
    test_dataset.to_parquet(os.path.join(args.local_dir, "libritts_test.parquet"))

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=args.local_dir, dst=args.hdfs_dir)


if __name__ == "__main__":
    main()
