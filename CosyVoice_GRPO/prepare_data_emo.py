"""
Preprocess the Text to Speech dataset to parquet format
"""

import argparse
import os
import re

import datasets

from verl.utils.hdfs_io import copy, makedirs

from typing import List
import random

def code_to_solution_str(code_list: List[int]) -> str:
    """Convert code list to solution string format."""
    return ''.join([f"<|s_{code}|>" for code in code_list])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True, help="Path to training JSON/JSONL file")
    parser.add_argument("--test_file", required=True, help="Path to test JSON/JSONL file")
    parser.add_argument("--local_dir", default=None, required=True)
    parser.add_argument("--hdfs_dir", default=None)
    # parser.add_argument("--use_speech_prefix", action="store_true", help="Use speech prefix")

    args = parser.parse_args()

    # Load datasets from local JSON files
    train_dataset = datasets.load_dataset("json", data_files=args.train_file)['train']
    test_dataset = datasets.load_dataset("json", data_files=args.test_file)['train']

    # add a row to each data item that represents a unique id
    def make_map_fn(split):
        def process_fn(example, idx):
            text = example.pop("text")
            # --- 最小改动：提取 duration ---
            # 优先获取 speech_duration，如果没有则尝试 duration，默认 5.0
            duration = example.get("speech_duration", example.get("duration", 2.0))
            
            # use cosyvoice2 official huggingface compatible checkpoint template
            emotion = example.get("emotion", "NEUTRAL")
            
            random_number = random.random() * 4 + 1
            speech_token_len = int(random_number * 25)
            # codes = example.pop("Codes")
            # prefix_speech_token = codes[:speech_token_len]
            answer = ""
            question = text
            # prefix_speech_str = code_to_solution_str(prefix_speech_token)

            # answer = prefix_speech_str if args.use_speech_prefix else ""

            data = {
                "data_source": f"{args.train_file}_{args.test_file}",
                "prompt": [
                    {
                        "role": "user",
                        "content": f"Speak the following sentence in a {emotion.lower()} tone. <|endofprompt|> {question} ",
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                    },
                ],
                "ability": "text-to-speech",

                "reward_model": {
                    "style": "model", 
                    "ground_truth": text
                    },

                "extra_info": {
                    "split": split,
                    "index": idx,
                    "text": text,
                    "emotion": emotion,
                    "speech_duration": duration, 
                },
            }

            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn("train"), with_indices=True)
    test_dataset = test_dataset.map(function=make_map_fn("test"), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    print(train_dataset)
    print(test_dataset)
    train_dataset.to_parquet(os.path.join(local_dir, "libritts_train.parquet"))
    test_dataset.to_parquet(os.path.join(local_dir, "libritts_test.parquet"))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
