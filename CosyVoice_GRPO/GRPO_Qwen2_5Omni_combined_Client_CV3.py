# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Combined Reward Client for CosyVoice2-0.5B RL Training.
Sends Tokens, Emotion, and Ground Truth Text to the integrated Triton Server.
"""

from __future__ import annotations
import os, re, warnings, json, time, argparse
from typing import List
from collections import defaultdict
import numpy as np
import requests
import torch
import asyncio

# ================= 1. 配置唯一的后端接口 =================
# 这里的 URL 必须指向你 Server 端 triton.bind 注册的 model_name
# 结合我们上一版的 server 代码，这里保持 emotion2vec 名字不变以向下兼容
REWARD_SERVER_URL = "http://localhost:8001/v2/models/Qwen2_5Omni/infer"

def _parse_ids(token_str: str) -> List[int]:
    """剥离字符串，提取干净的 Token ID"""
    return [int(t) for t in re.findall(r"<\|s_(\d+)\|>", token_str)]


def _response_ids_to_cv3_speech_ids(response_ids, tokenizer) -> List[int]:
    """Convert global model IDs to local CV3 acoustic IDs, rejecting everything else."""
    speech_begin = int(tokenizer.convert_tokens_to_ids("<|s_0|>"))
    speech_last = int(tokenizer.convert_tokens_to_ids("<|s_6560|>"))
    if speech_begin < 0 or speech_last != speech_begin + 6560:
        raise RuntimeError(
            f"Invalid CV3 tokenizer speech layout: first={speech_begin}, last={speech_last}"
        )

    # CV3 control layout is SOS, EOS, task, fill, ... immediately after speech.
    eos_token_id = speech_last + 2
    raw_ids = response_ids.detach().cpu().tolist() if torch.is_tensor(response_ids) else list(response_ids)
    speech_ids: List[int] = []
    for position, raw_token_id in enumerate(raw_ids):
        token_id = int(raw_token_id)
        if speech_begin <= token_id <= speech_last:
            speech_ids.append(token_id - speech_begin)
            continue
        if token_id == eos_token_id and position == len(raw_ids) - 1:
            continue
        raise RuntimeError(
            "CV3 rollout emitted an illegal non-speech token: "
            f"id={token_id}, position={position}, speech=[{speech_begin}, {speech_last}], "
            f"eos={eos_token_id}"
        )

    if not speech_ids:
        raise RuntimeError("CV3 rollout produced no acoustic tokens")
    return speech_ids


# ================= 2. 核心打分函数 (单次 HTTP 请求) =================
def _remote_combined_reward(
    tokens: List[int],
    emotion: str,
    gt_text: str,
    gt_duration: float,
    data_source: str,
    rollout_group_id: str,
    trainer_step: int,
    timeout: float = 200.0,
) -> float:
    rewards = _remote_combined_reward_batch([{
        "tokens": tokens, "emotion": emotion, "gt_text": gt_text,
        "gt_duration": gt_duration, "data_source": data_source,
        "rollout_group_id": rollout_group_id, "trainer_step": trainer_step,
    }], timeout=timeout)
    return rewards[0]


def _remote_combined_reward_batch(samples: List[dict], timeout: float = 200.0) -> List[float]:
    """Send complete rollout group(s) in one indivisible Triton request."""
    if not samples:
        return []
    batch_size = len(samples)
    lengths = [len(x["tokens"]) for x in samples]
    max_len = max(max(lengths), 1)
    target_length = 256 if max_len < 256 else 512 if max_len < 512 else 1024
    if max_len > target_length:
        raise ValueError(f"Acoustic token length {max_len} exceeds supported limit {target_length}")

    tokens_arr = np.zeros((batch_size, target_length), dtype=np.int32)
    for i, sample in enumerate(samples):
        tokens_arr[i, :lengths[i]] = np.asarray(sample["tokens"], dtype=np.int32)
    lens_arr = np.asarray(lengths, dtype=np.int32).reshape(-1, 1)
    duration_arr = np.asarray([x["gt_duration"] for x in samples], dtype=np.float32).reshape(-1, 1)
    step_arr = np.asarray([x["trainer_step"] for x in samples], dtype=np.int64).reshape(-1, 1)

    payload = {
        "inputs": [
            {
                "name": "TOKENS",
                "shape": list(tokens_arr.shape),
                "datatype": "INT32",
                "data": tokens_arr.tolist(),
            },
            {
                "name": "TOKEN_LENS",
                "shape": list(lens_arr.shape),
                "datatype": "INT32",
                "data": lens_arr.tolist(),
            },
            {
                "name": "TARGET_EMOTION",
                "shape": [batch_size, 1],
                "datatype": "BYTES",
                "data": [str(x["emotion"]) for x in samples],
            },
            {
                "name": "GT_TEXT",
                "shape": [batch_size, 1],
                "datatype": "BYTES",
                "data": [str(x["gt_text"]) for x in samples],
            },
            {
                "name": "GT_DURATION",
                "shape": [batch_size, 1],
                "datatype": "FP32", # 注意：Triton HTTP API 中 float32 对应 FP32
                "data": duration_arr.tolist(),
            },
            {
                "name": "DATA_SOURCE",
                "shape": [batch_size, 1],
                "datatype": "BYTES",
                "data": [str(x["data_source"]) for x in samples],
            },
            {
                "name": "ROLLOUT_GROUP_ID",
                "shape": [batch_size, 1],
                "datatype": "BYTES",
                "data": [str(x["rollout_group_id"]) for x in samples],
            },
            {
                "name": "TRAINER_STEP",
                "shape": [batch_size, 1],
                "datatype": "INT64",
                "data": step_arr.tolist(),
            },
        ]
    }
    
    try:
        rsp = requests.post(
            REWARD_SERVER_URL,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
            verify=False,
        )
        if not rsp.ok:
            # Triton/PyTriton 的 500 响应正文通常包含后端真实异常；原来的
            # raise_for_status() 会丢掉这部分关键信息。
            raise RuntimeError(
                f"Reward server HTTP {rsp.status_code}: {rsp.text[:4000]}"
            )
        result = rsp.json()
        values = [float(x) for x in result["outputs"][0]["data"]]
        if len(values) != batch_size:
            raise RuntimeError(f"Reward server returned {len(values)} scores for {batch_size} samples")
        return values
        
    except Exception as e:
        warnings.warn(f"Remote combined reward server error: {e}")
        raise RuntimeError(f"Remote combined reward server error: {e}") from e
    
# ================= 3. VeRL 框架调用的核心中枢 =================
def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str, 
    extra_info: dict | None = None,
    *,
    debug_dump: bool = False,
) -> dict:
    
    # # 1. 提取目标文本、情绪和时长
    target_text = ground_truth
    emotion = "UNKNOWN"
    # 默认参考时长，如果 jsonl 里没有，给个保守估计（比如 5秒）或从数据里拿
    # 建议你在构建训练 dataset 时，确保 speech_duration 传进了 extra_info
    gt_duration = 5.0 

    if extra_info:
        if "text" in extra_info: 
            target_text = extra_info["text"]
        emotion = extra_info.get("emotion", extra_info.get("target_emotion", emotion))
        # 从 extra_info 获取我们在数据里准备好的时长
        gt_duration = float(extra_info.get("speech_duration", extra_info.get("duration", 5.0)))
    
    # 2.1 提取额外上下文（用于服务端按 step/data_source/group 落盘）
    rollout_group_id = "unknown"
    trainer_step = -1
    if extra_info:
        split = str(extra_info.get("split", "unknown")) if extra_info else "unknown"
        idx = str(extra_info.get("index", extra_info.get("id", "unknown"))) if extra_info else "unknown"
        rollout_group_id = f"{split}_{idx}"
        try:
            trainer_step = int(extra_info.get("global_steps", extra_info.get("step", -1)))
        except Exception:
            trainer_step = -1

    # 2. 解析生成的 Token
    if extra_info and "prefix_speech_str" in extra_info:
        ids = _parse_ids(extra_info["prefix_speech_str"] + solution_str)
    else:
        ids = _parse_ids(solution_str)

    # 3. 向服务器请求分数，传入 gt_duration + 分组信息
    final_reward = _remote_combined_reward(
        ids,
        emotion,
        target_text,
        gt_duration,
        data_source=str(data_source),
        rollout_group_id=rollout_group_id,
        trainer_step=trainer_step,
    )

    if debug_dump:
        # 增加时长 debug 信息
        print(f"\033[92m[{data_source}] Text: {target_text[:10]}... | Emo: {emotion} | GTDur: {gt_duration:.2f}s | Final: {final_reward:.4f}\033[0m")
    
    return {"score": final_reward}


# ================= 4. Group-safe verl reward manager =================
# New verl RewardLoop API (the version that creates RewardLoopWorker actors).
try:
    from verl.experimental.reward_loop.reward_manager import register as reward_loop_register
    from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

    @reward_loop_register("grouped_tts")
    class GroupedTTSRewardLoopManager(RewardManagerBase):
        """Collect concurrent run_single calls by verl uid before scoring."""

        def __init__(self, config, tokenizer, compute_score,
                     reward_router_address=None, reward_model_tokenizer=None):
            super().__init__(config, tokenizer, compute_score)
            self.expected_group_size = int(os.environ.get("ROLLOUT_GROUP_SIZE", "4"))
            self.group_wait_timeout = float(os.environ.get("ROLLOUT_GROUP_WAIT_TIMEOUT", "300"))
            configured_n = int(config.actor_rollout_ref.rollout.n)
            if configured_n != self.expected_group_size:
                raise ValueError(
                    f"actor_rollout_ref.rollout.n={configured_n} but "
                    f"ROLLOUT_GROUP_SIZE={self.expected_group_size}"
                )
            # Group state is process-local. More than one RewardLoopWorker could
            # split one uid across processes, so require one worker. Its event
            # loop still scores all uid groups concurrently.
            reward_workers = int(config.reward.num_workers)
            if reward_workers != 1:
                raise ValueError(
                    f"grouped_tts requires reward.num_workers=1, got {reward_workers}. "
                    "One worker is required for group integrity; requests for "
                    "different uid groups still run concurrently on the two Triton GPUs."
                )
            self._pending = defaultdict(list)
            self._group_tasks = set()

        async def _score_complete_group(self, uid: str, entries: list[tuple]):
            try:
                records = [record for _, record in entries]
                scores = await self.loop.run_in_executor(
                    None, lambda: _remote_combined_reward_batch(records)
                )
                for (future, _), score in zip(entries, scores):
                    if not future.done():
                        future.set_result(float(score))
            except Exception as exc:
                for future, _ in entries:
                    if not future.done():
                        future.set_exception(exc)

        async def run_single(self, data) -> dict:
            data = data[-1:]
            item = data[0]
            response_ids = item.batch["responses"]
            response_length = response_ids.shape[-1]
            valid_response_length = int(item.batch["attention_mask"][-response_length:].sum())
            valid_response_ids = response_ids[:valid_response_length]

            uid_value = item.non_tensor_batch.get("uid", None)
            if uid_value is None or str(uid_value) in ("", "unknown", "None"):
                raise RuntimeError("verl uid is missing; refusing unsafe duration grouping")
            uid = str(uid_value)

            extra_info = dict(item.non_tensor_batch.get("extra_info", {}) or {})
            response_tokens = _response_ids_to_cv3_speech_ids(valid_response_ids, self.tokenizer)
            ground_truth = item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = item.non_tensor_batch["data_source"]
            target_text = extra_info.get("text", ground_truth)
            emotion = extra_info.get("emotion", extra_info.get("target_emotion", "UNKNOWN"))
            gt_duration = float(extra_info.get("speech_duration", extra_info.get("duration", 0.0)))
            trainer_step = int(extra_info.get("global_steps", extra_info.get("step", -1)))
            prefix = extra_info.get("prefix_speech_str", "")

            record = {
                "tokens": _parse_ids(prefix) + response_tokens,
                "emotion": emotion,
                "gt_text": target_text,
                "gt_duration": gt_duration,
                "data_source": str(data_source),
                "rollout_group_id": uid,
                "trainer_step": trainer_step,
            }
            future = self.loop.create_future()
            entries = self._pending[uid]
            entries.append((future, record))
            if len(entries) > self.expected_group_size:
                raise RuntimeError(
                    f"Rollout uid {uid!r} received more than "
                    f"{self.expected_group_size} samples"
                )
            if len(entries) == self.expected_group_size:
                complete_entries = self._pending.pop(uid)
                task = self.loop.create_task(self._score_complete_group(uid, complete_entries))
                self._group_tasks.add(task)
                task.add_done_callback(self._group_tasks.discard)

            try:
                score = await asyncio.wait_for(
                    asyncio.shield(future), timeout=self.group_wait_timeout
                )
            except asyncio.TimeoutError as exc:
                current_count = len(self._pending.get(uid, []))
                raise RuntimeError(
                    f"Timed out waiting for rollout uid {uid!r}: received "
                    f"{current_count}/{self.expected_group_size} samples. Check "
                    "reward.num_workers and train/validation rollout n."
                ) from exc
            return {
                "reward_score": score,
                "reward_extra_info": {
                    "score": score,
                    "acc": score,
                    "rollout_group_id": uid,
                },
            }

except ImportError:
    GroupedTTSRewardLoopManager = None


# Legacy verl API fallback. It is kept so the same client remains usable with
# older non-RewardLoop releases.
# `naive` calls compute_score serially, one sample at a time.  That API cannot
# calculate a rollout-group median.  Loading this file registers a manager that
# groups the full DataProto by verl's own uid and sends each complete group in a
# single HTTP request.
try:
    from verl.workers.reward_manager import register
    from verl.workers.reward_manager.naive import NaiveRewardManager

    @register("grouped_tts")
    class GroupedTTSRewardManager(NaiveRewardManager):
        def __init__(self, tokenizer, num_examine, compute_score=None,
                     reward_fn_key="data_source", **kwargs):
            super().__init__(tokenizer, num_examine, compute_score, reward_fn_key)
            self.expected_group_size = int(os.environ.get("ROLLOUT_GROUP_SIZE", "4"))

        def __call__(self, data, return_dict: bool = False):
            reward_from_rm_scores = self._extract_reward_from_rm_scores(data, return_dict)
            if reward_from_rm_scores is not None:
                return reward_from_rm_scores

            reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
            reward_extra_info = defaultdict(list)
            records = []
            groups = defaultdict(list)

            for i in range(len(data)):
                item = data[i]
                prompt_ids = item.batch["prompts"]
                prompt_length = prompt_ids.shape[-1]
                valid_prompt_length = int(item.batch["attention_mask"][:prompt_length].sum())
                valid_prompt_ids = prompt_ids[-valid_prompt_length:]
                response_ids = item.batch["responses"]
                valid_response_length = int(item.batch["attention_mask"][prompt_length:].sum())
                valid_response_ids = response_ids[:valid_response_length]

                extra_info = dict(item.non_tensor_batch.get("extra_info", {}) or {})
                uid = item.non_tensor_batch.get("uid", None)
                if uid is None or str(uid) in ("", "unknown", "None"):
                    raise RuntimeError(
                        "verl uid is missing. grouped_tts refuses to infer groups from "
                        "sample adjacency because that is unsafe under distributed rollout."
                    )
                uid = str(uid)
                solution_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=False)
                response_tokens = _response_ids_to_cv3_speech_ids(valid_response_ids, self.tokenizer)
                ground_truth = item.non_tensor_batch["reward_model"]["ground_truth"]
                data_source = item.non_tensor_batch[self.reward_fn_key]

                target_text = extra_info.get("text", ground_truth)
                emotion = extra_info.get("emotion", extra_info.get("target_emotion", "UNKNOWN"))
                gt_duration = float(extra_info.get("speech_duration", extra_info.get("duration", 0.0)))
                trainer_step = int(extra_info.get("global_steps", extra_info.get("step", -1)))
                prefix = extra_info.get("prefix_speech_str", "")
                token_ids = _parse_ids(prefix) + response_tokens

                record = {
                    "index": i,
                    "valid_response_length": valid_response_length,
                    "tokens": token_ids,
                    "emotion": emotion,
                    "gt_text": target_text,
                    "gt_duration": gt_duration,  # logging/backward compatibility only
                    "data_source": str(data_source),
                    "rollout_group_id": uid,
                    "trainer_step": trainer_step,
                    "prompt_str": self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True),
                    "solution_str": solution_str,
                }
                records.append(record)
                groups[uid].append(record)

            bad_groups = {uid: len(items) for uid, items in groups.items()
                          if len(items) != self.expected_group_size}
            if bad_groups:
                preview = dict(list(bad_groups.items())[:10])
                raise RuntimeError(
                    f"Invalid rollout grouping: expected {self.expected_group_size} samples "
                    f"per verl uid, but found {preview}. Ensure actor_rollout_ref.rollout.n "
                    "equals ROLLOUT_GROUP_SIZE."
                )

            scores_by_index = {}
            for uid, group_records in groups.items():
                scores = _remote_combined_reward_batch(group_records)
                for record, score in zip(group_records, scores):
                    scores_by_index[record["index"]] = score

            for record in records:
                score = float(scores_by_index[record["index"]])
                reward_tensor[record["index"], record["valid_response_length"] - 1] = score
                reward_extra_info["score"].append(score)
                reward_extra_info["rollout_group_id"].append(record["rollout_group_id"])

            if return_dict:
                return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
            return reward_tensor

except ImportError:
    # Allows importing the client for its standalone CLI on machines without verl.
    GroupedTTSRewardManager = None

# ================= 5. 本地离线测试代码 (CLI quick test) =================
if __name__ == "__main__":
    def get_args():
        """Parse command line arguments."""
        parser = argparse.ArgumentParser(
            description="Test Combined Reward scoring with data from JSONL file",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        parser.add_argument(
            "--input", "-i",
            type=str,
            # default="/path/to/RL_TTS_Codes/datasets_demo/aishell_cuts_test.00000000.jsonl",
            help="Path to input JSONL file"
        )
        parser.add_argument(
            "--max-samples", "-n",
            type=int,
            default=None,
            help="Maximum number of samples to process (default: all)"
        )
        parser.add_argument(
            "--no-interactive",
            action="store_true",
            help="Run in non-interactive mode"
        )
        parser.add_argument(
            "--debug",
            action="store_true",
            help="Enable debug mode"
        )
        return parser.parse_args()
    
    def load_jsonl(file_path: str):
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line.strip()))
        return data
    
    def code_to_solution_str(code_list: List[int]) -> str:
        return ''.join([f"<|s_{code}|>" for code in code_list])
    
    args = get_args()
    
    try:
        print(f"Loading data from: {args.input}")
        data_list = load_jsonl(args.input)
        print(f"Loaded {len(data_list)} samples")
        
        if args.max_samples is not None:
            data_list = data_list[:args.max_samples]
            print(f"Processing first {len(data_list)} samples")
        
        begin_time = time.time()
        for i, sample in enumerate(data_list):
            print(f"\n--- Sample {i+1}/{len(data_list)} ---")
            
            # 提取文本、情绪和 Token 数据
            target_text = sample.get('text', '')
            print(f"Text: {target_text}")
            
            # code_list = sample.get('Codes', [])  
            target_emotion = sample.get('emotion') 
            data_source = sample.get('index', f'sample_{i}')  
            target_duration = sample.get('speech_duration') 

            # solution_str = code_to_solution_str(code_list)
            # print(f"Solution tokens: {len(code_list)} tokens")
            
            # 构造传给 compute_score 的额外信息
            extra_info_payload = {"text": target_text, "emotion": target_emotion, "speech_duration": target_duration}

            # 调用核心打分函数
            try:
                score_dict = compute_score(
                    data_source=data_source,
                    # solution_str=solution_str,
                    ground_truth=target_text,
                    extra_info=extra_info_payload,
                    debug_dump=args.debug
                )
                print(f"Final Score returned to RL: {score_dict['score']:.4f}")
            except Exception as e:
                print(f"Error computing score: {e}")
            
            if not args.no_interactive and i < len(data_list) - 1:
                try:
                    response = input("\nPress Enter to continue or 'q' to quit: ").strip().lower()
                    if response == 'q':
                        break
                except KeyboardInterrupt:
                    print("\nStopped by user")
                    break
        
        print(f"\nProcessed {min(i+1, len(data_list))} samples")
        end_time = time.time()
        print(f"Time taken: {end_time - begin_time:.2f} seconds")
        
    except FileNotFoundError:
        print(f"Error: File not found - {args.input}")
    except Exception as e:
        print(f"Error: {e}")
