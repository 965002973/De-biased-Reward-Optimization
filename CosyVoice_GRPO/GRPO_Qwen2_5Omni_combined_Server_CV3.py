"""
Combined Reward Server for run_test.sh: 
Integrates Emotion2vec and SenseVoice ASR for RL-TTS Training.
[UPGRADED] Optimized multi-reward scale to fix text gibberish, word dropping, and trailing audio issues.
"""
import argparse
import logging
from typing import List
import numpy as np
import torch
from scipy.signal import resample
import torchaudio

import sys
import random
import librosa
import re
from jiwer import wer

import soundfile as sf
import time
import os
import uuid
import json
from datetime import datetime, timezone

# 基础模块
from token2wav_cv3 import CosyVoice3_Token2Wav
from pytriton.decorators import batch
from pytriton.model_config import DynamicBatcher, ModelConfig, Tensor
from pytriton.triton import Triton, TritonConfig
from omnisense.models import OmniSenseVoiceSmall
from datasets import load_dataset
# [原版-已弃用] 改用 omnisense 的 OmniSenseVoiceSmall，funasr 会与 omnisense 的 SenseVoiceSmall 注册冲突
# from funasr import AutoModel

# 适配你的 run_test.sh 路径
sys.path.append("/path/to/your/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm/CosyVoice/third_party/Matcha-TTS")
sys.path.append("/path/to/your/emotion2vec_sft_grpo/downstream")

from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

logger = logging.getLogger("GRPO_Qwen2_5Omni_asr_combined_Server")

EMOTION_LABELS = ["neutral", "happy", "sad", "angry", "surprised"]

SYSTEM_PROMPT = f"""
You are an expert in audio emotion classification. Listen to the provided audio and classify it into EXACTLY ONE of the following 5 emotions: {', '.join(EMOTION_LABELS)}.

CRITICAL REQUIREMENTS:
1. You MUST reply with ONLY the exact emotion label name from the list.
2. DO NOT include any punctuation (such as periods), spaces, newlines, or explanatory text.
3. Your output must be strictly limited to a single word.
"""

def _to_str(x):
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8")
    return str(x)

def _safe_path_part(s: str, max_len: int = 80) -> str:
    s = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(s)).strip('_')
    if not s:
        s = "unknown"
    return s[:max_len]

def clean_text_en(text):
    # 1. 移除 SenseVoice 的特殊标签，如 <|en|>, <|Speech|> 等
    text = re.sub(r'<\|.*?\|>', '', text)
    # 2. 转小写并只保留字母空格
    text = text.lower()
    return re.sub(r'[^a-z\s]', '', text).strip()

# ==================== 重构后的新奖励子模块 ====================

def get_asr_reward(wer_value: float) -> float:
    """Paper reward: R_asr = 1 - WER (intentionally not clipped)."""
    return float(1.0 - wer_value)


def get_duration_reward(gen_dur: float, median_group_dur: float) -> float:
    """Paper Eq. (7): -abs((T_i - T_m) / T_m)."""
    if median_group_dur <= 0:
        raise ValueError(f"Invalid rollout-group median duration: {median_group_dur}")
    return float(-abs((gen_dur - median_group_dur) / median_group_dur))

# =============================================================

def get_prompt_by_emotion(dataset, emotion_map, target_emotion):
    target_emotion = target_emotion.upper()
    if target_emotion not in emotion_map:
        target_emotion = "NEUTRAL" if "NEUTRAL" in emotion_map else list(emotion_map.keys())[0]

    indices = emotion_map[target_emotion]
    random_idx = random.choice(indices)
    sample = dataset[random_idx]
    
    try:
        audio_array, _ = librosa.load(sample.get("wav_path"), sr=16000)
        prompt_speech_16k = torch.from_numpy(audio_array).float()
        return prompt_speech_16k
    except Exception:
        return get_prompt_by_emotion(dataset, emotion_map, target_emotion)

class _Combined_Reward_Service:
    def __init__(self, device_id: int, dump_wavs_dir: str = None,
                 rollout_group_size: int = 4, w_asr: float = 1.0,
                 w_duration: float = 1.0, w_emotion: float = 1.0):
        self.device_id = device_id
        self.target_device = f"cuda:{device_id}"
        self.dump_wavs_dir = dump_wavs_dir
        self.rollout_group_size = rollout_group_size
        self.w_asr = w_asr
        self.w_duration = w_duration
        self.w_emotion = w_emotion
        
        # 1. 初始化 ASR 识别模型 (SenseVoice)
        print(f"Loading SenseVoice Small on device {self.target_device}...")
        # [原版-已弃用] funasr AutoModel 与 omnisense 注册冲突，会报 inference() got unexpected keyword 'data_in'
        # self.asr_model = AutoModel(
        #     model="iic/SenseVoiceSmall",
        #     device=self.target_device,
        #     disable_update=True
        # )
        self.asr_model = OmniSenseVoiceSmall(
            "/path/to/your/RL_Models/SenseVoiceSmall",
            quantize=False, device_id=device_id
        )
        
        # 2. 仅在情感奖励实际启用时加载 Qwen2.5-Omni。
        # ASR/时长实验传入 w_emotion=0；此时继续加载并运行 Qwen 不仅没有
        # 任何奖励贡献，还会占用大量显存，尤其容易使 n=8 的声码器 batch OOM。
        self.qwen_processor = None
        self.qwen_model = None
        if self.w_emotion != 0.0:
            model_path = "/path/to/your/RL_Models/Qwen2.5-Omni-3B"
            print(f"Loading Qwen2.5-Omni from {model_path} on device {self.target_device}...")
            self.qwen_processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
            self.qwen_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype="auto",
                device_map={"": self.target_device},
            )
            self.qwen_model.eval()
        else:
            print("Emotion reward is disabled (w_emotion=0); skipping Qwen2.5-Omni load.")
        
        # 3. 加载 RAVDESS 提示音频参考数据集
        self.dataset = load_dataset("json", data_files={"test": "/path/to/your/RL_TTS_Codes/datasets_en_GRPO_training/ravdess_with_codes.jsonl"}, split="test")
        self.emotion_map = {}
        for i, sample in enumerate(self.dataset):
            emo = sample.get("emotion", "NEUTRAL").upper()
            if emo not in self.emotion_map: 
                self.emotion_map[emo] = []
            self.emotion_map[emo].append(i)

        # 4. 加载 CosyVoice3 声学编解码器
        with torch.cuda.device(self.device_id):
            path = "/path/to/your/RL_Models/CosyVoice3-0.5B"
            self.codec_decoder = CosyVoice3_Token2Wav(model_dir=path, enable_trt=False, device_id=self.device_id)

    @batch
    def __call__(self, TOKENS: np.ndarray, TOKEN_LENS: np.ndarray, 
                 TARGET_EMOTION: np.ndarray, GT_TEXT: np.ndarray, 
                 GT_DURATION: np.ndarray, DATA_SOURCE: np.ndarray, 
                 ROLLOUT_GROUP_ID: np.ndarray, TRAINER_STEP: np.ndarray):
        
        torch.cuda.set_device(self.device_id)
        batch_size = len(TOKENS)
        
        # 解析来自 Client 的一维/二维批量元数据
        tokens_list = [TOKENS[i, :TOKEN_LENS[i, 0]].tolist() for i in range(batch_size)]
        target_emotions = [
            _to_str(TARGET_EMOTION[i, 0] if TARGET_EMOTION.ndim == 2 else TARGET_EMOTION[i]).upper()
            for i in range(batch_size)
        ]
        gt_texts = [
            _to_str(GT_TEXT[i, 0] if GT_TEXT.ndim == 2 else GT_TEXT[i])
            for i in range(batch_size)
        ]
        gt_durations = [
            float(GT_DURATION[i, 0] if GT_DURATION.ndim == 2 else GT_DURATION[i])
            for i in range(batch_size)
        ]
        data_sources = [
            _to_str(DATA_SOURCE[i, 0] if DATA_SOURCE.ndim == 2 else DATA_SOURCE[i])
            for i in range(batch_size)
        ]
        rollout_group_ids = [
            _to_str(ROLLOUT_GROUP_ID[i, 0] if ROLLOUT_GROUP_ID.ndim == 2 else ROLLOUT_GROUP_ID[i])
            for i in range(batch_size)
        ]
        trainer_steps = [
            int(TRAINER_STEP[i, 0] if TRAINER_STEP.ndim == 2 else TRAINER_STEP[i])
            for i in range(batch_size)
        ]

        # 调用 CosyVoice2 声学网络生成 24kHz 音频
        prompt_speech_list = [get_prompt_by_emotion(self.dataset, self.emotion_map, emo) for emo in target_emotions]
        output_wavs_24k = self.codec_decoder(tokens_list, prompt_speech_list, [16000]*batch_size)
        
        wav_paths = []
        wavs_16k = []          # 新增：每条样本的 16k 数组，喂给 omnisense ASR 批量转写
        gen_durations = []
        
        # 音频存储与预处理
        for i, audio in enumerate(output_wavs_24k):
            audio_np = audio.squeeze().float().cpu().numpy()
            duration = len(audio_np) / 24000.0
            gen_durations.append(duration)

            if self.dump_wavs_dir is not None:
                safe_emo = target_emotions[i].lower()
                if trainer_steps[i] >= 0:
                    step = int(trainer_steps[i])
                    block_start = ((step - 1) // 100) * 100 + 1
                    block_end = block_start + 99
                    big_step_dir = f"steps_{block_start:04d}_{block_end:04d}"
                    step_dir = f"step_{step}"
                else:
                    big_step_dir = "steps_unknown"
                    step_dir = "step_unknown"

                source_dir = _safe_path_part(data_sources[i], max_len=120)
                group_dir = _safe_path_part(rollout_group_ids[i], max_len=80)
                leaf_dir = f"emo_{safe_emo}"

                batch_subdir = os.path.join(self.dump_wavs_dir, big_step_dir, step_dir, source_dir, group_dir, leaf_dir)
                os.makedirs(batch_subdir, exist_ok=True)

                ts = int(time.time() * 1000000)
                uid = uuid.uuid4().hex[:6]
                wav_path = os.path.join(batch_subdir, f"sample_{i}_{ts}_{uid}.wav")
                sf.write(wav_path, audio_np, 24000)
                wav_paths.append(wav_path)

                metadata = {
                    "target_emotion": target_emotions[i],
                    "gt_text": gt_texts[i],
                    "gt_duration": gt_durations[i],
                    "gen_duration": duration,
                    "data_source": data_sources[i],
                    "rollout_group_id": rollout_group_ids[i],
                    "trainer_step": trainer_steps[i],
                }
                with open(os.path.join(batch_subdir, "metadata.json"), "w", encoding="utf-8") as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=4)

            # 无论是否落盘，都算一份 16k 数组给 ASR（omnisense 吃内存数组）
            audio_24k = torch.from_numpy(audio_np).float().unsqueeze(0)
            audio_16k = torchaudio.functional.resample(audio_24k, orig_freq=24000, new_freq=16000)
            resampled = audio_16k.squeeze(0).cpu().numpy()
            wavs_16k.append(resampled)

            if self.dump_wavs_dir is None:
                # 不落盘时，写临时 16k 文件给 Qwen 读
                tmp = f"/tmp/combined_tmp_{self.device_id}_{i}.wav"
                sf.write(tmp, resampled, 16000)
                wav_paths.append(tmp)

        # 用 omnisense 一次性批量转写（输入为 16k 数组列表）
        asr_results = self.asr_model.transcribe_single_batch(wavs_16k, language="en", textnorm="woitn")

        # A Triton dynamic batch may contain more than one rollout group.  Never
        # infer groups from adjacency: use the uid supplied by verl instead.
        group_to_indices = {}
        for i, group_id in enumerate(rollout_group_ids):
            group_to_indices.setdefault(group_id, []).append(i)

        group_median_durations = {}
        for group_id, indices in group_to_indices.items():
            if group_id in ("", "unknown", "None"):
                raise RuntimeError("Missing verl rollout uid; refusing to mix duration groups")
            if len(indices) != self.rollout_group_size:
                raise RuntimeError(
                    f"Incomplete rollout group {group_id!r}: expected "
                    f"{self.rollout_group_size}, received {len(indices)}. "
                    "The grouped_tts reward manager must send one complete group per request."
                )
            group_median_durations[group_id] = float(
                np.median([gen_durations[i] for i in indices])
            )

        final_rewards = []
        
        # 逐条评估 ASR、时长和情感奖励
        for i in range(batch_size):
            current_wav_path = wav_paths[i]
            
            # 1. 测算 ASR & 升级版 ASR 奖励
            # [原版-已弃用] funasr generate（与 omnisense 注册冲突，报 data_in 错误）
            # res = self.asr_model.generate(
            #     input=current_wav_path,
            #     cache={},
            #     language="auto",
            #     use_itn=True,
            #     batch_size_s=60,
            #     merge_vad=True,
            #     merge_length_to_subtrack=2048,
            # )
            # pred_text = ""
            # if isinstance(res, list) and len(res) > 0 and 'text' in res[0]:
            #     pred_text = res[0]['text'].strip()
            #
            # [原版-已弃用] 拆成单字符列表传 jiwer，句子数不等时 wer() 会抛 ValueError
            # clean_pred = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', pred_text)
            # clean_gt = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', gt_texts[i])
            # if len(clean_gt) == 0:
            #     c_wer = 0.0 if len(clean_pred) == 0 else 1.0
            # else:
            #     c_wer = wer(list(clean_gt), list(clean_pred))

            pred_text = asr_results[i].text
            gt_norm = clean_text_en(gt_texts[i])
            hyp_norm = clean_text_en(pred_text)
            c_wer = float(wer(gt_norm, hyp_norm))

            r_asr_scaled = get_asr_reward(c_wer)

            # Paper duration reward: median is calculated only within this uid.
            median_group_dur = group_median_durations[rollout_group_ids[i]]
            r_duration_scaled = get_duration_reward(gen_durations[i], median_group_dur)

            target_emo_lower = target_emotions[i].lower()
            # 3. 情感权重为零时不要做无效的 Qwen 前向。
            if self.w_emotion == 0.0:
                pred_label = "disabled"
                r_emotion_final = 0.0
            else:
                conversations = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": wavs_16k[i]},
                            {"type": "text", "text": "Given the following audio input, classify the speaker’s emotion.\n\nEmotion categories (choose exactly ONE):\n  angry  \n  happy  \n  neutral  \n  sad  \n  surprised  \n\nRules:\nOutput only the emotion label (all lowercase, no punctuation)."}
                        ]
                    }
                ]
                inputs = self.qwen_processor.apply_chat_template(
                    conversations,
                    load_audio_from_video=False,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={
                        "fps": 1,
                        "padding": True,
                        "use_audio_in_video": False,
                    },
                ).to(self.target_device)
                with torch.no_grad():
                    input_len = inputs.input_ids.shape[1]
                    text_ids = self.qwen_model.generate(**inputs, max_new_tokens=10, do_sample=False)
                    generated_ids = [output[input_len:] for output in text_ids]
                    text_outputs = self.qwen_processor.batch_decode(
                        generated_ids, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    raw_text = text_outputs[0].strip().lower()
                    pred_label = raw_text.split()[0] if raw_text else "neutral"
                r_emotion_raw = 3.0 if (
                    pred_label == target_emo_lower or target_emo_lower in pred_label
                ) else -1.0
                # WER 熔断只属于启用的情感奖励。
                r_emotion_final = -2.0 if c_wer > 0.5 else r_emotion_raw

            # 4. 汇总线性组合 (通过调整单体乘积权重，强化可读性制约)
            total_reward = (self.w_asr * r_asr_scaled) + (self.w_duration * r_duration_scaled) + (self.w_emotion * r_emotion_final)
            final_rewards.append(float(total_reward))

            # 5. 指标落盘与终端打印
            if self.dump_wavs_dir is not None:
                step_val = int(trainer_steps[i])
                step_block = f"steps_{((step_val - 1) // 100) * 100 + 1:04d}_{(((step_val - 1) // 100) * 100 + 1) + 99:04d}" if step_val >= 0 else "steps_unknown"
                log_path = os.path.join(self.dump_wavs_dir, step_block, "reward_log.jsonl")
                row = {
                    "ts_utc": datetime.now(timezone.utc).isoformat(),
                    "trainer_step": step_val,
                    "sample_idx_in_batch": int(i),
                    "data_source": data_sources[i],
                    "rollout_group_id": rollout_group_ids[i],
                    "gt_text": gt_texts[i],
                    "pred_text": pred_text,
                    "wer": float(c_wer),
                    "gt_dur": float(gt_durations[i]),
                    "gen_dur": float(gen_durations[i]),
                    "median_group_dur": float(median_group_dur),
                    "target_emotion": target_emotions[i],
                    "pred_emotion": pred_label,
                    "r_asr_scaled": float(r_asr_scaled),
                    "r_duration_scaled": float(r_duration_scaled),
                    "r_emotion_final": float(r_emotion_final),
                    "reward_total": float(total_reward),
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if self.device_id == 0:
                print(f"[Combined-RM] Sample {i} | "
                      f"WER: {c_wer:.2f} (R_ASR: {r_asr_scaled:.2f}) | "
                      f"Dur(Gen/GroupMedian): {gen_durations[i]:.2f}/{median_group_dur:.2f} (R_Dur: {r_duration_scaled:.2f}) | "
                      f"Emo(Pred/GT): {pred_label}/{target_emo_lower} (R_Emo: {r_emotion_final:.1f}) -> "
                      f"Total Score: {total_reward:.4f}")
                
        return {"REWARDS": np.array(final_rewards, dtype=np.float32).reshape(-1, 1)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--number-of-devices", type=int, default=2)
    parser.add_argument("--rollout-group-size", type=int, default=4)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--w-asr", type=float, default=1.0)
    parser.add_argument("--w-duration", type=float, default=1.0)
    parser.add_argument("--w-emotion", type=float, default=1.0)
    parser.add_argument("--dump-wavs-dir", type=str, default="/path/to/your/RL_TTS_Codes/mair-hub-main/save_wav/GRPO_CV3_Qwen2_5Omni")
    args = parser.parse_args()

    os.makedirs(args.dump_wavs_dir, exist_ok=True)

    triton_config = TritonConfig(
        http_port=8001,   
        grpc_port=8002,    
        metrics_port=8003, 
    )
    device_ids = [i for i in range(args.number_of_devices)]

    with Triton(config=triton_config) as triton:
        triton.bind(
            model_name="Qwen2_5Omni", 
            infer_func=[_Combined_Reward_Service(
                d, dump_wavs_dir=args.dump_wavs_dir,
                rollout_group_size=args.rollout_group_size,
                w_asr=args.w_asr, w_duration=args.w_duration,
                w_emotion=args.w_emotion,
            ) for d in device_ids],
            inputs=[
                Tensor(name="TOKENS", dtype=np.int32, shape=(-1,)),
                Tensor(name="TOKEN_LENS", dtype=np.int32, shape=(-1,)),
                Tensor(name="TARGET_EMOTION", dtype=bytes, shape=(-1,)),
                Tensor(name="GT_TEXT", dtype=bytes, shape=(-1,)), 
                Tensor(name="GT_DURATION", dtype=np.float32, shape=(-1,)), 
                Tensor(name="DATA_SOURCE", dtype=bytes, shape=(-1,)),
                Tensor(name="ROLLOUT_GROUP_ID", dtype=bytes, shape=(-1,)),
                Tensor(name="TRAINER_STEP", dtype=np.int64, shape=(-1,)),
            ],
            outputs=[
                Tensor(name="REWARDS", dtype=np.float32, shape=(-1,)),
            ],
            config=ModelConfig(max_batch_size=args.max_batch_size, batcher=DynamicBatcher(max_queue_delay_microseconds=10000)),
            strict=True,
        )
        triton.serve()

if __name__ == "__main__":
    main()
