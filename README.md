<h1 align="center"> Dr.EMO: De-biased Reward Optimization for Emotionally Expressive Text-to-Speech</h1>
<h4 align="center"> Haishu Zhao, Yuan Ge, Bingsen Zhou, Bingyu Liu, AoKai Hao, Junxiang Zhang, Kaiyang Ye, Chenglong Wang</h4>
<h4 align="center">Jingbo Zhu, Zhengtao Yu, Tong Xiao</h4>

<p align="center">
  📄 <a href="https://arxiv.org/pdf/2612.01849v1">Paper</a> |  
  🤗 <a href="https://huggingface.co/datasets/zhs965002973/De-biased-Reward-Optimization">Dataset </a>
</p>

<h3 align="center"> A framework for enhancing the emotional expression capability of TTS models </h3>

# 1. De-biased Reward Model SFT #
## 1.1 Emotion2vec Full-parameter Fine-tuning 
### Setup
```bash
cd path/to/emotion2vec_sft
pip install -r requirements.txt
modelscope download --model iic/emotion2vec_base --local_dir models/emotion2vec_base
```
### Training
Each JSON item has the following form:
```json
{"wav_path": "path/to/audio.wav", "emotion": "happy"}
```
Training setup:
```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 bash train.sh \
  models/emotion2vec_base data/train.json data/val.json
```

## 1.2 Qwen2.5-Omni Fine-tuning
### Setup
```bash
cd path/to/LLaMA-Factory
pip install -e .
```

### Data Format
Each training sample is formatted as:
```json
{
  "instruction": "Given the following audio input, classify the speaker’s emotion.\n\naudio_input:\n<audio>\n",
  "input": "",
  "output": "angry",
  "audios": [
    "/path/to/audio.wav"
  ]
}
```
The training data are stored in:
```text
path/to/LLaMA-Factory/data/Reward_model_SFT.json
```

### Dataset Registration
Register the dataset in `path/to/LLaMA-Factory/data/dataset_info.json`:

```json
"Reward_model_SFT": {
  "file_name": "Reward_model_SFT.json",
  "columns": {
    "prompt": "instruction",
    "query": "input",
    "response": "output",
    "audios": "audios"
  }
}
```

### Training
Launch training with:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
llamafactory-cli train path/to/LLaMA-Factory/examples/emodr/Reward_model_SFT.yaml \
2>&1 | tee path/to/your_log.log
```

# 2. Multi-objective GRPO with De-biased Rewards #

## 2.1 Experimental Setup
> [!IMPORTANT]
> The bundled `verl/` is **required**. It is based on veRL commit
> `87c68d2124ead7e1e3611e6ad0a8d0393dfd5274` with local modifications.
> **Do not replace it with a newly cloned upstream veRL repository.**

> The provided installer creates the following environment from scratch:
> - Python 3.12.13
> - PyTorch 2.11.0+cu130
> - vLLM 0.25.1
> - transformers 5.10.4
> - veRL 0.9.0.dev0 (local modified source)

Create a comparable environment for training and inference with:
```
cd /path/to/CosyVoice_GRPO
bash run_environments.sh
conda activate your_env_name
```
See `reference_requirements.txt` for the pinned package versions. The installer also installs the bundled modified `./verl` and obtains the external
*PytritonSenseVoice* and *FlashCosyVoice* packages used by the reward servers. 

This recipe pins `numpy==1.26.4` for compatibility with the CosyVoice audio stack. The bundled veRL is installed with `--no-deps` so its broader dependency metadata does not replace the pinned package set.
## 2.2 Data Preparation
Input JSON/JSONL records require `text`. The optional fields are `emotion` and `speech_duration` (or `duration`):

```json
{"text": "Example sentence.", "emotion": "happy", "speech_duration": 2.4}
```
Prepare CV2 data:

```bash
python prepare_data_emo.py \
  --train_file /path/to/train.jsonl \
  --test_file /path/to/test.jsonl \
  --local_dir /path/to/cv2_parquet
```

Prepare CV3 data using its instruct prompt layout:

```bash
python prepare_data_emo_cv3.py \
  --train_file /path/to/train.jsonl \
  --test_file /path/to/test.jsonl \
  --local_dir /path/to/cv3_parquet
```

`libritts_train.parquet` and `libritts_test.parquet` are available at the anonymous link, which can be directly used for training.

## 2.3 Training 
Four original launchers are retained:

| Version | Emotion2vec reward | Qwen2.5-Omni reward |
| --- | --- | --- |
| CosyVoice2 | `GRPO_Emotion2Vec_combined_bash_CV2.sh` | `GRPO_Qwen2_5Omni_combined_bash_CV2.sh` |
| CosyVoice3 | `GRPO_Emotion2Vec_combined_bash_CV3.sh` | `GRPO_Qwen2_5Omni_combined_bash_CV3.sh` |

Each launcher accepts `stage` and `stop_stage`:

- **Stage `0` — Data Preparation:** Convert JSON/JSONL data to veRL Parquet.
- **Stage `1` — Reward Server:** Start the reward server and keep it running.
- **Stage `2` — GRPO Training:** Run training in another terminal.
- **Stage `3` — Model Merging:** Merge the FSDP actor checkpoint into Hugging Face format.

Example using the CV3 Emotion2vec reward:

```bash
# Terminal 1: reward server
bash GRPO_Emotion2Vec_combined_bash_CV3.sh 1 1

# Terminal 2: training
bash GRPO_Emotion2Vec_combined_bash_CV3.sh 2 2

# Merge the model
bash GRPO_Emotion2Vec_combined_bash_CV3.sh 3 3
```

Before running, update the absolute dataset, model, checkpoint, GPU, and output
paths inside the selected launcher. The server `--rollout-group-size`,
`ROLLOUT_GROUP_SIZE`, and `actor_rollout_ref.rollout.n` must remain identical.

> **Note:** Main source files
> - `prepare_data_emo.py`, `prepare_data_emo_cv3.py`: CV2/CV3 data conversion.
> - `GRPO_*_Server_CV2.py`, `GRPO_*_Server_CV3.py`: reward servers.
> - `GRPO_*_Client_CV2.py`, `GRPO_*_Client_CV3.py`: grouped reward clients.
> - `GRPO_CosyVoice3_AgentLoop.py`: CV3 rollout handling.
> - `GRPO_CosyVoice3_VLLMLogitsProcessor.py`: CV3 speech-token constraints.
> - `convert_cosyvoice{2,3}_to_grpo_safetensors.py`: model conversion.
> - `CosyVoice/`: required CosyVoice runtime code.
> - `verl/`: required locally modified veRL runtime code.

## 2.4 Inference
### Dataset Format

`--texts` points to a JSON array. Each item can be a string or an object with a `text` field:
```json
[
  {"text": "This is the first sentence."},
  {"text": "This is the second sentence."}
]
```
`--ravdess` points to an extracted RAVDESS directory containing `Actor_*` subdirectories. The scripts select **prompt audio** for five emotions: `angry`, `happy`, `neutral`, `sad`, and `surprised`.

### CosyVoice2_Inference

```bash
CUDA_VISIBLE_DEVICES=0 python /path/to/CosyVoice_infer/cv2_infer.py \
  --device 0 \
  --model /path/to/cv2/global_step_468/merged_hf_model \
  --token2wav /path/to/CosyVoice2-0.5B \
  --texts /path/to/texts.json \
  --ravdess /path/to/ravdess \
  --out outputs/cv2
```
### CosyVoice3_Inference

```bash
CUDA_VISIBLE_DEVICES=0 python /path/to/CosyVoice_infer/cv3_infer.py \
  --device 0 \
  --model /path/to/cv3/global_step_468/merged_hf_model \
  --token2wav /path/to/CosyVoice3-0.5B \
  --texts /path/to/texts.json \
  --ravdess /path/to/ravdess \
  --out outputs/cv3
```
