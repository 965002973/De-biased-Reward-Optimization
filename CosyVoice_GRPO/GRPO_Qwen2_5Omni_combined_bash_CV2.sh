#!/usr/bin/env bash

set -eou pipefail

stage=$1
stop_stage=$2

log() {
  # This function is from espnet
  local fname=${BASH_SOURCE[1]##*/}
  echo -e "$(date '+%Y-%m-%d %H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

export PYTHONPATH=/path/to/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm/CosyVoice

data_dir=/path/to/RL_TTS_Codes/datasets_en_GRPO_training
if [ $stage -le 0 ] && [ $stop_stage -ge 0 ]; then
  log "stage 0: prepare data into verl format"
  python /path/to/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm/prepare_data_emo.py \
    --train_file /path/to/RL_TTS_Codes/datasets_en_GRPO_training/libritts_train_15K.jsonl \
    --test_file /path/to/RL_TTS_Codes/datasets_en_GRPO_training/libritts_test_3K.jsonl \
    --local_dir $data_dir
fi

n_gpus=2
if [ $stage -le 1 ] && [ $stop_stage -ge 1 ]; then
  log "stage 1: start CosyVoice2 server for reward function"

  export CUDA_VISIBLE_DEVICES="0,1"
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
  
  python3 /path/to/your/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm/GRPO_Qwen2_5Omni_combined_Server_CV2.py \
    --number-of-devices 2 \
    --rollout-group-size 8 \
    --max-batch-size 32 \
    --w-asr 1.0 \
    --w-duration 1.0 \
    --w-emotion 1.0
fi 

sft_model_path=/path/to/your/RL_Models/CosyVoice2-0.5B-safetensors
exp_name=CosyVoice2_Qwen2.5SER_Reward_tmp1.0
# 改这个部分 CosyVoice2_Emotion2vec_Reward CosyVoice2_Qwen2.5omni_Reward CosyVoice2_Qwen2.5SER_Reward 

if [ $stage -le 2 ] && [ $stop_stage -ge 2 ]; then
  log "stage 2: grpo train"
  export CUDA_VISIBLE_DEVICES="0,1"
  export MKL_SERVICE_FORCE_INTEL=TRUE
  metrics_root="${TRAINING_METRICS_ROOT:-/path/to/your/RL_TTS_Codes/training_metrics}"
  run_id="${TRAINING_RUN_ID:-${exp_name}_$(date -u '+%Y%m%dT%H%M%SZ')}"
  metrics_dir="${metrics_root}/${run_id}"
  mkdir -p "$metrics_dir"
  export VERL_XLSX_LOG_PATH="${metrics_dir}/step_metrics_CosyVoice2_Qwen2.5SER_Reward_tmp1.0.xlsx"
  # 这个最好也改一下 确定一下训练的rm是什么 做个标记 比如 step_metrics_CosyVoice2_Emotion2vec_Reward 之后保存xlsx做分析 
  log "per-step XLSX metrics will be saved to ${VERL_XLSX_LOG_PATH}"
  n_gpus_per_node=2
  micro_batch_size=16
  train_batch_size=32
  # Must be identical to actor_rollout_ref.rollout.n and server --rollout-group-size.
  export ROLLOUT_GROUP_SIZE=8
  export ROLLOUT_GROUP_WAIT_TIMEOUT=1800
  
  python3 -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo \
      data.train_files=/path/to/your/RL_TTS_Codes/datasets_en_GRPO_training/libritts_train.parquet \
      data.val_files=/path/to/your/RL_TTS_Codes/datasets_en_GRPO_training/libritts_test.parquet \
      data.train_batch_size=$train_batch_size \
      data.max_prompt_length=1024 \
      data.max_response_length=512 \
      data.truncation='error' \
      actor_rollout_ref.model.use_remove_padding=False \
      actor_rollout_ref.model.use_fused_kernels=False \
      actor_rollout_ref.model.path=$sft_model_path \
      actor_rollout_ref.actor.optim.lr=1e-6 \
      actor_rollout_ref.actor.ppo_mini_batch_size=32 \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$micro_batch_size \
      actor_rollout_ref.actor.use_kl_loss=True \
      actor_rollout_ref.actor.kl_loss_coef=0.001 \
      actor_rollout_ref.actor.kl_loss_type=low_var_kl \
      actor_rollout_ref.model.enable_gradient_checkpointing=True \
      actor_rollout_ref.actor.fsdp_config.param_offload=False \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$micro_batch_size \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$micro_batch_size \
      actor_rollout_ref.ref.fsdp_config.param_offload=False \
      actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
      actor_rollout_ref.rollout.max_num_seqs=64 \
      actor_rollout_ref.rollout.do_sample=true \
      actor_rollout_ref.rollout.temperature=1.0 \
      actor_rollout_ref.rollout.top_p=0.95 \
      actor_rollout_ref.rollout.top_k=25 \
      actor_rollout_ref.rollout.n=8 \
      actor_rollout_ref.rollout.val_kwargs.do_sample=true \
      actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
      actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
      actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
      actor_rollout_ref.rollout.val_kwargs.n=8 \
      reward.reward_manager.name=grouped_tts \
      reward.num_workers=1 \
      reward.custom_reward_function.path=/path/to/your/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm/GRPO_Qwen2_5Omni_combined_Client_CV2.py \
      reward.custom_reward_function.name=compute_score \
      trainer.project_name='GRPO_Qwen2_5Omni_asr_combined' \
      trainer.experiment_name=$exp_name \
      trainer.logger=['console','xlsx'] \
      trainer.n_gpus_per_node=$n_gpus_per_node \
      trainer.nnodes=1 \
      trainer.save_freq=20 \
      trainer.test_freq=-1 \
      trainer.resume_mode='auto' \
      trainer.total_epochs=1 \
      trainer.val_before_train=False
fi

# 以下我都没改，用到的时候再具体看
step=468
#step=62
llm_path=/path/to/your/checkpoints/GRPO_Qwen2_5Omni_asr_combined/${exp_name}/global_step_${step}
if [ $stage -le 3 ] && [ $stop_stage -ge 3 ]; then
  log "stage 3: merge the model"
  python -m verl.model_merger merge \
      --backend fsdp \
      --local_dir $llm_path/actor \
      --target_dir $llm_path/merged_hf_model || exit 1
    
fi 

