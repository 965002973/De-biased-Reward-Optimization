cd /path/to/your/RL_TTS_Codes/mair-hub-main/rl-tutorial/cosyvoice_llm

# /path/to/your/conda/envs/your_env/bin/python3 \
#   convert_cosyvoice3_to_grpo_safetensors.py \
#   --pretrained-cosyvoice2-path /path/to/your/RL_Models/CosyVoice2-0.5B \
#   --save-path /path/to/your/RL_Models/CosyVoice2-0.5B-safetensors

python convert_cosyvoice3_to_grpo_safetensors.py \
    --pretrained-cosyvoice3-path /path/to/your/RL_Models/CosyVoice3-0.5B \
    --save-path /path/to/your/RL_Models/CosyVoice3-0.5B-safetensors \
    --dtype bfloat16 \
    --force
