#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUM_GPUS="${NUM_GPUS:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

if [[ "$#" -lt 3 ]]; then
  echo "Usage: NUM_GPUS=2 $0 MODEL_PATH TRAIN_JSON VAL_JSON [train.py options]" >&2
  exit 2
fi

MODEL_PATH="$1"
TRAIN_JSON="$2"
VAL_JSON="$3"
shift 3

torchrun --nnodes=1 --node_rank=0 \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --nproc_per_node="$NUM_GPUS" "$ROOT/train.py" \
  --model-path "$MODEL_PATH" \
  --train-json "$TRAIN_JSON" \
  --val-json "$VAL_JSON" \
  "$@"
