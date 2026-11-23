#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-cosyvoice_cv2cv3}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
EXTERNAL_DIR="${EXTERNAL_DIR:-$ROOT/external}"
INSTALL_FLASH_ATTN="${INSTALL_FLASH_ATTN:-1}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found. Install Miniconda/Anaconda first." >&2
  exit 1
fi

eval "$(conda shell.bash hook)"

if ! conda env list | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
  log "Creating Conda environment: $ENV_NAME (Python $PYTHON_VERSION)"
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" ffmpeg git git-lfs
else
  log "Using existing Conda environment: $ENV_NAME"
fi

conda activate "$ENV_NAME"
python -m pip install --upgrade "pip==26.1.2" "setuptools==80.10.2" "wheel==0.47.0"

log "Installing the versioned reference package set"
python -m pip install -r "$ROOT/reference_requirements.txt"

if [[ "$INSTALL_FLASH_ATTN" == "1" ]]; then
  log "Installing flash-attn 2.8.3 against the installed PyTorch"
  MAX_JOBS="${MAX_JOBS:-16}" python -m pip install \
    --no-build-isolation "flash-attn==2.8.3"
fi

log "Installing the bundled modified veRL without replacing pinned packages"
python -m pip install --no-deps -e "$ROOT/verl"

mkdir -p "$EXTERNAL_DIR"

PYTRITON_SENSEVOICE_DIR="${PYTRITON_SENSEVOICE_DIR:-$EXTERNAL_DIR/PytritonSenseVoice}"
if [[ ! -d "$PYTRITON_SENSEVOICE_DIR" ]]; then
  log "Cloning PytritonSenseVoice"
  git clone https://github.com/yuekaizhang/PytritonSenseVoice.git \
    "$PYTRITON_SENSEVOICE_DIR"
fi
python -m pip install --no-deps -e "$PYTRITON_SENSEVOICE_DIR"

FLASH_COSYVOICE_DIR="${FLASH_COSYVOICE_DIR:-$EXTERNAL_DIR/FlashCosyVoice}"
if [[ ! -d "$FLASH_COSYVOICE_DIR" ]]; then
  log "Cloning FlashCosyVoice (trt branch)"
  git clone --branch trt https://github.com/yuekaizhang/FlashCosyVoice.git \
    "$FLASH_COSYVOICE_DIR"
fi
python -m pip install --no-deps -e "$FLASH_COSYVOICE_DIR"

export PYTHONPATH="$ROOT/CosyVoice:$ROOT/CosyVoice/third_party/Matcha-TTS:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

log "Checking core imports and installed versions"
python -c 'import torch, torchaudio, transformers, vllm, verl, datasets, funasr, pytriton, s3tokenizer; print("torch", torch.__version__); print("torchaudio", torchaudio.__version__); print("transformers", transformers.__version__); print("vllm", vllm.__version__); print("CUDA available", torch.cuda.is_available())'

if ! python -m pip check; then
  log "pip check reported dependency metadata differences. See the NumPy note in reference_requirements.txt."
fi

cat <<EOF

Environment installation finished.

Activate it with:
  conda activate $ENV_NAME

Set this before training from another directory:
  export PYTHONPATH="$ROOT/CosyVoice:$ROOT/CosyVoice/third_party/Matcha-TTS:$ROOT:\${PYTHONPATH:-}"

Model and dataset downloads are intentionally not included.
EOF
