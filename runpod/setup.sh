#!/usr/bin/env bash
# vlm-surgery — RunPod cold-start bootstrap. Run from the repo root on a fresh pod:
#   bash runpod/setup.sh
# Idempotent: safe to re-run. Persists downloads on the /workspace volume so a
# pod restart doesn't re-fetch multi-GB models.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
# Persist all model/weight caches on the volume (survive pod restarts).
export HF_HOME="${HF_HOME:-$WORKSPACE/hf}"
export TORCH_HOME="${TORCH_HOME:-$WORKSPACE/torch}"          # facenet vggface2 weights
mkdir -p "$HF_HOME" "$TORCH_HOME" "$WORKSPACE/data"
# insightface (ArcFace buffalo_l) has no env var -> symlink its home onto the volume
if [ ! -L "$HOME/.insightface" ]; then
  rm -rf "$HOME/.insightface"
  ln -s "$WORKSPACE/insightface" "$HOME/.insightface"
  mkdir -p "$WORKSPACE/insightface"
fi

echo "==> 1/4  uv"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "==> 2/4  python deps (installs pinned torch 2.12 cu130 from uv.lock)"
uv sync

echo "==> 3/4  models + data"
# VLM: point the code at the HF id so it downloads into HF_HOME (no local path).
export VLMS_VLM_PATH="${VLMS_VLM_PATH:-Qwen/Qwen3-VL-2B-Instruct}"
uv run hf download "$VLMS_VLM_PATH" >/dev/null 2>&1 || echo "   (qwen will fetch on first use)"
# Diffusion (sdxl-turbo / sdxl-base-1.0), ArcFace, facenet auto-download on first run.

# LFW deep-funneled (face probe + S0/S1/S2 training).
export VLMS_LFW="${VLMS_LFW:-$WORKSPACE/data/lfw/lfw-deepfunneled/lfw-deepfunneled}"
if [ ! -d "$VLMS_LFW" ]; then
  echo "   downloading LFW deep-funneled..."
  curl -L http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz \
    | tar xz -C "$WORKSPACE/data/lfw" 2>/dev/null \
    || echo "   (LFW download failed — set VLMS_LFW to your own face data)"
fi

echo "==> 4/4  sanity check"
if ! uv run python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu'); assert torch.cuda.is_available()"; then
  echo "!! torch can't see CUDA. The pinned wheel is cu130 — your pod's driver"
  echo "!! may be too old. Fallback: pick a CUDA 13 (driver >= 580) base image,"
  echo "!! or reinstall torch for the pod's CUDA, e.g.:"
  echo "!!   uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124"
  exit 1
fi

cat <<EOF

Setup complete. Add these to your shell (or ~/.bashrc) before running:
  export HF_HOME=$HF_HOME
  export TORCH_HOME=$TORCH_HOME
  export VLMS_VLM_PATH=$VLMS_VLM_PATH
  export VLMS_LFW=$VLMS_LFW

Smoke test:
  uv run python -m vs.generate "a photo of a dog"     # text->image MVP
  uv run python -m vs.probe 8 4                        # identity probe
EOF
