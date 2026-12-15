#!/usr/bin/env bash
# Build LVNet's environment (Linux / WSL): pipelines/lvnet/.venv, the CLIPpy checkpoint,
# and the `llava.open_clip` package name the upstream code imports.
#   bash adapters/lvnet/setup_env.sh        (from the repo root)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../../pipelines/lvnet"

uv venv .venv --python 3.10 --allow-existing
# Upstream requirements.txt, made installable: PIL -> Pillow, clip -> OpenAI CLIP from git,
# shutil dropped (standard library); numpy < 2 for torch 2.1. Added: timm 0.6.x, which
# src/open_clip needs for CLIPpy's vision tower (vit_base_patch16_224_dino, timm.models.layers.*).
# Versions left open upstream are pinned to releases contemporary with transformers 4.37 (early 2024).
uv pip install --python .venv/bin/python \
  torch==2.1.2 torchvision==0.16.2 transformers==4.37.2 tokenizers==0.15.1 sentencepiece==0.1.99 \
  shortuuid peft==0.8.2 accelerate==0.26.1 safetensors==0.4.2 "numpy<2" requests uvicorn fastapi rp tqdm Pillow natsort \
  ftfy regex sentence-transformers==2.3.1 huggingface_hub==0.20.3 einops timm==0.6.13 \
  "clip @ git+https://github.com/openai/CLIP.git"

# src/open_clip imports itself as `llava.open_clip` (the authors had it inside LLaVA).
# Make that name point at the repo's own src/open_clip; no upstream file is changed.
SITE=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
mkdir -p "$SITE/llava"
touch "$SITE/llava/__init__.py"
ln -sfn "$PWD/src/open_clip" "$SITE/llava/open_clip"

# CLIPpy checkpoint used by coarseKeyframeDetector.py: the authors' copy on Hugging Face
# (same file as https://github.com/kahnchana/clippy/releases/download/v1.0/clippy_5k.pt).
# Resumable; only moved into place once complete.
CKPT=checkpoints/clippy_5k.pt
CKPT_BYTES=784148491
mkdir -p checkpoints
if [ "$(stat -c %s "$CKPT" 2>/dev/null || echo 0)" != "$CKPT_BYTES" ]; then
  rm -f "$CKPT"
  curl -fL --retry 10 --retry-all-errors --retry-delay 5 -C - -o "$CKPT.part" \
    https://huggingface.co/jongwoopark7978/LVNet/resolve/main/clippy_5k.pt
  [ "$(stat -c %s "$CKPT.part")" = "$CKPT_BYTES" ] || { echo "checkpoint size mismatch"; exit 1; }
  mv "$CKPT.part" "$CKPT"
fi

.venv/bin/python - <<'PY'
import sys; sys.path.insert(0, ".")
import torch, clip, rp, timm
from src.open_clip import create_model_and_transforms
print("LVNet environment OK: torch", torch.__version__, "| CUDA", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
