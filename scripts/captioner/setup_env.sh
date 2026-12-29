#!/usr/bin/env bash
# Environment for scripts/captioner/caption_llava_next.py: scripts/captioner/.venv
#   bash scripts/captioner/setup_env.sh        (from the repo root)
set -euo pipefail
cd "$(dirname "$0")"
uv venv .venv --python 3.10 --allow-existing
# cu118 build: keeps kernels for Volta (V100). LLaVA-NeXT needs transformers >= 4.39.
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple \
  torch==2.4.1 transformers==4.46.3 accelerate==1.1.1 opencv-python-headless==4.10.0.84 Pillow "numpy<2" protobuf==5.28.3 sentencepiece==0.2.0
