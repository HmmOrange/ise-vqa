#!/usr/bin/env bash
# Build VideoTree's environment (Linux / WSL): pipelines/videotree/.venv, the patched
# kmeans_pytorch from the upstream README, and LLoVi's data.zip in pipelines/videotree/data.
#   bash adapters/videotree/setup_env.sh        (from the repo root)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../../pipelines/videotree"

uv venv .venv --python 3.10 --allow-existing
# Upstream README: openai, torch (cu118), pandas, transformers==4.28.1, accelerate.
# Imported by the code but not listed: scipy, scikit-learn, opencv-python, Pillow, tqdm.
# torch cu118 keeps Volta (V100) kernels; transformers stays at the README's 4.28.1.
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cu118 --extra-index-url https://pypi.org/simple \
  torch==2.1.2 torchvision==0.16.2 transformers==4.28.1 tokenizers==0.13.3 accelerate==0.20.3 \
  "openai>=1.50,<2" pandas==2.2.3 scipy==1.11.4 scikit-learn==1.3.2 opencv-python-headless==4.8.1.78 \
  Pillow tqdm "numpy<2" einops==0.7.0 xformers==0.0.23.post1 numba==0.58.1 "setuptools<70"

# README "Update Kmeans-pytorch": clone kmeans_pytorch, replace its __init__.py with the
# repo's kmeans_pytorch/__init__.py (adds an iteration limit), install it editable.
if [ ! -d .deps/kmeans_pytorch ]; then
  mkdir -p .deps
  git clone -q https://github.com/subhadarship/kmeans_pytorch .deps/kmeans_pytorch
fi
cp kmeans_pytorch/__init__.py .deps/kmeans_pytorch/kmeans_pytorch/__init__.py
uv pip install --python .venv/bin/python -e .deps/kmeans_pytorch --no-deps

if [ ! -f data/egoschema/lavila_subset.json ]; then
  curl -fL --retry 5 -o data.zip "https://drive.google.com/uc?export=download&id=13M10CB5ePPVlycn754_ff3CwnpPtDfJA"
  unzip -q -o data.zip -x '__MACOSX/*' && rm data.zip
fi
echo "VideoTree environment ready: pipelines/videotree/.venv"
