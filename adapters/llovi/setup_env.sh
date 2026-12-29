#!/usr/bin/env bash
# Build LLoVi's environment (Linux / WSL): pipelines/llovi/.venv, plus the authors'
# data.zip (annotations and LaViLa/LLaVA captions) unzipped to pipelines/llovi/data as
# their README says.
#   bash adapters/llovi/setup_env.sh        (from the repo root)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../../pipelines/llovi"

uv venv .venv --python 3.10 --allow-existing
# Upstream README: openai, torch (cu118), pandas, transformers, accelerate, unpinned.
# Only the OpenAI-client path runs here, so torch is the CPU build; pins are from early 2025.
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  torch==2.5.1 "openai>=1.50,<2" pandas==2.2.3 transformers==4.46.3 accelerate==1.1.1 tqdm "numpy<2"

# data.zip from the LLoVi README (Google Drive file 13M10CB5ePPVlycn754_ff3CwnpPtDfJA, 14.6 MB).
if [ ! -f data/egoschema/lavila_subset.json ]; then
  curl -fL --retry 5 -o data.zip "https://drive.google.com/uc?export=download&id=13M10CB5ePPVlycn754_ff3CwnpPtDfJA"
  unzip -q -o data.zip -x '__MACOSX/*' && rm data.zip
fi
echo "LLoVi environment ready: pipelines/llovi/.venv"
