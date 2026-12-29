"""Download BAAI/EVA-CLIP-8B as a local float16 copy for VideoTree's feature extraction.

Upstream extract_features.py loads "BAAI/EVA-CLIP-8B" with torch_dtype=torch.float16. The
Hugging Face checkpoint is float32 (~33 GB), so this downloads it one shard at a time, casts
each shard to float16 (the dtype upstream loads it in) and deletes the float32 shard: the
copy takes ~16.5 GB and loading it gives the same float16 weights. File names and the shard
index stay as published, with the remote-code files next to them.

    pipelines/videotree/.venv/bin/python adapters/videotree/fetch_eva_clip.py
    # -> pipelines/videotree/cache/models/EVA-CLIP-8B-fp16

prepare_features.py passes this folder where upstream's comment says
("# or /path/to/local/EVA-CLIP-8B").
"""

import json
import os
import shutil
import sys

import torch
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "BAAI/EVA-CLIP-8B"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUT = os.path.join(ROOT, "pipelines", "videotree", "cache", "models", "EVA-CLIP-8B-fp16")
# The other large files in the repo are original (non-HF) checkpoints that transformers doesn't load.
SKIP = {"EVA_8B_psz14.bin", "EVA_CLIP_8B_psz14_s9B.pt"}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    files = [f for f in HfApi().list_repo_files(REPO_ID) if f not in SKIP and not f.startswith(".")]
    shards = sorted(f for f in files if f.startswith("pytorch_model-") and f.endswith(".bin"))
    tmp = os.path.join(out, "_download")
    for name in files:
        if name in shards or os.path.exists(os.path.join(out, name)):
            continue
        path = hf_hub_download(REPO_ID, name, local_dir=tmp)
        os.makedirs(os.path.dirname(os.path.join(out, name)) or out, exist_ok=True)
        shutil.move(path, os.path.join(out, name))
    for name in shards:
        target = os.path.join(out, name)
        if os.path.exists(target):
            continue
        print("downloading", name, flush=True)
        path = hf_hub_download(REPO_ID, name, local_dir=tmp)
        state = torch.load(path, map_location="cpu")
        state = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in state.items()}
        torch.save(state, target + ".part")
        os.replace(target + ".part", target)
        os.remove(path)
        del state
        print("  saved float16", name, flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(out, "SOURCE.json"), "w") as handle:
        json.dump({"repo_id": REPO_ID, "revision": HfApi().model_info(REPO_ID).sha, "dtype": "float16",
                   "made_by": "adapters/videotree/fetch_eva_clip.py"}, handle, indent=2)
    print("done:", out)


if __name__ == "__main__":
    main()
