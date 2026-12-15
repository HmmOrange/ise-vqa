# VideoAgent timing test on the rented VM

For the Claude Code session running on the VM. Read `CLAUDE.md` first; its rules apply
here too. In particular: never edit `pipelines/`, and put temporary files in `tmp/`.

## Goal

Find out whether the owner needs to rent a GPU for longer, and how much longer.
Build VideoAgent's video memory for 10 EgoSchema videos and measure, per stage, the
time per video and the peak GPU memory. Then estimate the time and cost for the
500-question subset.

This test measures no accuracy: there is no OpenAI or Azure key on the VM.

## The machine

- Vast.ai container: RTX 3090 24 GB, about 15 CPU cores (`nproc` shows the host's 64),
  about 120 GB RAM, 200 GB disk, Ubuntu 22.04, CUDA 12.1. You are root. It can't be
  assumed to have systemd or Docker.
- **It bills by the hour**: $0.306/h, plus about $0.013 per GB downloaded. On
  2026-12-16 the credit was $3.93, about 11 hours in total. Keep downloads lean and
  tell the owner as soon as the test is finished.
- Run long jobs in `tmux`, logging to a file in `tmp/`.
- It belongs to a third party. Don't put secrets on it without asking the owner.
- Don't stop or destroy the instance yourself. The owner does that, from their PC.
  Destroying it deletes everything, so the results have to be copied off first.

## What is already here

- The repo, in `/root/ise-vqa`, with both submodules. `configs/config.yaml` is left out
  on purpose: it holds a secret.
- `data/videos/egoschema/`: 10 videos (3 min, 480x360, 30 fps), for question IDs
  6, 10, 13, 15, 17, 21, 38, 42, 53, 71. `data/questions/normalized/egoschema.json` too.
- `pipelines/videoagent/tool_models/facebookresearch_dinov2_main/`, the DINOv2 code from
  the authors' zip.
- On its way from the owner's PC: `pipelines/videoagent/tool_models/viCLIP/ViClip-InternVid-10M-FLT.pth`,
  expected about 01:00 (UTC+7) on 2026-12-16. While it uploads, it has a `.part` ending.
  Set up the rest meanwhile. If it never arrives, ask the owner.

Still to do: conda, the environments and the other weights.

## Weights

The README's Zenodo link returns 403 from this VM, so don't spend time on it. These
sources were checked from the VM on 2026-12-16. Sizes match the files in the authors'
zips. Paths are relative to `pipelines/videoagent/`.

| File | Source | Bytes | CRC32 in the authors' zip |
|---|---|---|---|
| `tool_models/LaViLa/vclm_openai_timesformer_large_336px_gpt2_xl.pt_ego4d.jobid_246897.ep_0003.md5sum_443263.pth` | `https://dl.fbaipublicfiles.com/lavila/checkpoints/narrator/<same name>` | 9905490359 | 3e81a191 |
| `tool_models/CLIP/ViT-B-32.pt` | `https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt` | 353976522 | 931a8873 |
| `tool_models/tracking/rtdetr-l.pt` | `https://github.com/ultralytics/assets/releases/download/v0.0.0/rtdetr-l.pt` | 66500054 | c72fce65 |
| `tool_models/viCLIP/ViClip-InternVid-10M-FLT.pth` | uploaded from the owner's PC (gated on Hugging Face) | 1710545812 | e659fe91 |

- Use **v0.0.0** of `rtdetr-l.pt`. The v8.1.0 file has a different size.
- Check the CRC32 after downloading. A matching size alone doesn't prove it's the same file.
- DINOv2 ViT-g/14 (4.5 GB) isn't in the authors' zips. `torch.hub` downloads it from
  Meta the first time tracking runs, so leave that download out of the timings.
- The zips' other files (SAM, YOLO, other CLIP models) aren't referenced by the
  top-level pipeline code.

Video-LLaVA (about 19 GB, so about $0.25 to download) is only needed for step 4. Get
these exact revisions from Hugging Face, into `cache_dir/`:

- `LanguageBind/Video-LLaVA-7B` at `aecae02b7dee5c249e096dcb0ce546eb6f811806`. This
  revision also holds a second, `.bin` copy of the model. The authors' zip has only
  `*.safetensors`, so skip `*.bin` (15 GB).
- `LanguageBind/LanguageBind_Image` at `d8c2e37b439f4fc47c649dc8b90cdcd3a4e0c80e`
- `LanguageBind/LanguageBind_Video_merge` at `efc40ec6ba6b2081276c11e7e19b24f08a099e79`

## Environments

Follow `adapters/videoagent/README.md`: `videoagent` (Python 3.9, from
`environment.yaml`) and, for step 4, `videollava` (Python 3.10). Nobody has built them
for this project yet. From upstream's GitHub issues:

- `gensim==3.8.3` may fail to build with pip. Users fixed it with
  `conda install gensim=3.8.3`, or by installing numpy 1.x first.
- `GPT2LMHeadModel does not support ... scaled_dot_product_attention` means the
  `transformers` version is wrong. `environment.yaml` pins 4.27.0; one user fixed the
  error with 4.35.2. Check the pin was really installed before changing it.
- Report every version that ends up different from `environment.yaml`.

## Steps

1. Set up the `videoagent` environment and the weights in the first table.
2. Time **one** video first, and fix any setup problems before running ten.
3. Build the memory for all 10 videos.

   Upstream's `inference.preprocess()` can't run without a key, because its second
   stage embeds the captions with OpenAI. So call the stages from a script in `tmp/`,
   with `pipelines/videoagent` as the working directory, using the same arguments as
   `preprocess()` in `inference.py`:

   1. `Captioning(video_path_list, base_dir).run()` (LaViLa)
   2. `SegmentFeature(video_path_list, base_dir).create_visual_embedding()` (ViCLIP).
      Skip only `create_textual_embedding()`, which needs the key.
   3. `Tracking(video_path_list, base_dir, tracking_fps=15, sample_num=5, show=False).run()`
      (RT-DETR, then CLIP and DINOv2)
   4. `ReID(video_path_list, base_dir).run()`

   - Set `base_dir` to a folder in the repo's `tmp/`. This memory is incomplete, so it
     must not end up in `preprocess/`, where real runs look for it.
   - Upstream prints the time per video for every stage except re-ID; time that one
     yourself. Record model loading separately: it happens once per run, not per video.
   - Sample `nvidia-smi` every 0.5 s or so to get the peak GPU memory per stage.
4. Optional, and only after asking the owner: start the Video-LLaVA server and measure
   its GPU memory. This shows whether it fits next to the other models in 24 GB.

## What to report

- Per stage: seconds per video (mean and max) and peak GPU memory.
- The estimate for 500 videos: (seconds per video x 500) + model loading, in hours and
  in dollars at $0.306/h. Say that it's scaled up from 10 videos.
- What the estimate leaves out: caption embeddings and the agent's answers (GPT-4o
  calls plus Video-LLaVA). The authors publish no timings for any of this.
- Anything that failed, and every version or file that differs from upstream.

Write it to `tmp/videoagent_timing.md` so the owner can copy it off the VM.

## Waiting on the owner

Don't decide these yourself; `CLAUDE.md` requires the owner's explicit OK.

- Full runs need Azure GPT-4o (`gpt-4o-2024-05-13`) and OpenAI `text-embedding-3-large`.
  Using another model for either one changes the pipeline.
- The owner's local Qwen server has a private address, so the VM can't reach it directly.
