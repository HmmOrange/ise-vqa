# LVNet adapter

[Too Many Frames, Not All Useful: Efficient Strategies for Long-Form Video QA](https://arxiv.org/abs/2406.09396)
(Park et al., EACL 2026), submodule `pipelines/lvnet` (github.com/jongwoopark7978/LVNet).
What the adapter does is described at the top of `adapter.py`.

> **Model change.** At the project owner's request, `configs/pipelines/lvnet.yaml`
> sends every model call to `or-glm-5.3-flash` (GLM 5.3 Flash on OpenRouter) instead of GPT-4o. Results from it are an
> LVNet variant and are not comparable to the paper's numbers.

## Requirements

- Linux or WSL2 with an NVIDIA GPU (an RTX 3060 12 GB is plenty). On native Windows,
  upstream's code breaks (`temporalSceneClustering.py` has no `__main__` guard but
  starts 16 DataLoader workers; frame paths are split on `/`).
- `ffmpeg` and `ffprobe` on the PATH (upstream ships no frame extraction).
- Internet on the first run: torchvision ResNet-18, OpenAI CLIP ViT-B/32 and
  `sentence-transformers/sentence-t5-base` are downloaded to the user cache.
- An OpenAI-compatible model that accepts images, as the `llm` profile.

## Setup

```bash
git submodule update --init pipelines/lvnet
bash adapters/lvnet/setup_env.sh
```

`setup_env.sh` builds `pipelines/lvnet/.venv` from upstream's `requirements.txt`,
fixed so it installs, and downloads the CLIPpy checkpoint. It also fills one gap in
upstream: `src/open_clip` imports itself as `llava.open_clip`, a package that isn't in
the repo, so the script makes that name point at the repo's own `src/open_clip`.

In `configs/config.yaml`:

```yaml
environments:
  lvnet:
    python: pipelines/lvnet/.venv/bin/python
```

## Running

```bash
uv run ise-vqa run --pipeline lvnet --benchmark egoschema --subset subset --limit 10
```

- Frames are cached in `pipelines/lvnet/cache/frames/<benchmark>/<q_uid>/`
  (900 JPEGs per video, 30–40 MB; about 18 GB for the 500-question EgoSchema subset).
- Each question's intermediate files (the output of each stage, keyframe grids,
  captions) are in `artifacts/repeat_<n>/lvnet/<id>/`.
- Only EgoSchema works for now: upstream ships its per-question keywords for
  EgoSchema only, and expects exactly 5 options.
- If the model server is down, upstream's `run_gpt` retries forever, waiting 60 s
  between tries. The run waits; stop it with Ctrl+C and use `--continue`.

## Paper vs. code (checked 2026-12-15 against the EACL'26 paper and arXiv v6)

| Point | Paper | Code (commit 1edebdf) | Adapter |
|---|---|---|---|
| Input frames | 900 uniformly sampled frames (EgoSchema) | reads pre-extracted JPEGs; extraction not released | 900 uniform frames via ffmpeg |
| Frame size | Fig. A.6 grid is 2020×780 = 8 tiles of 480×360: native EgoSchema size | uses frames as given | native size, no resizing |
| Timestamp format in captions | not stated | parsed from file names | `image_<s>_<ms>.jpg` with 3-digit ms (a guess) |
| FKD prompt | Fig. A.6: "...choose any **three** images at random" | "...choose any **two** images at random" (asks for 3) | upstream text, as is |
| FKD grid | "annotated with visually identifiable tags" | red separators only; image names given by position in the prompt (same as Fig. A.6) | as is |
| System prompt | none described | every call (keyframe selection, captioning, answering) carries the EgoSchema *answering* system prompt; `_run_gpt` drops the `dataset` argument, so the alternative prompt is dead code; reported in issue #4 (open, unanswered) | as is |
| Released captions | — | `ESsub_captions_gpt4o.jsonl` is a 404 (issue #5) | — |

The system prompt is the one that matters: with Qwen, captions come back as
`{"selection": ..., "reasons": "<description>"}` rather than plain descriptions.
It looks unintended, but it is how the released code behaves, so the adapter keeps it.

## The open-ended variant (`pipelines/lvnet_oe`) on a fresh clone

Its commit is ours and isn't on the upstream GitHub repo, so `git submodule update` can't
fetch it. It is kept in `adapters/lvnet/lvnet_oe.bundle`. From the repo root:

```bash
git submodule update --init pipelines/lvnet pipelines/videoagent
git clone https://github.com/jongwoopark7978/LVNet pipelines/lvnet_oe
git -C pipelines/lvnet_oe fetch ../../adapters/lvnet/lvnet_oe.bundle open-ended:open-ended
git -C pipelines/lvnet_oe checkout open-ended
```

After a new commit in `pipelines/lvnet_oe`, recreate the bundle:
`git -C pipelines/lvnet_oe bundle create "$PWD/adapters/lvnet/lvnet_oe.bundle" main..open-ended`
