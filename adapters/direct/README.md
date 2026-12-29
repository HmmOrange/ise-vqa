# Direct adapter

Our own baseline, not a published method: each question sends **the whole video and the
question to a video-capable model in one request** (OpenAI-compatible `video_url` content,
as OpenRouter accepts it). No frame selection, captions, tools or agent: the model
provider decides which frames the model sees. What the adapter does is described at the top
of `adapter.py`.

## Setup

Nothing to install: the adapter uses only the standard library and runs with the runner's
own Python. `ffmpeg` must be on the PATH (for re-encoding large videos). In `configs/config.yaml`:

```yaml
environments:
  direct:
    python: .venv/bin/python
```

The `llm` model profile must point at a provider that really accepts video. Many providers
of a "video" model on OpenRouter don't: some refuse `video_url`, and one (SiliconFlow,
Qwen 3.8 27B) accepts the request but the model sees no video. Check a provider with a
clip before using it.

## Providers (checked 2026-12-17)

| Profile | Model | Provider | Why |
|---|---|---|---|
| `or-glm-5.3-flash-video` | z-ai/glm-5.3-flash, nvfp4, reasoning effort high | CoreWeave | Wafer (used by LVNet/VideoAgent) takes text and images only |
| `or-qwen3.8-27b-video` | qwen/qwen3.8-27b, fp8, thinking off | CoreWeave | Near AI takes no video; Wafer and PrimeIntellect fp8 refuse videos over ~3 min |

Both profiles keep the settings of the profiles used by LVNet and VideoAgent; only the
pinned provider differs. Limits found: Wafer accepts at most 20 MiB of media, CoreWeave a
45 MB request body; base64 makes a video a third larger. Hence `max_video_mb: 18`.

The providers sample frames themselves, and differently: for a 180 s clip, GLM on CoreWeave
uses about 27,000 prompt tokens, Qwen on CoreWeave about 3,700 (Qwen on Wafer or Crusoe:
12,500). Both found a text shown for 4 s at 20 s and at 170 s of a 180 s test clip.

## Running

```bash
uv run ise-vqa run --pipeline direct --benchmark egoschema --subset subset --limit 100 --workers 3
```

Switch the model by editing `models.llm` in `configs/pipelines/direct.yaml`.
Rate limits and server errors are `infra_error` and are rerun by `--continue`;
other refused requests (e.g. a video too long for the provider) are `pipeline_error`.
