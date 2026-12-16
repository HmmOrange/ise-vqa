# VideoAgent adapter

[VideoAgent: A Memory-augmented Multimodal Agent for Video Understanding](https://videoagent.github.io/)
(Fan et al., ECCV 2024), submodule `pipelines/videoagent`
(github.com/YueFan1014/VideoAgent). The adapter calls the upstream code without
changes; see the docstring in `adapter.py` for exactly what it does.

> **Model change.** At the project owner's request, `configs/pipelines/videoagent.yaml`
> uses `or-glm-5.3-flash` (GLM 5.3 Flash on OpenRouter) instead of GPT-4o for the agent.
> Results from it are a VideoAgent variant and are not comparable to the paper's numbers.
> Embeddings are still `text-embedding-3-large`, through OpenRouter.

## Requirements

- **Linux with an NVIDIA GPU.** Upstream is tested on Ubuntu 20.04 with an RTX 4090
  (24 GB). Video-LLaVA answers through a Unix socket, which Python on Windows doesn't have.
- For upstream's own models: **Azure OpenAI**, with a deployment named exactly `gpt-4o-2024-05-13`, for
  multiple-choice questions. This is what upstream `inference.py` (their EgoSchema
  script) calls, and the name is hard-coded there.
- **OpenAI API key**, for `text-embedding-3-large` (memory and segment search), and
  for `gpt-4` on open-ended questions (upstream `main.py`).
- **Internet access** while running: the agent pulls the ReAct prompt `hwchase17/react`
  from LangChain Hub, then replaces its text with the repo's own prompt.

## Setup (from the upstream README)

```bash
git submodule update --init pipelines/videoagent
cd pipelines/videoagent

# 1. the agent's environment
conda env create -f environment.yaml          # creates "videoagent" (Python 3.9)

# 2. Video-LLaVA's environment (only the environment is needed, not the clone)
git clone https://github.com/PKU-YuanGroup/Video-LLaVA /tmp/Video-LLaVA && cd /tmp/Video-LLaVA
conda create -n videollava python=3.10 -y && conda activate videollava
pip install --upgrade pip && pip install -e . && pip install -e ".[train]"
pip install flash-attn --no-build-isolation
pip install decord opencv-python git+https://github.com/facebookresearch/pytorchvideo.git@28fe037d212663c6a24f373b94cc5d478c8c1a1d
cd -

# 3. model weights: cache_dir.zip and tool_models.zip from https://zenodo.org/records/11031717,
#    unzipped here (creates pipelines/videoagent/cache_dir and pipelines/videoagent/tool_models)
```

In `configs/config.yaml` (see `configs/config.example.yaml`):

```yaml
environments:
  videoagent:
    launch: [conda, run, --no-capture-output, -n, videoagent, python]
models:
  azure_gpt4o:
    provider: azure_openai
    base_url: "${AZURE_OPENAI_ENDPOINT}"     # https://<resource>.openai.azure.com
    model: gpt-4o-2024-05-13
    api_key: "${AZURE_OPENAI_API_KEY}"
  openai:
    provider: openai
    api_key: "${OPENAI_API_KEY}"
```

You don't need to fill in `config/default.yaml` or the placeholders in `inference.py`:
the adapter passes the keys from these profiles.

## Running

Start the Video-LLaVA server first, from the pipeline folder, and wait for
`ready for connection!`:

```bash
cd pipelines/videoagent && conda activate videollava && python video-llava.py
```

Then, in another terminal:

```bash
uv run ise-vqa run --pipeline videoagent --benchmark egoschema --subset subset --workers 1
```

- **Several workers:** upstream uses fixed files in its folder (`database.db`,
  `tmp/content.pkl`, `tmp/vqa.sock`). With `--workers 2` or more, each worker gets a
  temporary folder of links with its own `database.db`, and they take turns on the
  Video-LLaVA server. Each worker needs about 7 GB of VRAM next to the server's 5-6 GB, so
  2 fit on 24 GB. Build the memory first (e.g. with one worker): building it in
  several workers at once can run out of GPU memory.
- **Memory is built first.** Before the first answer, the memory of every selected
  video is built: captions, features, tracking and re-ID (upstream gives no timings; not measured here yet).
  It is kept in `pipelines/videoagent/preprocess/<benchmark>/<video>/` and reused by
  later runs and repeats, as upstream does. Captions are sampled (LaViLa,
  temperature 0.7), so delete that folder if you want memory rebuilt for a run.
- **Questions that fail:** if the Video-LLaVA server isn't running, questions are
  recorded as `infra_error`, and `--continue` reruns them. A question whose agent
  never writes `Final Answer: <label>` is recorded as `unparsed`, with its output in
  `raw_output`.
- **What gets recorded:** the agent's full chain of thought, in
  `artifacts/repeat_<n>/videoagent_logs/<id>.txt`. Tokens count the agent's LLM
  calls; embedding calls aren't counted. Costs in `resources.csv` include both.
