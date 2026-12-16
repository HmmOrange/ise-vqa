# ise-vqa

Benchmark runner for video QA pipelines. Repository layout, data formats and the
planned CLI are described in [docs/STRUCTURE.md](docs/STRUCTURE.md).

## Commands

```bash
uv sync                      # install into .venv
uv run pytest                # tests
uv run ise-vqa list          # what's available
uv run ise-vqa run --pipeline dummy --benchmark <name> --ids 0-9   # smoke test without a model
uv run ise-vqa --config <file> ...   # use another local config than configs/config.yaml

uv run python web/server.py  # dashboard; settings in config.yaml (web:); --tunnel also puts it online

uv run python scripts/download_egoschema.py     # questions + 500 subset videos (--videos all|none)
uv run python scripts/normalize_egoschema.py    # -> data/questions/normalized/egoschema.json
uv run python scripts/download_traffic.py       # annotations + 80 videos (--zip <file> for a local copy)
uv run python scripts/normalize_traffic.py      # -> data/questions/normalized/traffic.json
```

The local config is `configs/config.yaml` (copied from
`configs/config.example.yaml`, gitignored). Model profiles hold secrets: never print
or copy their values.

Pipelines are git submodules in `pipelines/`; each adapter's setup and caveats are in
`adapters/<pipeline>/README.md` (e.g. VideoAgent: Linux only, 2 workers on 24 GB, `or-glm-5.3-flash` instead of Azure GPT-4o;
LVNet: Linux/WSL, runs on `or-glm-5.3-flash` instead of GPT-4o at the owner's request).
Shell scripts must keep LF line endings (`.gitattributes`); they run in Linux/WSL.

`adapters/adapter_kit.py` and every `adapters/*/adapter.py` run inside the
pipeline's own environment: standard library only, Python 3.8 compatible.

## Rules

### Temporary files go in `tmp/`
Anything temporary (test and wiring runs, scratch scripts, probe downloads) goes in
`tmp/` at the repo root, which is gitignored. Move test run folders out of
`outputs/` into `tmp/` when done; never leave them in `data/` or `outputs/`.

### Adapters must not change upstream behaviour
An adapter exists only to connect a pipeline to this repo. It must never change
what the upstream pipeline does in order to get better results.

Allowed in an adapter:
- converting normalized input into what the pipeline expects, and its output into
  the normalized prediction format
- redirecting input and output paths
- tracking tokens, time and cost, and logging

Not allowed (unless the project owner asks for it explicitly):
- fixing bugs or broken behaviour in the pipeline
- changing prompts, models, parameters or decoding settings away from the
  pipeline's own defaults or the run config
- adding retries, fallbacks, or "smarter" parsing that rescues bad outputs
- editing anything in `pipelines/` (the submodules stay as upstream wrote them)
- writing to `data/`: if a pipeline writes next to its inputs, point it at the run
  folder or give it a temporary copy

If the pipeline is broken or its output can't be mapped to a prediction, record it
as it is (keep `raw_output`) and report it; don't work around it.
