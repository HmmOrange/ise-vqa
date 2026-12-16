# Repository structure

`ise-vqa` is a benchmark runner for video question answering pipelines.
It runs any pipeline on any benchmark with the same command, because both sides
use the same normalized format.

```
ise-vqa run ─→ data/questions/normalized/<benchmark>.json ─→ adapters/<pipeline> ─→ pipelines/<pipeline>
                                    (videos read from data/videos/)        │
                                                                           ↓
                                    outputs/<run>/predictions_<n>.json ─→ evaluators/ ─→ metrics
```

Benchmarks in scope:

| Benchmark | Question types              |
|-----------|-----------------------------|
| EgoSchema | Multiple choice             |
| NExT-QA   | Multiple choice, open-ended |
| WorldQA   | Open-ended                  |
| traffic   | Open-ended (Vietnamese)     |

## Layout

```
ise-vqa/
├── adapters/
│   ├── adapter_kit.py     # Shared helper for adapters (standard library only)
│   ├── dummy/             # Test adapter that needs no model
│   └── <pipeline>/adapter.py   # One adapter per pipeline: normalized input in, normalized output out
├── configs/               # Tracked configs, plus the local configs/config.yaml (not committed)
├── data/                  # Not committed
│   ├── questions/
│   │   ├── raw/<benchmark>/              # Question/annotation files exactly as downloaded
│   │   └── normalized/<benchmark>.json   # The same questions in the shared format
│   └── videos/<benchmark>/               # Video files, stored once and shared by every pipeline
├── docs/                  # Project documentation (this file)
├── evaluators/            # Scoring: compares predictions with ground-truth answers
├── outputs/               # Run results (not committed)
├── pipelines/<pipeline>/  # VQA pipelines, each a git submodule with its own environment
├── scripts/               # Utilities: download, normalize, etc.
├── src/ise_vqa/           # The runner and the `ise-vqa` CLI
├── tests/                 # Tests for the runner, normalization and evaluators
└── web/                   # Dashboard for viewing data and run results
```

## Directories

### `data/questions/raw/<benchmark>/`
Each benchmark's question and annotation files as they come from the source,
with no changes.

### `data/questions/normalized/<benchmark>.json`
Each benchmark's questions converted to the shared format
(see [Normalized question](#normalized-question)). **One benchmark is one JSON file**,
whatever versions or splits it has: NExT-QA's multiple-choice and open-ended questions
go in the same `nextqa.json`, told apart by each question's `type`.

**A benchmark is normalized once, by a script in `scripts/`.** After that, the runner,
the adapters and the evaluators read only this format. Adding a benchmark means
writing one normalization script and nothing else.

### `data/videos/<benchmark>/`
Video files, stored once. Normalized questions refer to videos by a path relative
to `data/videos/`, so videos are never copied per pipeline or per run.

### `data/` is read-only during a run
Nothing in a run writes to `data/`. If a pipeline writes next to its inputs
(e.g. extracted frames, caches), the adapter points it at a folder inside the run
folder or gives it a temporary copy, so benchmark inputs are never changed.

### `pipelines/<pipeline>/`
Each VQA pipeline is a git submodule, kept as upstream wrote it. **Each pipeline
has its own environment, set up by following that pipeline's own setup guide**,
because pipelines often need conflicting versions of torch, transformers, etc.
Neither the submodule nor the adapter changes how the pipeline behaves
(see the adapter rule in [CLAUDE.md](../CLAUDE.md)).

```bash
git submodule add <repo-url> pipelines/<name>
git submodule update --init --recursive   # after cloning ise-vqa
```

In `.gitmodules`, set `ignore = dirty` on a pipeline whose setup creates
untracked files (environments, checkpoints, outputs) inside the submodule, so
`git status` stays readable.

### `adapters/<pipeline>/adapter.py`
One adapter for each pipeline. The runner starts it as a separate process
**inside the pipeline's environment**, with the pipeline's folder as the working
directory. The adapter is the only code that knows how a pipeline works inside.
It only connects the pipeline to this repo: it may convert input/output, redirect
paths and track tokens or time, but it never fixes or tunes the pipeline's behaviour.

Adapters import only the standard library, `adapter_kit` and their own pipeline,
so they don't add `ise-vqa`'s dependencies to every pipeline environment.
`adapters/` is put on `PYTHONPATH`, so `import adapter_kit` works. An adapter
implements two methods and `adapter_kit` does the rest:

```python
import adapter_kit as kit

class MyAdapter(kit.Adapter):
    def setup(self, job):          # once per process: load the pipeline/model
        self.job = job
        self.num_frames = job.params["num_frames"]
        self.llm = job.model("llm")   # model profile from config.yaml, with its api_key
    def answer(self, question):     # once per question; question has no "answer" field
        video = self.job.video_path(question)
        ...
        return kit.Answer(raw_output=text, prediction=2, tokens={"input": 5120, "output": 87})

if __name__ == "__main__":
    kit.main(MyAdapter())
```

`adapter_kit.main()` reads the job the runner sends on stdin (the question IDs,
parameters, model profiles, and where to write), runs each question, times it,
turns exceptions into a `pipeline_error` or `infra_error` status, marks
predictions that don't fit the question as `unparsed`, and rewrites its
predictions file after every question. Raise `kit.InfraError` for failures
outside the pipeline (server down, rate limit) so `--continue` reruns them.

The job never contains ground-truth answers: `input.json` is written without them.

`adapters/dummy/` answers with option 0 or a seeded random option and no model.
Its params can make chosen questions fail, which the tests use to check
failures and `--continue` end to end without a GPU.

### `configs/`
Tracked configuration, with no secrets and no machine-specific paths:

```
configs/
├── config.example.yaml              # Template for the local config.yaml
├── config.yaml                      # Local: machine paths and secrets (not committed)
├── pipelines/<pipeline>.yaml        # Adapter, model roles, and parameters (frames, decoding, …)
├── pipelines/_template.yaml.example # Starting point for a new pipeline config
├── evaluators/<name>.yaml           # Evaluator type, default model, question types, parameters
├── benchmarks/<benchmark>.yaml      # Default evaluators for the benchmark
└── subsets/<benchmark>/<name>.txt   # Named question subsets: one id, range or list per line
```

A pipeline config looks like this:

```yaml
adapter: my_pipeline     # folder in adapters/ (default: the pipeline's name)
models:
  llm: gpt4o             # role -> model profile in config.yaml
params:                  # passed to the adapter as they are
  num_frames: 32
```

The local `configs/config.yaml` is copied from `config.example.yaml`
and not committed (gitignored). It holds what differs per machine:
- how to launch each pipeline's environment (e.g. the path to its Python
  interpreter), since that depends on the pipeline's own setup guide,
- API endpoints and model profiles that pipelines and evaluators refer to by name.

Secrets are never written into YAML; they are referenced as environment variables:
`api_key: "${OPENAI_API_KEY}"`, or with a default: `"${VLLM_URL:-http://localhost:8000/v1}"`.

A run's config is resolved in full and copied into its run folder with secret
values redacted, so every result can be reproduced without leaking keys.

### `evaluators/`
Scoring code, which compares normalized predictions with ground-truth answers.
The scoring methods are decided by the project owner and implemented here.

There are two parts:
- **An evaluator type** is a Python class in `evaluators/`, registered with
  `@register("<type>")`. Included so far: `exact_match` and `llm_judge`.
  Adding a type means adding one module; it's found automatically.
- **An evaluator** is a config in `configs/evaluators/<name>.yaml` that picks a
  type and sets its model, question types and parameters. Several evaluators
  can share a type, e.g. two LLM judges with different prompts.

```yaml
# configs/evaluators/llm_judge.yaml
type: llm_judge
model: gpt4o                    # model profile in config.yaml
question_types: [open_ended]
params:
  prompt: "... {question} ... {answer} ... {prediction} ..."
```

Which evaluators score a run:
- `configs/benchmarks/<benchmark>.yaml` lists the defaults for a benchmark,
- `--evaluator <name>` replaces them, and can be given several times,
- `--evaluator <name>@<model profile>` uses another model for an evaluator that
  needs one, e.g. `--evaluator llm_judge@gpt4o --evaluator llm_judge@qwen_local`
  scores the same predictions with two judges side by side.

An evaluator only sees questions of its question types that have a ground-truth
answer. Questions the pipeline didn't answer (`status` other than `ok`) count as
0 without calling the evaluator. If scoring one question fails (e.g. the judge's
reply can't be read), it is recorded and left out of the averages.

Each evaluator reports two scores, and leaves the choice of which to use to you:
- `score_all`: the mean over all scored questions, with failed questions counted as 0,
- `score_answered`: the mean over questions the pipeline answered (`status` `ok`).

### `outputs/`
The result of each run. One folder per run (see [Run folder](#run-folder)).

### `scripts/`
Utilities that don't belong to the runner: downloading questions and videos,
and normalizing raw questions into `data/questions/normalized/`.
`ise-vqa run` never downloads data on its own: if a benchmark is missing, it
stops and says so. A normalization script should finish with
`ise-vqa validate <benchmark>`, which checks the file against the normalized format.

### `src/ise_vqa/`
The runner, run with `uv run ise-vqa …`:

| Module          | Does                                                           |
|-----------------|----------------------------------------------------------------|
| `cli.py`        | The `ise-vqa` command                                          |
| `project.py`    | Finds the repo root and loads `config.yaml`                    |
| `config.py`     | YAML loading, `${ENV}` expansion, secret redaction             |
| `resolve.py`    | Turns pipeline, evaluator and model names into resolved configs|
| `benchmarks.py` | Loads and validates normalized benchmarks                      |
| `ids.py`        | Parses `--ids`, ID files and subsets                           |
| `run.py`        | Starts, continues and re-scores runs; launches adapter workers |
| `resources.py`  | Records CPU, RAM and GPU use during a run (`resources.csv`)    |
| `scoring.py`    | Runs evaluators and summarizes scores                          |
| `models.py`     | Chat model client for evaluators (OpenAI-compatible APIs)      |

### `web/`
Read-only dashboard with two tabs: **Datasets** (questions, answers, videos) and
**Results** (runs, and what each one answered). Start it with
`uv run python web/server.py`. `index.html` is the whole page, so there is nothing to
build. It reads `data/` and `outputs/` directly; new benchmarks and runs show up on
reload, and runs in progress update by themselves.

The `web` section of `configs/config.yaml` sets the port, login and Cloudflare tunnel
token. `--tunnel` also opens that tunnel, which puts the dashboard on the internet.

### `tests/`
Tests for ID parsing, config handling, benchmark validation, evaluators,
`adapter_kit`, and end-to-end runs with the dummy adapter (failures, `--continue`,
workers, repeats, re-scoring, secret redaction). Run with `uv run pytest`.

## How a run works

The `ise-vqa` process runs in its own environment. For each run it:
1. loads the normalized benchmark and keeps the selected questions,
2. writes them to `input.json` without their answers, and the resolved config
   with secrets redacted to `config.yaml`,
3. starts `--workers` adapter processes in the pipeline's environment, splitting
   the questions between them, and sends each its job on stdin (secrets travel
   this way, never on disk),
4. shows progress while each worker writes its own `predictions_<n>.part<k>.json`,
5. merges the parts into `predictions_<n>.json` when the workers stop,
6. runs the evaluators and writes `metrics_<n>.json` and `summary.json`.

**Failures stay with the question.** If one question fails, the adapter records
it with a status and the error message, then moves on to the next question.
One bad question doesn't stop the run.

**Partial results survive.** Predictions are written after each question, by
writing a temporary file and renaming it over the old one, so a crash or Ctrl+C
never leaves a half-written file. Ctrl+C stops the run and keeps every question
that already finished.

**Runs can be continued.** `--continue` reruns only the questions that never
finished or failed for infrastructure reasons (connection error, rate limit,
server error). Questions where the pipeline itself failed or gave an answer that
couldn't be parsed are kept as they are, since rerunning them until they pass
would inflate the score. A run can't be continued if its pipeline config, the
model profiles it uses, or the pipeline's commit changed since it started.

**Runs can be re-scored.** `ise-vqa score` recomputes metrics from saved
predictions, for example after an evaluator changes or to add another judge,
without running the pipeline again. New results are added to `metrics_<n>.json`
next to the existing ones.

## CLI

Python package managed with `uv` (`pyproject.toml` and `uv.lock`), installing
the console command `ise-vqa`.

```bash
uv sync                                      # once: create .venv and install
cp configs/config.example.yaml configs/config.yaml   # once: then edit it

uv run ise-vqa run --pipeline <name> --benchmark <name> [selection] [options]
uv run ise-vqa run --continue [<run folder>] # continue the latest run, or a given one
uv run ise-vqa score [<run folder>] [--evaluator <name>[@<model>] ...]
uv run ise-vqa list                          # benchmarks, pipelines, evaluators, model profiles
uv run ise-vqa validate <benchmark | file.json>
```

Selecting which questions to run, using the integer `id`s of the normalized
benchmark (ranges include both ends):

| Selection        | Example                           |
|------------------|-----------------------------------|
| A single ID      | `--ids 42`                        |
| A range          | `--ids 10-50`                     |
| A set            | `--ids 3,7,19`                    |
| A mix            | `--ids 1-5,9,20-25`               |
| A named subset   | `--subset mini` → `configs/subsets/<benchmark>/mini.txt` |
| From a file      | `--ids-file my_subset.txt`        |
| The first N      | `--limit 20`                      |
| Everything       | *(leave out the selection)*       |

Other options:

| Option              | Meaning                                                                 |
|---------------------|-------------------------------------------------------------------------|
| `--config <file>`   | Use another local config instead of `configs/config.yaml`                       |
| `--repeats <n>`     | Run the selection n times and report each repeat and their average      |
| `--workers <n>`     | Number of adapter processes running at once (default: `run.workers` in configs/config.yaml, or 1) |
| `--run-name <name>` | Use this folder name instead of the timestamp                            |
| `--evaluator <name>[@<model>]` | Use these evaluators instead of the benchmark's defaults; repeatable |

`--continue` takes no selection or evaluator options: a continued run keeps its
own. Only `--workers` can change.

## Formats

### Normalized question
`data/questions/normalized/<benchmark>.json` is a JSON array of questions.
`id`s are integers numbered from 0 in each benchmark file. `original_id` keeps the
benchmark's own ID so results can be mapped back.

Multiple choice:
```json
{
  "id": 0,
  "original_id": "…",
  "video": "egoschema/<video>.mp4",
  "type": "multiple_choice",
  "question": "…",
  "options": ["…", "…", "…", "…", "…"],
  "answer": 2,
  "meta": {}
}
```

Open-ended:
```json
{
  "id": 0,
  "original_id": "…",
  "video": "worldqa/<video>.mp4",
  "type": "open_ended",
  "question": "…",
  "answer": "…",
  "meta": {}
}
```

- `video` is relative to `data/videos/`.
- `answer` is the 0-based option index for multiple choice, and text (or a list
  of accepted texts) for open-ended. It is `null` when the benchmark doesn't
  publish the answer; those questions still run, but aren't scored.
- `meta` holds benchmark-specific fields, such as the split or NExT-QA's question category.

### Normalized prediction
`predictions_<n>.json` (one per repeat) is a JSON array of predictions:

```json
{
  "id": 0,
  "prediction": 2,
  "status": "ok",
  "raw_output": "…",
  "latency_s": 12.4,
  "tokens": { "input": 5120, "output": 87 },
  "meta": {},
  "error": null
}
```

All output files put results first and errors last: in predictions the
answer comes before the error; in `metrics_<n>.json` and `summary.json` the
scores come before counts, bookkeeping and errors; `scores.csv` starts with the
scores and ends with the failure counts.

- `status` is one of:
  - `ok`: the pipeline answered and the answer was parsed,
  - `unparsed`: the pipeline answered but the answer couldn't be mapped to a prediction,
  - `pipeline_error`: the pipeline raised an error,
  - `infra_error`: connection error, rate limit, server error, out of memory, etc.
- `prediction` is the option index for multiple choice and text for open-ended,
  and `null` unless `status` is `ok`.
- `raw_output` keeps the pipeline's unparsed output, for debugging and re-parsing.
- `error` holds the error message and traceback when there is one.
- `tokens` is `null` when the pipeline doesn't report token usage.

### Run folder
Runs are stored as `outputs/<pipeline>/<benchmark>/<timestamp>/`, with the timestamp
to the second, e.g. `outputs/<pipeline>/egoschema/2026-12-14_23-05-12/`.
(No colons, so the folder names also work on Windows.) `--run-name` replaces
the timestamp.

```
outputs/<pipeline>/<benchmark>/<timestamp>/
├── config.yaml          # the resolved config, secrets redacted
├── input.json           # the selected questions, without answers
├── predictions_1.json   # one file per repeat
├── metrics_1.json       # one file per repeat
├── summary.json         # see below
├── scores.csv           # one row per repeat (+ average): status counts, latency, tokens, scores
├── resources.csv        # CPU, RAM, GPU use and model cost over time, one row per sample
├── artifacts/repeat_1/  # anything else the adapter writes (frames, traces, caches)
└── logs/
    ├── run.log          # log of the runner
    └── adapter.log      # stdout/stderr of the adapter (adapter_w<k>.log with several workers)
```

While a repeat runs, each worker writes `predictions_<n>.part<k>.json`; they are
merged into `predictions_<n>.json` when the workers stop, and on `--continue`
if a crash left them behind.

`metrics_<n>.json` maps each evaluator (`exact_match`, `llm_judge@gpt4o`, …) to
its summary (`score_all`, `score_answered`, counts, per question type when the
run has both) and a score for every question.

`summary.json` holds:
- `status`: `running`, `completed`, `incomplete` (some questions have no prediction)
  or `interrupted`,
- the run's settings: pipeline, benchmark, selection, question IDs, repeats, evaluators,
- a hash of the benchmark file and the pipeline's commit (and whether it had local changes),
- each session (start or continue): command, start and end time, outcome,
- per repeat: question counts by `status`, latency and tokens (total and
  average/min/max per question), and each evaluator's summary,
- the average of each evaluator's scores over the repeats.

`scores.csv` is built from `summary.json` whenever it is written, for reading in
a spreadsheet. Columns: `repeat`, the status counts, `latency_avg_s`,
`latency_max_s`, token totals and averages, then `<evaluator>.score_all` and
`<evaluator>.score_answered`, and `<evaluator>.<question type>.score_…` when the
run has both question types. With more than one repeat, a last row named
`average` holds the mean of each column. If the file is open in Excel when the
run ends, it can't be replaced; the run warns and goes on, and `ise-vqa score`
rewrites it later.

`resources.csv` gets a row every `run.resource_interval_s` seconds (in
`configs/config.yaml`; default 2, 0 turns it off) while adapter workers run, so it
can be followed live. `--continue` adds to it.
- `model_calls`, `model_cost_usd`: totals of the run so far, over all repeats and
  sessions, so the last row has the run's cost. It is what the provider reports per
  call (OpenRouter does), failed questions included. Adapters log it with
  `job.record_cost(usd)`, to `artifacts/repeat_<n>/model_costs_w<k>.jsonl`. Empty if the
  provider or adapter doesn't report it. Evaluators' model calls aren't included.
- `pipeline_*`: the adapter workers and every process they start. CPU is in cores
  (2.5 = two and a half cores busy).
- `machine_*`: everything on the machine, and its limits. In a container, the
  container's own use and limits.
- `gpu<n>_*`: everything on that GPU, including other programs such as a model
  server. Left out without `nvidia-smi`.

Short peaks between two samples are missed. If a run is continued on a machine with
other GPUs, its samples go in `resources_2.csv`.

The console shows only progress and the final scores; details go to `logs/run.log`.
