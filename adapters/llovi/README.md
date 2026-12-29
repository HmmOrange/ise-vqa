# LLoVi adapter

[A Simple LLM Framework for Long-Range Video Question-Answering](https://arxiv.org/abs/2312.17235)
(Zhang et al., EMNLP 2024), submodule `pipelines/llovi` (github.com/CeeZh/LLoVi). The adapter
calls the upstream code without changes; see the docstring in `adapter.py` for exactly what it does.

LLoVi is a two-stage method: a captioner describes the video every second, then an LLM answers
from the captions. **The repository ships only the second stage.** The captions come as
precomputed files in the authors' `data.zip`; there is no captioning code.

> **Model change.** At the project owner's request, `configs/pipelines/llovi.yaml` uses
> `or-qwen3.6-35b-a3b` instead of upstream's `gpt-3.5-turbo-0613`.
>
> **Caption change on NExT-QA.** At the project owner's request, NExT-QA uses captions from
> LLaVA-1.6-vicuna-7B (`scripts/captioner/caption_llava_next.py`) instead of the authors'
> LLaVA-1.5-13B file, so LLoVi and VideoTree read the same captions.
>
> Results are an LLoVi variant and are not comparable to the paper's numbers.

## Benchmarks

| Benchmark | Captions | Upstream setting |
|---|---|---|
| EgoSchema (multiple choice) | `data/egoschema/lavila_subset.json`, LaViLa, 1 fps, 180 per video (authors') | README "standard": `qa_standard`, every caption |
| NExT-QA (multiple choice) | `data/captions/nextqa/llava-v1.6-vicuna-7b_fps1.json` (this repo) | README "NeXT-QA": `qa_next`, every 2nd caption |

Open-ended questions and traffic aren't supported: upstream has no open-ended prompt for these
datasets, and there are no traffic captions.

## Setup

```bash
git submodule update --init pipelines/llovi
bash adapters/llovi/setup_env.sh      # pipelines/llovi/.venv + the authors' data.zip in pipelines/llovi/data
```

For NExT-QA, make the captions first (GPU, about 15 GB):

```bash
bash scripts/captioner/setup_env.sh
scripts/captioner/.venv/bin/python scripts/captioner/caption_llava_next.py --benchmark nextqa --subset val_mc_first100
```

## Run

```bash
uv run ise-vqa run --pipeline llovi --benchmark egoschema --subset subset --limit 100
uv run ise-vqa run --pipeline llovi --benchmark nextqa --subset val_mc_first100
```

One LLM call per question; no GPU.

## Upstream behaviour kept as it is

- `eval.py` imports `eval_videomme`, which the repository doesn't contain, so upstream
  `main.py` stops at import. The adapter doesn't need `eval.py` (ise-vqa scores the run).
- `GPT.get_response` retries forever on connection, rate-limit and timeout errors. On a
  `BadRequestError` it replaces the prompt with "Randomly return one letter from A, B, C, D."
  The adapter keeps this and sets `meta.upstream_badrequest_fallback` when it happens.
- Answers are read with `first_char_as_answer`: the reply's first character must be A–E,
  otherwise upstream returns -1, which is recorded as `unparsed`.
- The two EgoSchema caption files (`lavila_subset.json`, `lavila_fullset.json`) have different
  captions for the same videos. The README's subset commands use `lavila_subset.json`.
