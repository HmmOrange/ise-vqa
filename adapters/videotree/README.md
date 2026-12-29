# VideoTree adapter

[VideoTree: Adaptive Tree-based Video Representation for LLM Reasoning on Long Videos](https://arxiv.org/abs/2405.19209)
(Wang et al., CVPR 2025), submodule `pipelines/videotree` (github.com/Ziyang412/VideoTree).
See the docstring in `adapter.py` for exactly what the adapter does.

VideoTree clusters EVA-CLIP-8B frame features into a tree, asks the LLM which clusters matter
(breadth), splits the relevant ones further (depth), then answers from the captions of the
chosen frames. **It does not caption frames itself.** It reads LLoVi's precomputed
LaViLa captions (README: "Download data.zip from the File LLoVi provided"; `util.py` default
`lavila_subset.json`) and picks captions by frame index.

> **Model change.** At the project owner's request, `configs/pipelines/videotree.yaml` uses
> `or-qwen3.6-35b-a3b` instead of upstream's `gpt-4-1106`.
>
> **LLM client.** Upstream `get_model()` calls `GPT(args.api_key, model_name, temperature)`,
> but `GPT.__init__` takes `(model_name, temperature)`, so upstream stops with a `TypeError`
> before the first question. The project owner allowed the adapter to call
> `GPT(model_name, temperature)` itself (2026-12-29). Nothing in `pipelines/` is changed.
>
> Results are a VideoTree variant and are not comparable to the paper's numbers.

## Benchmarks: EgoSchema only

The released code runs EgoSchema only:

- The README says NExT-QA and IntentQA scripts "will be incorporated in the future". The paper's
  NExT-QA captions (CogAgent) and hyper-parameters (8, 3, 2, 3) have no code.
- The NExT-QA prompts in `prompts.py` can't drive the breadth step: `next_rel` post-processes
  the reply with `first_char_as_answer` (an int), and `adaptive_breath_expansion.py` then calls
  `.count(3)` on it. `PromptTemplate.fill` also selects captions by splitting on LaViLa's
  `#C`/`#O` markers, which LLaVA captions don't have, so the prompt would get no captions.

## Setup

```bash
git submodule update --init pipelines/videotree
bash adapters/videotree/setup_env.sh    # .venv, patched kmeans_pytorch, LLoVi's data.zip in pipelines/videotree/data
# 1 fps frames + EVA-CLIP-8B features with upstream's data_extraction scripts (GPU, ~17 GB):
pipelines/videotree/.venv/bin/python adapters/videotree/prepare_features.py --benchmark egoschema --subset subset --limit 100
```

Features go to `pipelines/videotree/cache/egoschema/features/<video>.pt`, frames to
`.../frames/<video>/<n>.jpg`. `prepare_features.py` runs upstream's `extract_images.py` and
`extract_features.py` unchanged except for their `/path/to/...` placeholders.

## Run

```bash
uv run ise-vqa run --pipeline videotree --benchmark egoschema --subset subset --limit 100
```

Two to four LLM calls per question (breadth rounds, then the answer). k-means runs on `cuda:0`.

## Upstream behaviour kept as it is

- **Answer default:** `update_pred_response` returns 0 (option A) when the reply has no
  `prediction: X`. The adapter keeps upstream's answer and sets `meta.upstream_default_pred`.
- **Few-shot leak:** the QA prompt includes 6 EgoSchema subset examples *with their answers*
  (`few_shot_6.json`). For those 6 questions the prompt contains the answer; the adapter sets
  `meta.fewshot_includes_this_question`.
- **Caption indexing:** `fill()` takes caption `i - 1` for tree frame `i` and drops frame 0.
- **Breadth step:** if the relevance reply has no `frame relevance: [...]`,
  `update_relevance_response` raises `UnboundLocalError`; the question is recorded as
  `pipeline_error`.
- `GPT.get_response` retries forever on connection, rate-limit and timeout errors, and returns
  `None` on a `BadRequestError` (recorded as `unparsed`).
- k-means starts from random centres and upstream sets no seed, so reruns can choose different frames.
