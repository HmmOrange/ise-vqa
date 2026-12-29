"""LLoVi adapter (Zhang et al., EMNLP 2024), pipelines/llovi (github.com/CeeZh/LLoVi).

Runs inside pipelines/llovi/.venv (adapters/llovi/setup_env.sh). For each question it does
what upstream main.py does for one dataset item:

    dataset item -> prompter.fill(...) -> model.forward(prompter.head, prompt) -> pred

using upstream's own dataset.py, prompts.py and model.GPT, with nothing changed. The
adapter only:
- writes the job's questions (without answers) as the annotation file upstream reads
  (EgoSchema: {q_uid: {question, option 0..4}}; NExT-QA: val.csv's columns) and gives
  upstream the caption file and durations from the benchmark's params;
- points model.GPT's OpenAI client at the profile's server (base_url, api_key, extra_body)
  and uses the profile's model name: upstream's get_model() only accepts names containing
  "gpt" or "Llama", so the adapter builds model.GPT itself (same class, same arguments);
- records tokens and cost, and keeps upstream's raw reply.

Not imported: upstream eval.py (scoring is done by ise-vqa's evaluators; it also imports an
eval_videomme module the repo doesn't ship). Upstream's GPT.get_response retries on API
errors and, on a BadRequestError, asks the model to "Randomly return one letter": that is
upstream behaviour and is kept; the adapter flags it in meta when it happens.

Params (configs/pipelines/llovi.yaml), per benchmark under `benchmarks.<name>`:
  data_path, duration_path   caption / duration files, relative to pipelines/llovi or the repo root
  prompt_type, caption_every, fps, temperature, num_words_in_sum, fewshot_example_path
"""

import csv
import json
import os
import sys

import adapter_kit as kit

UPSTREAM_DATASETS = {"egoschema": "egoschema", "nextqa": "nextqa"}
LETTERS = "ABCDE"
RANDOM_LETTER = "Randomly return one letter from A, B, C, D."


class LLoViAdapter(kit.Adapter):
    def setup(self, job):
        self.job = job
        self.root = str(job.pipeline_root)
        self.repo = os.path.dirname(os.path.dirname(self.root))
        sys.path.insert(0, self.root)
        import util
        import dataset as upstream_dataset
        import prompts as upstream_prompts
        import model as upstream_model
        self.util = util
        self.upstream_dataset = upstream_dataset
        self.upstream_model = upstream_model
        self.factory = upstream_prompts.PromptFactory()

        profile = job.model("llm")
        if not profile.get("model") or not profile.get("base_url"):
            raise RuntimeError("The llm model profile needs 'model' and 'base_url'")
        self.profile = profile
        self.usage = Usage(job.record_cost)
        self.benchmarks = job.params.get("benchmarks") or {}
        self.items = {}  # (benchmark, upstream key) -> dataset item
        self.models = {}  # benchmark -> (args, prompter, model)
        by_benchmark = {}
        for q in job.questions:
            by_benchmark.setdefault(_benchmark(q), []).append(q)
        for name, questions in by_benchmark.items():
            self._build(name, questions)

    # ------------------------------------------------------------------ setup helpers

    def _path(self, value):
        """A params path: as given if absolute, else under pipelines/llovi, else under the repo root."""
        if not value:
            return ""
        if os.path.isabs(value):
            return value
        local = os.path.join(self.root, value)
        return local if os.path.exists(local) else os.path.join(self.repo, value)

    def _build(self, name, questions):
        if name not in UPSTREAM_DATASETS or name not in self.benchmarks:
            raise RuntimeError("LLoVi is configured for %s, not %r" % (sorted(self.benchmarks), name))
        params = self.benchmarks[name]
        anno_dir = os.path.join(str(self.job.artifacts_dir), "llovi_anno_w%d" % self.job.worker)
        os.makedirs(anno_dir, exist_ok=True)
        if name == "egoschema":
            anno_path = os.path.join(anno_dir, "egoschema_anno.json")
            _write_egoschema_anno(anno_path, questions)
        else:
            anno_path = os.path.join(anno_dir, "nextqa_anno.csv")
            _write_nextqa_anno(anno_path, questions)

        argv = [
            "llovi",
            "--dataset", UPSTREAM_DATASETS[name],
            "--data_path", self._path(params["data_path"]),
            "--anno_path", anno_path,
            "--duration_path", self._path(params["duration_path"]),
            "--output_base_path", anno_dir,
            "--output_filename", "unused.json",
            "--model", str(self.profile["model"]),
        ]
        for key in ("prompt_type", "caption_every", "fps", "temperature", "num_words_in_sum", "fewshot_example_path"):
            if key in params and params[key] is not None:
                value = params[key]
                if key == "fewshot_example_path":
                    value = self._path(value)
                argv += ["--" + key, str(value)]
        old_argv = sys.argv
        sys.argv = argv
        try:
            args = self.util.parse_args()
        finally:
            sys.argv = old_argv

        data = self.upstream_dataset.get_dataset(args)
        for item in data:
            self.items[(name, str(item[data.ukey]))] = item
        prompter = self.factory.get(args.prompt_type)
        # upstream get_model(args) for a 'gpt' name: GPT(args.api_key, args.model, args.temperature)
        llm = self.upstream_model.GPT("unused", args.model, args.temperature)
        llm.client = Client(self.profile, self.usage)
        llm.set_post_process_fn(prompter.post_process_fn)
        self.models[name] = (args, prompter, llm)

    # ------------------------------------------------------------------ per question

    def answer(self, question):
        name = _benchmark(question)
        args, prompter, llm = self.models[name]
        key = _upstream_key(name, question)
        item = self.items.get((name, key))
        if item is None:
            raise ValueError("LLoVi has no captions for this question's video (%s) in %s" % (key, args.data_path))
        # upstream main.py, one loop iteration
        clip_length = int(1 / args.fps) if args.fps < 1 else 1 / args.fps
        clip_length *= args.caption_every
        few_shot_examples = self.util.build_fewshot_examples(args.fewshot_example_path, args.data_path)
        prompt = prompter.fill(**item, fps=args.fps, clip_length=clip_length, caption_every=args.caption_every,
                               num_words=args.num_words_in_sum, examplars=few_shot_examples)
        self.usage.reset()
        pred, info = llm.forward(prompter.head, prompt)
        meta = {"upstream_pred": pred, "num_captions_in_prompt": item["narration"].count("\n") + 1}
        if self.usage.random_fallback:
            meta["upstream_badrequest_fallback"] = True
        prediction = pred if isinstance(pred, int) and 0 <= pred < len(LETTERS) else None
        return kit.Answer(raw_output=info.get("response"), prediction=prediction, tokens=self.usage.tokens(), meta=meta)


# ---------------------------------------------------------------------- annotations

def _benchmark(question):
    return os.path.dirname(question["video"]) or "videos"


def _video_id(question):
    return os.path.splitext(os.path.basename(question["video"]))[0]


def _meta(question):
    meta = question.get("meta") or {}
    return meta if isinstance(meta, dict) else {}


def _nextqa_qid(question):
    # normalized original_id: "mc_<video>_<qid>"
    return str(question["original_id"]).rsplit("_", 1)[1]


def _upstream_key(name, question):
    if name == "egoschema":
        return str(question["original_id"])
    return "%s_%s" % (_video_id(question), _nextqa_qid(question))


def _options(question, n=5):
    options = list(question.get("options") or [])
    if len(options) != n:
        raise ValueError("LLoVi handles exactly %d options; question %s has %d" % (n, question["id"], len(options)))
    return options


def _write_egoschema_anno(path, questions):
    anno = {}
    for q in questions:
        options = _options(q)
        entry = {"q_uid": str(q["original_id"]), "question": q["question"]}
        for i, option in enumerate(options):
            entry["option %d" % i] = option
        anno[str(q["original_id"])] = entry  # no "truth": upstream then uses -1
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(anno, handle, ensure_ascii=False)


def _write_nextqa_anno(path, questions):
    columns = ["video", "frame_count", "width", "height", "question", "answer", "qid", "type", "a0", "a1", "a2", "a3", "a4"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for q in questions:
            if q["type"] != "multiple_choice":
                raise ValueError("LLoVi answers multiple-choice questions only")
            options = _options(q)
            row = {"video": _video_id(q), "frame_count": "", "width": "", "height": "", "question": q["question"],
                   "answer": -1, "qid": _nextqa_qid(q), "type": _meta(q).get("category", "")}
            for i, option in enumerate(options):
                row["a%d" % i] = option
            writer.writerow(row)


# ---------------------------------------------------------------------- model client

class Usage(object):
    def __init__(self, record_cost):
        self.record_cost = record_cost
        self.reset()

    def reset(self):
        self.input = self.output = 0
        self.seen = False
        self.random_fallback = False

    def add(self, usage):
        self.seen = True
        self.input += int(usage.get("prompt_tokens") or 0)
        self.output += int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            self.record_cost(usage["cost"])

    def tokens(self):
        return {"input": self.input, "output": self.output} if self.seen else None


class Client(object):
    """Stands in for model.GPT's OpenAI() client: same chat.completions.create, sent to the profile's server."""

    def __init__(self, profile, usage):
        from openai import OpenAI
        self._client = OpenAI(base_url=str(profile["base_url"]), api_key=str(profile.get("api_key") or "EMPTY"),
                              timeout=float(profile.get("timeout_seconds") or 600), max_retries=0)
        self._extra_body = profile.get("extra_body") or None
        self._usage = usage
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        messages = kwargs.get("messages") or []
        if messages and messages[-1].get("content") == RANDOM_LETTER:
            self._usage.random_fallback = True
        if self._extra_body:
            kwargs["extra_body"] = self._extra_body
        response = self._client.chat.completions.create(**kwargs)
        usage = response.usage.model_dump() if getattr(response, "usage", None) is not None else None
        if usage:
            self._usage.add(usage)
        return response


if __name__ == "__main__":
    kit.main(LLoViAdapter())
