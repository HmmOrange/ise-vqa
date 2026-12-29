"""VideoTree adapter (Wang et al., CVPR 2025), pipelines/videotree (github.com/Ziyang412/VideoTree).

Runs inside pipelines/videotree/.venv (adapters/videotree/setup_env.sh) and needs the frame
features from adapters/videotree/prepare_features.py. Upstream runs three scripts one after
the other over a whole dataset, passing JSON files between them; the adapter does the same
three steps for one question at a time, with upstream's own functions and prompts:

  1. adaptive_breath_expansion.py (scripts/breath_expansion.sh): k-means over the frame
     features, cap_score prompt, widen until enough clusters score 3 (the loop body of launch()).
  2. depth_expansion.py: hierarchical_clustering_with_external_primary(..., 4, 4) and
     find_closest_points_in_temporal_order_subsub() on step 1's clusters and relevance.
  3. main_qa.py (scripts/egoschema_qa.sh): qa_standard prompt with the 6 few-shot examples
     on the captions of step 2's frames.

The adapter only:
- writes the job's questions (without answers) as the annotation file upstream reads and
  gives upstream the caption file, durations and feature folder from params;
- builds the LLM itself, as the project owner allowed (2026-12-29): upstream get_model()
  calls GPT(args.api_key, model, temperature) but GPT.__init__ takes (model, temperature),
  so upstream stops with a TypeError before the first question. The adapter calls
  GPT(model, temperature) and points the module-level `openai` client GPT uses at the
  profile's server (base_url, api_key, extra_body);
- records tokens and cost, keeps every raw reply, and flags in meta where upstream's own
  post-processing substitutes an answer (update_pred_response returns 0, i.e. "A", when the
  reply has no "prediction: X"), and when a few-shot example is the question itself.

EgoSchema only: the repository has no NExT-QA scripts ("will incorporate ... in the
future"), and its NExT-QA prompts can't drive step 1 (see adapters/videotree/README.md).
"""

import json
import os
import re
import sys

import adapter_kit as kit

LETTERS = "ABCDE"
PREDICTION = re.compile(r"prediction: ([A-E])", re.IGNORECASE)


class VideoTreeAdapter(kit.Adapter):
    def setup(self, job):
        self.job = job
        self.root = str(job.pipeline_root)
        self.repo = os.path.dirname(os.path.dirname(self.root))
        os.chdir(self.root)
        sys.path.insert(0, self.root)
        import torch
        import util
        import dataset as upstream_dataset
        import prompts as upstream_prompts
        import model as upstream_model
        import adaptive_breath_expansion as breadth
        import depth_expansion as depth
        from kmeans_pytorch import kmeans
        self.torch = torch
        self.util = util
        self.breadth = breadth
        self.depth = depth
        self.kmeans = kmeans

        params = job.params
        benchmarks = params.get("benchmarks") or {}
        names = sorted({_benchmark(q) for q in job.questions})
        if names != ["egoschema"] or "egoschema" not in benchmarks:
            raise RuntimeError("VideoTree's released code runs EgoSchema only; this job has %s" % names)
        self.params = benchmarks["egoschema"]
        self.features_dir = self._path(self.params["frame_feat_path"])

        profile = job.model("llm")
        if not profile.get("model") or not profile.get("base_url"):
            raise RuntimeError("The llm model profile needs 'model' and 'base_url'")
        self.usage = Usage(job.record_cost)
        upstream_model.openai = OpenAIModule(profile, self.usage)

        anno_dir = os.path.join(str(job.artifacts_dir), "videotree_anno_w%d" % job.worker)
        os.makedirs(anno_dir, exist_ok=True)
        anno_path = os.path.join(anno_dir, "egoschema_anno.json")
        _write_egoschema_anno(anno_path, job.questions)
        common = [
            "--dataset", "egoschema",
            "--data_path", self._path(self.params["data_path"]),
            "--anno_path", anno_path,
            "--duration_path", self._path(self.params["duration_path"]),
            "--output_base_path", anno_dir,
            "--model", str(profile["model"]),
        ]
        step1 = self.params.get("breadth") or {}
        step3 = self.params.get("qa") or {}
        self.args1 = self._parse(common + ["--output_filename", "relevance_score.json",
                                           "--frame_feat_path", self.features_dir] + _flags(step1))
        qa_flags = dict(step3)
        if qa_flags.get("fewshot_example_path"):
            qa_flags["fewshot_example_path"] = self._path(qa_flags["fewshot_example_path"])
        self.args3 = self._parse(common + ["--output_filename", "standard_qa.json"] + _flags(qa_flags))
        depth_params = self.params.get("depth") or {}
        self.num_subclusters = int(depth_params.get("num_subclusters", 4))
        self.num_subsubclusters = int(depth_params.get("num_subsubclusters", 4))

        data = upstream_dataset.get_dataset(self.args3)
        self.items = {str(item[data.ukey]): item for item in data}
        factory = upstream_prompts.PromptFactory()
        self.prompter1 = factory.get(self.args1.prompt_type)
        self.prompter3 = factory.get(self.args3.prompt_type)
        # what get_model() means to build for a 'gpt' model name, with GPT's own signature
        self.llm1 = upstream_model.GPT(self.args1.model, self.args1.temperature)
        self.llm3 = upstream_model.GPT(self.args3.model, self.args3.temperature)
        self.fewshot_ids = set()
        if self.args3.fewshot_example_path:
            with open(self.args3.fewshot_example_path, encoding="utf-8") as handle:
                self.fewshot_ids = set(json.load(handle))

    def _path(self, value):
        if not value:
            return ""
        if os.path.isabs(value):
            return value
        local = os.path.join(self.root, value)
        return local if os.path.exists(local) else os.path.join(self.repo, value)

    def _parse(self, argv):
        old = sys.argv
        sys.argv = ["videotree"] + [str(a) for a in argv]
        try:
            return self.util.parse_args()
        finally:
            sys.argv = old

    # ------------------------------------------------------------------ per question

    def answer(self, question):
        uid = str(question["original_id"])
        item = self.items.get(uid)
        if item is None:
            raise ValueError("VideoTree has no captions for video %s" % uid)
        feature_file = os.path.join(self.features_dir, uid + ".pt")
        if not os.path.isfile(feature_file):
            raise ValueError("No frame features for %s: run adapters/videotree/prepare_features.py" % uid)
        self.usage.reset()
        meta = {}

        # ---- step 1: adaptive breadth expansion (adaptive_breath_expansion.launch, loop body)
        args = self.args1
        prompter = self.prompter1
        model = self.llm1
        model.set_post_process_fn(prompter.post_process_fn)
        tree_node = [0]
        max_cluster_num = args.max_cluster_num
        cluster_num = args.init_cluster_num
        iter_threshold = args.iter_threshold
        adaptive_rate = args.default_adpative_rate
        clip_length = int(1 / args.fps) if args.fps < 1 else 1 / args.fps
        few_shot_examples = self.util.build_fewshot_examples(args.fewshot_example_path, args.data_path)
        frame_feats = self.breadth.load_frame_features(uid, args.frame_feat_path)
        rounds = []
        while True:
            cluster_ids_x, cluster_centers = self.kmeans(X=frame_feats, num_clusters=cluster_num, distance='cosine',
                                                         device=self.torch.device('cuda:0'))
            cluster_ids_x = cluster_ids_x.to('cuda')
            cluster_centers = cluster_centers.to('cuda')
            closest_points_idx_per_cluster = self.breadth.find_closest_points_per_cluster(frame_feats, cluster_ids_x, cluster_centers)
            if closest_points_idx_per_cluster is None:
                continue
            tree_node = sorted([value for sublist in closest_points_idx_per_cluster.values() for value in sublist])
            cluster_ids_x = cluster_ids_x.tolist()
            model.set_post_process_fn(prompter.post_process_fn)
            prompt = prompter.fill(**item, fps=args.fps, clip_length=clip_length, num_words=args.num_words_in_sum,
                                   examplars=few_shot_examples, loc_pred=tree_node)
            pred, info = model.forward(prompter.head, prompt)
            rounds.append({"num_clusters": cluster_num, "tree_node": tree_node, "response": info.get("response"), "relevance": pred})
            frame_relevance = pred
            high_relevance_frame_num = frame_relevance.count(3)
            if high_relevance_frame_num < iter_threshold:
                if cluster_num < max_cluster_num:
                    cluster_num = cluster_num * adaptive_rate
                else:
                    break
            else:
                break
        relevance_scores = pred
        meta["breadth_rounds"] = rounds

        # ---- step 2: relevance-based depth expansion (depth_expansion.depth_expansion, loop body)
        img_feats = self.depth.load_image_features(uid, self.features_dir).cpu()
        clusters_info = self.depth.hierarchical_clustering_with_external_primary(
            img_feats, cluster_ids_x, relevance_scores,
            num_subclusters=self.num_subclusters, num_subsubclusters=self.num_subsubclusters)
        sorted_values = self.depth.find_closest_points_in_temporal_order_subsub(img_feats, clusters_info, relevance_scores)
        meta["tree_frames"] = sorted_values

        # ---- step 3: LLM reasoning (main_qa.launch, loop body)
        args = self.args3
        prompter = self.prompter3
        model = self.llm3
        clip_length = int(1 / args.fps) if args.fps < 1 else 1 / args.fps
        few_shot_examples = self.util.build_fewshot_examples(args.fewshot_example_path, args.data_path)
        model.set_post_process_fn(prompter.post_process_fn)
        prompt = prompter.fill(**item, fps=args.fps, clip_length=clip_length, num_words=args.num_words_in_sum,
                               examplars=few_shot_examples, loc_pred=sorted_values)
        pred, info = model.forward(prompter.head, prompt)
        raw = info.get("response")

        meta["upstream_pred"] = pred
        if isinstance(raw, str) and not PREDICTION.search(raw):
            meta["upstream_default_pred"] = "no 'prediction: X' in the reply; upstream's update_pred_response returns 0"
        if uid in self.fewshot_ids:
            meta["fewshot_includes_this_question"] = True
        prediction = pred if isinstance(pred, int) and 0 <= pred < len(LETTERS) else None
        return kit.Answer(raw_output=raw, prediction=prediction, tokens=self.usage.tokens(), meta=meta)


# ---------------------------------------------------------------------- helpers

def _benchmark(question):
    return os.path.dirname(question["video"]) or "videos"


def _flags(params):
    argv = []
    for key, value in params.items():
        if value is not None:
            argv += ["--" + key, str(value)]
    return argv


def _write_egoschema_anno(path, questions):
    anno = {}
    for q in questions:
        options = list(q.get("options") or [])
        if len(options) != 5:
            raise ValueError("VideoTree handles exactly 5 options; question %s has %d" % (q["id"], len(options)))
        entry = {"q_uid": str(q["original_id"]), "question": q["question"]}
        for i, option in enumerate(options):
            entry["option %d" % i] = option
        anno[str(q["original_id"])] = entry  # no "truth": upstream then uses -1
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(anno, handle, ensure_ascii=False)


class Usage(object):
    def __init__(self, record_cost):
        self.record_cost = record_cost
        self.reset()

    def reset(self):
        self.input = self.output = self.calls = 0

    def add(self, usage):
        self.calls += 1
        self.input += int(usage.get("prompt_tokens") or 0)
        self.output += int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            self.record_cost(usage["cost"])

    def tokens(self):
        return {"input": self.input, "output": self.output} if self.calls else None


class OpenAIModule(object):
    """Stands in for the `openai` module inside upstream model.py: openai.chat.completions.create
    goes to the profile's server; everything else (the exception classes) is the real module."""

    def __init__(self, profile, usage):
        import openai
        self._openai = openai
        self._client = openai.OpenAI(base_url=str(profile["base_url"]), api_key=str(profile.get("api_key") or "EMPTY"),
                                     timeout=float(profile.get("timeout_seconds") or 600), max_retries=0)
        self._extra_body = profile.get("extra_body") or None
        self._usage = usage
        self.chat = self
        self.completions = self

    def __getattr__(self, name):
        return getattr(self._openai, name)

    def create(self, **kwargs):
        if self._extra_body:
            kwargs["extra_body"] = self._extra_body
        response = self._client.chat.completions.create(**kwargs)
        if getattr(response, "usage", None) is not None:
            self._usage.add(response.usage.model_dump())
        return response


if __name__ == "__main__":
    kit.main(VideoTreeAdapter())
