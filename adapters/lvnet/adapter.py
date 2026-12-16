"""Adapter for LVNet (Park et al., EACL 2026): https://github.com/jongwoopark7978/LVNet

"Too Many Frames, Not All Useful: Efficient Strategies for Long-Form Video QA".
Runs in LVNet's environment (see README.md), with pipelines/lvnet as the working
directory. For each question it runs the upstream stages in the upstream order,
with upstream's hyper-parameters (config/config.py, scripts/create_caption.sh,
scripts/eval_ES.sh):

  1. temporalSceneClustering.py   900 frames -> scenes -> ~280 frames  (ResNet-18)
  2. coarseKeyframeDetector.py    -> 32 keyframes matched to keywords   (CLIPpy)
  3. fineKeyframeDetector.py      -> 12 keyframes, chosen by the VLM on 4 grids of 8
     + src/refine.py
  4. VLM_stage.py                 one caption per keyframe              (VLM, temp 0)
  5. LLM_stage.py                 answer from the 12 captions           (LLM, temp 0.0)

What the adapter does besides calling upstream:
- Frames. Upstream ships no frame extraction; it expects 900 JPEGs per video named
  <prefix>_<seconds>_<milliseconds>.jpg under <img_folder>/<q_uid>/. The adapter makes
  them with ffmpeg: `num_frames` frames sampled uniformly over the video, named
  image_<s>_<ms>.jpg (ms zero-padded to 3 digits), cached in <frames_dir>/<benchmark>/<q_uid>/.
- Paths. config/config.py holds placeholder paths ("your_path"); the adapter sets them
  to a folder per question in the run's artifacts, and points the frame paths at the cache.
- Model endpoint. Upstream posts every model call to https://api.openai.com/v1/chat/completions
  (src/run_gpt.py). The adapter sends those requests to the `llm` model profile's
  base_url instead, with its api_key, model name and extra_body; the request upstream
  builds (prompts, images, max_tokens, temperature) is not changed.
  ! The paper uses GPT-4o; with any other profile the results are a variant, not a
    reproduction. The project owner asked for this (or-glm-5.3-flash), see configs/pipelines/lvnet.yaml.
- GPU memory: upstream runs every stage as a separate process; here they share one, so the
  adapter frees the GPU memory after each stage. The computation is not changed.
- Tokens: read from each response's `usage`, summed per question. If `usage` has a `cost`
  (OpenRouter), it is logged per call for resources.csv.
- Keywords: upstream ships the per-question keywords for EgoSchema only
  (keywords/Keyword_500questions.jsonl, Keyword_4531questions.json, made with GPT-4).
  Those of other benchmarks are made beforehand with make_keywords.py (`keywords_files`).
  Questions without keywords fail with an error (upstream would skip them silently).
- The answer: LLM_stage asks for JSON {"selection": <option number>, "reasons": ...};
  the "selection" number is the prediction. Anything else is unparsed.

The same adapter runs pipelines/lvnet_oe, our variant of LVNet that accepts open-ended questions
(configs/pipelines/lvnet_oe.yaml). There LLM_stage asks for {"answer": <text>, "reasons": ...}, and
the "answer" text is the prediction. Upstream's LVNet refuses open-ended questions.

Notes from upstream that stay as they are:
- run_gpt retries a failed request forever, waiting 60 s between tries. If the model
  server is down, the run waits instead of failing.
- The system prompt of every model call is the EgoSchema answering prompt, also for
  keyframe selection and captioning.

params (configs/pipelines/lvnet.yaml):
  num_frames:    frames extracted per video (upstream: 900)
  frames_dir:    frame cache, relative to the pipeline folder (default: cache/frames)
  checkpoint:    CLIPpy checkpoint (default: checkpoints/clippy_5k.pt)
  num_kf:        captions per question (upstream: 12)
  vlm_temp:      captioning temperature (upstream create_caption.sh: 0)
  llm_temp:      answering temperature (upstream eval_ES.sh: 0.0)
  keywords_files: more keyword files, relative to this folder (default: none)
  ffmpeg, ffprobe: commands (default: ffmpeg, ffprobe)
models:
  llm: OpenAI-compatible profile used for every model call (upstream: gpt-4o)
"""

import argparse
import gc
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import threading
import time

import adapter_kit as kit

OPENAI_URL = "https://api.openai.com/v1"
NUM_OPTIONS = 5  # upstream reads 'option 0' .. 'option 4'
SELECTION = re.compile(r'"selection"\s*:\s*"?\s*(\d+)')

ANSWER = re.compile(r'"answer"\s*:\s*(?:("(?:[^"\\]|\\.)*")|(-?\d+(?:\.\d+)?))')


class LVNetAdapter(kit.Adapter):
    def setup(self, job):
        self.job = job
        self.root = str(job.pipeline_root)
        params = job.params
        self.num_frames = int(params.get("num_frames", 900))
        self.frames_dir = self._abs(params.get("frames_dir", os.path.join("cache", "frames")))
        self.checkpoint = self._abs(params.get("checkpoint", os.path.join("checkpoints", "clippy_5k.pt")))
        self.num_kf = int(params.get("num_kf", 12))
        self.vlm_temp = params.get("vlm_temp", 0)
        self.llm_temp = params.get("llm_temp", 0.0)
        self.ffmpeg = str(params.get("ffmpeg", "ffmpeg"))
        self.ffprobe = str(params.get("ffprobe", "ffprobe"))
        if not os.path.isfile(self.checkpoint):
            raise RuntimeError("CLIPpy checkpoint not found at %s (see adapters/lvnet/README.md)" % self.checkpoint)

        profile = job.model("llm")
        self.model = str(profile.get("model") or "")
        self.api_key = str(profile.get("api_key") or "EMPTY")
        if not self.model or not profile.get("base_url"):
            raise RuntimeError("The llm model profile needs 'model' and 'base_url'")
        self.base_url = str(profile["base_url"]).rstrip("/")
        self.extra_body = profile.get("extra_body") or {}

        sys.path.insert(0, self.root)
        from config import config as cfg  # upstream config/config.py
        import src.run_gpt as run_gpt
        import coarseKeyframeDetector
        import fineKeyframeDetector
        import VLM_stage
        import LLM_stage
        from src.refine import refine_answer
        self.cfg = cfg
        self.coarse = coarseKeyframeDetector
        self.fine = fineKeyframeDetector
        self.vlm_stage = VLM_stage
        self.llm_stage = LLM_stage
        self.refine_answer = refine_answer

        self.usage = Usage(job.record_cost)
        run_gpt.requests = Redirect(run_gpt.requests, self.base_url, self.api_key, self.extra_body, self.usage)
        self.keywords = self._load_keywords()

    # ------------------------------------------------------------------ per question

    def answer(self, question):
        options = question.get("options") or []
        open_ended = question["type"] == "open_ended"
        if open_ended and not hasattr(self.llm_stage, "_OPEN_ENDED_TEMPLATE"):
            raise ValueError("LVNet answers multiple-choice questions only; use the lvnet_oe pipeline")
        if not open_ended and len(options) != NUM_OPTIONS:
            raise ValueError("LVNet handles exactly %d options; this question has %d" % (NUM_OPTIONS, len(options)))
        q_uid = str(question["original_id"])
        if q_uid not in self.keywords:
            raise ValueError("No LVNet keywords for q_uid %s: make them with make_keywords.py" % q_uid)

        meta = {}
        benchmark = os.path.dirname(question["video"]) or "videos"
        img_folder = os.path.join(self.frames_dir, benchmark)
        start = time.perf_counter()
        meta["frames_extracted"] = self._extract_frames(str(self.job.video_path(question)), os.path.join(img_folder, q_uid))
        meta["frames_s"] = round(time.perf_counter() - start, 3)

        work = os.path.join(str(self.job.artifacts_dir), "lvnet", str(question["id"]))
        if os.path.isdir(work):
            shutil.rmtree(work)
        os.makedirs(work)
        meta["work_dir"] = os.path.relpath(work, str(self.job.artifacts_dir))
        line = {"q_uid": q_uid, "google_drive_id": (question.get("meta") or {}).get("google_drive_id") or "",
                "question": question["question"]}
        for index, option in enumerate(options):
            line["option %d" % index] = option
        _write_jsonl(os.path.join(work, "questions.jsonl"), [line])
        _write_jsonl(os.path.join(work, "keywords.jsonl"), [{"q_uid": q_uid, "Activity": self.keywords[q_uid]}])
        qa_data = {q_uid: dict((k, v) for k, v in line.items() if k != "google_drive_id")}
        with open(os.path.join(work, "qa_data.json"), "w", encoding="utf-8") as handle:
            json.dump(qa_data, handle)

        self._set_config(work, img_folder)
        self.usage.reset()
        timings, vram = {}, {}

        def stage(name, func):
            t0 = time.perf_counter()
            try:
                func()
            finally:
                timings[name] = round(time.perf_counter() - t0, 3)
                vram[name] = _release_gpu_memory()

        cfg = self.cfg
        stage("scene_clustering", lambda: runpy.run_path(os.path.join(self.root, "temporalSceneClustering.py"),
                                                         run_name="lvnet_temporalSceneClustering"))
        _require_lines(cfg.a_path, "temporal scene clustering")
        stage("coarse_keyframes", self.coarse.eval_model)
        _require_lines(cfg.answerpath, "coarse keyframe detection")
        stage("fine_keyframes", self.fine.eval_model)
        stage("refine", self.refine_answer)
        _require_lines(cfg.refine_output_path, "fine keyframe detection")

        self.vlm_stage.dict_api = {"api_key": self.api_key}
        vlm_dir = os.path.join(work, "vlm")
        stage("captions", lambda: self.vlm_stage.eval_model(argparse.Namespace(
            output_dir=vlm_dir, question_path=cfg.refine_output_path, gptmodel=self.model,
            num_kf=self.num_kf, temp=self.vlm_temp)))
        captions = os.path.join(vlm_dir, "egoschema", str(self.num_kf), os.path.basename(cfg.refine_output_path))
        _require_lines(captions, "captioning")

        self.llm_stage.dict_api = {"api_key": self.api_key}
        llm_dir = os.path.join(work, "llm")
        stage("answer", lambda: self.llm_stage.eval_model(argparse.Namespace(
            captions=captions, data=os.path.join(work, "qa_data.json"), per_vid_captions=self.num_kf,
            gptmodel=self.model, temperature=self.llm_temp, output_dir=llm_dir, job_name="run")))
        result_path = os.path.join(llm_dir, "egoschema", "run", os.path.basename(captions))
        results = _read_jsonl(result_path)
        if len(results) != 1:
            raise RuntimeError("LLM stage wrote %d answers, expected 1" % len(results))

        meta["stage_s"] = timings
        meta["stage_peak_vram_gib"] = vram
        meta["keyframe_timeline"] = results[0].get("timeline")
        raw = results[0].get("answer")
        return kit.Answer(raw_output=raw, prediction=_parse_answer(raw) if open_ended else _parse_selection(raw),
                          tokens=self.usage.tokens(), meta=meta)

    # ------------------------------------------------------------------ helpers

    def _abs(self, path):
        path = os.path.expanduser(str(path))
        return path if os.path.isabs(path) else os.path.normpath(os.path.join(self.root, path))

    def _load_keywords(self):
        keywords = {}
        for name in ("Keyword_500questions.jsonl", "Keyword_4531questions.json"):  # both are JSON lines
            for item in _read_jsonl(os.path.join(self.root, "keywords", name)):
                keywords.setdefault(item["q_uid"], item["Activity"])
        for name in self.job.params.get("keywords_files") or []:
            for item in _read_jsonl(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)):
                keywords[item["q_uid"]] = item["Activity"]
        return keywords

    def _set_config(self, work, img_folder):
        """Fill upstream config/config.py's placeholder paths; keep its hyper-parameters."""
        cfg = self.cfg
        # coarseKeyframeDetector rebuilds frame paths as base_dir + the last 4 path parts
        # (<frames folder>/<benchmark>/<q_uid>/<frame>.jpg), so base_dir is the frames folder's parent.
        cfg.base_dir = os.path.dirname(self.frames_dir)
        cfg.dict_api = {"api_key": self.api_key}
        cfg.f_path = os.path.join(work, "keywords.jsonl")
        cfg.q_path = os.path.join(work, "questions.jsonl")
        cfg.a_path = os.path.join(work, "1_scene_clustering.jsonl")
        cfg.img_folder = img_folder
        cfg.modelpath = self.checkpoint
        cfg.question_path = cfg.a_path
        cfg.answerpath = os.path.join(work, "2_coarse_keyframes.jsonl")
        cfg.concatdir = os.path.join(work, "concat")
        cfg.kf_vlm = self.model
        cfg.kf_question_path = cfg.answerpath
        cfg.kf_answer_path = os.path.join(work, "3_fine_keyframes.jsonl")
        cfg.refine_output_path = os.path.join(work, "4_refined.jsonl")

    def _extract_frames(self, video, folder):
        """num_frames frames sampled uniformly, as image_<s>_<ms>.jpg. Returns False if cached."""
        if os.path.isdir(folder) and len([f for f in os.listdir(folder) if f.endswith(".jpg")]) >= self.num_frames:
            return False
        duration = float(subprocess.check_output([
            self.ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video,
        ]).decode().strip())
        fps = self.num_frames / duration
        tmp = folder + ".part"
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        subprocess.check_call([
            self.ffmpeg, "-v", "error", "-nostdin", "-i", video, "-vf", "fps=%r" % fps,
            "-frames:v", str(self.num_frames), "-q:v", "2", os.path.join(tmp, "%06d.jpg"),
        ])
        frames = sorted(f for f in os.listdir(tmp) if f.endswith(".jpg"))
        for index, name in enumerate(frames):
            millis = int(round(index * 1000.0 / fps))
            os.rename(os.path.join(tmp, name), os.path.join(tmp, "image_%d_%03d.jpg" % (millis // 1000, millis % 1000)))
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        os.rename(tmp, folder)
        return True


class Usage(object):
    """Token counts of the model calls of one question (upstream calls from several threads)."""

    def __init__(self, record_cost=None):
        self.lock = threading.Lock()
        self.record_cost = record_cost
        self.reset()

    def reset(self):
        self.input = self.output = 0
        self.seen = False

    def add(self, usage):
        with self.lock:
            self.seen = True
            self.input += int(usage.get("prompt_tokens") or 0)
            self.output += int(usage.get("completion_tokens") or 0)
        if self.record_cost and usage.get("cost") is not None:
            self.record_cost(usage["cost"])

    def tokens(self):
        return {"input": self.input, "output": self.output} if self.seen else None


class Redirect(object):
    """Stands in for the `requests` module inside src/run_gpt.py: sends its OpenAI calls to the profile's server."""

    def __init__(self, requests_module, base_url, api_key, extra_body, usage):
        self._requests = requests_module
        self._base_url = base_url
        self._api_key = api_key
        self._extra_body = extra_body
        self._usage = usage

    def __getattr__(self, name):
        return getattr(self._requests, name)

    def post(self, url, headers=None, json=None, **kwargs):
        if url.startswith(OPENAI_URL):
            url = self._base_url + url[len(OPENAI_URL):]
            headers = dict(headers or {}, Authorization="Bearer %s" % self._api_key)
            json = dict(json or {}, **self._extra_body)
        response = self._requests.post(url, headers=headers, json=json, **kwargs)
        try:
            usage = response.json().get("usage")
        except ValueError:
            usage = None
        if usage:
            self._usage.add(usage)
        return response


def _release_gpu_memory():
    """Give the GPU memory of a finished stage back, as upstream does by ending the stage's
    process; otherwise PyTorch keeps it and other workers run out. Returns the stage's peak (GiB)."""
    import torch
    if not torch.cuda.is_available():
        return None
    peak = torch.cuda.max_memory_reserved()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return round(peak / 1024.0 ** 3, 2)


def _parse_selection(raw):
    if not isinstance(raw, str):
        return None
    match = SELECTION.search(raw)
    return int(match.group(1)) if match else None


def _parse_answer(raw):
    """The "answer" text of lvnet_oe's JSON reply; None if there isn't one."""
    match = ANSWER.search(raw) if isinstance(raw, str) else None
    if not match:
        return None
    if match.group(2):  # a bare number
        return match.group(2)
    try:
        return json.loads(match.group(1), strict=False).strip() or None
    except ValueError:
        return None


def _read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path, items):
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")


def _require_lines(path, stage):
    if not os.path.isfile(path) or not _read_jsonl(path):
        raise RuntimeError("LVNet's %s stage produced no output for this question (%s)" % (stage, path))


if __name__ == "__main__":
    kit.main(LVNetAdapter())
