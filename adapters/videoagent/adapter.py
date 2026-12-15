"""Adapter for VideoAgent (Fan et al., ECCV 2024): https://github.com/YueFan1014/VideoAgent

Runs in the `videoagent` conda environment, with pipelines/videoagent as the working
directory. It calls the upstream code as it is:

- multiple choice -> inference.ReActAgent: the authors' EgoSchema script. Azure
  OpenAI deployment "gpt-4o-2024-05-13", prompts/multiple_choice_prompt.txt, and the
  question written as inference.py writes it ("<question>\\n0: <option>\\n1: ...").
- open-ended -> main.ReActAgent: the authors' general script. OpenAI "gpt-4" and
  prompts/prompt.txt.

Both need the memory of the video first, built by inference.preprocess (LaViLa
captions, ViCLIP and text-embedding-3-large segment features, RT-DETR tracking,
re-ID). It is built once per video and reused, as upstream does: for every video of
this worker in setup(), and again in answer() for any video that setup failed on, so
the error is recorded with that question.

What the adapter does besides calling upstream:
- memory goes to <memory_dir>/<benchmark>/<video name>/ (upstream: preprocess/<video name>/)
- credentials from the model profiles go into the environment variables the
  upstream code reads (upstream: placeholders in inference.py and config/default.yaml)
- tokens of the agent's LLM calls are counted with LangChain's OpenAI callback
  (embedding calls are not counted)
- each question's agent log is saved to artifacts/repeat_<n>/videoagent_logs/<id>.txt
- the "Final Answer:" line is mapped to a prediction: for multiple choice, an
  option label ("2", or "2: ..." / "2." followed by text); anything else is unparsed.

Needs Linux: Video-LLaVA answers through a Unix socket (tmp/vqa.sock), served by
`python video-llava.py` in the `videollava` environment, started beforehand.
Only one worker: upstream uses fixed paths in its folder (database.db, tmp/content.pkl).

params (configs/pipelines/videoagent.yaml):
  use_reid:   true (upstream default)
  vqa_tool:   videollava | gpt-4v (upstream default: videollava)
  memory_dir: where video memory is kept, relative to the pipeline folder (default: preprocess)

models:
  azure_llm: Azure OpenAI profile for multiple choice: base_url (the Azure endpoint)
             and api_key. Upstream fixes the deployment to gpt-4o-2024-05-13.
  openai:    OpenAI profile: api_key (and optional base_url), used for
             text-embedding-3-large, gpt-4 (open-ended) and gpt-4v (vqa_tool: gpt-4v).
"""

import io
import os
import re
import sys
import time
import traceback

import adapter_kit as kit

AZURE_DEPLOYMENT = "gpt-4o-2024-05-13"  # fixed in upstream inference.py
VQA_SOCKET = os.path.join("tmp", "vqa.sock")  # fixed in upstream tools.py / video-llava.py
LABEL = re.compile(r"\s*(\d+)\s*(?:[:.)]\s*.*)?", re.DOTALL)


class VideoAgentAdapter(kit.Adapter):
    azure_env = {}  # set by _set_azure_credentials when the job has multiple-choice questions

    def setup(self, job):
        if int(job.payload.get("workers", 1)) > 1:
            raise RuntimeError(
                "VideoAgent supports only one worker: upstream uses fixed paths in its folder "
                "(database.db, tmp/content.pkl, tmp/vqa.sock). Run with --workers 1."
            )
        self.job = job
        self.use_reid = bool(job.params.get("use_reid", True))
        self.vqa_tool = job.params.get("vqa_tool", "videollava")
        self.memory_dir = str(job.params.get("memory_dir", "preprocess"))
        self.log_dir = job.artifacts_dir / "videoagent_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        types = {q["type"] for q in job.questions}
        self.openai_key = self._set_openai_credentials(job.model("openai"))
        if "multiple_choice" in types:
            self._set_azure_credentials(job.model("azure_llm"))

        sys.path.insert(0, str(job.pipeline_root))
        import inference  # noqa: E402 - upstream modules, importable only after the path is set
        self.inference = inference
        # inference.py writes placeholder Azure credentials into os.environ at import; put ours back.
        os.environ.update(self.azure_env)
        if "open_ended" in types:
            import main as upstream_main
            self.upstream_main = upstream_main
        self.token_callback = _token_callback()

        if self.vqa_tool == "videollava" and not os.path.exists(VQA_SOCKET):
            print("adapter: warning: %s not found; start the Video-LLaVA server "
                  "(python video-llava.py in the videollava environment)" % VQA_SOCKET, flush=True)

        # Build the memory of every video once, as upstream does before answering.
        by_dir = {}
        for question in job.questions:
            by_dir.setdefault(self._base_dir(question), []).append(str(job.video_path(question)))
        for base_dir, videos in sorted(by_dir.items()):
            videos = sorted(set(videos))
            print("adapter: building memory for %d video(s) in %s" % (len(videos), base_dir), flush=True)
            start = time.perf_counter()
            try:
                self.inference.preprocess(video_path_list=videos, base_dir=base_dir, show_tracking=False)
            except Exception:  # noqa: BLE001 - redone per question in answer(), which records the error
                traceback.print_exc()
                print("adapter: memory building failed; it is retried per question", flush=True)
            print("adapter: memory done in %.0fs" % (time.perf_counter() - start), flush=True)

    def answer(self, question):
        video = str(self.job.video_path(question))
        base_dir = self._base_dir(question)
        meta = {"memory_dir": base_dir}

        start = time.perf_counter()
        self.inference.preprocess(video_path_list=[video], base_dir=base_dir, show_tracking=False)
        meta["memory_build_s"] = round(time.perf_counter() - start, 3)  # ~0 when built in setup

        if self.vqa_tool == "videollava" and not os.path.exists(VQA_SOCKET):
            raise kit.InfraError("Video-LLaVA server is not running (%s not found)" % VQA_SOCKET)

        if question["type"] == "multiple_choice":
            agent = self.inference.ReActAgent
            text = question["question"] + "\n"  # exactly as upstream inference.py builds it
            for index, option in enumerate(question["options"]):
                text += "%d: %s\n" % (index, option)
        else:
            agent = self.upstream_main.ReActAgent
            text = question["question"]

        log_path = self.log_dir / ("%s.txt" % question["id"])
        meta["log"] = str(log_path.relative_to(self.job.artifacts_dir))
        stdout = sys.stdout
        with self.token_callback() as usage:
            try:
                answer, log = agent(
                    video_path=video, question=text, base_dir=base_dir, vqa_tool=self.vqa_tool,
                    use_reid=self.use_reid, openai_api_key=self.openai_key,
                )
            except BaseException:
                # Upstream swaps sys.stdout for a buffer while the agent runs and doesn't
                # restore it on errors: keep what it caught, and give the adapter its stdout back.
                caught = sys.stdout.getvalue() if sys.stdout is not stdout and isinstance(sys.stdout, io.StringIO) else ""
                sys.stdout = stdout
                log_path.write_text(text + "\n" + _strip_colors(caught), encoding="utf-8")
                raise
        log_path.write_text(text + log, encoding="utf-8")  # as upstream writes question_<i>_log.txt

        tokens = usage.tokens()
        return kit.Answer(raw_output=answer, prediction=_parse(question, answer), tokens=tokens, meta=meta)

    def _base_dir(self, question):
        # Upstream names a video's memory folder after the file name; keep benchmarks apart.
        benchmark = os.path.dirname(question["video"]) or "videos"
        return os.path.join(self.memory_dir, benchmark)

    def _set_openai_credentials(self, profile):
        api_key = _required(profile, "api_key", "openai")
        os.environ["OPENAI_API_KEY"] = api_key  # encoder.py: OpenAI() for text-embedding-3-large
        if profile.get("base_url"):
            os.environ["OPENAI_BASE_URL"] = str(profile["base_url"])
        return api_key  # passed as upstream's openai_api_key (gpt-4, gpt-4v)

    def _set_azure_credentials(self, profile):
        model = profile.get("model")
        if model and model != AZURE_DEPLOYMENT:
            raise RuntimeError(
                "Upstream VideoAgent always calls the Azure deployment %r, but the azure_llm profile "
                "names %r. Point azure_llm at a deployment named %r." % (AZURE_DEPLOYMENT, model, AZURE_DEPLOYMENT)
            )
        self.azure_env = {
            "AZURE_OPENAI_ENDPOINT": _required(profile, "base_url", "azure_llm"),
            "AZURE_OPENAI_API_KEY": _required(profile, "api_key", "azure_llm"),
        }
        os.environ.update(self.azure_env)


def _parse(question, answer):
    """Map upstream's final answer to a prediction; None if it isn't one."""
    if answer is None:
        return None
    if question["type"] == "multiple_choice":
        match = LABEL.fullmatch(answer.strip())
        return int(match.group(1)) if match else None
    return answer.strip() or None


def _strip_colors(text):
    return re.sub(r"\x1B\[[0-9;]*[mK]", "", text)


def _required(profile, key, role):
    value = profile.get(key)
    if not value:
        raise RuntimeError("The %s model profile needs '%s' (see configs/config.example.yaml)" % (role, key))
    return str(value)


def _token_callback():
    """LangChain's OpenAI callback, wrapped to return {"input", "output"} tokens."""
    try:
        from langchain_community.callbacks import get_openai_callback
    except ImportError:
        try:
            from langchain.callbacks import get_openai_callback
        except ImportError:
            get_openai_callback = None

    class Usage(object):
        def __init__(self):
            self.handler = None

        def tokens(self):
            if self.handler is None:
                return None
            return {"input": self.handler.prompt_tokens, "output": self.handler.completion_tokens}

    class Counter(object):
        def __enter__(self):
            self.usage = Usage()
            self.context = get_openai_callback() if get_openai_callback else None
            if self.context is not None:
                self.usage.handler = self.context.__enter__()
            return self.usage

        def __exit__(self, *exc):
            if self.context is not None:
                self.context.__exit__(*exc)
            return False

    return Counter


if __name__ == "__main__":
    kit.main(VideoAgentAdapter())
