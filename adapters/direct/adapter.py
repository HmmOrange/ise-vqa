"""Direct pipeline: send the whole video and the question to a video-capable model, in one request.

Our own baseline, not a published method: no frame selection, captions, tools or agent.
The model provider samples the frames itself. One request per question, no retries.

The request (OpenAI-compatible /chat/completions, as OpenRouter accepts video):
  one user message: [video_url (the video as a base64 data URL), text (the prompt below)]
  plus the profile's temperature, max_tokens and extra_body (provider pinning, reasoning).

Prompts (params `mc_prompt` and `open_prompt` override them): the question (and for multiple
choice the options, numbered from 0), then "End your reply with a last line of the form
"Answer: ..."". The model may reason before that line (GLM 5.3 Flash always explains).
The prediction comes from what follows the reply's last "Answer:", up to the end of that line
(GLM often writes it at the end of its last paragraph instead of on a line of its own):
  multiple choice: the option number at the start of that answer ("Answer: 2", "Answer: **2**",
                   "Answer: option 2", "Answer: 2. strum the string"); a number that is not an
                   option, or no "Answer:", is unparsed.
  open-ended:      the text of that answer, stripped of surrounding spaces and asterisks.

Video size: providers refuse large requests (checked 2026-12-17: Wafer takes at most 20 MiB of
media, CoreWeave 45 MB of request body). A video up to `max_video_mb` is sent as it is.
A larger one is re-encoded to H.264 without audio, at the original resolution, trying in turn
2 fps CRF 23, 2 fps CRF 28, 1 fps CRF 28 and 1 fps CRF 32, and the first that fits is sent.
The providers sample a fixed set of frames themselves: the same 180 s clip at 30 fps and at
2 fps gave identical prompt token counts on both models. The re-encoded file is written to
the run's artifacts and deleted after the request; meta records what was sent.

params (configs/pipelines/direct.yaml):
  max_video_mb:      largest video sent as it is, in MiB (default 18)
  request_timeout_s: seconds to wait for a reply (default 600)
  mc_prompt, open_prompt: prompt templates with {question} and {options}
  ffmpeg:            command (default ffmpeg)
models:
  llm: OpenAI-compatible profile of a model that accepts video_url input
"""

import base64
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request

import adapter_kit as kit

MC_PROMPT = (
    "Watch the video and answer the multiple-choice question.\n\n"
    "Question: {question}\n\n"
    "Options:\n{options}\n\n"
    'End your reply with a last line of the form "Answer: <number of the correct option>".'
)
OPEN_PROMPT = (
    "Watch the video and answer the question.\n\n"
    "Question: {question}\n\n"
    'End your reply with a last line of the form "Answer: <short answer>", '
    "with the answer in the same language as the question."
)
REENCODE_STEPS = [(2, 23), (2, 28), (1, 28), (1, 32)]  # (fps, CRF), tried in this order
MIB = 1024 * 1024
ANSWER = re.compile(r"\banswer[*_`]*\s*:([^\n]*)", re.IGNORECASE)
OPTION = re.compile(r"^[\s*_`(\[]*(?:option\s*)?(\d+)(?!\d)", re.IGNORECASE)
INFRA_HTTP = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class DirectAdapter(kit.Adapter):
    def setup(self, job):
        self.job = job
        params = job.params
        self.max_bytes = int(float(params.get("max_video_mb", 18)) * MIB)
        self.timeout = float(params.get("request_timeout_s", 600))
        self.mc_prompt = str(params.get("mc_prompt") or MC_PROMPT)
        self.open_prompt = str(params.get("open_prompt") or OPEN_PROMPT)
        self.ffmpeg = str(params.get("ffmpeg", "ffmpeg"))
        profile = job.model("llm")
        if not profile.get("model") or not profile.get("base_url"):
            raise RuntimeError("The llm model profile needs 'model' and 'base_url'")
        self.url = str(profile["base_url"]).rstrip("/") + "/chat/completions"
        self.api_key = str(profile.get("api_key") or "EMPTY")
        self.body = {"model": str(profile["model"])}
        for key in ("temperature", "max_tokens"):
            if profile.get(key) is not None:
                self.body[key] = profile[key]
        self.body.update(profile.get("extra_body") or {})
        self.work = os.path.join(str(job.artifacts_dir), "direct")
        os.makedirs(self.work, exist_ok=True)

    def answer(self, question):
        meta = {}
        video, meta["video"] = self._video(question)
        try:
            with open(video, "rb") as handle:
                data = base64.b64encode(handle.read()).decode("ascii")
        finally:
            if video != str(self.job.video_path(question)):
                os.remove(video)
        prompt = build_prompt(question, self.mc_prompt, self.open_prompt)
        body = dict(self.body, messages=[{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + data}},
            {"type": "text", "text": prompt},
        ]}])
        start = time.perf_counter()
        reply = self._post(body)
        meta["request_s"] = round(time.perf_counter() - start, 3)
        meta["provider"] = reply.get("provider")

        usage = reply.get("usage") or {}
        if usage.get("cost") is not None:
            self.job.record_cost(usage["cost"])
        tokens = None
        if usage:
            tokens = {"input": int(usage.get("prompt_tokens") or 0), "output": int(usage.get("completion_tokens") or 0)}
            details = usage.get("completion_tokens_details") or {}
            if details.get("reasoning_tokens"):
                meta["reasoning_tokens"] = details["reasoning_tokens"]
        error = reply.get("error")
        if error:  # an error inside a 200 response (OpenRouter does this for provider failures)
            _raise_api_error(error.get("code"), json.dumps(error)[:2000])
        choices = reply.get("choices") or []
        if not choices:
            raise RuntimeError("Reply has no choices: %s" % json.dumps(reply)[:2000])
        meta["finish_reason"] = choices[0].get("finish_reason")
        if meta["finish_reason"] == "error":  # the provider failed mid-reply: like a broken connection
            raise kit.InfraError("The provider stopped the reply with finish_reason 'error' (%s output tokens)"
                                 % usage.get("completion_tokens"))
        text = (choices[0].get("message") or {}).get("content")
        if question["type"] == "multiple_choice":
            prediction = parse_option(text, len(question.get("options") or []))
        else:
            prediction = parse_open(text)
        return kit.Answer(raw_output=text, prediction=prediction, tokens=tokens, meta=meta)

    def _video(self, question):
        """The file to send: the original, or a re-encoded copy if the original is too large."""
        original = str(self.job.video_path(question))
        size = os.path.getsize(original)
        info = {"original_bytes": size}
        if size <= self.max_bytes:
            info["sent"] = "original"
            return original, info
        out = os.path.join(self.work, "q%s.mp4" % question["id"])
        for fps, crf in REENCODE_STEPS:
            subprocess.check_call([
                self.ffmpeg, "-v", "error", "-y", "-nostdin", "-threads", "4", "-i", original, "-an",
                "-vf", "fps=%d" % fps, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", out,
            ])
            if os.path.getsize(out) <= self.max_bytes:
                info.update(sent="re-encoded", fps=fps, crf=crf, sent_bytes=os.path.getsize(out))
                return out, info
        os.remove(out)
        raise RuntimeError("Video is still over %d bytes after re-encoding at 1 fps CRF 32" % self.max_bytes)

    def _post(self, body):
        request = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers={
            "Authorization": "Bearer %s" % self.api_key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            _raise_api_error(exc.code, exc.read().decode("utf-8", errors="replace")[:2000])
        except (urllib.error.URLError, socket.timeout, ConnectionError) as exc:
            raise kit.InfraError("Request failed: %r" % (exc,))
        try:
            return json.loads(text)
        except ValueError:
            raise kit.InfraError("Reply is not JSON: %s" % text[:500])


def _raise_api_error(code, detail):
    """Rate limits and server errors are infrastructure (rerun by --continue); the rest is not."""
    try:
        code = int(code)
    except (TypeError, ValueError):
        code = None
    if code is None or code in INFRA_HTTP or code >= 500:
        raise kit.InfraError("HTTP %s: %s" % (code, detail))
    raise RuntimeError("HTTP %s: %s" % (code, detail))


def build_prompt(question, mc_prompt=MC_PROMPT, open_prompt=OPEN_PROMPT):
    if question["type"] == "multiple_choice":
        options = "\n".join("%d. %s" % (i, option) for i, option in enumerate(question.get("options") or []))
        return mc_prompt.replace("{question}", question["question"]).replace("{options}", options)
    return open_prompt.replace("{question}", question["question"])


def answer_text(text):
    """What follows the reply's last "Answer:", up to the end of that line, or None."""
    if not isinstance(text, str):
        return None
    matches = list(ANSWER.finditer(text))
    return matches[-1].group(1) if matches else None


def parse_option(text, num_options):
    """The option number given on the "Answer:" line, or None."""
    answer = answer_text(text)
    match = OPTION.match(answer) if answer is not None else None
    if not match:
        return None
    value = int(match.group(1))
    return value if 0 <= value < num_options else None


def parse_open(text):
    """The text given on the "Answer:" line, or None."""
    answer = answer_text(text)
    answer = answer.strip(" \t*_`") if answer is not None else ""
    return answer or None


if __name__ == "__main__":
    kit.main(DirectAdapter())
