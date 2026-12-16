"""Make LVNet's per-question keywords for a benchmark, with the pipeline's own extractKeyword.py.

    uv run python adapters/lvnet/make_keywords.py lvnet traffic_mc      # -> keywords/traffic_mc.jsonl
    uv run python adapters/lvnet/make_keywords.py lvnet_oe traffic      # -> keywords/traffic.jsonl

Upstream ships keywords for EgoSchema only. This runs extractKeyword.py's prompt on the pipeline's
`llm` model, and collects the keywords of all options and the question, in order and without
duplicates, like upstream's files (upstream doesn't publish that step).

Multiple choice: extractKeyword.py keeps the words of the options, and CLIPpy, which matches the
keywords to the frames, reads English only. So it is given an English translation of the question
and options, made by the same model. Only the keywords come from the translation: the pipeline
answers the original question. lvnet_oe's prompt asks for English keywords itself.

The answer is never used. Needs the pipeline's environment; run it again to redo failed questions.
"""

import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRANSLATE = """Translate this question about a traffic video and its answer options into English. Translate literally, \
keep the meaning of each option, and don't answer the question. Reply with only a JSON object:
{"question": "...", "options": ["...", "...", "...", "...", "..."]}

"""

# Runs in the pipeline's environment and folder: upstream's script, with its calls sent to the profile's model.
RUN_UPSTREAM = """
import argparse, json, sys
job = json.load(sys.stdin)
sys.path[:0] = [job["root"], job["here"], job["adapters"]]
import adapter, extractKeyword
import src.run_gpt as run_gpt
profile = job["profile"]
run_gpt.requests = adapter.Redirect(run_gpt.requests, profile["base_url"].rstrip("/"), profile["api_key"],
                                    profile.get("extra_body") or {}, adapter.Usage())
extractKeyword.dict_api = {"api_key": profile["api_key"]}
extractKeyword.main(argparse.Namespace(output_dir=job["out"], question=job["questions"], gptmodel=profile["model"], temperature=None))
"""


def read_json(reply):
    return json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group(0))


def main():
    from ise_vqa.benchmarks import load_benchmark
    from ise_vqa.models import ChatModel
    from ise_vqa.project import Project
    from ise_vqa.resolve import resolve_environment, resolve_model

    import yaml

    pipeline, benchmark = sys.argv[1:3]
    project = Project.load()
    config = yaml.safe_load((project.root / "configs" / "pipelines" / (pipeline + ".yaml")).read_text(encoding="utf-8"))
    profile_name = config["models"]["llm"]
    profile = resolve_model(project, profile_name, "make_keywords")
    out = HERE / "keywords" / (benchmark + ".jsonl")
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.is_file():
        done = {item["q_uid"]: item for item in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    questions = load_benchmark(project, benchmark)
    todo = [q for q in questions if str(q["original_id"]) not in done]
    chat = ChatModel(profile_name, profile)

    def prepare(question):
        line = {"q_uid": str(question["original_id"]), "question": question["question"]}
        if question["type"] == "multiple_choice":
            source = {"question": question["question"], "options": question["options"]}
            english = read_json(chat.complete(TRANSLATE + json.dumps(source, ensure_ascii=False))[0])
            if len(english["options"]) != len(question["options"]):
                raise ValueError("%s: the translation lost an option" % line["q_uid"])
            line["question"] = english["question"]
            for index, option in enumerate(english["options"]):
                line["option %d" % index] = option
        return line

    with ThreadPoolExecutor(8) as pool:
        lines = list(pool.map(prepare, todo))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "questions.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        root = project.pipelines_dir / pipeline
        job = {"root": str(root), "here": str(HERE), "adapters": str(HERE.parent), "profile": profile,
               "questions": str(path), "out": folder}
        command = resolve_environment(project, {"name": pipeline})["command"]
        subprocess.run([*command, "-c", RUN_UPSTREAM], input=json.dumps(job).encode(), cwd=root, check=True,
                       stdout=subprocess.DEVNULL)
        replies = [json.loads(line) for line in (Path(folder) / "extractedKeywords" / "questions.jsonl").open()]

    failed = []
    for line, reply in zip(lines, replies):
        try:
            groups = read_json(reply["answer"])
            keywords = list(dict.fromkeys(k.strip() for group in groups.values() for k in group if k.strip()))
            assert keywords and all(isinstance(group, list) for group in groups.values())
        except (AttributeError, TypeError, ValueError, AssertionError):
            failed.append((line["q_uid"], reply["answer"]))
            continue
        done[line["q_uid"]] = {"q_uid": line["q_uid"], "Activity": keywords}
    order = [str(q["original_id"]) for q in questions]
    out.write_text("".join(json.dumps(done[uid], ensure_ascii=False) + "\n" for uid in order if uid in done), encoding="utf-8")
    print("%d/%d questions have keywords: %s" % (len(done), len(order), out))
    for uid, reply in failed:
        print("no keywords for %s: %r" % (uid, reply))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
