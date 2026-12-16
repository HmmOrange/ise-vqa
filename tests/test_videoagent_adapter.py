"""The VideoAgent adapter against stand-ins for upstream inference.py and main.py."""

import importlib.util
import json
import os
import sys
import textwrap

import pytest

from conftest import REPO

sys.path.insert(0, str(REPO / "adapters"))
import adapter_kit as kit  # noqa: E402

spec = importlib.util.spec_from_file_location("videoagent_adapter", REPO / "adapters" / "videoagent" / "adapter.py")
videoagent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(videoagent)

# Stand-in for upstream: same function signatures; answers are chosen by the question text.
FAKE_INFERENCE = textwrap.dedent('''
    import os, sys, io
    os.environ["AZURE_OPENAI_ENDPOINT"] = "YOUR_AZURE_OPENAI_ENDPOINT"
    os.environ["AZURE_OPENAI_API_KEY"] = "YOUR_AZURE_OPENAI_API_KEY"
    calls = []
    REPLIES = {"plain": "2\\n", "labelled": "3: because\\n", "vague": "I think 1\\n", "none": None}

    def preprocess(video_path_list, base_dir="preprocess", show_tracking=False):
        calls.append(("preprocess", list(video_path_list), base_dir))

    def ReActAgent(video_path, question, base_dir="preprocess", vqa_tool="videollava", use_reid=True, openai_api_key="k"):
        calls.append(("agent", video_path, question, base_dir, os.environ["AZURE_OPENAI_ENDPOINT"], openai_api_key))
        if question.startswith("crash"):
            sys.stdout = io.StringIO()
            print("Thought: partial log")
            raise ValueError("agent failed")
        return REPLIES[question.split("\\n")[0]], "Thought: ...\\nFinal Answer: x\\n"
''')
FAKE_MAIN = textwrap.dedent('''
    def ReActAgent(video_path, question, base_dir="preprocess", vqa_tool="videollava", use_reid=True, openai_api_key="k"):
        return "A red cup.\\n", "Final Answer: A red cup.\\n"
''')

MODELS = {
    "azure_llm": {"base_url": "https://example.azure.com", "api_key": "az-key", "model": "gpt-4o-2024-05-13"},
    "openai": {"api_key": "oa-key"},
}


def mc(qid, text):
    return {"id": qid, "original_id": str(qid), "video": "egoschema/v%d.mp4" % qid, "type": "multiple_choice",
            "question": text, "options": ["o0", "o1", "o2", "o3", "o4"]}


@pytest.fixture
def make_job(tmp_path, monkeypatch):
    pipeline = tmp_path / "pipeline"
    pipeline.mkdir()
    (pipeline / "inference.py").write_text(FAKE_INFERENCE, encoding="utf-8")
    (pipeline / "main.py").write_text(FAKE_MAIN, encoding="utf-8")
    (pipeline / "tmp").mkdir()
    (pipeline / "tmp" / "vqa.sock").write_text("", encoding="utf-8")
    monkeypatch.chdir(pipeline)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("inference", "main"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def make(questions, workers=1, models=MODELS, params=None):
        (tmp_path / "input.json").write_text(json.dumps(questions), encoding="utf-8")
        return kit.Job({
            "protocol": kit.PROTOCOL_VERSION, "input_path": str(tmp_path / "input.json"),
            "question_ids": [q["id"] for q in questions], "output_path": str(tmp_path / "pred.json"),
            "artifacts_dir": str(tmp_path / "artifacts"), "videos_root": str(tmp_path / "videos"),
            "pipeline_root": str(pipeline), "params": params or {}, "models": models, "workers": workers,
        })

    return make


def run(job):
    adapter = videoagent.VideoAgentAdapter()
    adapter.setup(job)
    return adapter, [kit.run_question(adapter, q) for q in job.questions]


def test_multiple_choice_calls_upstream_as_inference_py_does(make_job):
    job = make_job([mc(0, "plain"), mc(1, "labelled"), mc(2, "vague"), mc(3, "none")])
    adapter, records = run(job)
    assert [r["status"] for r in records] == ["ok", "ok", "unparsed", "unparsed"]
    assert [r["prediction"] for r in records] == [2, 3, None, None]
    assert records[2]["raw_output"] == "I think 1\n"

    calls = adapter.inference.calls
    base_dir = os.path.join("preprocess", "egoschema")
    assert calls[0] == ("preprocess", sorted(str(job.video_path(q)) for q in job.questions), base_dir)
    agent = [c for c in calls if c[0] == "agent"][0]
    assert agent[2] == "plain\n0: o0\n1: o1\n2: o2\n3: o3\n4: o4\n"
    assert agent[3] == base_dir
    assert agent[4] == "https://example.azure.com"  # not upstream's import-time placeholder
    assert agent[5] == "oa-key" and os.environ["OPENAI_API_KEY"] == "oa-key"

    log = job.artifacts_dir / records[0]["meta"]["log"]
    assert log.read_text(encoding="utf-8").startswith("plain\n0: o0")


def test_open_ended_uses_upstream_main(make_job):
    question = {"id": 0, "original_id": "a", "video": "worldqa/v.mp4", "type": "open_ended", "question": "What?"}
    _, records = run(make_job([question]))
    assert records[0]["status"] == "ok" and records[0]["prediction"] == "A red cup."


def test_agent_error_keeps_the_log_and_gives_stdout_back(make_job):
    job = make_job([mc(0, "crash")])
    stdout = sys.stdout
    _, records = run(job)
    assert sys.stdout is stdout
    assert records[0]["status"] == "pipeline_error"
    log = job.artifacts_dir / "videoagent_logs" / "0.txt"
    assert "Thought: partial log" in log.read_text(encoding="utf-8")


def test_missing_videollava_server_is_an_infra_error(make_job):
    job = make_job([mc(0, "plain")])
    os.remove(os.path.join("tmp", "vqa.sock"))
    _, records = run(job)
    assert records[0]["status"] == "infra_error"


def test_several_workers_get_their_own_folder_and_take_turns_on_the_server(make_job, monkeypatch):
    import types

    tools = types.ModuleType("tools")
    tools.ToolKit = type("ToolKit", (), {"videollava_VQA": lambda self, question, segment_id: (question, segment_id)})
    monkeypatch.setitem(sys.modules, "tools", tools)
    job = make_job([mc(0, "plain")], workers=2)
    root = job.pipeline_root
    (root / "database.db").write_text("shared", encoding="utf-8")
    adapter = videoagent.VideoAgentAdapter()
    adapter.setup(job)
    own = adapter.work_dir
    assert os.path.samefile(os.getcwd(), own) and not os.path.samefile(own, root)
    assert not os.path.exists("database.db")  # upstream creates it here, not in the shared folder
    assert os.path.samefile("tmp", root / "tmp") and os.path.samefile("preprocess", root / "preprocess")
    assert tools.ToolKit().videollava_VQA("q", segment_id=3) == ("q", 3)
    assert kit.run_question(adapter, job.questions[0])["status"] == "ok"
    adapter.teardown()
    assert not os.path.exists(own)
    assert (root / "database.db").read_text(encoding="utf-8") == "shared" and (root / "tmp" / "vqa.sock").exists()


def test_refuses_other_azure_deployments(make_job):
    other = dict(MODELS, azure_llm=dict(MODELS["azure_llm"], model="gpt-4o-mini"))
    with pytest.raises(RuntimeError, match="gpt-4o-2024-05-13"):
        run(make_job([mc(0, "plain")], models=other))


def test_openai_compatible_profile_replaces_azure(make_job, monkeypatch):
    import types

    built = []
    fake = types.ModuleType("langchain_openai")
    fake.ChatOpenAI = lambda **kwargs: built.append(kwargs)
    monkeypatch.setitem(sys.modules, "langchain_openai", fake)
    profile = {"provider": "openrouter", "base_url": "https://or/v1", "api_key": "or-key", "model": "deepseek/x",
               "extra_body": {"reasoning": {"enabled": False}}}
    adapter, records = run(make_job([mc(0, "plain")], models={"azure_llm": profile, "openai": profile}))
    assert records[0]["status"] == "ok"
    assert os.environ["OPENAI_BASE_URL"] == "https://or/v1"  # embeddings
    # as upstream inference.py builds it
    adapter.inference.AzureChatOpenAI(
        temperature=0, openai_api_version="2024-02-01", azure_deployment="gpt-4o-2024-05-13", streaming=False)
    assert built == [{"temperature": 0, "streaming": False, "model": "deepseek/x", "openai_api_base": "https://or/v1",
                      "openai_api_key": "or-key", "model_kwargs": {"extra_body": {"reasoning": {"enabled": False}}}}]


def test_open_ended_uses_the_openai_profiles_model_only_for_other_providers(make_job, monkeypatch):
    import types

    built = []
    fake = types.ModuleType("langchain_openai")
    fake.ChatOpenAI = lambda **kwargs: built.append(kwargs)
    monkeypatch.setitem(sys.modules, "langchain_openai", fake)
    question = {"id": 0, "original_id": "a", "video": "traffic/v.mp4", "type": "open_ended", "question": "What?"}
    profile = {"provider": "openrouter", "base_url": "https://or/v1", "api_key": "or-key", "model": "deepseek/x"}
    adapter, records = run(make_job([question], models={"openai": profile}))
    assert records[0]["status"] == "ok"
    adapter.upstream_main.ChatOpenAI(model="gpt-4", temperature=0.0, openai_api_key="or-key")  # as main.py calls it
    assert built == [{"model": "deepseek/x", "temperature": 0.0, "openai_api_base": "https://or/v1",
                      "openai_api_key": "or-key"}]

    monkeypatch.delitem(sys.modules, "main")
    adapter, _ = run(make_job([question]))  # OpenAI itself: upstream's gpt-4 stays
    assert not hasattr(adapter.upstream_main, "ChatOpenAI")


def test_usage_is_counted_for_streamed_and_plain_calls():
    from types import SimpleNamespace as NS

    costs = []
    usage = videoagent.CallUsage(costs.append)
    plain = {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.01}
    chunks = [NS(usage=None), NS(), NS(usage={"prompt_tokens": 5, "completion_tokens": 1, "cost": 0.002})]
    assert usage.tokens() is None
    usage.wrap_chat(lambda **kw: NS(usage=plain))()
    assert list(usage.wrap_chat(lambda **kw: iter(chunks))(stream=True)) == chunks
    usage.wrap_embeddings(lambda **kw: NS(usage={"prompt_tokens": 99, "cost": 0.0001}))()
    assert usage.tokens() == {"input": 15, "output": 3}  # embeddings cost, but aren't counted as LLM tokens
    assert costs == [0.01, 0.002, 0.0001]
