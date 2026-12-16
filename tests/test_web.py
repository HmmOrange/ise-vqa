import base64
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "web_server", Path(__file__).resolve().parents[1] / "web" / "server.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)

VIDEO = bytes(range(256)) * 10


def store(root):
    return web.Store(root / "data", root / "outputs")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    write(tmp_path / "data/questions/normalized/b.json", [
        {"id": i, "original_id": f"q{i}", "video": f"b/{i}.mp4", "type": "multiple_choice",
         "question": f"Question {i}", "options": ["x", "y"], "answer": 0, "meta": {}}
        for i in range(4)])
    (tmp_path / "data/videos/b").mkdir(parents=True)
    (tmp_path / "data/videos/b/0.mp4").write_bytes(VIDEO)
    (tmp_path / "secret.txt").write_text("secret")
    run = tmp_path / "outputs/p/b/r"
    write(run / "summary.json", {"status": "running", "average": {"exact_match": {"score_all": 0.5}},
                                 "run": {"pipeline": "p", "benchmark": "b", "question_ids": [0, 1, 2, 3]}})
    ok = {"status": "ok", "prediction": 0, "meta": {}}
    write(run / "predictions_1.json", [{"id": 0, **ok}, {"id": 1, **ok}])
    write(run / "predictions_1.part0.json", [
        {"id": 2, "status": "pipeline_error", "prediction": None, "meta": {"log": "../../../../../../secret.txt"}}])
    write(run / "metrics_1.json", {"exact_match": {"per_question": [
        {"id": 0, "score": 1.0}, {"id": 1, "score": 0.0}]}})
    return tmp_path


@pytest.fixture
def get(root):
    server = web.make_server(store(root))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path, **headers):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, reply.headers, reply.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers, error.read()
    yield get
    server.shutdown()
    server.server_close()


def test_marks_include_parts_of_a_running_repeat(root):
    rows, counts, _ = store(root).select("b", "p/b/r", evaluator="exact_match")
    assert [r[2] for r in rows] == ["correct", "wrong", "failed", "pending"]
    assert counts == {"all": 4, "correct": 1, "wrong": 1, "failed": 1, "pending": 1}


def test_list_updates_when_files_change(root):
    s = store(root)
    assert len(s.select("b", show="video")[0]) == 1
    (root / "data/videos/b/1.mp4").write_bytes(VIDEO)
    assert len(s.select("b", show="video")[0]) == 2


def test_paging_and_search(get):
    page = json.loads(get("/api/questions?benchmark=b&offset=1&limit=2&at=3")[2])
    assert page["total"] == 4 and page["at"] == 3
    assert [r[0] for r in page["rows"]] == [1, 2]
    assert json.loads(get("/api/questions?benchmark=b&search=QUESTION+2")[2])["total"] == 1


def test_question_has_run_results_only_when_a_run_is_chosen(get):
    q = json.loads(get("/api/question?benchmark=b&id=1")[2])
    assert q["answer"] == 0 and q["result"] is None and q["others"] == []
    q = json.loads(get("/api/question?benchmark=b&id=1&run=p/b/r")[2])
    assert q["result"]["scores"] == [{"evaluator": "exact_match", "score": 0.0, "reason": None}]


def test_filter_by_type(get):
    assert json.loads(get("/api/questions?benchmark=b&type=multiple_choice")[2])["total"] == 4
    assert json.loads(get("/api/questions?benchmark=b&type=open_ended")[2])["total"] == 0


@pytest.mark.parametrize("value, status, body", [
    ("bytes=0-", 206, VIDEO),
    ("bytes=10-19", 206, VIDEO[10:20]),
    ("bytes=-5", 206, VIDEO[-5:]),
    ("bytes=2550-9999", 206, VIDEO[2550:]),
    ("bytes=9999-", 416, b""),
])
def test_video_ranges(get, value, status, body):
    assert get("/video/b/0.mp4", Range=value)[::2] == (status, body)


def test_files_outside_their_folder_are_not_served(get):
    assert get("/video/..%2F..%2Fsecret.txt")[0] == 404
    assert get("/api/log?run=p/b/r&id=2")[0] == 404
    assert get("/api/questions?benchmark=..%2Fb")[0] == 404
    assert get("/api/questions?benchmark=b&run=../x")[0] == 404


def test_password_protects_everything(root):
    server = web.make_server(store(root), login=("me", "pw"))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def status(path, auth=None):
        headers = {"Authorization": "Basic " + base64.b64encode(auth).decode()} if auth else {}
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status
        except urllib.error.HTTPError as error:
            return error.code
    try:
        for path in ("/", "/api/index", "/video/b/0.mp4"):
            assert [status(path), status(path, b"me:no"), status(path, b"you:pw"),
                    status(path, b"me:pw")] == [401, 401, 401, 200]
    finally:
        server.shutdown()
        server.server_close()
