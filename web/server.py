"""Dashboard for benchmark questions, videos and run results. Read-only.

    uv run python web/server.py [--tunnel] [--port N] [--host ADDRESS]

Settings come from the `web` section of configs/config.yaml.
"""

import argparse
import base64
import binascii
import csv
import gzip
import hmac
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

PAGE = Path(__file__).resolve().parent / "index.html"
CHUNK = 1 << 20


class NotFound(Exception):
    pass


def stamp(path):
    """Changes whenever the file does; None if it doesn't exist."""
    try:
        s = os.stat(path)
    except OSError:
        return None
    return s.st_mtime_ns, s.st_size


class Store:
    """Reads data/ and outputs/. Parsed files are kept in memory until they change on disk."""

    def __init__(self, data, outputs):
        self.normalized = Path(data).resolve() / "questions" / "normalized"
        self.videos = Path(data).resolve() / "videos"
        self.outputs = Path(outputs).resolve()
        self._cache = {}
        self._lock = threading.RLock()
        self._select = lru_cache(maxsize=64)(self._select_uncached)

    def _load(self, path, parse):
        path, now = str(path), stamp(path)
        if now is None:
            return None
        with self._lock:
            hit = self._cache.get((path, parse))
            if hit and hit[0] == now:
                return hit[1]
            value = parse(path)
            self._cache[path, parse] = now, value
            return value

    # --- benchmarks

    def benchmarks(self):
        return sorted(p.stem for p in self.normalized.glob("*.json"))

    def questions(self, benchmark):
        if benchmark not in self.benchmarks():
            raise NotFound(f"benchmark {benchmark}")
        return self._load(self.normalized / f"{benchmark}.json", parse_questions)

    def video_names(self, folder):
        return self._load(self.videos / folder, parse_listing) or frozenset()

    def has_video(self, question):
        folder, _, name = question["video"].rpartition("/")
        return name in self.video_names(folder)

    # --- runs

    def run_names(self):
        return [p.parent.relative_to(self.outputs).as_posix()
                for p in self.outputs.glob("*/*/*/summary.json")]

    def run_dir(self, run):
        summary = inside(self.outputs, f"{run}/summary.json")
        if summary is None or run != summary.parent.relative_to(self.outputs.resolve()).as_posix():
            raise NotFound(f"run {run}")
        return summary.parent

    def summary(self, run):
        return self._load(self.run_dir(run) / "summary.json", parse_json)

    def predictions(self, run, repeat):
        folder = self.run_dir(run)
        rows = dict(self._load(folder / f"predictions_{repeat}.json", parse_by_id) or {})
        # A repeat that is still running writes one part per worker.
        for part in sorted(folder.glob(f"predictions_{repeat}.part*.json")):
            rows.update(self._load(part, parse_by_id) or {})
        return rows

    def metrics(self, run, repeat):
        return self._load(self.run_dir(run) / f"metrics_{repeat}.json", parse_metrics) or {}

    def runs(self):
        rows = []
        for run in self.run_names():
            summary = self.summary(run)
            info = summary["run"]
            repeats = info.get("repeats", 1)
            counts, seconds = {}, []
            for repeat in range(1, repeats + 1):
                for p in self.predictions(run, repeat).values():
                    counts[p["status"]] = counts.get(p["status"], 0) + 1
                    if p.get("latency_s") is not None:
                        seconds.append(p["latency_s"])
            done = sum(counts.values())
            rows.append({
                "run": run,
                "pipeline": info["pipeline"],
                "benchmark": info["benchmark"],
                "name": run.split("/")[-1],
                "status": summary["status"],
                "created_at": summary.get("created_at") or "",
                "repeats": repeats,
                "questions": len(info["question_ids"]) * repeats,
                "done": done,
                "failed": done - counts.get("ok", 0),
                "latency_s": sum(seconds) / len(seconds) if seconds else None,
                "cost_usd": self.cost(run),
                "scores": {k: v["score_all"] for k, v in (summary.get("average") or {}).items()},
            })
        return sorted(rows, key=lambda r: r["created_at"], reverse=True)

    def cost(self, run):
        files = sorted(self.run_dir(run).glob("resources*.csv"), key=lambda p: p.stat().st_mtime)
        return self._load(files[-1], parse_cost) if files else None

    # --- the question list

    def version(self, benchmark, run, repeat):
        """Everything the question list depends on, so a cached list is never stale."""
        folders = self.questions(benchmark)["folders"]
        files = [self.normalized / f"{benchmark}.json"]
        files += [self.videos / f for f in sorted(folders)]
        if run:
            folder = self.run_dir(run)
            files += [folder / "summary.json", folder / f"metrics_{repeat}.json",
                      *sorted(folder.glob(f"predictions_{repeat}*.json"))]
        return tuple((str(f), stamp(f)) for f in files)

    def select(self, benchmark, run=None, repeat=1, evaluator=None, show="all", search="", kind=None):
        return self._select(self.version(benchmark, run, repeat), benchmark, run, repeat,
                            evaluator, show, search.strip().lower(), kind)

    def _select_uncached(self, _version, benchmark, run, repeat, evaluator, show, search, kind):
        by_id = self.questions(benchmark)["by_id"]
        if run:
            predictions = self.predictions(run, repeat)
            scores = self.metrics(run, repeat).get(evaluator, {})
            marks = {i: mark(predictions.get(i), scores.get(i))
                     for i in self.summary(run)["run"]["question_ids"] if i in by_id}
        else:
            marks = {i: "video" if self.has_video(q) else "no_video" for i, q in by_id.items()}
        rows, counts = [], {"all": 0}
        for i, m in marks.items():
            q = by_id[i]
            if kind and q["type"] != kind:
                continue
            if search and search not in q["question"].lower() and search != str(i) \
                    and search not in str(q["original_id"]).lower():
                continue
            counts["all"] += 1
            counts[m] = counts.get(m, 0) + 1
            if show in ("all", m):
                rows.append((i, q["question"], m))
        return rows, counts, {row[0]: n for n, row in enumerate(rows)}

    # --- one question

    def question(self, benchmark, qid, run=None, repeat=1):
        """A question; with a run, also that run's result and the other runs' answers."""
        q = self.questions(benchmark)["by_id"].get(qid)
        if q is None:
            raise NotFound(f"question {qid}")
        q = {**q, "has_video": self.has_video(q), "result": None, "others": []}
        if not run:
            return q
        for name in self.run_names():
            info = self.summary(name)["run"]
            if info["benchmark"] != benchmark:
                continue
            for n in range(1, info.get("repeats", 1) + 1):
                p = self.predictions(name, n).get(qid)
                if p is None:
                    continue
                scores = [{"evaluator": evaluator, "score": rows[qid].get("score"),
                           "reason": rows[qid].get("reason") or rows[qid].get("scoring_error")}
                          for evaluator, rows in self.metrics(name, n).items() if qid in rows]
                result = {"run": name, "repeat": n, "repeats": info.get("repeats", 1),
                          "prediction": p["prediction"], "status": p["status"], "scores": scores}
                if (name, n) == (run, repeat):
                    q["result"] = {
                        **result, "raw_output": p.get("raw_output"), "error": p.get("error"),
                        "latency_s": p.get("latency_s"), "tokens": p.get("tokens"),
                        "frames": (p.get("meta") or {}).get("keyframe_timeline"),
                        "has_log": self.log_path(name, n, p) is not None,
                    }
                else:
                    q["others"].append(result)
        q["others"].sort(key=lambda r: (r["run"], r["repeat"]))
        return q

    def log_path(self, run, repeat, prediction):
        name = (prediction.get("meta") or {}).get("log")
        if not name:
            return None
        folder = self.run_dir(run) / "artifacts" / f"repeat_{repeat}"
        return inside(folder, name)

    def log(self, run, repeat, qid):
        prediction = self.predictions(run, repeat).get(qid)
        path = prediction and self.log_path(run, repeat, prediction)
        if not path:
            raise NotFound("log")
        return path.read_text(encoding="utf-8", errors="replace")


def inside(folder, name):
    """The file `name` in `folder`, or None if it is missing or outside the folder."""
    folder = folder.resolve()
    path = (folder / name).resolve()
    return path if folder in path.parents and path.is_file() else None


def mark(prediction, score):
    if prediction is None:
        return "pending"
    if prediction["status"] != "ok":
        return "failed"
    if score is None or score.get("score") is None:
        return "unscored"
    return "correct" if score["score"] >= 1 else "wrong"


def parse_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def parse_by_id(path):
    return {row["id"]: row for row in parse_json(path)}


def parse_questions(path):
    by_id = parse_by_id(path)
    return {"by_id": by_id, "types": sorted({q["type"] for q in by_id.values()}),
            "folders": {q["video"].rpartition("/")[0] for q in by_id.values()}}


def parse_metrics(path):
    return {name: {row["id"]: row for row in m["per_question"]}
            for name, m in parse_json(path).items()}


def parse_listing(path):
    return frozenset(os.listdir(path))


def parse_cost(path):
    """Cost so far: the last complete row. Only the ends are read, the file can be long."""
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8-sig")
        start = f.tell()
        f.seek(max(start, os.path.getsize(path) - 8192))
        lines = f.read().decode("utf-8", "replace").split("\n")[:-1]
    columns = next(csv.reader([header]))
    if "model_cost_usd" not in columns:
        return None
    for line in reversed(lines):
        row = next(csv.reader([line]), [])
        if len(row) == len(columns):
            value = row[columns.index("model_cost_usd")]
            return float(value) if value else None
    return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keeps connections open between requests
    store = None
    login = None  # (username, password)

    def allowed(self):
        if self.login is None:
            return True
        scheme, _, value = self.headers.get("Authorization", "").partition(" ")
        try:
            given = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError):
            return False
        return scheme.lower() == "basic" and hmac.compare_digest(given, ":".join(self.login).encode())

    def do_GET(self):
        if not self.allowed():
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="ise-vqa", charset="UTF-8"')
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        url = urlsplit(self.path)
        args = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path.startswith("/video/"):
                self.send_video(unquote(url.path[len("/video/"):]))
            elif url.path.startswith("/api/"):
                body = json.dumps(self.api(url.path[len("/api/"):], args), ensure_ascii=False)
                self.send(body.encode("utf-8"), "application/json; charset=utf-8")
            else:
                raise NotFound(url.path)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser stopped loading, e.g. on a seek
        except NotFound as exc:
            self.send(f"Not found: {exc}".encode(), "text/plain; charset=utf-8", 404)
        except (KeyError, ValueError) as exc:
            self.send(f"{type(exc).__name__}: {exc}".encode(), "text/plain; charset=utf-8", 400)

    do_HEAD = do_GET

    def api(self, name, args):
        store = self.store
        if name == "index":
            return {"datasets": [{"name": b, "types": store.questions(b)["types"]}
                                 for b in store.benchmarks()], "runs": store.runs()}
        if name == "questions":
            rows, counts, positions = store.select(
                args["benchmark"], args.get("run"), int(args.get("repeat", 1)),
                args.get("evaluator"), args.get("show", "all"), args.get("search", ""),
                args.get("type"))
            offset = max(0, int(args.get("offset", 0)))
            limit = min(500, max(0, int(args.get("limit", 100))))
            at = positions.get(int(args["at"])) if args.get("at") else None
            return {"total": len(rows), "counts": counts, "at": at,
                    "rows": rows[offset:offset + limit]}
        if name == "question":
            return store.question(args["benchmark"], int(args["id"]),
                                  args.get("run"), int(args.get("repeat", 1)))
        if name == "log":
            return store.log(args["run"], int(args.get("repeat", 1)), int(args["id"]))
        raise NotFound(name)

    def send(self, body, content_type, status=200):
        self.send_response(status)
        if len(body) > 1024 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body = gzip.compress(body, 5)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_video(self, name):
        """Byte ranges, so the browser starts at once and seeks without loading the whole file."""
        path = inside(self.store.videos, name)
        if path is None:
            raise NotFound(name)
        with open(path, "rb") as f:
            info = os.fstat(f.fileno())
            size, etag = info.st_size, f'"{info.st_mtime_ns:x}-{info.st_size:x}"'
            start, end, status = 0, size - 1, 200
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if match and any(match.groups()) and self.headers.get("If-Range", etag) == etag:
                first, last = match.groups()
                if first:
                    start, end = int(first), min(int(last or size), size - 1)
                else:
                    start = max(0, size - int(last))
                status = 206 if start <= end else 416
            length = end - start + 1 if status != 416 else 0
            self.send_response(status)
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            elif status == 416:
                self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "video/mp4")
            self.send_header("Content-Length", str(length))
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            if self.command == "HEAD":
                return
            self.wfile.flush()
            while length:
                sent = os.sendfile(self.connection.fileno(), f.fileno(), start, min(CHUNK, length))
                if not sent:
                    self.close_connection = True
                    return
                start, length = start + sent, length - sent

    def log_message(self, *args):
        pass


def make_server(store, host="127.0.0.1", port=0, login=None):
    handler = type("BoundHandler", (Handler,), {"store": store, "login": login})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main():
    from ise_vqa.project import Project

    project = Project.load(Path(__file__).resolve().parents[1])
    config = project.config.get("web") or {}
    parser = argparse.ArgumentParser(description="View benchmark questions, videos and run results.")
    parser.add_argument("--host", default=config.get("host") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=config.get("port") or 8000)
    parser.add_argument("--tunnel", action="store_true",
                        help="also open the Cloudflare tunnel of web.tunnel_token")
    args = parser.parse_args()
    login = None
    if config.get("username") and config.get("password"):
        login = str(config["username"]), str(config["password"])
    if args.tunnel:
        if not config.get("tunnel_token"):
            parser.error("--tunnel needs web.tunnel_token in configs/config.yaml")
        if login is None:
            parser.error("--tunnel needs web.username and web.password in configs/config.yaml")
        if not shutil.which("cloudflared"):
            parser.error("--tunnel needs cloudflared to be installed")

    server = make_server(Store(project.data_dir, project.outputs_dir), args.host, args.port, login)
    print(f"http://{args.host}:{server.server_port}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so the tunnel is closed too
    tunnel = None
    try:
        if args.tunnel:
            tunnel = subprocess.Popen(  # the token goes by environment: arguments show up in `ps`
                ["cloudflared", "tunnel", "--no-autoupdate", "run"],
                env={**os.environ, "TUNNEL_TOKEN": str(config["tunnel_token"])})
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if tunnel:
            tunnel.terminate()
            tunnel.wait()


if __name__ == "__main__":
    main()
