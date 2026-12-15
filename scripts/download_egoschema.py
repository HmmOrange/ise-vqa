"""Download the public part of EgoSchema into data/.

    uv run python scripts/download_egoschema.py                  # questions + the 500 subset videos
    uv run python scripts/download_egoschema.py --videos all     # questions + all 5031 videos (~106 GB)
    uv run python scripts/download_egoschema.py --videos none    # questions only

What EgoSchema publishes (https://egoschema.github.io/):
- questions.json: all 5031 questions with 5 options each, without answers,
- subset_answers.json: the answers to 500 of them (the "subset").
The other answers are kept private and scored only by the authors' server, so in
the normalized benchmark those questions have `answer: null`.

Questions come from the GitHub repo (github.com/egoschema/EgoSchema), pinned to
the commit current at download time, and are saved unchanged to
data/questions/raw/egoschema/ with a source.json that records where they came from.

Videos come from the Hugging Face mirror (datasets/lmms-lab/egoschema), which holds
all 5031 videos in five ~21 GB zips. The upstream Wasabi links (uid_to_url.json)
no longer exist. Instead of downloading whole zips, this script reads each zip's
file list over HTTP and fetches only the videos it needs, one range request each,
so the subset costs roughly 10 GB instead of 106 GB. Videos are saved as
data/videos/egoschema/<q_uid>.mp4, and existing files of the right size are skipped,
so an interrupted download can simply be started again.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ise_vqa.project import Project

GITHUB_REPO = "egoschema/EgoSchema"
QUESTION_FILES = ("questions.json", "subset_answers.json")
HF_DATASET = "lmms-lab/egoschema"
HF_ZIPS = [f"videos_chunked_{i:02d}.zip" for i in range(1, 6)]
USER_AGENT = "ise-vqa-downloader"
CHUNK = 1 << 20
ATTEMPTS = 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--videos", choices=("subset", "all", "none"), default="subset",
        help="which videos to download: the 500 with public answers (default), all 5031, or none",
    )
    parser.add_argument("--workers", type=int, default=4, help="parallel video downloads (default 4)")
    parser.add_argument("--ref", default=None, help="git ref of the EgoSchema repo (default: latest main commit)")
    parser.add_argument(
        "--hf-endpoint", default="https://huggingface.co",
        help="Hugging Face endpoint, e.g. a mirror (default https://huggingface.co)",
    )
    parser.add_argument("--force", action="store_true", help="download the question files again even if present")
    args = parser.parse_args(argv)

    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / "egoschema"
    video_dir = project.videos_dir / "egoschema"

    download_questions(raw_dir, args.ref, args.force)
    if args.videos == "none":
        return 0

    questions = json.loads((raw_dir / "questions.json").read_text(encoding="utf-8"))
    if args.videos == "subset":
        wanted = set(json.loads((raw_dir / "subset_answers.json").read_text(encoding="utf-8")))
    else:
        wanted = {q["q_uid"] for q in questions}
    failed = download_videos(wanted, video_dir, args.hf_endpoint.rstrip("/"), args.workers)
    if failed:
        print(f"\n{len(failed)} video(s) are missing; run the script again to retry them.", file=sys.stderr)
        return 1
    print("\nDone. Next: uv run python scripts/normalize_egoschema.py")
    return 0


# --------------------------------------------------------------------------- questions


def download_questions(raw_dir: Path, ref: str | None, force: bool) -> None:
    if not force and all((raw_dir / name).is_file() for name in QUESTION_FILES):
        print(f"Questions already in {raw_dir} (use --force to download them again).")
        return
    commit = ref or latest_commit()
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in QUESTION_FILES:
        url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{commit}/{name}"
        print(f"Downloading {url}")
        data = http_get(url)
        json.loads(data)  # fail now, not at normalization, if GitHub served an error page
        write_bytes_atomic(raw_dir / name, data)
        files[name] = {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    source = {
        "benchmark": "EgoSchema",
        "homepage": "https://egoschema.github.io/",
        "repo": f"https://github.com/{GITHUB_REPO}",
        "ref": commit,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
        "videos": f"https://huggingface.co/datasets/{HF_DATASET} ({', '.join(HF_ZIPS)})",
    }
    write_bytes_atomic(raw_dir / "source.json", json.dumps(source, indent=2).encode("utf-8"))
    print(f"Saved questions to {raw_dir} (commit {commit})")


def latest_commit() -> str:
    """The SHA of the repo's main branch, so the download is reproducible; 'main' if GitHub won't say."""
    try:
        data = http_get(f"https://api.github.com/repos/{GITHUB_REPO}/commits/main")
        return json.loads(data)["sha"]
    except (urllib.error.URLError, KeyError, ValueError) as exc:
        print(f"warning: could not look up the latest commit ({exc}); using 'main'", file=sys.stderr)
        return "main"


# --------------------------------------------------------------------------- videos


def download_videos(wanted: set[str], video_dir: Path, hf_endpoint: str, workers: int) -> list[str]:
    """Fetch the wanted videos out of the remote zips. Returns the q_uids that failed or weren't found."""
    video_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nListing the video zips in {HF_DATASET} …")
    jobs: list[tuple[str, str, zipfile.ZipInfo]] = []  # (q_uid, zip url, member)
    found: set[str] = set()
    for name in HF_ZIPS:
        url = f"{hf_endpoint}/datasets/{HF_DATASET}/resolve/main/{name}"
        for member in remote_zip_members(url):
            uid = Path(member.filename).stem
            if uid in wanted and member.filename.endswith(".mp4"):
                found.add(uid)
                target = video_dir / f"{uid}.mp4"
                if not (target.is_file() and target.stat().st_size == member.file_size):
                    jobs.append((uid, url, member))
    not_found = sorted(wanted - found)
    if not_found:
        print(f"warning: {len(not_found)} video(s) are in none of the zips, e.g. {not_found[:3]}", file=sys.stderr)

    total = sum(member.compress_size for _, _, member in jobs)
    print(f"{len(found) - len(jobs)} of {len(found)} videos already present; "
          f"{len(jobs)} to download ({total / 1e9:.1f} GB) into {video_dir}")
    if not jobs:
        return not_found
    free = shutil.disk_usage(video_dir).free
    if free < total * 1.05:
        print(f"error: only {free / 1e9:.1f} GB free in {video_dir}", file=sys.stderr)
        return not_found + [uid for uid, _, _ in jobs]

    failed = list(not_found)
    done_bytes = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(fetch_member, url, member, video_dir / f"{uid}.mp4"): (uid, member)
            for uid, url, member in jobs
        }
        for count, future in enumerate(as_completed(futures), 1):
            uid, member = futures[future]
            try:
                future.result()
                done_bytes += member.compress_size
            except Exception as exc:  # keep going; the rest can still finish
                failed.append(uid)
                print(f"\n  failed {uid}: {exc}", file=sys.stderr)
            rate = done_bytes / max(time.monotonic() - started, 1e-6) / 1e6
            print(f"\r  {count}/{len(jobs)} videos, {done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB, "
                  f"{rate:.1f} MB/s   ", end="", flush=True)
    print()
    return failed


def remote_zip_members(url: str) -> list[zipfile.ZipInfo]:
    """Read a remote zip's file list with range requests, without downloading the zip."""
    with zipfile.ZipFile(io.BufferedReader(RangeReader(url), CHUNK)) as archive:
        return archive.infolist()


def fetch_member(url: str, member: zipfile.ZipInfo, target: Path) -> None:
    """Download one zip member with a single range request, check its CRC, and save it."""
    if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise RuntimeError(f"unsupported compression method {member.compress_type}")
    # The local header (30 bytes + name + extra) sits before the data; its extra
    # field can differ from the central directory's, so read its real length.
    header = http_get(url, member.header_offset, member.header_offset + 29)
    if len(header) < 30 or header[:4] != b"PK\x03\x04":
        raise RuntimeError("bad local file header")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = member.header_offset + 30 + name_len + extra_len

    last_error: Exception | None = None
    for attempt in range(ATTEMPTS):
        try:
            _stream_member(url, start, member, target)
            return
        except (OSError, urllib.error.URLError, RuntimeError, zlib.error) as exc:
            last_error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"gave up after {ATTEMPTS} attempts: {last_error}")


def _stream_member(url: str, start: int, member: zipfile.ZipInfo, target: Path) -> None:
    part = target.with_name(target.name + ".part")
    decompress = zlib.decompressobj(-15) if member.compress_type == zipfile.ZIP_DEFLATED else None
    crc = 0
    written = 0
    request = make_request(url, start, start + member.compress_size - 1)
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        if response.status != 206:
            raise RuntimeError(f"server ignored the range request (HTTP {response.status})")
        while chunk := response.read(CHUNK):
            data = decompress.decompress(chunk) if decompress else chunk
            crc = zlib.crc32(data, crc)
            written += len(data)
            out.write(data)
        if decompress:
            data = decompress.flush()
            crc = zlib.crc32(data, crc)
            written += len(data)
            out.write(data)
    if written != member.file_size or crc != member.CRC:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"corrupt download ({written} of {member.file_size} bytes, CRC mismatch={crc != member.CRC})")
    part.replace(target)


class RangeReader(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests (enough for zipfile to read the file list)."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        with urllib.request.urlopen(make_request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        data = http_get(self.url, self.pos, end)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


# --------------------------------------------------------------------------- HTTP


def make_request(url: str, start: int | None = None, end: int | None = None, method: str = "GET") -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    return urllib.request.Request(url, headers=headers, method=method)


def http_get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    """GET a URL (or a byte range of it), retrying transient failures."""
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(make_request(url, start, end), timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise
            error: Exception = exc
        except (urllib.error.URLError, OSError) as exc:
            error = exc
        if attempt == ATTEMPTS - 1:
            raise error
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def write_bytes_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


if __name__ == "__main__":
    sys.exit(main())
