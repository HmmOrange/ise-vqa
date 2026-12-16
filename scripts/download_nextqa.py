"""Download NExT-QA's validation split into data/.

    python scripts/download_nextqa.py               # questions + videos of the first 100 MC and first 100 OE questions
    python scripts/download_nextqa.py --first 500   # ... of the first 500 of each
    python scripts/download_nextqa.py --first all   # ... of the whole split (570 videos, ~2.5 GB)
    python scripts/download_nextqa.py --first 0     # questions only

Questions come from the authors' GitHub repos, pinned to the commit current at
download time, and are saved unchanged to data/questions/raw/nextqa/:
- val_mc.csv: 4996 multiple-choice questions (github.com/doc-doc/NExT-QA),
- val_oe.csv: 5343 open-ended questions (github.com/doc-doc/NExT-OE).
They are separate lists with different questions about the same 570 videos.

Videos come from the Hugging Face mirror datasets/VLM2Vec/NExTQA (videos.zip). Only the
videos needed are fetched, one range request each, and saved as
data/videos/nextqa/<video>.mp4. Existing files of the right size are skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from download_egoschema import fetch_member, http_get, remote_zip_members, write_bytes_atomic

from ise_vqa.project import Project

SOURCES = {  # saved name -> (GitHub repo, path in it)
    "val_mc.csv": ("doc-doc/NExT-QA", "dataset/nextqa/val.csv"),
    "val_oe.csv": ("doc-doc/NExT-OE", "dataset/nextqa/val.csv"),
}
VIDEO_ZIP = "https://huggingface.co/datasets/VLM2Vec/NExTQA/resolve/main/videos.zip"


def count(text: str) -> int | None:
    return None if text == "all" else int(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--first", type=count, default=100, metavar="N",
                        help="get the videos of the first N questions of each version, or 'all' (default 100)")
    parser.add_argument("--workers", type=int, default=4, help="parallel video downloads (default 4)")
    parser.add_argument("--force", action="store_true", help="download the question files again even if present")
    args = parser.parse_args(argv)

    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / "nextqa"
    download_questions(raw_dir, args.force)
    wanted: set[str] = set()
    for name in SOURCES:
        wanted |= {row["video"] for row in read_rows((raw_dir / name).read_bytes())[: args.first]}
    failed = download_videos(wanted, project.videos_dir / "nextqa", args.workers)
    if failed:
        print(f"{len(failed)} video(s) are missing: {failed[:5]}; run the script again to retry.", file=sys.stderr)
        return 1
    print("Done. Next: python scripts/normalize_nextqa.py")
    return 0


def read_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def download_questions(raw_dir: Path, force: bool) -> None:
    if not force and all((raw_dir / name).is_file() for name in (*SOURCES, "source.json")):
        print(f"Questions already in {raw_dir} (use --force to download them again).")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, (repo, path) in SOURCES.items():
        commit = json.loads(http_get(f"https://api.github.com/repos/{repo}/commits/main"))["sha"]
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        print(f"Downloading {url}")
        data = http_get(url)
        rows = read_rows(data)
        if not rows or not {"video", "question", "answer", "qid", "type"} <= rows[0].keys():
            raise RuntimeError(f"{url} is not a NExT-QA question file")
        write_bytes_atomic(raw_dir / name, data)
        files[name] = {"url": url, "ref": commit, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    source = {
        "benchmark": "NExT-QA",
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
        "videos": VIDEO_ZIP,
    }
    write_bytes_atomic(raw_dir / "source.json", json.dumps(source, indent=2).encode("utf-8"))


def download_videos(wanted: set[str], video_dir: Path, workers: int) -> list[str]:
    """Fetch the wanted videos out of the remote zip. Returns the ones that failed or weren't found."""
    if not wanted:
        return []
    video_dir.mkdir(parents=True, exist_ok=True)
    members = {Path(m.filename).stem: m for m in remote_zip_members(VIDEO_ZIP)
               if m.filename.endswith(".mp4") and "__MACOSX" not in m.filename}
    failed = sorted(wanted - members.keys())
    jobs = []
    for video in sorted(wanted & members.keys()):
        target = video_dir / f"{video}.mp4"
        if not (target.is_file() and target.stat().st_size == members[video].file_size):
            jobs.append((video, target))
    size = sum(members[video].compress_size for video, _ in jobs)
    print(f"{len(wanted)} videos wanted, {len(jobs)} to download ({size / 1e6:.0f} MB) into {video_dir}")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fetch_member, VIDEO_ZIP, members[v], target): v for v, target in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:  # keep going; the rest can still finish
                failed.append(futures[future])
                print(f"  failed {futures[future]}: {exc}", file=sys.stderr)
    return failed


if __name__ == "__main__":
    sys.exit(main())
