"""Download the traffic benchmark (VSS_FULL_80Q) into data/.

    uv run python scripts/download_traffic.py                      # annotations + all 80 videos (~0.7 GB)
    uv run python scripts/download_traffic.py --videos none        # annotations only
    uv run python scripts/download_traffic.py --zip <file.zip>     # from an already downloaded zip

80 Vietnamese open-ended questions about traffic camera clips, published as one zip on
Google Drive. The zip also holds ~400 MB of review images and a PDF that a run doesn't
need, so only the needed files are fetched, one range request each.

Annotations are saved unchanged to data/questions/raw/traffic/, with a source.json that
records where they came from and the benchmark's revision. Videos are saved as
data/videos/traffic/<question_id>.mp4; existing files of the right size are skipped, so
an interrupted download can simply be started again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Callable

from download_egoschema import fetch_member, remote_zip_members, write_bytes_atomic

from ise_vqa.project import Project

BENCHMARK = "traffic"
DRIVE_ID = "1I5uwarE92PzNg0DgcZA5d0-egHTqUvnb"
DRIVE_PAGE = f"https://drive.google.com/file/d/{DRIVE_ID}/view"
# confirm=t skips Drive's "can't scan this file for viruses" page.
DRIVE_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
ANNOTATION_FILES = (
    "benchmark/annotations/benchmark.json",
    "benchmark/analysis/capabilities.json",
    "benchmark/revision.json",
)
VIDEO_PREFIX = "benchmark/videos/"

Fetch = Callable[[zipfile.ZipInfo, Path], None]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--videos", choices=("all", "none"), default="all", help="download the videos (default) or not")
    parser.add_argument("--workers", type=int, default=4, help="parallel video downloads (default 4)")
    parser.add_argument("--zip", type=Path, default=None, help="read this local copy of the zip instead of Google Drive")
    args = parser.parse_args(argv)

    project = Project.load()
    raw_dir = project.data_dir / "questions" / "raw" / BENCHMARK
    video_dir = project.videos_dir / BENCHMARK

    if args.zip:
        print(f"Reading {args.zip}")
        with zipfile.ZipFile(args.zip) as archive:
            members = archive.infolist()

        def fetch(member: zipfile.ZipInfo, target: Path) -> None:
            extract_member(args.zip, member, target)
    else:
        print(f"Listing {DRIVE_PAGE} …")
        try:
            members = remote_zip_members(DRIVE_URL)
        except (OSError, KeyError, zipfile.BadZipFile) as exc:
            print(f"error: could not read the zip on Google Drive ({exc}).\n"
                  f"Check that {DRIVE_PAGE} is shared with anyone who has the link and isn't over its "
                  "download quota, or download it yourself and pass --zip.", file=sys.stderr)
            return 1

        def fetch(member: zipfile.ZipInfo, target: Path) -> None:
            fetch_member(DRIVE_URL, member, target)

    download_annotations(members, raw_dir, fetch)
    if args.videos == "all":
        failed = download_videos(members, video_dir, fetch, args.workers)
        if failed:
            print(f"\n{len(failed)} video(s) are missing; run the script again to retry them.", file=sys.stderr)
            return 1
    print("\nDone. Next: uv run python scripts/normalize_traffic.py")
    return 0


def download_annotations(members: list[zipfile.ZipInfo], raw_dir: Path, fetch: Fetch) -> None:
    by_name = {member.filename: member for member in members}
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ANNOTATION_FILES:
        target = raw_dir / PurePosixPath(name).name
        fetch(by_name[name], target)
        data = target.read_bytes()
        files[target.name] = {"member": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    revision = json.loads((raw_dir / "revision.json").read_text(encoding="utf-8"))
    source = {
        "benchmark": "VSS_FULL_80Q",
        "url": DRIVE_PAGE,
        "revision": revision.get("revision"),
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
    }
    write_bytes_atomic(raw_dir / "source.json", json.dumps(source, indent=2).encode("utf-8"))
    print(f"Saved annotations to {raw_dir} (revision {source['revision']})")


def download_videos(members: list[zipfile.ZipInfo], video_dir: Path, fetch: Fetch, workers: int) -> list[str]:
    """Save every video of the zip into video_dir. Returns the names that failed."""
    video_dir.mkdir(parents=True, exist_ok=True)
    videos = {
        PurePosixPath(member.filename).name: member
        for member in members
        if member.filename.startswith(VIDEO_PREFIX) and member.filename.endswith(".mp4")
    }
    jobs = {
        name: member for name, member in videos.items()
        if not ((video_dir / name).is_file() and (video_dir / name).stat().st_size == member.file_size)
    }
    total = sum(member.file_size for member in jobs.values())
    print(f"{len(videos) - len(jobs)} of {len(videos)} videos already present; "
          f"{len(jobs)} to save ({total / 1e9:.2f} GB) into {video_dir}")
    free = shutil.disk_usage(video_dir).free
    if free < total * 1.05:
        print(f"error: only {free / 1e9:.1f} GB free in {video_dir}", file=sys.stderr)
        return sorted(jobs)

    failed = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(fetch, member, video_dir / name): name for name, member in jobs.items()}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as exc:  # keep going; the rest can still finish
                failed.append(futures[future])
                print(f"\n  failed {futures[future]}: {exc}", file=sys.stderr)
            print(f"\r  {count}/{len(jobs)} videos", end="", flush=True)
    if jobs:
        print()
    return sorted(failed)


def extract_member(zip_path: Path, member: zipfile.ZipInfo, target: Path) -> None:
    """Copy one member out of a local zip. zipfile checks its CRC while reading."""
    part = target.with_name(target.name + ".part")
    with zipfile.ZipFile(zip_path) as archive, archive.open(member) as src, part.open("wb") as out:
        shutil.copyfileobj(src, out, 1 << 20)
    part.replace(target)


if __name__ == "__main__":
    sys.exit(main())
