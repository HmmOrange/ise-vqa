"""Make VideoTree's EgoSchema frames and EVA-CLIP-8B frame features, with upstream's own scripts.

Runs pipelines/videotree/data_extraction/extract_images.py (1 fps JPEG frames) and then
extract_features.py (EVA-CLIP-8B features, one .pt per video), exactly as written, except
for their placeholder paths, which this script replaces (the upstream README says to "update
the paths" before running them):

    /path/to/egoschema/videos            -> a folder of links to the chosen videos
    /path/to/data/egoschema_frames)      -> <cache>/frames   (sic: upstream's literal has the ')')
    path/to/data/egoschema_frames        -> <cache>/frames
    /path/to/egoschema/frame_features    -> <cache>/features
    ./data/subset_answers.json           -> a JSON whose keys are the chosen videos
    "BAAI/EVA-CLIP-8B"                   -> the local float16 copy from fetch_eva_clip.py

Run in VideoTree's environment, from the repo root (needs ~17 GB of free GPU memory):

    pipelines/videotree/.venv/bin/python adapters/videotree/prepare_features.py \
        --benchmark egoschema --subset subset --limit 100

Already extracted videos are skipped. Upstream's model download (BAAI/EVA-CLIP-8B) goes
to the Hugging Face cache.
"""

import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PIPELINE = os.path.join(ROOT, "pipelines", "videotree")


def read_ids(path):
    ids = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            for part in filter(None, (p.strip() for p in line.split(","))):
                if "-" in part:
                    a, b = part.split("-")
                    ids.extend(range(int(a), int(b) + 1))
                else:
                    ids.append(int(part))
    return ids


def chosen_videos(benchmark, subset, limit):
    with open(os.path.join(ROOT, "data", "questions", "normalized", benchmark + ".json"), encoding="utf-8") as handle:
        questions = json.load(handle)
    if subset:
        by_id = {int(q["id"]): q for q in questions}
        questions = [by_id[i] for i in read_ids(os.path.join(ROOT, "configs", "subsets", benchmark, subset + ".txt"))]
    if limit:
        questions = questions[:limit]
    videos = []
    for q in questions:
        if q["video"] not in videos:
            videos.append(q["video"])
    return videos


def run_upstream(script, replacements):
    """Execute an upstream script as __main__ with its placeholder path literals replaced."""
    path = os.path.join(PIPELINE, "data_extraction", script)
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    for old, new in replacements:
        quoted = [q % old for q in ("'%s'", '"%s"') if source.count(q % old)]
        if len(quoted) != 1 or source.count(quoted[0]) != 1:
            raise RuntimeError("%s: expected the literal %r once, found %s" % (script, old, quoted))
        source = source.replace(quoted[0], repr(new))
    exec(compile(source, path, "exec"), {"__name__": "__main__", "__file__": path})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", default="egoschema")
    parser.add_argument("--subset")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--cache", default=os.path.join(PIPELINE, "cache"), help="default: pipelines/videotree/cache")
    parser.add_argument("--eva-clip", default=os.path.join(PIPELINE, "cache", "models", "EVA-CLIP-8B-fp16"),
                        help="local EVA-CLIP-8B from fetch_eva_clip.py (default: pipelines/videotree/cache/models/EVA-CLIP-8B-fp16)")
    args = parser.parse_args()
    if args.benchmark != "egoschema":
        raise SystemExit("VideoTree's released extraction and tree code covers EgoSchema only (see adapters/videotree/README.md)")

    cache = os.path.join(args.cache, args.benchmark)
    frames_dir = os.path.join(cache, "frames")
    features_dir = os.path.join(cache, "features")
    os.makedirs(features_dir, exist_ok=True)

    videos = chosen_videos(args.benchmark, args.subset, args.limit)
    names = [os.path.splitext(os.path.basename(v))[0] for v in videos]
    todo = [(v, n) for v, n in zip(videos, names) if not os.path.isfile(os.path.join(features_dir, n + ".pt"))]
    print("%d videos, %d without features" % (len(videos), len(todo)), flush=True)
    if not todo:
        return 0

    # Work folders: only the videos still to do, so upstream's directory loops see nothing else.
    work = os.path.join(cache, "_work")
    shutil.rmtree(work, ignore_errors=True)
    links = os.path.join(work, "videos")
    frames_work = os.path.join(work, "frames")
    os.makedirs(links)
    for video, name in todo:
        os.symlink(os.path.join(ROOT, "data", "videos", video), os.path.join(links, os.path.basename(video)))
    keys_file = os.path.join(work, "names.json")
    with open(keys_file, "w", encoding="utf-8") as handle:
        json.dump({name: None for _, name in todo}, handle)

    os.chdir(PIPELINE)
    sys.path.insert(0, PIPELINE)
    run_upstream("extract_images.py", [
        ("/path/to/egoschema/videos", links),
        ("/path/to/data/egoschema_frames)", frames_work),
    ])
    run_upstream("extract_features.py", [
        ("path/to/data/egoschema_frames", frames_work),
        ("/path/to/egoschema/frame_features", features_dir),
        ("./data/subset_answers.json", keys_file),
        ("BAAI/EVA-CLIP-8B", args.eva_clip),  # upstream comment: "or /path/to/local/EVA-CLIP-8B"
    ])

    os.makedirs(frames_dir, exist_ok=True)
    for _, name in todo:
        target = os.path.join(frames_dir, name)
        shutil.rmtree(target, ignore_errors=True)
        os.rename(os.path.join(frames_work, name), target)
    shutil.rmtree(work, ignore_errors=True)
    missing = [n for _, n in todo if not os.path.isfile(os.path.join(features_dir, n + ".pt"))]
    print("done; %d videos without features: %s" % (len(missing), missing[:5]), flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
