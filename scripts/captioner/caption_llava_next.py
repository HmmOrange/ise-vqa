"""Caption videos at 1 fps with LLaVA-1.6 (LLaVA-NeXT), for caption-based pipelines.

Owner's choice (2026-12-29): LLoVi and VideoTree read these captions on NExT-QA. VideoTree's
paper (Tab. 14) reports a "unified captioner, LLaVA1.6-7B" run without giving the checkpoint,
prompt or decoding; those below are this repo's choices, recorded in the .meta.json written
next to the captions.

    bash scripts/captioner/setup_env.sh          # once: scripts/captioner/.venv
    scripts/captioner/.venv/bin/python scripts/captioner/caption_llava_next.py \
        --benchmark nextqa --subset val_mc_first100

Writes data/captions/<benchmark>/<name>.json as {video_id: [caption at 0 s, 1 s, ...]},
the layout of LLoVi's own caption files. Resumable: videos already in the file are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "llava-hf/llava-v1.6-vicuna-7b-hf"
PROMPT = "Describe this image in one sentence."
FPS = 1.0
MAX_NEW_TOKENS = 60


def read_ids(path: Path) -> list[int]:
    ids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        for part in line.split(","):
            if "-" in part:
                a, b = part.split("-")
                ids.extend(range(int(a), int(b) + 1))
            else:
                ids.append(int(part))
    return ids


def videos_for(benchmark: str, subset: str | None, limit: int | None) -> list[str]:
    questions = json.loads((ROOT / "data/questions/normalized" / f"{benchmark}.json").read_text(encoding="utf-8"))
    by_id = {int(q["id"]): q for q in questions}
    if subset:
        chosen = [by_id[i] for i in read_ids(ROOT / "configs/subsets" / benchmark / f"{subset}.txt")]
    else:
        chosen = questions
    if limit:
        chosen = chosen[:limit]
    videos: list[str] = []
    for q in chosen:
        if q["video"] not in videos:
            videos.append(q["video"])
    return videos


def sample_frames(path: Path, fps: float):
    """Frames at t = 0, 1/fps, 2/fps, ... seconds, as RGB PIL images."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    t = 0.0
    while True:
        index = int(round(t * native))
        if index >= count:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        t += 1.0 / fps
    cap.release()
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--subset", help="configs/subsets/<benchmark>/<name>.txt; default: every question")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--name", default="llava-v1.6-vicuna-7b_fps1")
    args = parser.parse_args()

    import torch
    from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

    out = ROOT / "data/captions" / args.benchmark / f"{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    captions: dict[str, list[str]] = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    meta = {
        "model": MODEL, "prompt": PROMPT, "fps": FPS, "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS, "dtype": "float16",
        "frame_times": "t = 0, 1, 2, ... s, nearest native frame", "written_by": "scripts/captioner/caption_llava_next.py",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    videos = [v for v in videos_for(args.benchmark, args.subset, args.limit)]
    todo = [v for v in videos if Path(v).stem not in captions]
    print(f"{len(videos)} videos, {len(todo)} to caption -> {out}", flush=True)
    if not todo:
        return 0

    processor = LlavaNextProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = "left"
    model = LlavaNextForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda:0").eval()
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True)

    for n, video in enumerate(todo, 1):
        start = time.time()
        frames = sample_frames(ROOT / "data/videos" / video, FPS)
        if not frames:
            print(f"[{n}/{len(todo)}] {video}: no frames read, skipped", file=sys.stderr, flush=True)
            continue
        caps: list[str] = []
        for i in range(0, len(frames), args.batch_size):
            batch = frames[i:i + args.batch_size]
            inputs = processor(images=batch, text=[text] * len(batch), return_tensors="pt", padding=True).to("cuda:0", torch.float16)
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            new = ids[:, inputs["input_ids"].shape[1]:]
            caps.extend(s.strip() for s in processor.batch_decode(new, skip_special_tokens=True))
        captions[Path(video).stem] = caps
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(captions, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)
        print(f"[{n}/{len(todo)}] {video}: {len(caps)} captions, {time.time() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
