"""Blind items and answer keys are deliberately written to separate locations."""

import argparse
import csv
import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageOps

from config import ROOT
from schemas.dataset_io import EvalSample, Nonempty, Strict, read_rows, safe_path, unique
from schemas.prediction_io import MODES
from scripts.run_batch import experiment
from scripts.validate_outputs import require, validate


class HumanReference(Strict):
    sample_id: Nonempty
    record_id: Nonempty
    text: Nonempty
    image_path: str | None = None
    video_path: str | None = None


def clean_text(text):
    text = re.sub(r"https?://\S+", "", text)
    return re.sub(r"@[\w\-·]+", "[…]", text).strip()


def export(data, exp, refs_path, seed):
    rng = random.Random(seed)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    refs = unique(read_rows(refs_path, HumanReference))
    require(refs.keys() == samples.keys(), "Reference coverage")
    items = []
    for mode in MODES:
        predictions = validate(data, exp, mode)
        for sid in samples:
            items.append((sid, mode, predictions[sid].output, exp.parent.parent))
    for sid, ref in refs.items():
        require(
            ref.record_id in samples[sid].isolation_meta.blocked_record_ids, "Reference not isolated"
        )
        items.append((sid, "human_reference", ref, refs_path.parent))
    rng.shuffle(items)
    target = exp / "blind"
    require(not target.exists(), "blind directory already exists, archive it before a new export")
    with tempfile.TemporaryDirectory(dir=exp) as tmp:
        base = Path(tmp) / "blind"
        public = base / "public"
        (public / "media").mkdir(parents=True)
        with (
            (public / "items.jsonl").open("w", encoding="utf8") as stream,
            (base / "private_key.jsonl").open("w") as keys,
            (public / "ratings.csv").open("w", newline="") as file,
        ):
            writer = csv.writer(file)
            writer.writerow(
                [
                    "blind_id",
                    "relevance",
                    "stance",
                    "coordination",
                    "factuality",
                    "persuasiveness",
                    "notes",
                ]
            )
            for sid, method, result, root in items:
                uid = f"{rng.getrandbits(80):020x}"
                sample = samples[sid]
                entry = dict(
                    blind_id=uid,
                    background=sample.background.model_dump(),
                    proposition=sample.proposition,
                    language=sample.language,
                    text=clean_text(result.text),
                    image=None,
                    video=None,
                )
                if result.image_path:
                    entry["image"] = f"media/{uid}.jpg"
                    with Image.open(safe_path(root, result.image_path)) as im:
                        picture = ImageOps.exif_transpose(im).convert("RGB")
                        picture.info.clear()
                        picture.save(public / entry["image"], quality=95)
                if result.video_path:
                    entry["video"] = f"media/{uid}.mp4"
                    subprocess.run(
                        [
                            imageio_ffmpeg.get_ffmpeg_exe(),
                            "-loglevel",
                            "error",
                            "-i",
                            str(safe_path(root, result.video_path)),
                            "-map",
                            "0:v:0",
                            "-map",
                            "0:a?",
                            "-map_metadata",
                            "-1",
                            "-map_chapters",
                            "-1",
                            "-c",
                            "copy",
                            str(public / entry["video"]),
                        ],
                        check=True,
                    )
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                keys.write(
                    json.dumps(dict(blind_id=uid, sample_id=sid, method=method, stance=sample.stance))
                    + "\n"
                )
                writer.writerow([uid] + [""] * 6)
        base.rename(target)
    print(len(items), "blind items:", target / "public")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/mock")
    ap.add_argument("--exp_name", default="demo")
    ap.add_argument("--references", type=Path)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    export(
        args.data,
        experiment(args.exp_name),
        args.references or args.data / "human_reference.jsonl",
        args.seed,
    )
