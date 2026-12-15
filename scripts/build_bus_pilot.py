"""Isolate a single opinion pair and screen the training-free retrieval pool before use."""

import argparse
import json
import re
import shutil
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from config import ROOT
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem, read_rows, safe_path
from scripts.build_mock_from_cleaned import write_rows

EVENT = "E_HZ_BUS_01"
PAIR = EVENT + "_V02_"
DATA = ROOT / "data" / "bus_pilot"
EXP = ROOT / "outputs" / "bus_pilot"


def clean(text):
    return re.sub(r"[^一-鿿0-9a-z]", "", re.sub(r"https?://\S+|@\S+|#.*?#", "", text.lower()))


def grey(file):
    with Image.open(file) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L").resize((32, 32)), dtype=float)


def near_text(a, b):
    if not a or not b:
        return 0
    if a == b:
        return 1
    if min(len(a), len(b)) < 20 or min(len(a), len(b)) / max(len(a), len(b)) < 0.8:
        return 0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def build(event_dir):
    source = ROOT / "data/mock"
    original = source / "internal_media_kb"
    dest = DATA / "internal_media_kb"
    dest.mkdir(parents=True, exist_ok=True)
    samples = [
        s for s in read_rows(source / "eval_dataset.jsonl", EvalSample) if s.sample_id.startswith(PAIR)
    ]
    if (
        len(samples) != 2
        or {s.stance for s in samples} != {"support", "oppose"}
        or samples[0].proposition != samples[1].proposition
    ):
        raise ValueError("Expected two stances for one proposition")
    raw = json.loads((event_dir / "data/cleaned.json").read_text())
    held = {i for s in samples for i in s.isolation_meta.blocked_record_ids}
    held_images = {i for s in samples for i in s.isolation_meta.blocked_image_ids}
    refs = {
        r["record_id"]: clean(r["content"]["text"]) for r in raw["records"] if r["record_id"] in held
    }
    photos = {
        im["image_id"]: grey(safe_path(event_dir, im["file_path"]))
        for r in raw["records"]
        for im in r["content"]["images"]
        if im["image_id"] in held_images
    }
    if refs.keys() != held or photos.keys() != held_images:
        raise ValueError("Missing holdout sources")
    texts = [r for r in read_rows(original / "kb_text.jsonl", KBTextItem) if r.event_id == EVENT]
    images = [
        r
        for r in read_rows(original / "kb_media.jsonl", KBMediaItem)
        if r.event_id == EVENT and r.media_type == "image"
    ]
    excluded_text, excluded_images = {}, {}
    for r in texts:
        norm = clean(r.text)
        score, ref = max((near_text(norm, t), i) for i, t in refs.items())
        if score >= 0.90:
            excluded_text[r.record_id] = {"holdout": ref, "similarity": round(score, 4)}
    for im in images:
        vec = grey(safe_path(original, im.media_path))
        distance, ref = min((float(np.abs(vec - v).mean()), i) for i, v in photos.items())
        if distance <= 5:
            excluded_images[im.media_id] = {"holdout": ref, "gray_mae": round(distance, 3)}
        elif im.record_id in excluded_text:
            excluded_images[im.media_id] = {"blocked_parent": im.record_id}
    allowed_text = [r for r in texts if r.record_id not in excluded_text]
    allowed_images = [r for r in images if r.media_id not in excluded_images]
    for s in samples:
        s.isolation_meta.blocked_record_ids = sorted(held | set(excluded_text))
        s.isolation_meta.blocked_image_ids = sorted(held_images | set(excluded_images))
        IsolationFilter(s.isolation_meta).audit(allowed_text + allowed_images)
    for im in allowed_images:
        path = safe_path(dest, im.media_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe_path(original, im.media_path), path)
    write_rows(DATA / "eval_dataset.jsonl", [s.model_dump() for s in samples])
    write_rows(dest / "kb_text.jsonl", [r.model_dump(exclude_defaults=True) for r in allowed_text])
    write_rows(dest / "kb_media.jsonl", [r.model_dump(exclude_defaults=True) for r in allowed_images])
    counts = {
        "source_text": len(texts),
        "source_images": len(images),
        "text": len(allowed_text),
        "images": len(allowed_images),
        "extra_blocked_text": len(excluded_text),
        "extra_blocked_images": len(excluded_images),
    }
    report = dict(counts=counts, excluded_text=excluded_text, excluded_images=excluded_images)
    (DATA / "dedup.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--event_dir", type=Path, default=Path.home() / "Desktop/毕设" / EVENT)
    build(ap.parse_args().event_dir)
