"""Check the bundled offline demo, blind key alignment and all preview media links."""

import json
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import unquote

from PIL import Image

from backends.i2v_engine import check_video
from config import ROOT
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem, read_rows, safe_path, unique
from schemas.prediction_io import MODES
from scripts.export_blind_eval import HumanReference
from scripts.validate_outputs import require


class MediaLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        if tag in ("img", "video"):
            self.paths.append(unquote(dict(attrs)["src"]))


def check():
    data = ROOT / "data/mock"
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    refs = unique(read_rows(data / "human_reference.jsonl", HumanReference))
    kb = data / "internal_media_kb"
    texts = unique(read_rows(kb / "kb_text.jsonl", KBTextItem), "record_id")
    media = unique(read_rows(kb / "kb_media.jsonl", KBMediaItem), "media_id")
    require(len(samples) == 10 and refs.keys() == samples.keys(), "sample coverage")
    for s in samples.values():
        guard = IsolationFilter(s.isolation_meta)
        guard.audit([r for r in [*texts.values(), *media.values()] if r.event_id == s.event_id])
        ref = refs[s.sample_id]
        require(ref.record_id in guard.records and ref.record_id not in texts, "reference overlap")
        require(all(r.text.strip() != ref.text.strip() for r in texts.values()), "duplicate reference")
    for item in media.values():
        file = safe_path(kb, item.media_path)
        if item.media_type == "video":
            check_video(file)
        else:
            with Image.open(file) as im:
                im.verify()
    exp = ROOT / "outputs/demo"
    public = exp / "blind/public"
    entries = [json.loads(line) for line in (public / "items.jsonl").read_text().splitlines()]
    keys = [json.loads(line) for line in (exp / "blind/private_key.jsonl").read_text().splitlines()]
    require(len(entries) == len(keys) == 50, "item count")
    require(len({r["blind_id"] for r in keys}) == 50, "duplicate blind IDs")
    require(
        Counter((r["sample_id"], r["method"]) for r in keys)
        == Counter((s, m) for s in samples for m in [*MODES, "human_reference"]),
        "key coverage",
    )
    for row, key in zip(entries, keys, strict=True):
        require(
            set(row) == {"blind_id", "language", "background", "proposition", "text", "image", "video"},
            "public fields",
        )
        uid = row["blind_id"]
        require(
            uid == key["blind_id"] and key["stance"] == samples[key["sample_id"]].stance, "blind mapping"
        )
        for kind in ("image", "video"):
            if row[kind]:
                file = safe_path(public, row[kind])
                require(file.stem == uid and file.is_file(), "blind asset mismatch")
    links = MediaLinks()
    links.feed((exp / "index.html").read_text())
    require(
        len(links.paths) == 80
        and all(safe_path(ROOT, "outputs/demo/" + p).is_file() for p in links.paths),
        "preview links",
    )
    print(
        f"Package OK: {len(texts)} texts, {len(media)} media, {len(keys)} blind rows, {len(links.paths)} preview links"
    )


if __name__ == "__main__":
    check()
