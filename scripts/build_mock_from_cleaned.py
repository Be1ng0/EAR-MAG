"""Create a reproducible event-wise holdout. Original cleaned files are read-only."""

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg

from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem, safe_path


def write_rows(path, rows):
    with path.open("w", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def media(record):
    for key in ("image", "video"):
        labels = {label[key + "_id"]: label for label in record["media_labels"][key + "s"]}
        for m in record["content"][key + "s"]:
            mid = m[key + "_id"]
            yield mid, key, m["file_path"], labels.get(mid, {})


def usable(label):
    return label.get("usable", "yes") == "yes" and label.get("event_consistent", "yes") == "yes"


def author_stances(row, targets):
    return {
        targets[a["target_id"]]: a["stance"]
        for a in row["annotations"]
        if a["target_id"] in targets
        and a["holder_type"] == "author"
        and a["stance"] in ("support", "oppose")
    }


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def build(root, out, seed):
    rng = random.Random(seed)
    kb = out / "internal_media_kb"
    kb.mkdir(parents=True, exist_ok=True)
    samples, texts, assets, refs = [], [], [], []
    for path in sorted(root.glob("E_*/data/cleaned.json")):
        data = json.loads(path.read_text(encoding="utf8"))
        (event,) = data["events"]
        eid = event["event_id"]
        targets = {
            t["target_id"]: t["statement"] for t in data["targets"] if t["statement_type"] == "opinion"
        }
        rows = {r["record_id"]: r for r in data["records"] if r["event_id"] == eid}
        chosen = {}
        for tid, p in targets.items():
            for stance in ("support", "oppose"):
                candidates = [
                    r
                    for r in rows.values()
                    if author_stances(r, targets).get(p) == stance
                    and r["record_id"] not in chosen.values()
                ]

                def priority(r):
                    has_image = any(k == "image" and usable(label) for _, k, _, label in media(r))
                    text = r["content"]["text"]
                    return (not has_image, "@" in text, abs(len(text) - 90))

                sid = f"{eid}_{tid.split('_')[-1]}_{stance}"
                if not candidates:
                    raise ValueError(f"No author reference: {sid}")
                chosen[sid] = min(candidates, key=priority)["record_id"]

        # Hold out parents of the chosen comments too. Keep roughly 75% per source type.
        held = set(chosen.values())
        held.update(
            rows[r]["content"]["parent_record_id"]
            for r in chosen.values()
            if rows[r]["content"].get("parent_record_id") in rows
        )
        for kind in sorted({r["source"]["type"] for r in rows.values()}):
            group = [rid for rid, r in rows.items() if r["source"]["type"] == kind]
            other = [rid for rid in group if rid not in held]
            rng.shuffle(other)
            held.update(other[: max(0, round(len(group) * 0.25) - len(group) + len(other))])
        held_text = {rows[r]["content"]["text"].strip() for r in held}
        held.update(r for r in rows if rows[r]["content"]["text"].strip() in held_text)
        blocked = {"blocked_record_ids": sorted(held), "blocked_image_ids": [], "blocked_video_ids": []}
        hashes = set()
        directory = path.parents[1]
        for rid in sorted(held):
            for mid, kind, rel, label in media(rows[rid]):
                blocked[f"blocked_{kind}_ids"].append(mid)
                hashes.add(digest(safe_path(directory, rel)))
        for sid, rid in chosen.items():
            tid, stance = sid.rsplit("_", 2)[-2:]
            proposition = next(v for k, v in targets.items() if k.endswith("_" + tid))
            facts = [s for s in re.split("[，。；]", event["summary"]) if s]
            samples.append(
                EvalSample(
                    sample_id=sid,
                    event_id=eid,
                    language=event["language"],
                    subset="core_dual_zh",
                    background={"summary": event["summary"], "known_facts": facts},
                    proposition=proposition,
                    stance=stance,
                    isolation_meta=blocked,
                ).model_dump()
            )
            ref = {
                "sample_id": sid,
                "record_id": rid,
                "text": rows[rid]["content"]["text"],
                "image_path": None,
                "video_path": None,
            }
            for mid, kind, rel, label in media(rows[rid]):
                if usable(label) and not ref[kind + "_path"]:
                    dest = out / "references" / Path(rel).name
                    dest.parent.mkdir(exist_ok=True)
                    shutil.copyfile(safe_path(directory, rel), dest)
                    ref[kind + "_path"] = str(dest.relative_to(out))
            refs.append(ref)
        for rid, r in rows.items():
            if rid in held:
                continue
            text = r["content"]["text"].strip()
            stances = author_stances(r, targets)
            if text:
                texts.append(
                    KBTextItem(
                        record_id=rid,
                        event_id=eid,
                        text=text,
                        language=event["language"],
                        record_type="comment_arg" if stances else "no_stance_bg",
                        stance_by_proposition=stances,
                    ).model_dump(exclude_defaults=True)
                )
            for mid, kind, rel, label in media(r):
                src = safe_path(directory, rel)
                if not usable(label) or digest(src) in hashes:
                    continue
                dest = kb / eid / Path(rel).name
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(src, dest)
                hints = {
                    targets[s["target_id"]]: s["stance"]
                    for s in label.get("stances", [])
                    if s["target_id"] in targets
                }
                item = KBMediaItem(
                    media_id=mid,
                    record_id=rid,
                    event_id=eid,
                    media_type=kind,
                    media_path=str(dest.relative_to(kb)),
                    visual_caption=label.get("prompt") or "",
                    ocr_text=" ".join(label.get("on_screen_text") or []),
                    tags=[
                        label[k]
                        for k in ("scene", "presentation_form", "visual_style", "visual_stance")
                        if label.get(k)
                    ],
                    stance_by_proposition=hints,
                    parent_text=text[:300],
                )
                assets.append(item.model_dump(exclude_defaults=True))
                if kind == "video":
                    frame = dest.with_suffix(".jpg")
                    subprocess.run(
                        [
                            imageio_ffmpeg.get_ffmpeg_exe(),
                            "-loglevel",
                            "error",
                            "-y",
                            "-i",
                            str(dest),
                            "-frames:v",
                            "1",
                            "-q:v",
                            "3",
                            str(frame),
                        ],
                        check=True,
                    )
                    if not frame.exists():
                        raise ValueError(f"No frame: {mid}")
                    assets.append(
                        item.model_copy(
                            update=dict(
                                media_id="KF_" + mid,
                                media_type="video_keyframe",
                                parent_video_id=mid,
                                media_path=str(frame.relative_to(kb)),
                            )
                        ).model_dump(exclude_defaults=True)
                    )
        print(eid, len(rows) - len(held), "of", len(rows), "records released")
    if not samples:
        raise ValueError("No E_*/data/cleaned.json found")
    write_rows(out / "eval_dataset.jsonl", samples)
    write_rows(out / "human_reference.jsonl", refs)
    write_rows(kb / "kb_text.jsonl", texts)
    write_rows(kb / "kb_media.jsonl", assets)
    examples = [
        dict(
            proposition="图书馆应增设自习桌",
            aspect="高峰找座",
            route="RETRIEVE_DISPLAY",
            visual="阅览区书桌",
        ),
        dict(
            proposition="借书应网上预约", aspect="取书流程", route="PLAN_GENERATE", visual="无文字流程图"
        ),
        dict(
            proposition="公园应延长开放时间",
            aspect="晚间散步",
            route="RETRIEVE_DISPLAY",
            visual="步道照明",
        ),
    ]
    (out / "icl_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    print(len(samples), "samples,", len(texts), "texts,", len(assets), "media")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "Desktop/毕设")
    ap.add_argument("--out", type=Path, default=Path("data/mock"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build(args.root, args.out, args.seed)
