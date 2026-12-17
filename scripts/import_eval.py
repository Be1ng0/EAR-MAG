"""Import an event evaluation archive, keeping references outside generation inputs."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from config import ROOT
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem, read_rows, safe_path, unique


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_rows(path, rows):
    with path.open("w", encoding="utf8") as out:
        for row in rows:
            out.write(row.model_dump_json() + "\n")


def load_event(folder):
    model = json.loads((folder / "model_input.json").read_text(encoding="utf-8-sig"))
    selected = json.loads((folder / "selected_references.json").read_text(encoding="utf-8-sig"))
    with (folder / "reference_ground_truth.jsonl").open(encoding="utf-8-sig") as f:
        refs = [json.loads(line) for line in f if line.strip()]
    if refs != selected["references"]:
        raise ValueError(f"Reference files disagree in {folder}")
    with (folder / "eval_dataset.jsonl").open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    index = {r["task_id"]: r for r in rows}
    tasks = model["tasks"]
    if len(index) != len(rows) or set(index) != {t["task_id"] for t in tasks}:
        raise ValueError(f"Task ID mismatch in {folder}")
    samples = {}
    for task in tasks:
        sid = task["task_id"]
        row = index[sid]
        agent = row["agent_input"]
        stance = {"支持": "support", "反对": "oppose"}.get(task["stance"], task["stance"])
        if (
            row["event_id"],
            row["target_id"],
            agent["target_statement"],
            agent["stance"],
        ) != (
            model["event_id"],
            task["target_id"],
            task["proposition"],
            stance,
        ) or sid in samples:
            raise ValueError(f"Inconsistent task {sid}")
        samples[sid] = EvalSample(
            sample_id=sid,
            event_id=model["event_id"],
            subset=row["subset"],
            proposition=task["proposition"],
            stance=stance,
            background={"summary": model["event_background"], "known_facts": []},
            isolation_meta=row["isolation_meta"],
        )
    counts = Counter()
    files = set()
    for ref in refs:
        sid = ref["task_id"]
        sample = samples[sid]
        mask = sample.isolation_meta
        if (
            ref["event_id"] != sample.event_id
            or ref["stance"] != sample.stance
            or ref["target_id"] != index[sid]["target_id"]
            or ref["record_id"] not in mask.blocked_record_ids
        ):
            raise ValueError(f"Reference mismatch {ref['reference_id']}")
        counts[sid] += 1
        for kind, blocked in (("image", mask.blocked_image_ids), ("video", mask.blocked_video_ids)):
            for item in ref[kind + "s"]:
                path = safe_path(folder, item["file_path"])
                if item[kind + "_id"] not in blocked or not path.is_file():
                    raise ValueError(f"Invalid reference media {path}")
                files.add(path)
    mapping = {
        sid: dict(target_id=row["target_id"], folder=folder.name, references=counts[sid])
        for sid, row in index.items()
    }
    return list(samples.values()), mapping, refs, files


def build_kb(source, dest, samples, refs, hashes):
    dest.mkdir()
    guards = {}
    for sample in samples:
        guards.setdefault(sample.event_id, []).append(IsolationFilter(sample.isolation_meta))
    answers = {"".join(r["text"].split()).casefold() for r in refs if r.get("text")}
    coverage = {}
    for kind, schema, key in (("text", KBTextItem, "record_id"), ("media", KBMediaItem, "media_id")):
        name = f"kb_{kind}.jsonl"
        rows = unique(read_rows(source / name, schema), key).values() if source else []
        kept = []
        for row in rows:
            if row.event_id not in guards or not all(g.allows(row) for g in guards[row.event_id]):
                continue
            content = row.text if kind == "text" else row.parent_text
            if "".join(content.split()).casefold() in answers:
                continue
            if kind == "media":
                path = safe_path(source, row.media_path)
                checksum = digest(path)
                if checksum in hashes:
                    continue
                row.media_path = f"media/{checksum}{path.suffix}"
                target = safe_path(dest, row.media_path)
                target.parent.mkdir(exist_ok=True)
                if not target.exists():
                    shutil.copyfile(path, target)
            kept.append(row)
        write_rows(dest / name, kept)
        coverage[kind] = Counter(r.event_id for r in kept)
        if kind == "media" and kept:
            coverage["images"] = Counter(r.event_id for r in kept if r.media_type != "video")
    return coverage


def prepare(archive, out, kb=None):
    private = out.with_name(out.name + "_scoring")
    if out.exists() or private.exists():
        raise FileExistsError("请选择新的 --out，避免覆盖已冻结的实验数据")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        data = Path(tmp) / "inputs"
        data.mkdir()
        scoring = Path(tmp) / "scoring"
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if entry.is_dir() or "__MACOSX" in entry.filename:
                    continue
                target = safe_path(scoring, entry.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(entry) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        samples, mapping, refs, files = [], {}, [], set()
        for path in sorted(scoring.rglob("model_input.json")):
            batch, tasks, references, media = load_event(path.parent)
            samples.extend(batch)
            mapping.update(tasks)
            refs.extend(references)
            files.update(media)
        if not samples:
            raise ValueError("Missing model_input.json")
        unique(samples)
        write_rows(data / "eval_dataset.jsonl", samples)
        hashes = {digest(p) for p in files}
        coverage = build_kb(kb, data / "internal_media_kb", samples, refs, hashes)
        report = dict(
            archive_sha256=digest(archive),
            events=len({s.event_id for s in samples}),
            targets=len({(s.event_id, mapping[s.sample_id]["target_id"]) for s in samples}),
            tasks=len(samples),
            subsets=Counter(s.subset for s in samples),
            languages=Counter(s.language for s in samples),
            references=len(refs),
            reference_files=len(files),
            kb_coverage=coverage,
            kb_ready=bool(coverage.get("images"))
            and all(coverage["text"][s.event_id] or coverage["images"][s.event_id] for s in samples),
        )
        (data / "batch.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        (scoring / "task_index.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2))
        scoring.rename(private)
        try:
            data.rename(out)
        except OSError:
            private.rename(scoring)
            raise
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/paper_20261215")
    parser.add_argument("--kb", type=Path, help="独立的 internal_media_kb 目录")
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.out, args.kb), ensure_ascii=False, indent=2))
