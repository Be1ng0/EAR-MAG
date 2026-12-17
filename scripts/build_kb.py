"""Build a standardized internal_media_kb from heterogeneous multi-source event packages."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg

from schemas.dataset_io import KBMediaItem, KBTextItem, infer_language, read_rows, safe_path

PRIORITY_NAMES = {
    "dataset_b.json": 0,
    "dataset_final.json": 1,
    "step1_2_final.json": 2,
    "cleaned.json": 3,
    "已复核数据.json": 4,
    "dataset.json": 5,
    "step1_2_draft.json": 6,
    "records.json": 8,
}

SKIP_DIR_PARTS = {
    "__MACOSX",
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    "raw",
    "process",
    "rejected_images",
    "rejected_videos",
    "outputs",
}

SKIP_FILENAMES = {
    "raw.json",
    "event_meta.json",
    "cleaning_report.json",
    "dropped_records.json",
    "rejected_images_report.json",
    "model_input.json",
    "selected_references.json",
    "batch.json",
    "task_index.json",
    "dedup.json",
    "icl_examples.json",
    "package.json",
    "manifest.json",
    "topic_index.json",
}

STANCE_MAP = {
    "support": "support",
    "oppose": "oppose",
    "支持": "support",
    "反对": "oppose",
}

UNUSABLE_VALUES = {"no", "false", "0", "unusable", "invalid", "reject", "rejected"}
INCONSISTENT_VALUES = {"no", "false", "0", "wrong_event", "inconsistent", "irrelevant"}


@dataclass
class JsonCandidate:
    priority: int
    is_zip: bool
    source_label: str
    root_path: Path
    json_path: Path | None = None
    zip_path: Path | None = None
    zip_member: str | None = None


def _is_skipped_parts(parts):
    return any(part in SKIP_DIR_PARTS or part.startswith(".") for part in parts)


def _is_skipped_filename(name):
    low = name.lower()
    if low in SKIP_FILENAMES:
        return True
    if any(token in low for token in ("backup", "dropped", "rejected", "report", "meta")):
        return True
    return False


def _filename_priority(name):
    if name in PRIORITY_NAMES:
        return PRIORITY_NAMES[name]
    low = name.lower()
    if low in PRIORITY_NAMES:
        return PRIORITY_NAMES[low]
    return 7


def _looks_like_event_dataset(data):
    if not isinstance(data, dict):
        return False
    records = data.get("records")
    if not isinstance(records, list) or not records:
        return False
    first = next((r for r in records if isinstance(r, dict)), None)
    if not first:
        return False
    has_id = bool(first.get("record_id") or first.get("id"))
    has_schema = any(k in data for k in ("events", "event", "event_id", "targets", "propositions")) or bool(
        first.get("event_id")
    )
    return has_id and has_schema


def discover_candidates(sources):
    """Discover dataset JSON candidates from directories, zip archives, and direct JSON files."""
    candidates = []
    for raw_source in sources:
        source = Path(raw_source).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Source not found: {source}")
        if source.is_file():
            if source.suffix.lower() == ".zip":
                candidates.extend(_discover_in_zip(source))
            elif source.suffix.lower() == ".json":
                candidates.append(
                    JsonCandidate(
                        priority=_filename_priority(source.name),
                        is_zip=False,
                        source_label=str(source),
                        root_path=source.parent,
                        json_path=source,
                    )
                )
            continue

        # Directory scan: collect JSON files and nested zip archives
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(source)
            if _is_skipped_parts(rel.parts[:-1]):
                continue
            suffix = path.suffix.lower()
            if suffix == ".json":
                if _is_skipped_filename(path.name):
                    continue
                candidates.append(
                    JsonCandidate(
                        priority=_filename_priority(path.name),
                        is_zip=False,
                        source_label=str(path),
                        root_path=source,
                        json_path=path,
                    )
                )
            elif suffix == ".zip":
                candidates.extend(_discover_in_zip(path))

    candidates.sort(key=lambda c: (c.priority, c.is_zip, c.source_label))
    return candidates


def _discover_in_zip(zip_path):
    found = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if not parts or _is_skipped_parts(parts[:-1]):
                continue
            name = parts[-1]
            if not name.lower().endswith(".json") or _is_skipped_filename(name):
                continue
            found.append(
                JsonCandidate(
                    priority=_filename_priority(name),
                    is_zip=True,
                    source_label=f"{zip_path}::{info.filename}",
                    root_path=zip_path.parent,
                    zip_path=zip_path,
                    zip_member=info.filename,
                )
            )
    return found


def _load_candidate_json(candidate, archive):
    if candidate.is_zip:
        raw = archive.read(candidate.zip_member).decode("utf-8-sig")
    else:
        raw = candidate.json_path.read_text(encoding="utf-8-sig")
    return json.loads(raw)


def _norm_str(val):
    if val is None:
        return ""
    return str(val).strip()


def _norm_stance(val):
    if val is None:
        return None
    return STANCE_MAP.get(str(val).strip().lower()) or STANCE_MAP.get(str(val).strip())


def _is_usable_media(label):
    usable = label.get("usable")
    if usable is False or _norm_str(usable).lower() in UNUSABLE_VALUES:
        return False
    consistent = label.get("event_consistent")
    if consistent is False or _norm_str(consistent).lower() in INCONSISTENT_VALUES:
        return False
    return True


def _extract_events_and_targets(data):
    root_event_id = _norm_str(data.get("event_id"))
    root_language = _norm_str(data.get("language"))
    events_raw = data.get("events")
    if isinstance(events_raw, dict):
        events_list = list(events_raw.values()) if all(isinstance(v, dict) for v in events_raw.values()) else [events_raw]
    elif isinstance(events_raw, list):
        events_list = [e for e in events_raw if isinstance(e, dict)]
    elif isinstance(data.get("event"), dict):
        event = data["event"]
        events_list = [
            {
                **event,
                "event_id": event.get("event_id") or event.get("id") or root_event_id,
                "language": event.get("language") or root_language,
            }
        ]
    else:
        events_list = []

    events_by_id = {}
    for ev in events_list:
        eid = _norm_str(ev.get("event_id") or ev.get("id"))
        if eid:
            events_by_id[eid] = ev
    default_event_id = next(iter(events_by_id), root_event_id)
    if root_event_id and root_event_id not in events_by_id:
        events_by_id[root_event_id] = {"language": root_language}

    targets_raw = data.get("targets") or data.get("propositions") or []
    targets = {}
    if isinstance(targets_raw, list):
        for t in targets_raw:
            if not isinstance(t, dict):
                continue
            if _norm_str(t.get("statement_type")).lower() == "description":
                continue
            tid = _norm_str(t.get("target_id") or t.get("id"))
            stmt = _norm_str(t.get("statement") or t.get("proposition") or t.get("text"))
            if tid and stmt:
                targets[tid] = stmt
    elif isinstance(targets_raw, dict):
        for tid, val in targets_raw.items():
            stmt = _norm_str(val.get("statement") if isinstance(val, dict) else val)
            if tid and stmt:
                targets[str(tid)] = stmt

    return events_by_id, default_event_id, targets


def _extract_text(record):
    content = record.get("content")
    if isinstance(content, dict):
        text = content.get("text") or content.get("body") or ""
    elif isinstance(content, str):
        text = content
    else:
        text = ""
    if not text:
        text = record.get("text") or record.get("body") or ""
    return _norm_str(text)


def _extract_source_url(record, media_obj=None, label=None):
    for keys in (("source_url", "media_source_url"), ("url", "original_url")):
        for container in (media_obj, label):
            if not isinstance(container, dict):
                continue
            for key in keys:
                val = _norm_str(container.get(key))
                if val:
                    return val
    source = record.get("source")
    if isinstance(source, dict):
        for key in ("url", "source_url", "link"):
            val = _norm_str(source.get(key))
            if val:
                return val
    for key in ("source_url", "url", "link"):
        val = _norm_str(record.get(key))
        if val:
            return val
    return None


def _extract_language(record, event_meta, text):
    for candidate in (record.get("language"), (event_meta or {}).get("language")):
        val = _norm_str(candidate)
        if val:
            return val
    if text:
        try:
            return infer_language(text, "")
        except ValueError:
            pass
    return "zh" if any(not ch.isascii() for ch in text) else "en"


def _extract_text_stances(record, targets):
    result = {}
    existing = record.get("stance_by_proposition")
    if isinstance(existing, dict):
        for prop, st in existing.items():
            norm = _norm_stance(st)
            if _norm_str(prop) and norm:
                result[_norm_str(prop)] = norm
    anns = record.get("annotations") or record.get("stance_annotations") or []
    if isinstance(anns, list):
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            holder = _norm_str(ann.get("holder_type")).lower()
            if holder and holder != "author":
                continue
            stance = _norm_stance(ann.get("stance"))
            if not stance:
                continue
            tid = _norm_str(ann.get("target_id"))
            prop = targets.get(tid) or _norm_str(ann.get("proposition") or ann.get("statement"))
            if prop:
                result[prop] = stance
    return result


def _extract_record_type(record, stances):
    explicit = _norm_str(record.get("record_type"))
    if explicit in ("event_desc", "no_stance_bg", "comment_arg"):
        return explicit
    if stances:
        return "comment_arg"
    source_type = ""
    if isinstance(record.get("source"), dict):
        source_type = _norm_str(record["source"].get("type")).lower()
    if source_type in ("event_desc", "official_notice"):
        return "event_desc"
    return "no_stance_bg"


def _extract_media_entries(record):
    """Yield (media_id, kind, file_path, media_obj, merged_label) for a record."""
    content = record.get("content") if isinstance(record.get("content"), dict) else {}
    media_labels = record.get("media_labels")

    labels_by_kind = {"image": {}, "video": {}}
    if isinstance(media_labels, dict):
        for kind in ("image", "video"):
            raw_list = media_labels.get(kind + "s") or media_labels.get(kind) or []
            if isinstance(raw_list, list):
                for lbl in raw_list:
                    if not isinstance(lbl, dict):
                        continue
                    mid = _norm_str(lbl.get(kind + "_id") or lbl.get("media_id") or lbl.get("id"))
                    if mid:
                        labels_by_kind[kind][mid] = lbl
    elif isinstance(media_labels, list):
        for lbl in media_labels:
            if not isinstance(lbl, dict):
                continue
            if lbl.get("video_id") or _norm_str(lbl.get("media_type")) == "video":
                mid = _norm_str(lbl.get("video_id") or lbl.get("media_id") or lbl.get("id"))
                if mid:
                    labels_by_kind["video"][mid] = lbl
            else:
                mid = _norm_str(lbl.get("image_id") or lbl.get("media_id") or lbl.get("id"))
                if mid:
                    labels_by_kind["image"][mid] = lbl

    yielded = set()
    for kind in ("image", "video"):
        items = content.get(kind + "s")
        if not isinstance(items, list):
            items = record.get(kind + "s")
        if not isinstance(items, list):
            items = []
        for idx, m in enumerate(items, 1):
            if not isinstance(m, dict):
                continue
            mid = _norm_str(m.get(kind + "_id") or m.get("media_id") or m.get("id"))
            if not mid:
                rid = _norm_str(record.get("record_id") or record.get("id") or "REC")
                mid = f"{'IMG' if kind == 'image' else 'VID'}_{rid}_{idx:04d}"
            rel = _norm_str(
                m.get("file_path") or m.get("local_path") or m.get("path") or m.get("media_path")
            )
            lbl = {**m, **labels_by_kind[kind].get(mid, {})}
            yielded.add((kind, mid))
            yield mid, kind, rel, m, lbl

    # Also handle generic top-level `media` list if present
    generic = content.get("media") if isinstance(content.get("media"), list) else record.get("media")
    if isinstance(generic, list):
        for idx, m in enumerate(generic, 1):
            if not isinstance(m, dict):
                continue
            mtype = _norm_str(m.get("media_type") or m.get("type")).lower()
            kind = "video" if mtype == "video" or m.get("video_id") else "image"
            mid = _norm_str(m.get(kind + "_id") or m.get("media_id") or m.get("id"))
            if not mid:
                rid = _norm_str(record.get("record_id") or record.get("id") or "REC")
                mid = f"{'IMG' if kind == 'image' else 'VID'}_{rid}_{idx:04d}"
            if (kind, mid) in yielded:
                continue
            rel = _norm_str(
                m.get("file_path") or m.get("local_path") or m.get("path") or m.get("media_path")
            )
            lbl = {**m, **labels_by_kind[kind].get(mid, {})}
            yielded.add((kind, mid))
            yield mid, kind, rel, m, lbl


def _extract_media_tags(label):
    tags = []
    seen = set()

    def add(val):
        text = _norm_str(val)
        if text and text not in seen:
            seen.add(text)
            tags.append(text)

    for key in ("scene", "presentation_form", "visual_style", "visual_stance", "text_relation"):
        add(label.get(key))

    usable = label.get("usable")
    if usable is not None and _norm_str(usable):
        val = "yes" if usable is True else ("no" if usable is False else _norm_str(usable))
        add(f"usable:{val}")

    watermark = label.get("watermark")
    if watermark is not None and _norm_str(watermark):
        val = "yes" if watermark is True else ("no" if watermark is False else _norm_str(watermark))
        add(f"watermark:{val}")

    if isinstance(label.get("tags"), list):
        for t in label["tags"]:
            add(t)

    return tags


def _extract_ocr_text(label):
    parts = []
    for key in ("ocr_text", "on_screen_text"):
        val = label.get(key)
        if isinstance(val, list):
            joined = " ".join(_norm_str(x) for x in val if _norm_str(x))
            if joined:
                parts.append(joined)
        elif isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return " ".join(parts).strip()


def _extract_media_stances(label, targets):
    result = {}
    existing = label.get("stance_by_proposition")
    if isinstance(existing, dict):
        for prop, st in existing.items():
            norm = _norm_stance(st)
            if _norm_str(prop) and norm:
                result[_norm_str(prop)] = norm
    raw = label.get("stances")
    if isinstance(raw, list):
        for s in raw:
            if not isinstance(s, dict):
                continue
            norm = _norm_stance(s.get("stance"))
            if not norm:
                continue
            tid = _norm_str(s.get("target_id"))
            prop = targets.get(tid) or _norm_str(s.get("proposition") or s.get("statement"))
            if prop:
                result[prop] = norm
    return result


class _ZipMediaIndex:
    def __init__(self, archive):
        self.archive = archive
        self.by_path = {}
        self.by_basename = defaultdict(list)
        for info in archive.infolist():
            if info.is_dir() or "__MACOSX" in info.filename:
                continue
            norm = Path(info.filename).as_posix().lstrip("./")
            self.by_path[norm] = info.filename
            self.by_basename[Path(norm).name].append(info.filename)


class _MediaResolver:
    """Resolve and copy media relative to an event dataset using a shared zip index."""

    def __init__(self, candidate, zip_index=None):
        self.candidate = candidate
        self._zip_index = zip_index
        self._fs_by_basename = None

    def _build_fs_index(self):
        if self._fs_by_basename is not None:
            return
        self._fs_by_basename = defaultdict(list)
        bases = []
        if self.candidate.json_path:
            bases.append(self.candidate.json_path.parent)
            if self.candidate.json_path.parent != self.candidate.root_path:
                bases.append(self.candidate.json_path.parent.parent)
        bases.append(self.candidate.root_path)
        seen_dirs = set()
        for base in bases:
            if not base.exists() or base in seen_dirs:
                continue
            seen_dirs.add(base)
            for p in base.rglob("*"):
                if p.is_file() and not _is_skipped_parts(p.relative_to(base).parts[:-1]):
                    self._fs_by_basename[p.name].append(p)

    def _resolve_zip_member(self, rel, raw_event_id):
        clean_rel = Path(rel.replace("\\", "/")).as_posix().lstrip("./")
        member_dir = Path(self.candidate.zip_member).parent
        prefixes = [member_dir, member_dir.parent, Path("")]
        if raw_event_id:
            prefixes.append(Path(raw_event_id))
        for prefix in prefixes:
            cand = (prefix / clean_rel).as_posix().lstrip("./")
            if cand in self._zip_index.by_path:
                return self._zip_index.by_path[cand]
        name = Path(clean_rel).name
        hits = self._zip_index.by_basename.get(name, [])
        if raw_event_id:
            for h in hits:
                if raw_event_id in h:
                    return h
        return hits[0] if hits else None

    def _resolve_fs_path(self, rel, raw_event_id):
        clean_rel = rel.replace("\\", "/").lstrip("./")
        bases = []
        if self.candidate.json_path:
            bases.append(self.candidate.json_path.parent)
            bases.append(self.candidate.json_path.parent.parent)
        bases.append(self.candidate.root_path)
        if raw_event_id:
            bases.append(self.candidate.root_path / raw_event_id)
        for base in bases:
            try:
                p = safe_path(base, clean_rel)
            except ValueError:
                continue
            if p.is_file():
                return p
        self._build_fs_index()
        hits = self._fs_by_basename.get(Path(clean_rel).name, [])
        if raw_event_id:
            for h in hits:
                if raw_event_id in str(h):
                    return h
        return hits[0] if hits else None

    def copy_to(self, rel, raw_event_id, dest_dir, media_id):
        """Copy resolved media file into dest_dir; return destination Path or None."""
        if not rel:
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        if self.candidate.is_zip:
            member = self._resolve_zip_member(rel, raw_event_id)
            if not member:
                return None
            filename = Path(member).name
            dest = _choose_dest_path(dest_dir, filename, media_id)
            with self._zip_index.archive.open(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            return dest

        src_path = self._resolve_fs_path(rel, raw_event_id)
        if not src_path:
            return None
        dest = _choose_dest_path(dest_dir, src_path.name, media_id)
        if dest.exists() and _sha256(dest) == _sha256(src_path):
            return dest
        shutil.copyfile(src_path, dest)
        return dest


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _safe_filename(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _choose_dest_path(dest_dir, original_name, media_id):
    safe_orig = _safe_filename(original_name)
    cand = dest_dir / safe_orig
    if not cand.exists():
        return cand
    suffix = Path(safe_orig).suffix
    return dest_dir / f"{_safe_filename(media_id)}{suffix}"


def _extract_video_keyframe(video_path, frame_path):
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            str(frame_path),
        ],
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"ffmpeg exited with status {result.returncode}")
    if not frame_path.is_file() or frame_path.stat().st_size == 0:
        raise ValueError(f"Empty keyframe extracted from {video_path}")


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        for row in rows:
            line = row.model_dump_json(exclude_defaults=True)
            line = line.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            f.write(line + "\n")
    Path(f.name).replace(path)


def parse_event_map(raw):
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    path = Path(raw)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--event-map must be a JSON object mapping source event_id to target event_id")
    return {str(k): str(v) for k, v in data.items()}


def load_only_events(eval_dataset_path):
    events = set()
    with Path(eval_dataset_path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                eid = _norm_str(row.get("event_id"))
                if eid:
                    events.add(eid)
    return sorted(events)


def build_kb(
    sources,
    out,
    *,
    event_map=None,
    only_events=None,
    skip_video_frames=False,
):
    """Scan heterogeneous event packages and write a validated internal_media_kb."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mapping = parse_event_map(event_map)
    allowed_events = set(only_events) if only_events is not None else None

    candidates = discover_candidates(sources)
    texts = []
    media_items = []
    seen_records = set()
    seen_media = set()

    scanned_sources = []
    per_event = defaultdict(Counter)
    totals = Counter()
    video_frame_errors = []

    with ExitStack() as archives:
        zip_indexes = {}
        for cand in candidates:
            zip_index = None
            try:
                if cand.is_zip:
                    if cand.zip_path not in zip_indexes:
                        archive = archives.enter_context(zipfile.ZipFile(cand.zip_path))
                        zip_indexes[cand.zip_path] = _ZipMediaIndex(archive)
                    zip_index = zip_indexes[cand.zip_path]
                data = _load_candidate_json(cand, zip_index.archive if zip_index else None)
            except (OSError, ValueError, zipfile.BadZipFile):
                continue
            if not _looks_like_event_dataset(data):
                continue

            events_by_id, default_event_id, targets = _extract_events_and_targets(data)
            scanned_sources.append(cand.source_label)
            resolver = _MediaResolver(cand, zip_index)
            for record in data["records"]:
                if not isinstance(record, dict):
                    continue
                rid = _norm_str(record.get("record_id") or record.get("id"))
                if not rid:
                    continue
                raw_eid = _norm_str(record.get("event_id") or default_event_id)
                if not raw_eid:
                    continue
                eid = mapping.get(raw_eid, raw_eid)
                if allowed_events is not None and eid not in allowed_events:
                    continue

                ev_meta = events_by_id.get(raw_eid) or events_by_id.get(eid) or {}
                text = _extract_text(record)
                record_url = _extract_source_url(record)
                stances = _extract_text_stances(record, targets)

                if rid in seen_records:
                    totals["duplicate_records"] += 1
                    per_event[eid]["duplicate_records"] += 1
                else:
                    seen_records.add(rid)
                    if text:
                        item = KBTextItem(
                            record_id=rid,
                            event_id=eid,
                            text=text,
                            record_type=_extract_record_type(record, stances),
                            language=_extract_language(record, ev_meta, text),
                            stance_by_proposition=stances,
                            source_url=record_url,
                        )
                        texts.append(item)
                        totals["text"] += 1
                        per_event[eid]["text"] += 1

                for mid, kind, rel, media_obj, label in _extract_media_entries(record):
                    if not _is_usable_media(label):
                        totals["skipped_unusable_media"] += 1
                        per_event[eid]["skipped_unusable_media"] += 1
                        continue
                    if mid in seen_media:
                        totals["duplicate_media"] += 1
                        per_event[eid]["duplicate_media"] += 1
                        continue

                    copied = resolver.copy_to(rel, raw_eid, out / _safe_filename(eid), mid)
                    if not copied:
                        totals["skipped_missing_media"] += 1
                        per_event[eid]["skipped_missing_media"] += 1
                        continue

                    seen_media.add(mid)
                    media_url = _extract_source_url(record, media_obj, label)
                    caption = _norm_str(
                        label.get("visual_caption")
                        or label.get("prompt")
                        or label.get("caption")
                        or label.get("description")
                        or ""
                    )
                    ocr_text = _extract_ocr_text(label)
                    tags = _extract_media_tags(label)
                    media_stances = _extract_media_stances(label, targets)
                    rel_dest = copied.relative_to(out).as_posix()

                    m_item = KBMediaItem(
                        media_id=mid,
                        record_id=rid,
                        event_id=eid,
                        media_type=kind,
                        media_path=rel_dest,
                        visual_caption=caption,
                        ocr_text=ocr_text,
                        tags=tags,
                        parent_text=text[:300],
                        stance_by_proposition=media_stances,
                        source_url=media_url,
                    )
                    media_items.append(m_item)
                    totals["media"] += 1
                    per_event[eid]["media"] += 1
                    if kind == "image":
                        totals["images"] += 1
                        per_event[eid]["images"] += 1
                    else:
                        totals["videos"] += 1
                        per_event[eid]["videos"] += 1
                        if not skip_video_frames:
                            kf_id = f"KF_{mid}"
                            if kf_id not in seen_media:
                                kf_path = copied.with_name(f"{_safe_filename(kf_id)}.jpg")
                                try:
                                    _extract_video_keyframe(copied, kf_path)
                                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                                    kf_path.unlink(missing_ok=True)
                                    video_frame_errors.append(
                                        {"event_id": eid, "media_id": mid, "error": str(exc)}
                                    )
                                else:
                                    seen_media.add(kf_id)
                                    kf_item = m_item.model_copy(
                                        update=dict(
                                            media_id=kf_id,
                                            media_type="video_keyframe",
                                            parent_video_id=mid,
                                            media_path=kf_path.relative_to(out).as_posix(),
                                        )
                                    )
                                    media_items.append(kf_item)
                                    totals["media"] += 1
                                    totals["video_keyframes"] += 1
                                    per_event[eid]["media"] += 1
                                    per_event[eid]["video_keyframes"] += 1

    _write_jsonl(out / "kb_text.jsonl", texts)
    _write_jsonl(out / "kb_media.jsonl", media_items)

    # Strict self-check on written JSONL files
    list(read_rows(out / "kb_text.jsonl", KBTextItem))
    list(read_rows(out / "kb_media.jsonl", KBMediaItem))

    by_event = {}
    for eid in sorted(per_event):
        stats = per_event[eid]
        by_event[eid] = {
            "text": stats["text"],
            "media": stats["media"],
            "images": stats["images"],
            "videos": stats["videos"],
            "video_keyframes": stats["video_keyframes"],
            "skipped_unusable_media": stats["skipped_unusable_media"],
            "skipped_missing_media": stats["skipped_missing_media"],
            "duplicate_records": stats["duplicate_records"],
            "duplicate_media": stats["duplicate_media"],
        }

    report = {
        "out": str(out),
        "sources_scanned": scanned_sources,
        "event_map": mapping,
        "totals": {
            "events": len(by_event),
            "text": totals["text"],
            "media": totals["media"],
            "images": totals["images"],
            "videos": totals["videos"],
            "video_keyframes": totals["video_keyframes"],
            "skipped_unusable_media": totals["skipped_unusable_media"],
            "skipped_missing_media": totals["skipped_missing_media"],
            "duplicate_records": totals["duplicate_records"],
            "duplicate_media": totals["duplicate_media"],
            "video_frame_errors": len(video_frame_errors),
        },
        "by_event": by_event,
        "video_frame_errors": video_frame_errors,
    }
    if allowed_events is not None:
        target_list = sorted(allowed_events)
        covered = [
            eid
            for eid in target_list
            if per_event[eid]["text"] > 0 or per_event[eid]["images"] > 0 or per_event[eid]["video_keyframes"] > 0
        ]
        missing = [eid for eid in target_list if eid not in covered]
        report["only_events"] = {
            "target_events": len(target_list),
            "covered_events": covered,
            "missing_events": missing,
            "all_covered": len(missing) == 0,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="一个或多个包含事件原始标注包的目录、.zip 压缩包或单文件 .json",
    )
    parser.add_argument("--out", type=Path, required=True, help="输出 internal_media_kb 目录")
    parser.add_argument(
        "--event-map",
        "--event_map",
        dest="event_map",
        default=None,
        help="可选 event_id 映射 JSON 字符串或 JSON 文件路径，如 '{\"E_HZ_BUS_01\":\"E_HZ_BUS_RESP_01\"}'",
    )
    parser.add_argument(
        "--only-events",
        "--only_events",
        dest="only_events",
        type=Path,
        default=None,
        help="可选 eval_dataset.jsonl 路径，按目标评测集事件列表过滤并校验覆盖",
    )
    parser.add_argument(
        "--skip-video-frames",
        "--skip_video_frames",
        dest="skip_video_frames",
        action="store_true",
        help="跳过视频首帧抽取（用于极速测试）",
    )
    args = parser.parse_args()
    only = load_only_events(args.only_events) if args.only_events else None
    report = build_kb(
        args.sources,
        args.out,
        event_map=args.event_map,
        only_events=only,
        skip_video_frames=args.skip_video_frames,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
