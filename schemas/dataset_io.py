import re
from itertools import islice
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Nonempty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Stance = Literal["support", "oppose"]
Language = Literal["zh", "en"]
Subset = Literal["core_dual_zh", "core_dual_en", "imbalanced_probe"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EventBackground(Strict):
    summary: Nonempty
    known_facts: list[Nonempty]


class IsolationMeta(Strict):
    blocked_record_ids: list[Nonempty]
    blocked_image_ids: list[Nonempty]
    blocked_video_ids: list[Nonempty] = []
    blocked_source_urls: list[Nonempty] = []
    blocked_media_source_urls: list[Nonempty] = []


def infer_language(summary: str, proposition: str) -> Language:
    # Ignore dates and punctuation. Chinese openings can start with names like iPhone Duo.
    letters = re.finditer(r"[A-Za-z一-鿿]", summary + proposition)
    prefix = [match[0] for match in islice(letters, 16)]
    if not prefix:
        raise ValueError("事件背景和命题中缺少可识别的中文或英文")
    han = sum(not char.isascii() for char in prefix)
    return "zh" if han >= 2 or han == len(prefix) else "en"


class TaskIdentity(Strict):
    sample_id: str = Field(pattern=r"^[\w-][\w.-]{0,159}$")
    event_id: Nonempty
    subset: Subset
    proposition: Nonempty
    stance: Stance


class Identity(TaskIdentity):
    language: Language


class EvalSample(TaskIdentity):
    background: EventBackground
    aspect_hint: str | None = None
    statement_type: Literal["opinion"] = "opinion"
    isolation_meta: IsolationMeta

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_language(cls, data):
        if isinstance(data, dict) and "language" in data:
            return {key: value for key, value in data.items() if key != "language"}
        return data

    @property
    def language(self) -> Language:
        return infer_language(self.background.summary, self.proposition)


class KBTextItem(Strict):
    record_id: Nonempty
    event_id: Nonempty
    text: Nonempty
    record_type: Literal["event_desc", "no_stance_bg", "comment_arg"]
    language: Nonempty
    stance_hint: str | None = None
    stance_by_proposition: dict[str, str] = {}
    source_url: str | None = None


class KBMediaItem(Strict):
    media_id: Nonempty
    record_id: Nonempty
    event_id: Nonempty
    media_type: Literal["image", "video_keyframe", "video"]
    media_path: Nonempty
    visual_caption: str
    ocr_text: str = ""
    tags: list[str] = []
    parent_text: str = ""
    parent_video_id: str | None = None
    stance_by_proposition: dict[str, str] = {}
    source_url: str | None = None


class ICLExample(BaseModel):
    model_config = ConfigDict(extra="allow")


def read_rows(path, schema):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield schema.model_validate_json(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{n} {exc}") from exc


def unique(rows, key="sample_id"):
    result = {}
    for row in rows:
        identifier = getattr(row, key)
        if identifier in result:
            raise ValueError(f"duplicate {key}: {identifier}")
        result[identifier] = row
    return result


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Unsafe relative path: {relative}")
    return path
