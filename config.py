from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, field_validator

from schemas.dataset_io import Nonempty, Strict

ROOT = Path(__file__).resolve().parent


class Config(Strict):
    provider: Literal["generic", "openlux"] = "generic"
    target_modality: Literal["image", "video"] = "image"
    generation_candidates: Literal[1, 3, 9] = 1
    event_review: bool = False
    event_generate_only: bool = False
    clip_dir: Nonempty | None = None
    visual_vector_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    video_image_exp: str | None = Field(default=None, pattern=r"^[\w-][\w.-]{0,100}$", exclude=True)
    video_duration: int = Field(default=5, ge=5, le=10)
    video_resolution: Literal["540p", "720p", "1080p"] = "720p"
    video_aspect_ratio: Literal["16:9", "9:16", "1:1"] = "16:9"
    t2v_model: Nonempty | None = None
    mock_llm: bool
    mock_media: bool
    enable_video: bool
    enable_web_search: bool
    max_reflection_rounds: int = Field(ge=1, le=10)
    top_k_text: int = Field(ge=1)
    top_k_image: int = Field(ge=1)
    top_k_video: int = Field(ge=1)
    workers: int = Field(ge=1)
    sample_retries: int = Field(ge=0)
    timeout: int = Field(gt=0)
    seed: int
    llm_model: Nonempty
    vlm_critic_model: Nonempty
    t2i_model: Nonempty
    i2v_model: Nonempty
    llm_base_env: str
    llm_key_env: str
    vlm_base_env: str
    vlm_key_env: str
    t2i_url_env: str
    t2i_key_env: str
    i2v_url_env: str
    i2v_key_env: str
    web_url_env: str
    web_key_env: str
    embedding_url_env: str
    embedding_key_env: str
    embedding_model: str | None
    t2i_backend: Literal["api", "images_api", "diffusers"]
    i2v_backend: Literal["api", "diffusers"]

    @field_validator(
        "llm_model", "vlm_critic_model", "t2i_model", "i2v_model", "t2v_model", "embedding_model"
    )
    @classmethod
    def separate_judge(cls, value):
        if value and "gpt-6.1-sol" in value.lower():
            raise ValueError("预留的第四部分裁判不可用于第三部分")
        return value

    @classmethod
    def load(cls, path=ROOT / "configs/base.yaml", **overrides):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        if raw.get("extends") == "base.yaml":
            raw.pop("extends")
            raw = yaml.safe_load((ROOT / "configs/base.yaml").read_text(encoding="utf8")) | raw
        return cls.model_validate(raw | {k: v for k, v in overrides.items() if v is not None})
