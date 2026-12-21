from typing import Literal, get_args

from pydantic import Field, model_validator

from .dataset_io import Identity, Nonempty, Strict

Mode = Literal["zero_shot", "pure_retrieval", "always_generate", "full_adaptive"]
MODES = get_args(Mode)
Modality = Literal["image", "video"]
ImageRoute = Literal["RETRIEVE_DISPLAY", "PLAN_GENERATE"]
VideoRoute = Literal["NONE", "RETRIEVE_VIDEO", "I2V_FROM_IMAGE", "REFERENCE_VIDEO", "T2V_DIRECT"]
VisualDecision = Literal["direct_display", "reference_guided", "text_only_generate"]
Relation = Literal["mechanism", "scene", "reinforce", "neutral_ground"]


class EventEvidence(Strict):
    event_subject: Nonempty
    core_mechanism: Nonempty
    visual_anchors: list[Nonempty] = Field(min_length=1)
    verified_details: list[Nonempty]
    forbidden_details: list[Nonempty]
    display_ec: int | None = Field(default=None, ge=0, le=3)
    display_es: int | None = Field(default=None, ge=0, le=3)


class BlindEval(Strict):
    event_consistency: int | None = Field(default=None, ge=0, le=3)
    event_specificity: int | None = Field(default=None, ge=0, le=3)
    missing_visual_anchors: list[Nonempty] = Field(default_factory=list)
    factual_conflicts: list[Nonempty] = Field(default_factory=list)
    relevance_ok: bool
    blind_text_stance: Literal["support", "oppose", "unclear"]
    blind_media_stance: Literal["support", "oppose", "neutral", "irrelevant"]
    factual_score: int = Field(ge=1, le=5)
    factual_violations: list[str]
    coord_score: int = Field(ge=1, le=5)
    media_quality_ok: bool
    language_ok: bool
    critique_text: str
    critique_media: str


class CriticVerdict(Strict):
    action: Literal[
        "PASS",
        "SWITCH_RETRIEVED_IMAGE",
        "SWITCH_RETRIEVED_VIDEO",
        "FALLBACK_TO_GENERATE",
        "REVISE_TEXT_ONLY",
        "REVISE_MEDIA_ONLY",
    ]
    reason: str
    text_needs_fix: bool
    media_needs_fix: bool
    error_sources: list[str] = Field(default_factory=list)


class Round(BlindEval, CriticVerdict):
    round: int
    route: ImageRoute
    score: int
    selected: bool = False


class Output(Strict):
    text: Nonempty
    image_path: Nonempty | None
    image_source: Literal["retrieved", "generated", "none"]
    video_path: Nonempty | None
    video_source: Literal["retrieved", "i2v_generated", "t2v_generated", "none"]

    @model_validator(mode="after")
    def consistent(self):
        for key in ("image", "video"):
            if (getattr(self, key + "_path") is None) != (getattr(self, key + "_source") == "none"):
                raise ValueError(f"{key} path/source mismatch")
        return self


class RoutingTelemetry(Strict):
    output_modality: Modality = "image"
    image_initial_route: ImageRoute
    image_final_route: ImageRoute
    video_initial_route: VideoRoute | None = None
    video_final_route: VideoRoute
    visual_decision: VisualDecision | None = None
    visual_relation: Relation | None
    selected_kb_image_id: str | None
    selected_kb_video_id: str | None
    reference_media_ids: list[str] = Field(default_factory=list)
    fallback_triggered: bool
    fallback_reason: str | None
    reflection_rounds: int = Field(ge=0)
    internal_critic_passed: bool
    leakage_check_passed: bool


class Trace(Strict):
    event_evidence: EventEvidence | None = None
    chosen_aspect: str | None
    retrieved_text_ids: list[str]
    retrieved_media_ids: list[str]
    image_prompt: str | None
    video_motion_prompt: str | None
    video_prompt: str | None = None
    visual_reference_notes: dict[str, str | list[str] | None] | None = None
    critic_history: list[Round]


class RuntimeMeta(Strict):
    llm_model: Nonempty
    vlm_critic_model: Nonempty
    t2i_model: Nonempty
    i2v_model: Nonempty
    latency_sec: float = Field(ge=0)
    total_tokens: int = Field(ge=0)


class PredictionOutput(Identity):
    method: Mode
    output: Output
    routing_telemetry: RoutingTelemetry
    trace: Trace
    runtime_meta: RuntimeMeta
