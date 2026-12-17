import inspect

from pydantic import Field

from agents.visual_evidence import (
    can_direct_display,
    can_use_as_reference,
    watermark_level,
)
from backends.llm_vlm import render
from pipeline.observer import stage
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import Nonempty, Strict, safe_path
from schemas.prediction_io import ImageRoute, Relation, VisualDecision

from .parser import inputs


class Plan(Strict):
    chosen_aspect: Nonempty
    supporting_points: list[str]
    image_route: ImageRoute
    selected_media_id: str | None
    selected_video_id: str | None = None
    route_reason: Nonempty
    visual_relation: Relation | None
    visual_concept: str | None
    visual_decision: VisualDecision | None = None
    reference_media_ids: list[str] = Field(default_factory=list)


def _rejected_sets(rejected):
    items = (
        list(rejected)
        if isinstance(rejected, (list, tuple, set))
        else ([rejected] if rejected is not None else [])
    )
    return (
        {r.media_id for r in items if r is not None},
        {r.record_id for r in items if r is not None},
    )


def eligible(rows, s):
    return [r for r in rows if can_direct_display(r, s)]


def reference_eligible(rows, s, rejected=None):
    rejected_media, rejected_records = _rejected_sets(rejected)
    guard = IsolationFilter(s.isolation_meta)
    return [
        r
        for r in rows
        if r.media_type == "image"
        and r.event_id == s.event_id
        and guard.allows(r)
        and r.media_id not in rejected_media
        and r.record_id not in rejected_records
        and can_use_as_reference(r, s)
    ]


def describe(rows, display_ids=None, ref_ids=None):
    items = []
    for r in rows:
        entry = r.model_dump(include={"media_id", "visual_caption", "ocr_text", "tags", "parent_text"})
        entry["watermark_level"] = watermark_level(r)
        if display_ids is not None:
            entry["can_direct_display"] = r.media_id in display_ids
        if ref_ids is not None:
            entry["can_use_as_reference"] = r.media_id in ref_ids
        items.append(entry)
    return items


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _accepts_images(fn) -> bool:
    return _accepts_kwarg(fn, "images")


class StrategistRouter:
    def __init__(self, chat):
        self.chat = chat

    @stage("route")
    def plan(
        self,
        s,
        parsed,
        bundle,
        allow_retrieve_display,
        pure=False,
        revision="",
        force_image=False,
        kb_root=None,
        rejected=None,
    ):
        rejected_media, rejected_records = _rejected_sets(rejected)
        display_images = (
            [
                r
                for r in eligible(bundle.images, s)
                if r.media_id not in rejected_media and r.record_id not in rejected_records
            ]
            if allow_retrieve_display and not force_image
            else []
        )
        ref_images = (
            reference_eligible(bundle.images, s, rejected=rejected)
            if allow_retrieve_display and not pure
            else []
        )
        videos = eligible(bundle.videos, s) if allow_retrieve_display else []
        texts = [r.text[:450] for r in bundle.texts]

        display_ids = {r.media_id for r in display_images}
        ref_ids = {r.media_id for r in ref_images}
        candidate_images = []
        seen_ids = set()
        for r in list(display_images) + list(ref_images):
            if r.media_id not in seen_ids:
                seen_ids.add(r.media_id)
                candidate_images.append(r)

        if pure:
            revision += " 纯检索基线。必须选择 RETRIEVE_DISPLAY，分别挑选最合适图片和视频，没有素材时 ID 为 null。"
        if force_image:
            revision += " 图片必须改为 PLAN_GENERATE。"
        prompt = render(
            "03_strategist_router",
            **inputs(s),
            **parsed.model_dump(),
            retrieved_texts=texts,
            retrieved_images_json=describe(candidate_images, display_ids=display_ids, ref_ids=ref_ids),
            retrieved_videos_json=describe(videos),
            allow_retrieve_display=allow_retrieve_display,
            instructions=revision,
        )

        if self.chat.cfg.mock_llm:
            # Exercise both paths deterministically, without claiming visual understanding.
            display = bool(display_images) and (pure or s.stance == "support")
            if display or pure:
                route = "RETRIEVE_DISPLAY"
                decision = "direct_display"
                selected_id = display_images[0].media_id if display else None
                selected_refs = []
            else:
                route = "PLAN_GENERATE"
                selected_id = None
                selected_refs = [r.media_id for r in ref_images[:2]]
                decision = "reference_guided" if selected_refs else "text_only_generate"
            return Plan(
                chosen_aspect=s.aspect_hint or s.proposition,
                supporting_points=texts[:2],
                image_route=route,
                selected_media_id=selected_id,
                selected_video_id=videos[0].media_id if videos and (pure or display) else None,
                route_reason="offline fixture",
                visual_relation=None if display or pure else "mechanism",
                visual_concept=None if display or pure else "simple editorial diagram",
                visual_decision=decision,
                reference_media_ids=selected_refs,
            )

        def check(plan):
            display = plan.image_route == "RETRIEVE_DISPLAY"
            if display and (not allow_retrieve_display or force_image):
                raise ValueError("Image retrieval disabled")
            if pure and not display:
                raise ValueError("Pure retrieval required")
            if (
                display
                and (not pure or display_images)
                and plan.selected_media_id not in display_ids
            ):
                raise ValueError("Select an eligible image ID")
            if plan.selected_media_id and (
                not display or plan.selected_media_id not in display_ids
            ):
                raise ValueError("Invalid media ID")
            if plan.selected_video_id and plan.selected_video_id not in [r.media_id for r in videos]:
                raise ValueError("Invalid video ID")
            if not display and (not plan.visual_relation or not plan.visual_concept):
                raise ValueError("Missing visual concept/relation")
            if display:
                if plan.visual_decision not in (None, "direct_display"):
                    raise ValueError("RETRIEVE_DISPLAY requires visual_decision='direct_display'")
                if plan.reference_media_ids:
                    raise ValueError("RETRIEVE_DISPLAY must not set reference_media_ids")
            else:
                if plan.visual_decision == "direct_display":
                    raise ValueError("PLAN_GENERATE cannot use visual_decision='direct_display'")
                if any(mid not in ref_ids for mid in plan.reference_media_ids):
                    raise ValueError("Invalid reference media ID")
                if plan.visual_decision == "reference_guided" and not plan.reference_media_ids:
                    raise ValueError("reference_guided requires valid reference_media_ids")
                if plan.visual_decision == "text_only_generate" and plan.reference_media_ids:
                    raise ValueError("text_only_generate must not set reference_media_ids")

        vision_paths = []
        if kb_root is not None and candidate_images:
            for item in candidate_images:
                if len(vision_paths) >= 3:
                    break
                try:
                    path = safe_path(kb_root, item.media_path)
                except ValueError:
                    continue
                if path.is_file():
                    vision_paths.append(path)

        if vision_paths and _accepts_images(self.chat.ask):
            kwargs = {"images": vision_paths}
            if _accepts_kwarg(self.chat.ask, "image_max_side"):
                kwargs["image_max_side"] = 768
            plan = self.chat.ask(prompt, Plan, check=check, **kwargs)
        else:
            plan = self.chat.ask(prompt, Plan, check=check)

        if pure and videos and not plan.selected_video_id:
            plan.selected_video_id = videos[0].media_id
        if plan.image_route == "RETRIEVE_DISPLAY":
            plan.visual_relation = None
            plan.visual_decision = "direct_display"
            plan.reference_media_ids = []
        else:
            dedup_refs = list(dict.fromkeys(plan.reference_media_ids))
            plan.reference_media_ids = dedup_refs
            if plan.visual_decision is None:
                plan.visual_decision = "reference_guided" if dedup_refs else "text_only_generate"
        return plan

    def replan_for_generation(
        self, s, parsed, bundle, plan, verdict, allow_video, kb_root=None, rejected=None
    ):
        revision = f"前次切入点 {plan.chosen_aspect}，诊断 {verdict.reason}。{verdict.critique_text} {verdict.critique_media}"
        return self.plan(
            s,
            parsed,
            bundle,
            allow_video,
            revision=revision,
            force_image=True,
            kb_root=kb_root,
            rejected=rejected,
        )
