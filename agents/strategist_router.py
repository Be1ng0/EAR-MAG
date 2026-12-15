from backends.llm_vlm import render
from pipeline.observer import stage
from schemas.dataset_io import Nonempty, Strict
from schemas.prediction_io import ImageRoute, Relation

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


def eligible(rows, s):
    opposite = "oppose" if s.stance == "support" else "support"
    return [
        r
        for r in rows
        if r.stance_by_proposition.get(s.proposition) != opposite
        and not set(r.tags).intersection({"watermark", "unusable", "advertisement", opposite})
    ]


def describe(rows):
    return [
        r.model_dump(include={"media_id", "visual_caption", "ocr_text", "tags", "parent_text"})
        for r in rows
    ]


class StrategistRouter:
    def __init__(self, chat):
        self.chat = chat

    @stage("route")
    def plan(
        self, s, parsed, bundle, allow_retrieve_display, pure=False, revision="", force_image=False
    ):
        images = eligible(bundle.images, s) if allow_retrieve_display and not force_image else []
        videos = eligible(bundle.videos, s) if allow_retrieve_display else []
        texts = [r.text[:450] for r in bundle.texts]
        if pure:
            revision += " 纯检索基线。必须选择 RETRIEVE_DISPLAY，分别挑选最合适图片和视频，没有素材时 ID 为 null。"
        if force_image:
            revision += " 图片必须改为 PLAN_GENERATE。"
        prompt = render(
            "03_strategist_router",
            **inputs(s),
            **parsed.model_dump(),
            retrieved_texts=texts,
            retrieved_images_json=describe(images),
            retrieved_videos_json=describe(videos),
            allow_retrieve_display=allow_retrieve_display,
            instructions=revision,
        )

        if self.chat.cfg.mock_llm:
            # Exercise both paths deterministically, without claiming visual understanding.
            display = bool(images) and (pure or s.stance == "support")
            return Plan(
                chosen_aspect=s.aspect_hint or s.proposition,
                supporting_points=texts[:2],
                image_route="RETRIEVE_DISPLAY" if display or pure else "PLAN_GENERATE",
                selected_media_id=images[0].media_id if display else None,
                selected_video_id=videos[0].media_id if videos and (pure or display) else None,
                route_reason="offline fixture",
                visual_relation=None if display or pure else "mechanism",
                visual_concept=None if display or pure else "simple editorial diagram",
            )

        def check(plan):
            display = plan.image_route == "RETRIEVE_DISPLAY"
            if display and (not allow_retrieve_display or force_image):
                raise ValueError("Image retrieval disabled")
            if pure and not display:
                raise ValueError("Pure retrieval required")
            if (
                display
                and (not pure or images)
                and plan.selected_media_id not in [r.media_id for r in images]
            ):
                raise ValueError("Select an eligible image ID")
            if plan.selected_media_id and (
                not display or plan.selected_media_id not in [r.media_id for r in images]
            ):
                raise ValueError("Invalid media ID")
            if plan.selected_video_id and plan.selected_video_id not in [r.media_id for r in videos]:
                raise ValueError("Invalid video ID")
            if not display and (not plan.visual_relation or not plan.visual_concept):
                raise ValueError("Missing visual concept/relation")

        plan = self.chat.ask(prompt, Plan, check=check)
        if pure and videos and not plan.selected_video_id:
            plan.selected_video_id = videos[0].media_id
        if plan.image_route == "RETRIEVE_DISPLAY":
            plan.visual_relation = None
        return plan

    def replan_for_generation(self, s, parsed, bundle, plan, verdict, allow_video):
        revision = f"前次切入点 {plan.chosen_aspect}，诊断 {verdict.reason}。{verdict.critique_text} {verdict.critique_media}"
        return self.plan(s, parsed, bundle, allow_video, revision=revision, force_image=True)
