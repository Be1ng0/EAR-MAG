import inspect
import json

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
from schemas.prediction_io import EventEvidence, ImageRoute, Relation, VisualDecision

from .parser import inputs


class Plan(Strict):
    event_evidence: EventEvidence | None = None
    chosen_aspect: Nonempty
    supporting_points: list[str]
    image_route: ImageRoute
    video_route: ImageRoute | None = None
    selected_media_id: str | None
    selected_video_id: str | None = None
    route_reason: Nonempty
    visual_relation: Relation | None
    visual_concept: str | None
    visual_decision: VisualDecision | None = None
    reference_media_ids: list[str] = Field(default_factory=list)
    visual_reference_notes: dict[str, str | list[str] | None] | None = None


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


def reference_eligible(rows, s, rejected=None, *, allow_keyframes=False):
    rejected_media, rejected_records = _rejected_sets(rejected)
    guard = IsolationFilter(s.isolation_meta)
    allowed_types = ("image", "video_keyframe") if allow_keyframes else ("image",)
    result = []
    seen_ids = set()
    for r in rows:
        if r.media_id in seen_ids:
            continue
        if (
            r.media_type in allowed_types
            and r.event_id == s.event_id
            and guard.allows(r)
            and r.media_id not in rejected_media
            and r.record_id not in rejected_records
            and (r.parent_video_id is None or r.parent_video_id not in rejected_media)
            and can_use_as_reference(r, s)
        ):
            seen_ids.add(r.media_id)
            result.append(r)
    return result


def describe(rows, display_ids=None, ref_ids=None, scores=None):
    items = []
    for r in rows:
        entry = r.model_dump(include={"media_id", "visual_caption", "ocr_text", "tags", "parent_text"})
        entry["watermark_level"] = watermark_level(r)
        if display_ids is not None:
            entry["can_direct_display"] = r.media_id in display_ids
        if ref_ids is not None:
            entry["can_use_as_reference"] = r.media_id in ref_ids
        if scores is not None and r.media_id in scores:
            entry["score"] = round(float(scores[r.media_id]), 4)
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
        cfg = self.chat.cfg
        if getattr(cfg, "target_modality", "image") == "video":
            return self._plan_video(
                s,
                parsed,
                bundle,
                allow_retrieve_display,
                pure=pure,
                revision=revision,
                force_generate=force_image,
                kb_root=kb_root,
                rejected=rejected,
            )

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
        image_scores = getattr(bundle, "image_scores", None)
        video_scores = getattr(bundle, "video_scores", None)
        prompt = render(
            "03_strategist_router",
            **inputs(s),
            **parsed.model_dump(),
            target_modality="image",
            video_duration=getattr(cfg, "video_duration", 5),
            video_aspect_ratio=getattr(cfg, "video_aspect_ratio", "16:9"),
            video_resolution=getattr(cfg, "video_resolution", "720p"),
            retrieved_texts=texts,
            retrieved_images_json=describe(
                candidate_images, display_ids=display_ids, ref_ids=ref_ids, scores=image_scores
            ),
            retrieved_videos_json=describe(videos, scores=video_scores),
            allow_retrieve_display=allow_retrieve_display,
            instructions=revision,
        )

        if cfg.mock_llm:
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

        event_review = getattr(cfg, "event_review", False) and allow_retrieve_display and not pure

        def check(plan):
            display = plan.image_route == "RETRIEVE_DISPLAY"
            if event_review:
                evidence = plan.event_evidence
                if evidence is None:
                    raise ValueError("Include event_evidence")
                if display and (plan.selected_media_id not in inspected or
                                min(evidence.display_ec or 0, evidence.display_es or 0) < 2):
                    raise ValueError("Only inspected images with EC and ES >=2 may be displayed. Otherwise generate.")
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

        inspected = []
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
                    inspected.append(item.media_id)

        if event_review:
            prompt += (
                "\n事件材料优先于检索文字和观点：" + s.background.model_dump_json()
                + "\n随附图片依序为：" + json.dumps(inspected)
                + "\n顶层增加 event_evidence 对象，包含 event_subject、core_mechanism 两个字符串，"
                "visual_anchors（至少一个具体动作或关系）、verified_details（可对照材料的专属线索）、"
                "forbidden_details（未经证实的数字、归因或结果）三个字符串数组。"
                "逐图核对字幕、引语和数字。仅可直出已看过且 EC、ES 均≥2 的候选，"
                "在 event_evidence 内填 display_ec 和 display_es 整数，生成时均为 null。"
                "EC 0严重矛盾/1明确越界/2轻微偏差/3无冲突，ES 0无关/1通用/2机制/3机制加专属细节。"
                "若只见场景或字幕越界，优先参考可核验的物体结构重新画出机制，禁止照搬字幕或假造现场。"
                "冲突素材不作参考，无合格参考则按事实生成。"
            )

        plan = self._ask_plan(prompt, check, vision_paths)

        if pure and videos and not plan.selected_video_id:
            plan.selected_video_id = videos[0].media_id
        if plan.image_route == "RETRIEVE_DISPLAY":
            plan.visual_relation = None
            plan.visual_decision = "direct_display"
            plan.reference_media_ids = []
            plan.visual_reference_notes = None
        else:
            dedup_refs = list(dict.fromkeys(plan.reference_media_ids))
            plan.reference_media_ids = dedup_refs
            if plan.visual_decision is None:
                plan.visual_decision = "reference_guided" if dedup_refs else "text_only_generate"
            if plan.visual_decision != "reference_guided":
                plan.visual_reference_notes = None
        return plan

    def _ask_plan(self, prompt, check, vision_paths):
        if vision_paths and _accepts_images(self.chat.ask):
            kwargs = {"images": vision_paths}
            if _accepts_kwarg(self.chat.ask, "image_max_side"):
                kwargs["image_max_side"] = 768
            return self.chat.ask(prompt, Plan, check=check, **kwargs)
        return self.chat.ask(prompt, Plan, check=check)

    def _plan_video(
        self,
        s,
        parsed,
        bundle,
        allow_retrieve_display,
        *,
        pure=False,
        revision="",
        force_generate=False,
        kb_root=None,
        rejected=None,
    ):
        cfg = self.chat.cfg
        rejected_media, rejected_records = _rejected_sets(rejected)
        video_keyframes = getattr(bundle, "video_keyframes", {}) or {}
        display_videos = (
            [
                r
                for r in eligible(bundle.videos, s)
                if r.media_id not in rejected_media and r.record_id not in rejected_records
            ]
            if allow_retrieve_display and not force_generate
            else []
        )
        ref_pool = list(bundle.images) + list(video_keyframes.values())
        ref_media = (
            reference_eligible(ref_pool, s, rejected=rejected, allow_keyframes=True)
            if allow_retrieve_display and not pure
            else []
        )
        texts = [r.text[:450] for r in bundle.texts]

        display_video_ids = {r.media_id for r in display_videos}
        ref_media_ids = {r.media_id for r in ref_media}

        if pure:
            revision += " 纯检索基线（video模式）。必须选择 RETRIEVE_DISPLAY（image_route 与 video_route 均为 RETRIEVE_DISPLAY），挑选最合适视频，没有合规视频时 selected_video_id 为 null。"
        if force_generate:
            revision += " 视频必须改为 PLAN_GENERATE（image_route 与 video_route 均为 PLAN_GENERATE），selected_video_id 为 null。"

        image_scores = getattr(bundle, "image_scores", None)
        video_scores = getattr(bundle, "video_scores", None)
        prompt = render(
            "03_strategist_router",
            **inputs(s),
            **parsed.model_dump(),
            target_modality="video",
            video_duration=getattr(cfg, "video_duration", 5),
            video_aspect_ratio=getattr(cfg, "video_aspect_ratio", "16:9"),
            video_resolution=getattr(cfg, "video_resolution", "720p"),
            retrieved_texts=texts,
            retrieved_images_json=describe(
                ref_media, display_ids=set(), ref_ids=ref_media_ids, scores=image_scores
            ),
            retrieved_videos_json=describe(
                display_videos, display_ids=display_video_ids, ref_ids=set(), scores=video_scores
            ),
            allow_retrieve_display=allow_retrieve_display,
            instructions=revision,
        )

        if cfg.mock_llm:
            display = bool(display_videos) and (pure or s.stance == "support")
            if display or pure:
                route = "RETRIEVE_DISPLAY"
                decision = "direct_display"
                selected_vid = display_videos[0].media_id if display else None
                selected_refs = []
                ref_notes = None
            else:
                route = "PLAN_GENERATE"
                selected_vid = None
                selected_refs = [r.media_id for r in ref_media[:2]] if allow_retrieve_display else []
                decision = "reference_guided" if selected_refs else "text_only_generate"
                ref_notes = (
                    {
                        "subjects": [ref_media[0].visual_caption[:80] or "event subject"],
                        "key_objects": list(ref_media[0].tags[:3]) or ["scene object"],
                        "scene_environment": "realistic everyday event setting",
                        "spatial_relation": "main subject positioned clearly in foreground",
                        "motion_features": "steady observable action and state change",
                        "keep_details": ["core scene objects", "natural daylight"],
                        "exclude_details": ["watermarks", "logos", "overlay text"],
                    }
                    if decision == "reference_guided"
                    else None
                )
            return Plan(
                chosen_aspect=s.aspect_hint or s.proposition,
                supporting_points=texts[:2],
                image_route=route,
                video_route=route,
                selected_media_id=None,
                selected_video_id=selected_vid,
                route_reason="offline fixture",
                visual_relation=None if display or pure else "mechanism",
                visual_concept=(
                    None
                    if display or pure
                    else "concise 1-scene documentary clip showing clear action and state transition"
                ),
                visual_decision=decision,
                reference_media_ids=selected_refs,
                visual_reference_notes=ref_notes,
            )

        def check_video(plan):
            if plan.video_route is not None and plan.video_route != plan.image_route:
                raise ValueError("video_route must match image_route")
            display = plan.image_route == "RETRIEVE_DISPLAY"
            if display and (not allow_retrieve_display or force_generate):
                raise ValueError("Video retrieval disabled")
            if pure and not display:
                raise ValueError("Pure retrieval required")
            if plan.selected_media_id is not None:
                raise ValueError("Video mode must not set selected_media_id")
            if (
                display
                and (not pure or display_videos)
                and plan.selected_video_id not in display_video_ids
            ):
                raise ValueError("Select an eligible video ID")
            if plan.selected_video_id and (
                not display or plan.selected_video_id not in display_video_ids
            ):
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
                if any(mid not in ref_media_ids for mid in plan.reference_media_ids):
                    raise ValueError("Invalid reference media ID")
                if len(plan.reference_media_ids) > 2:
                    raise ValueError("At most 2 reference_media_ids allowed")
                if plan.visual_decision == "reference_guided" and not plan.reference_media_ids:
                    raise ValueError("reference_guided requires valid reference_media_ids")
                if plan.visual_decision == "text_only_generate" and plan.reference_media_ids:
                    raise ValueError("text_only_generate must not set reference_media_ids")

        vision_paths = []
        seen_paths = set()
        if kb_root is not None:
            for item in display_videos:
                if len(vision_paths) >= 3:
                    break
                kf = video_keyframes.get(item.media_id)
                if kf is None:
                    continue
                try:
                    path = safe_path(kb_root, kf.media_path)
                except ValueError:
                    continue
                resolved = path.resolve()
                if path.is_file() and resolved not in seen_paths:
                    seen_paths.add(resolved)
                    vision_paths.append(path)
            for item in ref_media:
                if len(vision_paths) >= 3:
                    break
                try:
                    path = safe_path(kb_root, item.media_path)
                except ValueError:
                    continue
                resolved = path.resolve()
                if path.is_file() and resolved not in seen_paths:
                    seen_paths.add(resolved)
                    vision_paths.append(path)

        plan = self._ask_plan(prompt, check_video, vision_paths)
        plan.video_route = plan.image_route
        plan.selected_media_id = None
        if plan.image_route == "RETRIEVE_DISPLAY":
            if pure and display_videos and not plan.selected_video_id:
                plan.selected_video_id = display_videos[0].media_id
            plan.visual_relation = None
            plan.visual_decision = "direct_display"
            plan.reference_media_ids = []
            plan.visual_reference_notes = None
        else:
            plan.selected_video_id = None
            dedup_refs = list(dict.fromkeys(plan.reference_media_ids))[:2]
            plan.reference_media_ids = dedup_refs
            if plan.visual_decision is None:
                plan.visual_decision = "reference_guided" if dedup_refs else "text_only_generate"
            if plan.visual_decision != "reference_guided":
                plan.visual_reference_notes = None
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
