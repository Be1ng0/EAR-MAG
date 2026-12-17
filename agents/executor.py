import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field

from agents.candidates import select
from agents.visual_evidence import can_use_as_reference, cue_prompt, visual_evidence
from backends.i2v_engine import I2VEngine
from backends.llm_vlm import render
from backends.t2i_engine import DEFAULT_NEG, T2IEngine
from pipeline.observer import stage
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import KBMediaItem, Nonempty, Strict, safe_path

from .parser import inputs

MOTION = "Slow steady camera push in, preserve composition and all shapes."


class Written(Strict):
    text: Nonempty


class ZeroShot(Written):
    image_prompt: Nonempty


class ZeroShotVideo(Written):
    video_prompt: Nonempty
    primary_motion: Nonempty


class Script(Strict):
    image_prompt: Nonempty
    negative_prompt: Nonempty
    video_motion_prompt: Nonempty


class VideoScript(Strict):
    video_prompt: Nonempty
    negative_prompt: Nonempty
    scene_count: int = Field(default=1, ge=1, le=2)
    primary_motion: Nonempty


@dataclass(frozen=True)
class Draft:
    text: str
    path: Path | None
    item: KBMediaItem | None = None
    prompt: str | None = None
    motion: str = MOTION
    video_source: str | None = None


def mock_text(s):
    if s.language == "en":
        lead = "I favor" if s.stance == "support" else "I disagree with"
        return (
            f"{lead} this proposal: {s.proposition} The real question is how it would work "
            "for people who depend on it every day. That practical impact matters more to me "
            "than how simple the idea sounds on paper."
        )
    lead = "我赞成" if s.stance == "support" else "我不赞同"
    return (
        f"说到“{s.proposition.rstrip('。')}”，{lead}这样的安排。"
        "对日常受影响的人来说，最要紧的是实际操作起来是否方便，遇到特殊情况又该怎么处理。"
    )


def check_text(s, result):
    if s.language == "zh":
        valid = 60 <= len(result.text) <= 180 and re.search("[一-鿿]", result.text)
    else:
        valid = 40 <= len(result.text.split()) <= 100 and not re.search("[一-鿿]", result.text)
    if not valid:
        raise ValueError("请遵守指定语言及长度限制")


def check_prompt(result, language=None):
    if re.search(r"\b(supporting|opposing|opinion|protesting)\b", result.image_prompt, re.IGNORECASE):
        raise ValueError("Use concrete subjects, no abstract stance terms")
    if language == "en" and re.search("[一-鿿]", result.image_prompt):
        raise ValueError("English tasks must not include Chinese characters in image_prompt")
    if isinstance(result, Script) and len(result.video_motion_prompt.split()) > 20:
        raise ValueError("Motion must be at most 20 words")


def check_video_prompt(result, language=None):
    if re.search(r"\b(supporting|opposing|opinion|protesting)\b", result.video_prompt, re.IGNORECASE):
        raise ValueError("Use concrete subjects and actions, no abstract stance terms")
    if language == "en" and re.search("[一-鿿]", result.video_prompt):
        raise ValueError("English tasks must not include Chinese characters in video_prompt")
    if language == "en" and re.search("[一-鿿]", result.primary_motion):
        raise ValueError("English tasks must not include Chinese characters in primary_motion")


def _reference_notes_prompt(plan) -> str:
    notes = getattr(plan, "visual_reference_notes", None)
    if not notes:
        return ""
    return (
        "\n以下为路由阶段从合规参考素材直接提取的结构化视觉笔记（仅复用客观主体、物体、场景与动作线索，"
        "严禁复刻水印、Logo、账号或背景白名单之外的事实）：\n"
        + json.dumps(notes, ensure_ascii=False)
    )


class MediaAnchoredWriter:
    def __init__(self, chat):
        self.chat = chat

    @stage("write")
    def write_media_anchored(self, s, parsed, plan, item=None, revision=""):
        context = {"caption": item.visual_caption, "ocr": item.ocr_text} if item else None
        prompt = render(
            "04_writer",
            **inputs(s),
            **parsed.model_dump(),
            chosen_aspect=plan.chosen_aspect,
            supporting_points=plan.supporting_points,
            media_context=context,
            revision_instruction=revision,
        )
        if self.chat.cfg.mock_llm:
            return mock_text(s)
        return self.chat.ask(prompt, Written, check=lambda r: check_text(s, r)).text


class VisualTranslator:
    def __init__(self, chat):
        self.chat = chat

    @stage("translate")
    def translate(self, s, plan, text, revision, cues=()):
        prompt = render(
            "04_visual_translator",
            **plan.model_dump(),
            language=s.language,
            text=text,
            revision_instruction=revision,
        )
        prompt += (
            "\n事实白名单："
            + s.background.model_dump_json()
            + _reference_notes_prompt(plan)
            + cue_prompt(cues)
        )
        if s.language == "en":
            prompt += "\n目标输出语言为英文（en）：image_prompt 必须纯英文且严禁任何汉字，画面禁止出现中文文字或中文标签。"
        if self.chat.cfg.mock_llm:
            return Script(
                image_prompt="Flat editorial illustration, no text, no watermark",
                negative_prompt=DEFAULT_NEG,
                video_motion_prompt=MOTION,
            )
        return self.chat.ask(prompt, Script, check=lambda r: check_prompt(r, language=s.language))


class VideoTranslator:
    def __init__(self, chat):
        self.chat = chat

    @stage("translate")
    def translate_video(self, s, plan, text, revision="", cues=()):
        cfg = self.chat.cfg
        prompt = render(
            "04_video_translator",
            **plan.model_dump(),
            language=s.language,
            text=text,
            revision_instruction=revision,
            video_duration=getattr(cfg, "video_duration", 5),
            video_aspect_ratio=getattr(cfg, "video_aspect_ratio", "16:9"),
            video_resolution=getattr(cfg, "video_resolution", "720p"),
        )
        prompt += (
            "\n事实白名单："
            + s.background.model_dump_json()
            + _reference_notes_prompt(plan)
            + cue_prompt(cues)
        )
        if s.language == "en":
            prompt += (
                "\n目标输出语言为英文（en）：video_prompt 与 primary_motion 必须纯英文且严禁任何汉字，"
                "视频画面禁止出现中文文字或中文标签。"
            )
        if cfg.mock_llm:
            return VideoScript(
                video_prompt=(
                    "Realistic documentary video showing concrete subject action and state transition, "
                    "natural daylight, steady camera movement, no text, no watermark"
                ),
                negative_prompt=DEFAULT_NEG,
                scene_count=1,
                primary_motion="Subject moves steadily across the scene with a clear observable state change",
            )
        return self.chat.ask(
            prompt, VideoScript, check=lambda r: check_video_prompt(r, language=s.language)
        )


class CoModalExecutor:
    def __init__(self, chat, kb, work, adaptive=False):
        self.adaptive = adaptive
        self.generation_log = []
        self.cues = []
        self.video_ref_paths: list[Path] = []
        self.rejected = None
        self.rejected_items = []
        self.chat, self.kb, self.work = chat, kb, work
        self.writer = MediaAnchoredWriter(chat)
        self.translator = VisualTranslator(chat)
        self.video_translator = VideoTranslator(chat)
        self.t2i, self.i2v = T2IEngine(chat.cfg), I2VEngine(chat.cfg)

    def reject_item(self, item):
        if item is None:
            return
        self.rejected = item
        if all(r.media_id != item.media_id for r in self.rejected_items):
            self.rejected_items.append(item)

    @stage("zero")
    def zero_prompt(self, s):
        prompt = render("00_zero_shot", **inputs(s))
        if self.chat.cfg.mock_llm:
            result = ZeroShot(text=mock_text(s), image_prompt="Editorial illustration without text")
        else:

            def validate(row):
                check_text(s, row)
                check_prompt(row, language=s.language)

            result = self.chat.ask(prompt, ZeroShot, check=validate)
        return result

    def zero_shot(self, s):
        result = self.zero_prompt(s)
        return Draft(
            result.text,
            self.t2i.generate(result.image_prompt, self.work / "0.png"),
            prompt=result.image_prompt,
        )

    @stage("zero")
    def zero_prompt_video(self, s):
        cfg = self.chat.cfg
        dur = getattr(cfg, "video_duration", 5)
        aspect = getattr(cfg, "video_aspect_ratio", "16:9")
        res = getattr(cfg, "video_resolution", "720p")
        info = inputs(s)
        prompt = (
            f"根据背景 {info['summary']} 和事实 {json.dumps(info['known_facts'], ensure_ascii=False)}，"
            f"围绕命题 {info['proposition']} 写一条独立明确表达 {info['stance']} 的社媒短评，{info['writing_rule']}。"
            f"只允许使用已知事实。另给出与文案相符的具体英文短视频提示词（video_prompt）及核心主体动作或状态变化（primary_motion），"
            f"面向 {dur} 秒 {aspect} {res} 短视频，包含 1~2 个具体场景和可见动态变化，"
            "不含抽象立场词（supporting/opposing/opinion/protesting），不加文字和水印。"
            '只输出 JSON {"text":"...", "video_prompt":"...", "primary_motion":"..."}。'
        )
        if s.language == "en":
            prompt += " 英文任务中 video_prompt 和 primary_motion 必须纯英文且严禁任何汉字。"
        if cfg.mock_llm:
            return ZeroShotVideo(
                text=mock_text(s),
                video_prompt=(
                    "Realistic documentary clip showing concrete subject action and state change, "
                    "steady camera, no text, no watermark"
                ),
                primary_motion="Subject performs a clear observable action across the scene",
            )

        def validate(row):
            check_text(s, row)
            check_video_prompt(row, language=s.language)

        return self.chat.ask(prompt, ZeroShotVideo, check=validate)

    def zero_shot_video(self, s):
        result = self.zero_prompt_video(s)
        video_path = self.i2v.generate_t2v(result.video_prompt, self.work / "v-0.mp4")
        return Draft(
            result.text,
            video_path,
            item=None,
            prompt=result.video_prompt,
            motion=result.primary_motion,
            video_source="t2v_generated",
        )

    def generate_text_and_image(self, s, parsed, bundle, plan, n=0, prev=None, critique=None):
        item = next((r for r in bundle.images if r.media_id == plan.selected_media_id), None)
        video = next((r for r in bundle.videos if r.media_id == plan.selected_video_id), None)
        if prev and not critique.text_needs_fix:
            text = prev.text
        else:
            text = self.revise_text(s, parsed, plan, item or video, prev, critique)
        if plan.image_route == "RETRIEVE_DISPLAY":
            return Draft(text, safe_path(self.kb, item.media_path) if item else None, item)
        if self.adaptive:
            if prev and prev.item:
                self.reject_item(prev.item)
            if plan.visual_decision == "text_only_generate":
                self.cues = []
            else:
                self.cues = visual_evidence(
                    s,
                    bundle.images,
                    self.rejected_items or self.rejected,
                    preferred_ids=plan.reference_media_ids or None,
                    aspect=plan.chosen_aspect,
                    chat=None if getattr(plan, "visual_reference_notes", None) else self.chat,
                    kb_root=self.kb,
                )
        return self.revise_image(s, plan, text, n, critique)

    def _resolve_video_references(self, s, bundle, plan) -> list[Path]:
        guard = IsolationFilter(s.isolation_meta)
        rejected_list = self.rejected_items or ([self.rejected] if self.rejected else [])
        rejected_media = {r.media_id for r in rejected_list if r is not None}
        rejected_records = {r.record_id for r in rejected_list if r is not None}

        by_id: dict[str, KBMediaItem] = {}
        for item in [*bundle.images, *getattr(bundle, "video_keyframes", {}).values()]:
            if item.media_id in by_id:
                continue
            if item.media_type not in ("image", "video_keyframe") or item.event_id != s.event_id:
                continue
            if not guard.allows(item) or not can_use_as_reference(item, s):
                continue
            if (
                item.media_id in rejected_media
                or item.record_id in rejected_records
                or (item.parent_video_id is not None and item.parent_video_id in rejected_media)
            ):
                continue
            by_id[item.media_id] = item

        ref_paths: list[Path] = []
        matched_items: list[KBMediaItem] = []
        for mid in plan.reference_media_ids:
            item = by_id.get(mid)
            if item is None:
                continue
            try:
                path = safe_path(self.kb, item.media_path)
            except ValueError:
                continue
            if path.is_file():
                ref_paths.append(path)
                matched_items.append(item)
            if len(ref_paths) >= 3:
                break

        cues = visual_evidence(
            s,
            bundle.images,
            rejected_list or None,
            preferred_ids=plan.reference_media_ids or None,
            aspect=plan.chosen_aspect,
            chat=None if getattr(plan, "visual_reference_notes", None) else self.chat,
            kb_root=self.kb,
        )
        seen_ids = {c["media_id"] for c in cues}
        seen_captions = {c["caption"] for c in cues}
        for item in matched_items:
            if len(cues) >= 2:
                break
            if item.media_id in seen_ids:
                continue
            caption = re.sub(r"https?://\S+|@\S+", "", item.visual_caption or "").strip()[:350]
            if caption and caption not in seen_captions:
                seen_ids.add(item.media_id)
                seen_captions.add(caption)
                cues.append({"media_id": item.media_id, "caption": caption})
        self.cues = cues
        return ref_paths

    def generate_text_and_video(self, s, parsed, bundle, plan, n=0, prev=None, critique=None):
        video_item = next((r for r in bundle.videos if r.media_id == plan.selected_video_id), None)
        if prev and critique and not critique.text_needs_fix:
            text = prev.text
        else:
            text = self.revise_text(s, parsed, plan, video_item, prev, critique)
        if plan.image_route == "RETRIEVE_DISPLAY":
            self.video_ref_paths = []
            return Draft(
                text,
                safe_path(self.kb, video_item.media_path) if video_item else None,
                item=video_item,
                video_source="retrieved" if video_item else None,
            )
        ref_paths: list[Path] = []
        if self.adaptive:
            if prev and prev.item:
                self.reject_item(prev.item)
            if plan.visual_decision == "reference_guided":
                ref_paths = self._resolve_video_references(s, bundle, plan)
            else:
                self.cues = []
        else:
            self.cues = []
        self.video_ref_paths = ref_paths
        return self.revise_video(s, plan, text, n, critique, ref_paths=ref_paths)

    def revise_text(self, s, parsed, plan, item, prev, critique):
        revision = (
            ""
            if not prev
            else dict(
                previous=prev.text,
                reason=critique.reason,
                feedback=critique.critique_text,
                facts=critique.factual_violations,
                actual_stance=critique.blind_text_stance,
                previous_image=prev.prompt,
                error_sources=getattr(critique, "error_sources", []),
            )
        )
        return self.writer.write_media_anchored(s, parsed, plan, item, revision)

    def revise_image(self, s, plan, text, n, critique):
        revision = "" if not critique else f"{critique.reason}: {critique.critique_media}"
        error_sources = getattr(critique, "error_sources", [])
        if error_sources:
            revision += "\n请针对这些错误调整画面：" + json.dumps(error_sources, ensure_ascii=False)
        count = self.chat.cfg.generation_candidates
        scripts = {}
        images = {}
        for slot in range(1, count + 1):
            instruction = revision
            if count > 1:
                previous = [script.image_prompt for script in scripts.values()]
                instruction += (
                    f" 第 {slot}/{count} 个候选。保持事实不变，用不同构图体现同一切入点。已有画面："
                    + json.dumps(previous, ensure_ascii=False)
                )
            script = self.translator.translate(s, plan, text, instruction, self.cues)
            scripts[slot] = script
            images[slot] = self.t2i.generate(
                script.image_prompt, self.work / f"{n}-{slot}.png", script.negative_prompt
            )
        winner, report = (
            select(self.chat, s, text, images) if count > 1 else (1, {"selection": "single"})
        )
        self.generation_log.append(
            dict(
                draft=n,
                reference_ids=[c["media_id"] for c in self.cues],
                prompts=[script.image_prompt for script in scripts.values()],
                winner=winner,
                **report,
            )
        )
        best = scripts[winner]
        return Draft(text, images[winner], prompt=best.image_prompt, motion=best.video_motion_prompt)

    def revise_video(self, s, plan, text, n, critique, ref_paths=()):
        revision = "" if not critique else f"{critique.reason}: {critique.critique_media}"
        error_sources = getattr(critique, "error_sources", [])
        if error_sources:
            revision += "\n请针对这些错误调整短视频画面与动作：" + json.dumps(
                error_sources, ensure_ascii=False
            )
        script = self.video_translator.translate_video(s, plan, text, revision, self.cues)
        active_refs = [Path(p) for p in (ref_paths or ()) if p is not None and Path(p).is_file()][:3]
        out_path = self.work / f"v-{n}.mp4"
        if active_refs:
            video_path = self.i2v.generate_reference_video(active_refs, script.video_prompt, out_path)
            video_source = "i2v_generated"
            gen_mode = "reference2video"
        else:
            video_path = self.i2v.generate_t2v(script.video_prompt, out_path)
            video_source = "t2v_generated"
            gen_mode = "text2video"
        ref_ids = (
            list(dict.fromkeys([*plan.reference_media_ids, *[c["media_id"] for c in self.cues]]))
            if active_refs
            else [c["media_id"] for c in self.cues]
        )
        self.generation_log.append(
            dict(
                draft=n,
                modality="video",
                mode=gen_mode,
                reference_ids=ref_ids,
                prompts=[script.video_prompt],
                primary_motion=script.primary_motion,
                scene_count=script.scene_count,
                winner=1,
                selection="single",
            )
        )
        return Draft(
            text,
            video_path,
            item=None,
            prompt=script.video_prompt,
            motion=script.primary_motion,
            video_source=video_source,
        )

    def produce_video(self, plan, bundle, draft, mode):
        if mode in ("pure_retrieval", "full_adaptive"):
            item = next((r for r in bundle.videos if r.media_id == plan.selected_video_id), None)
            if item:
                return safe_path(self.kb, item.media_path), item
            if mode == "pure_retrieval":
                return None, None
        return self.i2v.generate(draft.path, self.work / "video.mp4", draft.motion), None
