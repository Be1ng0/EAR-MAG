import json
import re
from dataclasses import dataclass
from pathlib import Path

from agents.candidates import select
from agents.visual_evidence import cue_prompt, visual_evidence
from backends.i2v_engine import I2VEngine
from backends.llm_vlm import render
from backends.t2i_engine import DEFAULT_NEG, T2IEngine
from pipeline.observer import stage
from schemas.dataset_io import KBMediaItem, Nonempty, Strict, safe_path

from .parser import inputs

MOTION = "Slow steady camera push in, preserve composition and all shapes."


class Written(Strict):
    text: Nonempty


class ZeroShot(Written):
    image_prompt: Nonempty


class Script(Strict):
    image_prompt: Nonempty
    negative_prompt: Nonempty
    video_motion_prompt: Nonempty


@dataclass(frozen=True)
class Draft:
    text: str
    path: Path | None
    item: KBMediaItem | None = None
    prompt: str | None = None
    motion: str = MOTION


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
        evidence = getattr(plan, "event_evidence", None)
        if evidence:
            prompt += (
                "\n命题（观点不作事实）：" + s.proposition + "\n视觉约束：" + evidence.model_dump_json()
                + "\n主体与关键行动放在同一构图中，让读者遮住标题也能识别争议机制。"
                "优先用可核实的物品、流程、空间对比呈现独特细节。争议或拟议事项用示意图，"
                "不得暗示已经实施或证实。确有必要才保留材料原有的简短标识。"
                "严禁擅加钟面时间、日期、价格、引语、人物身份或数字图表。"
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


class CoModalExecutor:
    def __init__(self, chat, kb, work, adaptive=False):
        self.adaptive = adaptive
        self.generation_log = []
        self.cues = []
        self.rejected = None
        self.rejected_items = []
        self.chat, self.kb, self.work = chat, kb, work
        self.writer = MediaAnchoredWriter(chat)
        self.translator = VisualTranslator(chat)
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
        if critique and getattr(plan, "event_evidence", None):
            revision += "\n删除或纠正：" + json.dumps(critique.factual_conflicts, ensure_ascii=False)
            revision += "\n补画以下可核验关系：" + json.dumps(critique.missing_visual_anchors, ensure_ascii=False)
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
