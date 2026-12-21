import inspect
from pathlib import Path

from backends.i2v_engine import extract_video_frames
from backends.llm_vlm import render
from pipeline.observer import stage
from schemas.prediction_io import BlindEval, CriticVerdict


def _accepts_kwarg(fn, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _mock_blind_eval(text: str) -> BlindEval:
    stance = (
        "support"
        if ("赞成" in text or "I favor" in text)
        else ("oppose" if "不赞同" in text or "I disagree" in text else "unclear")
    )
    return BlindEval(
        relevance_ok=True,
        blind_text_stance=stance,
        blind_media_stance="neutral",
        factual_score=5,
        factual_violations=[],
        coord_score=3,
        media_quality_ok=True,
        language_ok=True,
        critique_text="",
        critique_media="",
    )


class DirectBlindCritic:
    def __init__(self, chat, *, event_review=False):
        self.chat = chat
        self.event_review = event_review

    @stage("review")
    def blind_evaluate(self, *, background, proposition, language, text, image_path):
        # Only pixel bytes and the five allowed fields reach the VLM.
        prompt = render(
            "05_blind_critic",
            summary=background.summary,
            atomic_facts=background.known_facts,
            proposition=proposition,
            language=language,
            text=text,
        )
        if self.chat.cfg.mock_llm:
            return _mock_blind_eval(text)
        if not self.event_review:
            return self.chat.ask(prompt, BlindEval, image=image_path)
        prompt += (
            "\n在同一 JSON 增加四项。只依据画面、事件材料和命题核查图片，禁止用正文补足画面。"
            "event_consistency 整数 0严重矛盾/1明显越界/2轻微事实偏差/3无冲突，"
            "检查图内引语、数字、身份、事件结果，不因通用性或纯审美扣分。"
            "event_specificity 整数 0无关/1仅通用主题/2可见关键行为或机制/3另有可核验专属细节。"
            "标题口号不能代替机制。missing_visual_anchors 与 factual_conflicts 为字符串数组，"
            "分别列缺失的具体动作关系和画面事实问题。低于2分必须填对应数组及 critique_media。"
            "factual_score、factual_violations、relevance_ok 和 language_ok 此时仅判断正文，"
            "图片问题只归入媒体字段，图片语种问题计入 media_quality_ok。"
        )

        def validate_event(r):
            if r.event_consistency is None or r.event_specificity is None:
                raise ValueError("Both event scores required")
            if r.event_consistency < 2 and not r.factual_conflicts:
                raise ValueError("Describe factual_conflicts")
            if r.event_specificity < 2 and not r.missing_visual_anchors:
                raise ValueError("Describe missing_visual_anchors")

        return self.chat.ask(prompt, BlindEval, image=image_path, check=validate_event)

    @stage("review")
    def blind_evaluate_video(
        self, *, background, proposition, language, text, video_path, work_dir
    ):
        # Only extracted chronological keyframes and the five allowed fields reach the VLM.
        prompt = render(
            "05_blind_critic",
            summary=background.summary,
            atomic_facts=background.known_facts,
            proposition=proposition,
            language=language,
            text=text,
        )
        prompt += (
            "\n视频核验补充说明：附带的 3 张图像是从一段 5~10 秒待测短视频中按时间顺序均匀抽取的关键帧。"
            "请结合多帧变化评估整段短视频的主题相关性、动作/状态变化连贯性、立场倾向、事实一致性、"
            "与文案 T 的配合度、画面质量（无畸变/乱码/明显水印）及语种一致性；如存在问题，请在 critique_media "
            "中给出具体的短视频画面与动作修改建议。"
        )
        if self.chat.cfg.mock_llm:
            return _mock_blind_eval(text)
        frames = extract_video_frames(video_path, Path(work_dir), count=3)
        if _accepts_kwarg(self.chat.ask, "images"):
            kwargs = {"images": frames}
            if _accepts_kwarg(self.chat.ask, "image_max_side"):
                kwargs["image_max_side"] = 1024
            return self.chat.ask(prompt, BlindEval, **kwargs)
        return self.chat.ask(prompt, BlindEval, image=frames[0])


def conflict(blind, target):
    return blind.blind_media_stance == ("oppose" if target == "support" else "support")


def diagnose_error_sources(blind, target_stance, current_route) -> list[str]:
    """Report all defects regardless of the current routing decision."""
    checks = (
        ("text_off_topic", not blind.relevance_ok),
        ("text_stance_mismatch", blind.blind_text_stance != target_stance),
        ("text_factual_violation", blind.factual_score < 4 or bool(blind.factual_violations)),
        ("text_language_mismatch", not blind.language_ok),
        ("media_event_conflict", blind.event_consistency is not None and blind.event_consistency < 2),
        ("media_generic", blind.event_specificity is not None and blind.event_specificity < 2),
        ("media_stance_conflict", conflict(blind, target_stance)),
        ("media_irrelevant", blind.blind_media_stance == "irrelevant"),
        ("media_quality_or_watermark", not blind.media_quality_ok),
        ("cross_modal_mismatch", blind.coord_score < 3),
    )
    return [label for label, failed in checks if failed]


def _text_defect_reason(blind, target_stance):
    if not blind.relevance_ok:
        return "text_off_topic"
    if blind.blind_text_stance != target_stance:
        return "text_stance_mismatch"
    if blind.factual_score < 4 or bool(blind.factual_violations):
        return "text_factual_defect"
    if not blind.language_ok:
        return "text_language_mismatch"
    return "text_stance_fact_or_relevance_defect"


def _media_defect_reason(blind, opposite, *, retrieved=False, modality="image"):
    if retrieved:
        prefix = "retrieved_video" if modality == "video" else "retrieved_image"
    else:
        prefix = "generated_media"
    if blind.event_consistency is not None and blind.event_consistency < 2:
        return f"{prefix}_event_conflict"
    if blind.event_specificity is not None and blind.event_specificity < 2:
        return f"{prefix}_generic"
    if opposite:
        return f"{prefix}_stance_conflict"
    if blind.blind_media_stance == "irrelevant":
        return f"{prefix}_irrelevant"
    if not blind.media_quality_ok:
        return f"{prefix}_low_quality"
    if blind.coord_score < 3:
        return f"{prefix}_low_coordination"
    return f"{prefix}_defect"


def decide_action(
    blind,
    target_stance,
    current_route,
    allow_fallback_to_generate=True,
    has_alternative_retrieved=False,
    modality="image",
):
    error_sources = diagnose_error_sources(blind, target_stance, current_route)
    opposite = "media_stance_conflict" in error_sources
    text = any(source.startswith("text_") for source in error_sources)
    media = any(source.startswith(("media_", "cross_modal_")) for source in error_sources)
    if not text and not media:
        action, reason = "PASS", "ok"
    elif current_route == "RETRIEVE_DISPLAY" and media and has_alternative_retrieved:
        action = "SWITCH_RETRIEVED_VIDEO" if modality == "video" else "SWITCH_RETRIEVED_IMAGE"
        reason = _media_defect_reason(blind, opposite, retrieved=True, modality=modality)
    elif current_route == "RETRIEVE_DISPLAY" and media and allow_fallback_to_generate:
        action = "FALLBACK_TO_GENERATE"
        reason = _media_defect_reason(blind, opposite, retrieved=True, modality=modality)
    elif media and not text:
        action = "REVISE_MEDIA_ONLY"
        reason = _media_defect_reason(blind, opposite, retrieved=False, modality=modality)
    elif text and not media:
        action = "REVISE_TEXT_ONLY"
        reason = _text_defect_reason(blind, target_stance)
    else:
        action, reason = "FALLBACK_TO_GENERATE", "joint_text_media_defect"
    return CriticVerdict(
        action=action,
        reason=reason,
        text_needs_fix=text,
        media_needs_fix=media,
        error_sources=error_sources,
    )


def compute_composite_score(b, target):
    # Lexicographic priorities: relevance > pass > stance > factual floor > quality.
    if not b.relevance_ok:
        return 0
    passed = decide_action(b, target, "PLAN_GENERATE").action == "PASS"
    aligned = b.blind_text_stance == target and not conflict(b, target)
    return (
        1000
        + 500 * passed
        + 200 * aligned
        + 100 * (b.factual_score >= 3)
        + 8 * b.factual_score
        + 4 * b.coord_score
        + 2 * b.language_ok
        + b.media_quality_ok
    )
