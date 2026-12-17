from backends.llm_vlm import render
from pipeline.observer import stage
from schemas.prediction_io import BlindEval, CriticVerdict


class DirectBlindCritic:
    def __init__(self, chat):
        self.chat = chat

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
        return self.chat.ask(prompt, BlindEval, image=image_path)


def conflict(blind, target):
    return blind.blind_media_stance == ("oppose" if target == "support" else "support")


def diagnose_error_sources(blind, target_stance, current_route) -> list[str]:
    """Report all defects regardless of the current routing decision."""
    checks = (
        ("text_off_topic", not blind.relevance_ok),
        ("text_stance_mismatch", blind.blind_text_stance != target_stance),
        ("text_factual_violation", blind.factual_score < 4 or bool(blind.factual_violations)),
        ("text_language_mismatch", not blind.language_ok),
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


def _media_defect_reason(blind, opposite, *, retrieved=False):
    prefix = "retrieved_image" if retrieved else "generated_media"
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
):
    error_sources = diagnose_error_sources(blind, target_stance, current_route)
    opposite = "media_stance_conflict" in error_sources
    text = any(source.startswith("text_") for source in error_sources)
    media = any(source.startswith(("media_", "cross_modal_")) for source in error_sources)
    if not text and not media:
        action, reason = "PASS", "ok"
    elif current_route == "RETRIEVE_DISPLAY" and media and has_alternative_retrieved:
        action = "SWITCH_RETRIEVED_IMAGE"
        reason = _media_defect_reason(blind, opposite, retrieved=True)
    elif current_route == "RETRIEVE_DISPLAY" and media and allow_fallback_to_generate:
        action = "FALLBACK_TO_GENERATE"
        reason = _media_defect_reason(blind, opposite, retrieved=True)
    elif media and not text:
        action = "REVISE_MEDIA_ONLY"
        reason = _media_defect_reason(blind, opposite, retrieved=False)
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
