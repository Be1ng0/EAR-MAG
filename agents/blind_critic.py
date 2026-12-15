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


def decide_action(blind, target_stance, current_route, allow_fallback_to_generate=True):
    opposite = conflict(blind, target_stance)
    text = (
        not blind.relevance_ok
        or blind.blind_text_stance != target_stance
        or blind.factual_score < 4
        or bool(blind.factual_violations)
        or not blind.language_ok
    )
    media = (
        blind.coord_score < 3
        or opposite
        or not blind.media_quality_ok
        or blind.blind_media_stance == "irrelevant"
    )
    if not text and not media:
        action, reason = "PASS", "ok"
    elif current_route == "RETRIEVE_DISPLAY" and media and allow_fallback_to_generate:
        action = "FALLBACK_TO_GENERATE"
        reason = (
            "retrieved_image_stance_conflict"
            if opposite
            else "retrieved_image_low_coordination_or_quality"
        )
    elif media and not text:
        action, reason = "REVISE_MEDIA_ONLY", "generated_media_defect"
    elif text and not media:
        action, reason = "REVISE_TEXT_ONLY", "text_stance_fact_or_relevance_defect"
    else:
        action, reason = "FALLBACK_TO_GENERATE", "joint_text_media_defect"
    return CriticVerdict(action=action, reason=reason, text_needs_fix=text, media_needs_fix=media)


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
