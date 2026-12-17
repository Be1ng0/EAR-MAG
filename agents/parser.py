import random

from pydantic import Field

from backends.llm_vlm import render
from pipeline.observer import stage
from schemas.dataset_io import Nonempty, Strict

STYLES = ["理性务实型", "切身经历共鸣型", "细节追问型", "通俗直白短评型"]


class Parsed(Strict):
    atomic_facts: list[Nonempty] = Field(min_length=1, max_length=6)
    forbidden_assumptions: list[Nonempty]
    text_evidence_query: Nonempty
    visual_intent_query: Nonempty
    style_seed: Nonempty
    stance_aspect: str | None = None
    stance_arguments: list[str] = Field(default_factory=list)


def inputs(s):
    return dict(
        summary=s.background.summary,
        known_facts=s.background.known_facts,
        proposition=s.proposition,
        stance=s.stance,
        # Keep the computed value available to saved templates from earlier runs.
        language=s.language,
        writing_rule="用中文写 60 至 160 字" if s.language == "zh" else "用英文写 40 至 95 词",
        aspect_hint=s.aspect_hint,
    )


class ConstraintQueryParser:
    def __init__(self, chat):
        self.chat = chat

    @stage("parse")
    def run(self, sample, examples):
        cfg = self.chat.cfg
        style = random.Random(f"{cfg.seed}/{sample.sample_id}").choice(STYLES)
        bg = sample.background
        facts = bg.known_facts or [bg.summary]
        target_modality = getattr(cfg, "target_modality", "image")
        prompt = render(
            "01_parser",
            **inputs(sample),
            target_modality=target_modality,
            examples=examples,
            style=style,
        )
        if cfg.mock_llm:
            stance_label = (
                {"support": "支持", "oppose": "反对"}
                if sample.language == "zh"
                else {"support": "Case for", "oppose": "Case against"}
            )[sample.stance]
            hint = (sample.aspect_hint or "").strip()
            position = f"{stance_label} {sample.proposition}"
            aspect = hint or f"{facts[0]} ({position})"
            evidence_query = f"{sample.proposition} {hint}" if hint else aspect
            visual_query = f"{bg.summary} {evidence_query}"
            if target_modality == "video":
                motion_cue = (
                    "主体动作过程与状态变化"
                    if sample.language == "zh"
                    else "subject action and state change"
                )
                visual_query = f"{visual_query} {motion_cue}"
            return Parsed(
                atomic_facts=facts[:6],
                forbidden_assumptions=["未公布数字", "虚构日期", "杜撰结果"],
                text_evidence_query=evidence_query,
                visual_intent_query=visual_query,
                style_seed=style,
                stance_aspect=aspect,
                stance_arguments=[f"{position} ({fact})" for fact in facts[:2]],
            )
        result = self.chat.ask(prompt, Parsed)
        # Model summaries and retrieved claims cannot expand the fact whitelist.
        result.atomic_facts = [
            f for f in result.atomic_facts if any(f in x for x in [bg.summary, *facts])
        ] or facts[:6]
        return result
