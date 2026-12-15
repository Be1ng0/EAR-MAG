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


def inputs(s):
    return dict(
        summary=s.background.summary,
        known_facts=s.background.known_facts,
        proposition=s.proposition,
        stance=s.stance,
        language=s.language,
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
        prompt = render("01_parser", **inputs(sample), examples=examples, style=style)
        if cfg.mock_llm:
            return Parsed(
                atomic_facts=facts[:6],
                forbidden_assumptions=["未公布数字", "虚构日期", "杜撰结果"],
                text_evidence_query=sample.proposition + " " + (sample.aspect_hint or ""),
                visual_intent_query=bg.summary + " " + sample.proposition,
                style_seed=style,
            )
        result = self.chat.ask(prompt, Parsed)
        # Model summaries and retrieved claims cannot expand the fact whitelist.
        result.atomic_facts = [
            f for f in result.atomic_facts if any(f in x for x in [bg.summary, *facts])
        ] or facts[:6]
        return result
