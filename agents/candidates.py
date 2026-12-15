"""Blind candidate review shared by adaptive generation and the EAIG4SD adaptation."""

import json

from pydantic import Field

from agents.ranking import Candidate, rerank
from backends.clip_local import load_clip
from schemas.dataset_io import Nonempty, Strict


class Caption(Strict):
    caption: Nonempty


class Match(Strict):
    target: bool
    stance: bool


class Specificity(Strict):
    level: int = Field(ge=0, le=3)
    evidence: Nonempty


def event_specificity(chat, background, proposition, image):
    if chat.cfg.mock_llm:
        return None
    prompt = (
        '只审查图片中看得见的细节，禁止推测作者立场。输出 JSON {"level":整数,"evidence":"画面依据及不确定之处"}。'
        "0 无关、错误或冲突。1 只有通用主题。2 清楚体现命题涉及的机制、动作或设施。"
        "3 同时有机制与可从背景核对的事件专属细节。单独贴命题文字不能替代可见机制，不能凭空补全地名。"
        "\n"
        + json.dumps(
            {"background": background.model_dump(), "proposition": proposition}, ensure_ascii=False
        )
    )
    return chat.ask(prompt, Specificity, image=image)


def measure(chat, clip, slot, text, target, path):
    cosine, vector = clip.encode(text, path)
    # An independent caption first, without the opinion or expected stance.
    caption = chat.ask(
        '仅描述画面中实际可见的主体、动作、场景与文字。返回 JSON {"caption":"..."}', Caption, image=path
    ).caption
    question = (
        "判断材料是否具体关联命题，以及材料是否表达与评论一致的立场。中性或无法辨认时 stance 为 false。"
        '仅输出 JSON {"target":布尔值,"stance":布尔值}。\n'
        + json.dumps({"comment": text, "proposition": target}, ensure_ascii=False)
    )
    visual = chat.ask(question, Match, image=path)
    verbal = chat.ask(
        question + "\n材料为以下独立描述：" + json.dumps(caption, ensure_ascii=False), Match
    )
    return Candidate(
        slot=slot,
        clip_cosine=cosine,
        image_embedding=vector,
        target_image=visual.target,
        target_caption=verbal.target,
        stance_image=visual.stance,
        stance_caption=verbal.stance,
    )


def select(chat, sample, text, images):
    """images maps slot numbers to files. Mock runs never invent semantic scores."""
    if not images:
        raise ValueError("No candidate images")
    if chat.cfg.mock_media or chat.cfg.mock_llm:
        return min(images), {"selection": "mock_first", "scores": None, "specificity": None}
    clip = load_clip(chat.cfg.clip_dir)
    scores = [measure(chat, clip, k, text, sample.proposition, path) for k, path in images.items()]
    ranking = rerank(scores)
    winner = ranking[0]["slot"]
    # Do not feed event specificity back into the ranking that it evaluates.
    specificity = event_specificity(chat, sample.background, sample.proposition, images[winner])
    return winner, dict(
        selection="graph",
        scores=[r.model_dump() for r in scores],
        ranking=ranking,
        specificity=specificity.model_dump(),
    )
