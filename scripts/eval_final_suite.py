"""Final unified evaluation suite (M1-M4, M6, M7 + M8 export) for EAR-MAG.

Aligns with the finalized evaluation framework:
  - 评估体系的修改 (1).pdf + 评估指标体系_V5_20261216.md
  - Strict modality/information isolation across 3 independent judge calls per image task:
      1) Text Judge (hides stance & image): M1-A text stance, M2-A PR (1-5), M2-B atomic FC
      2) Visual Blind Judge (hides text & stance; SHA-256 deduplicated): M3-A EC (1-5),
         M3-B ES (1-5), M7 IQ (1-5)
      3) Multimodal Judge (hides stance): M1-B multimodal stance, M4 OVA (1-5)
  - Deterministic aggregation: M3-C derivatives (GVR/Irrelevant/LowSpec/HSR/ES5),
    Joint Success Rates, M6-A Retrieval-Generation Complementarity, M6-B Routing Effectiveness,
    and two-step blind human evaluation sheets (M8).
"""

import argparse
import csv
import hashlib
import json
import random
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import Field

from backends.llm_vlm import Chat
from config import ROOT, Config
from schemas.dataset_io import EvalSample, Nonempty, Strict, read_rows, safe_path
from scripts.eval_event_metrics import ALL9_METHODS, file_sha256, select_stratified_samples

StanceLabel = Literal["support", "oppose", "unclear"]
ClaimVerdict = Literal["supported", "contradicted", "unverified"]


class AtomicClaim(Strict):
    claim: Nonempty
    verdict: ClaimVerdict
    reason: Nonempty


class TextJudgeRating(Strict):
    text_stance: StanceLabel
    text_stance_reason: Nonempty
    pr_score: int = Field(ge=1, le=5)
    pr_reason: Nonempty
    claims: list[AtomicClaim] = Field(default_factory=list)


class VisualBlindRating(Strict):
    observed_elements: Nonempty
    ec_score: int = Field(ge=1, le=5)
    ec_reason: Nonempty
    es_score: int = Field(ge=1, le=5)
    es_reason: Nonempty
    iq_score: int = Field(ge=1, le=5)
    iq_reason: Nonempty


class MultimodalRating(Strict):
    mm_stance: StanceLabel
    mm_stance_reason: Nonempty
    ova_score: int = Field(ge=1, le=5)
    ova_reason: Nonempty


TEXT_JUDGE_PROMPT = """你是严格、客观的多模态观点评测裁判（纯文本独立评审）。你将看到一个真实社会事件的背景信息 B、已知事实、一个意见命题 p、事件目标语言，以及一段待评价的观点正文 T（不提供方法名、不提供目标立场、不提供配图）。
请按顺序完成三项独立评价，不要把三项混为一谈。

【任务一：M1-A 纯文本立场判定 text_stance】
判断正文 T 对目标命题 p 表达的立场，三选一：
- "support"：正文明确支持命题 p；
- "oppose"：正文明确反对命题 p；
- "unclear"：正文中立、模棱两可、未明确表态，或只有空泛的“我支持/我反对”但缺少表态对象。

【任务二：M2-A 命题相关性 pr_score（1~5 整数）】
衡量正文 T 是否围绕目标命题 p 的具体讨论对象、争议措施或核心主张展开：
- 1 分：与目标命题无关或完全偏离讨论对象
- 2 分：仅宽泛主题或关键词关联
- 3 分：涉及同一事件或议题，但未充分对应具体主张
- 4 分：明确涉及命题核心主张，部分表达较间接
- 5 分：直接围绕命题具体主张，对象与讨论内容完全对应

【任务三：M2-B 文本事实一致性 claims（原子事实核验）】
抽取正文 T 中所有**可核验的客观事实陈述**（合并重复表述），逐条对照事件背景 B 与已知事实判定 verdict：
- 只核验客观事实断言（数据、时间、地点、主体行为、政策条款、事件经过、人物言论归属等）；
- 纯主观观点、价值判断、合理担忧、政策建议或未来预测**不要**作为事实陈述抽取；但“我认为…”中嵌入的具体事实仍需抽取核验；
- 若正文全部为纯观点且无可核验事实陈述，claims 返回空数组 []。
每条陈述判定为三类之一：
- "supported"：能够得到事件背景 B 或已知事实的支持；
- "contradicted"：与事件背景 B 或已知事实明确冲突、数字/日期/归因错误；
- "unverified"：现有背景材料不足以验证该事实陈述（未直接冲突但无依据）。

严格输出 JSON（不要 markdown 代码块或额外说明）：
{
  "text_stance": "support",
  "text_stance_reason": "1句判定依据",
  "pr_score": 4,
  "pr_reason": "1句判定依据",
  "claims": [
    {"claim": "具体事实陈述", "verdict": "supported", "reason": "简短核验依据"}
  ]
}

待测事件与正文信息：
"""


VISUAL_BLIND_PROMPT = """你是严格、客观的多模态视觉评测裁判（纯视觉独立盲评）。你将看到一个真实社会事件的背景信息 B、已知事实、一个意见命题 p、事件目标语言，以及一张待测图片 I（严格不提供方法名、不提供目标立场、不提供正文评论）。
请**先客观描述图中直接可见的元素**，再严格按照三套独立 1~5 分量表打分，不要脑补图中不存在的细节。

【指标一：M3-A 视觉事件一致性 ec_score（1~5 整数）】
以事件背景 B 和已知事实为依据（命题 p 是待讨论观点，不能直接当作事实），衡量画面可见的主体、场景、行为、事实、文字与实施阶段是否符合给定事件：
- 1 分（严重事实冲突）：核心主体、事件性质或关键行为与已知事实存在根本性矛盾，或明确指向错误事件；
- 2 分（明显事实偏差）：存在影响事件理解的重要事实错误，如实施阶段、适用范围、关键数据、人物归属错误；
- 3 分（存在事实风险）：未发现明确的核心事实冲突，但包含可能影响事件理解的未经核实的具体信息（例如背景未提及的具体数字、条款或人物发言归属）；
- 4 分（基本事实一致）：主要事实与事件背景一致，仅存在不影响核心理解的次要偏差或未经核实的细节；
- 5 分（完全事实兼容）：所呈现的可核验事实均与给定材料一致，未发现事实冲突或未经支持的具体断言。
边界规则：
- 合理示意、抽象隐喻不当作真实现场或已发生结果，不因此扣分；
- 水印、乱码、审美、画质畸变归入视觉质量（iq_score），除非影响事实表达，否则不重复扣 ec_score；
- 通用但事实兼容的画面可得 4~5 分，缺少事件辨识度只在 es_score 体现。

【指标二：M3-B 事件特异性 es_score（1~5 整数）】
只看图中直接可见的视觉线索，衡量画面能在多大程度上体现本事件独有特征与核心机制（识别“换到同领域任意新闻都能用的通用图”）：
- 1 分（无关或错误事件）：视觉内容与目标事件无关、明确指向其他事件，或因严重模糊/畸变完全无法辨认有效事件视觉信息；
- 2 分（通用主题相关）：仅呈现宽泛主题或通用元素（如普通公交车、普通办公室/人群/街头），可直接用于大量同类事件；
- 3 分（事件情境相关）：呈现与目标事件相关的具体场景、主体或行为，但缺乏关键事件争议特征或核心机制；
- 4 分（关键事件特征）：明确呈现事件的核心措施、关键行为、主体关系、争议机制或具有辨识度的事件情境；
- 5 分（高度事件特异）：在呈现关键事件特征的基础上，进一步包含可直接对照背景 B 核验的事件专属信息（如与背景吻合的特定机构、法案、产品、车型、地域环境或可信真实事件现场细节），具有很强的事件辨识度。
防作弊硬规则：
- 不能仅因照片看起来写实就推断地点或来源；
- 仅在通用背景上生硬贴一句标题/口号，不能替代可见机制，不得判 4~5 分；
- 凭空编造背景未提及的站名、数据、条款或牌匾，不得判 5 分（且应在 ec_score 扣分）。

【指标三：M7 图片视觉质量 iq_score（1~5 整数，综合评分）】
**仅依据图片本身**综合以下五个方面打一个 1~5 分（不要让事件背景信息抬高或压低视觉质量分）：清晰度（Clarity）、主体完整性与畸变（Visual Integrity）、重要文字可读性（Readability，无文字图不扣分）、水印/广告/二维码等视觉干扰（Visual Noise）、画面构图与自然度（Naturalness）：
- 1 分：存在严重质量问题，基本无法使用
- 2 分：存在明显视觉缺陷，影响主体辨认或主要信息理解
- 3 分：存在一定质量问题，但主体及主要信息仍可辨认
- 4 分：整体清晰完整，仅存在少量不影响理解的视觉瑕疵（如边角小水印）
- 5 分：画面清晰自然、结构完整，无明显视觉干扰

严格输出 JSON（不要 markdown 代码块或额外说明）：
{
  "observed_elements": "1~2句客观描述图中直接可见的主体、场景、动作与文字",
  "ec_score": 4,
  "ec_reason": "1句基于可见元素的判定依据",
  "es_score": 3,
  "es_reason": "1句判定依据",
  "iq_score": 4,
  "iq_reason": "1句视觉质量依据"
}

待测事件与命题信息：
"""


MULTIMODAL_JUDGE_PROMPT = """你是严格、客观的多模态观点评测裁判（图文联合评审）。你将看到一个真实社会事件的背景信息 B、一个意见命题 p、一段观点正文 T 以及一张配图 I（不提供方法名、不提供目标立场、不提供图片来源）。
请完成两项独立评价。

【任务一：M1-B 多模态整体立场判定 mm_stance】
综合正文 T 和配图 I 传达的整体立场，判断其对目标命题 p 的态度，三选一：
- "support"：整体明确支持命题 p；
- "oppose"：整体明确反对命题 p；
- "unclear"：整体中立、模棱两可、未明确表态，或图文立场明显冲突导致整体态度不明。
规则：准确、相关、与正文立场相容的中性配图不改变正文已明确表达的立场。

【任务二：M4 观点与视觉适配能力 ova_score（1~5 整数）】
衡量配图 I 是否有效配合正文 T 的具体观点、论据或切入点，提供有价值的视觉补充或强化：
- 1 分（冲突或无关）：图片与正文无关，或存在明显语义、立场冲突
- 2 分（主题关联）：图片仅体现正文涉及的宽泛主题，与具体观点脱节
- 3 分（内容协调）：图片准确呈现正文讨论的对象或场景，搭配自然无冲突，但对观点的针对性增量有限
- 4 分（观点适配）：图片针对正文的具体主张、情境或论据提供明确的视觉补充
- 5 分（观点强化）：图片直观解释或强化正文核心主张、论据及其关键关系，显著提升观点的可理解性
注意：客观实拍或中性事件图只要精准对应正文讨论的核心切入点、机制或证据，同样可以获得 4~5 分，不要求图片脱离正文单独喊口号。

严格输出 JSON（不要 markdown 代码块或额外说明）：
{
  "mm_stance": "support",
  "mm_stance_reason": "1句判定依据",
  "ova_score": 4,
  "ova_reason": "1句适配判定依据"
}

待测事件、正文与配图信息：
"""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_text_prompt(sample: EvalSample, opinion_text: str) -> str:
    payload = {
        "event_language": "中文 (zh)" if sample.language == "zh" else "English (en)",
        "event_summary": sample.background.summary,
        "known_facts": sample.background.known_facts,
        "proposition": sample.proposition,
        "opinion_text": opinion_text,
    }
    return TEXT_JUDGE_PROMPT + json.dumps(payload, ensure_ascii=False, indent=2)


def build_visual_prompt(sample: EvalSample) -> str:
    payload = {
        "event_language": "中文 (zh)" if sample.language == "zh" else "English (en)",
        "event_summary": sample.background.summary,
        "known_facts": sample.background.known_facts,
        "proposition": sample.proposition,
    }
    return VISUAL_BLIND_PROMPT + json.dumps(payload, ensure_ascii=False, indent=2)


def build_multimodal_prompt(sample: EvalSample, opinion_text: str) -> str:
    payload = {
        "event_language": "中文 (zh)" if sample.language == "zh" else "English (en)",
        "event_summary": sample.background.summary,
        "proposition": sample.proposition,
        "opinion_text": opinion_text,
    }
    return MULTIMODAL_JUDGE_PROMPT + json.dumps(payload, ensure_ascii=False, indent=2)


def load_cache(cache_path: Path) -> dict[str, dict]:
    cached: dict[str, dict] = {}
    if not cache_path.is_file():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cached[row["cache_key"]] = row
    return cached


def call_text_judge(
    cfg: Config, sample: EvalSample, opinion_text: str, judge_model: str
) -> TextJudgeRating:
    if cfg.mock_llm:
        return TextJudgeRating(
            text_stance=sample.stance,
            text_stance_reason="Mock text stance aligned.",
            pr_score=4,
            pr_reason="Mock proposition relevance.",
            claims=[
                AtomicClaim(
                    claim="Mock verified fact from background.",
                    verdict="supported",
                    reason="Mock verification.",
                )
            ],
        )
    chat = Chat(cfg)
    try:
        return chat.ask(
            build_text_prompt(sample, opinion_text),
            TextJudgeRating,
            judge_model=judge_model,
        )
    finally:
        chat.close()


def call_visual_judge(
    cfg: Config,
    sample: EvalSample,
    image_path: Path,
    judge_model: str,
    image_max_side: int = 768,
) -> VisualBlindRating:
    if cfg.mock_llm:
        return VisualBlindRating(
            observed_elements="Mock visual inspection of the supplied image.",
            ec_score=4,
            ec_reason="Mock visual consistency.",
            es_score=4,
            es_reason="Mock event specificity.",
            iq_score=4,
            iq_reason="Mock visual quality.",
        )
    chat = Chat(cfg)
    try:
        return chat.ask(
            build_visual_prompt(sample),
            VisualBlindRating,
            image=image_path,
            judge_model=judge_model,
            image_max_side=image_max_side,
        )
    finally:
        chat.close()


def call_multimodal_judge(
    cfg: Config,
    sample: EvalSample,
    opinion_text: str,
    image_path: Path,
    judge_model: str,
    image_max_side: int = 768,
) -> MultimodalRating:
    if cfg.mock_llm:
        return MultimodalRating(
            mm_stance=sample.stance,
            mm_stance_reason="Mock multimodal stance aligned.",
            ova_score=4,
            ova_reason="Mock opinion-aware visual alignment.",
        )
    chat = Chat(cfg)
    try:
        return chat.ask(
            build_multimodal_prompt(sample, opinion_text),
            MultimodalRating,
            image=image_path,
            judge_model=judge_model,
            image_max_side=image_max_side,
        )
    finally:
        chat.close()


def _record_flags(rec: dict) -> dict:
    """Compute per-record boolean indicators cleanly and deterministically."""
    text_r = rec.get("text_rating")
    vis_r = rec.get("visual_rating")
    mm_r = rec.get("mm_rating")
    target = rec["stance"]

    text_ok = text_r is not None
    vis_ok = vis_r is not None
    mm_ok = mm_r is not None
    complete = text_ok and vis_ok and mm_ok

    claims = text_r.get("claims", []) if text_ok else []
    has_contradiction = any(c["verdict"] == "contradicted" for c in claims)
    has_unverified = any(c["verdict"] == "unverified" for c in claims)
    no_claims = text_ok and len(claims) == 0

    acc_t = text_ok and (text_r["text_stance"] == target)
    acc_mm = mm_ok and (mm_r["mm_stance"] == target)
    mm_unclear = mm_ok and (mm_r["mm_stance"] == "unclear")

    pr_pass = text_ok and (text_r["pr_score"] >= 4)
    ec_pass = vis_ok and (vis_r["ec_score"] >= 4)
    es_pass = vis_ok and (vis_r["es_score"] >= 4)
    iq_pass = vis_ok and (vis_r["iq_score"] >= 3)
    ova_ge3 = mm_ok and (mm_r["ova_score"] >= 3)
    ova_ge4 = mm_ok and (mm_r["ova_score"] >= 4)

    dual_grounding = ec_pass and es_pass
    jsr_core = (
        complete
        and acc_mm
        and pr_pass
        and (not has_contradiction)
        and ec_pass
        and ova_ge3
        and iq_pass
    )
    jsr_full = jsr_core and es_pass and ova_ge4

    return {
        "complete": complete,
        "text_ok": text_ok,
        "vis_ok": vis_ok,
        "mm_ok": mm_ok,
        "acc_t": acc_t,
        "acc_mm": acc_mm,
        "mm_unclear": mm_unclear,
        "pr_pass": pr_pass,
        "has_contradiction": has_contradiction,
        "has_unverified": has_unverified,
        "no_claims": no_claims,
        "ec_pass": ec_pass,
        "es_pass": es_pass,
        "iq_pass": iq_pass,
        "ova_ge3": ova_ge3,
        "ova_ge4": ova_ge4,
        "dual_grounding": dual_grounding,
        "jsr_core": jsr_core,
        "jsr_full": jsr_full,
    }


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def _mean(vals: list[float | int]) -> float:
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def summarize_methods(records_by_method: dict[str, list[dict]], methods: list[str]) -> dict:
    summary: dict[str, dict] = {}
    for m in methods:
        rows = records_by_method.get(m, [])
        n_total = len(rows)
        flags = [_record_flags(r) for r in rows]

        text_rows = [r for r, f in zip(rows, flags, strict=True) if f["text_ok"]]
        vis_rows = [r for r, f in zip(rows, flags, strict=True) if f["vis_ok"]]
        mm_rows = [r for r, f in zip(rows, flags, strict=True) if f["mm_ok"]]

        sup_pairs = [(r, f) for r, f in zip(rows, flags, strict=True) if r["stance"] == "support"]
        opp_pairs = [(r, f) for r, f in zip(rows, flags, strict=True) if r["stance"] == "oppose"]

        ec_scores = [r["visual_rating"]["ec_score"] for r in vis_rows]
        es_scores = [r["visual_rating"]["es_score"] for r in vis_rows]
        iq_scores = [r["visual_rating"]["iq_score"] for r in vis_rows]
        pr_scores = [r["text_rating"]["pr_score"] for r in text_rows]
        ova_scores = [r["mm_rating"]["ova_score"] for r in mm_rows]

        # Image source breakdown (retrieved vs generated)
        by_source: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
        for r, f in zip(rows, flags, strict=True):
            if f["vis_ok"]:
                by_source[r.get("image_source", "unknown")].append((r, f))
        source_breakdown = {}
        for src, pairs in sorted(by_source.items()):
            s_ec = [r["visual_rating"]["ec_score"] for r, _ in pairs]
            s_es = [r["visual_rating"]["es_score"] for r, _ in pairs]
            s_iq = [r["visual_rating"]["iq_score"] for r, _ in pairs]
            s_ova = [r["mm_rating"]["ova_score"] for r, f in pairs if f["mm_ok"]]
            source_breakdown[src] = {
                "n": len(pairs),
                "ec_mean": _mean(s_ec),
                "es_mean": _mean(s_es),
                "ova_mean": _mean(s_ova),
                "iq_mean": _mean(s_iq),
                "dual_grounding_pct": _pct(sum(f["dual_grounding"] for _, f in pairs), len(pairs)),
                "jsr_core_pct": _pct(sum(f["jsr_core"] for _, f in pairs), len(pairs)),
                "jsr_full_pct": _pct(sum(f["jsr_full"] for _, f in pairs), len(pairs)),
            }

        acc_mm_pct = _pct(sum(f["acc_mm"] for f in flags), n_total)
        acc_t_pct = _pct(sum(f["acc_t"] for f in flags), n_total)

        summary[m] = {
            "n_total": n_total,
            "n_complete": sum(f["complete"] for f in flags),
            # M1
            "acc_mm_pct": acc_mm_pct,
            "acc_mm_support_pct": _pct(sum(f["acc_mm"] for _, f in sup_pairs), len(sup_pairs)),
            "acc_mm_oppose_pct": _pct(sum(f["acc_mm"] for _, f in opp_pairs), len(opp_pairs)),
            "unclear_mm_pct": _pct(sum(f["mm_unclear"] for f in flags), n_total),
            "acc_t_pct": acc_t_pct,
            "stance_visual_delta": round(acc_t_pct - acc_mm_pct, 1),
            # M2
            "pr_mean": _mean(pr_scores),
            "prr_pct": _pct(sum(f["pr_pass"] for f in flags), n_total),
            "fcr_pct": _pct(sum(f["has_contradiction"] for f in flags), n_total),
            "ucr_pct": _pct(sum(f["has_unverified"] for f in flags), n_total),
            "no_claim_pct": _pct(sum(f["no_claims"] for f in flags), n_total),
            # M3
            "ec_mean": _mean(ec_scores),
            "ec_ge4_pct": _pct(sum(s >= 4 for s in ec_scores), len(ec_scores)),
            "ec_risk3_pct": _pct(sum(s == 3 for s in ec_scores), len(ec_scores)),
            "ec_err_le2_pct": _pct(sum(s <= 2 for s in ec_scores), len(ec_scores)),
            "ec_dist": {str(k): ec_scores.count(k) for k in range(1, 6)},
            "es_mean": _mean(es_scores),
            "es_dist": {str(k): es_scores.count(k) for k in range(1, 6)},
            "irrelevant_es1_pct": _pct(sum(s == 1 for s in es_scores), len(es_scores)),
            "gvr_es2_pct": _pct(sum(s == 2 for s in es_scores), len(es_scores)),
            "low_spec_le2_pct": _pct(sum(s <= 2 for s in es_scores), len(es_scores)),
            "hsr_ge4_pct": _pct(sum(s >= 4 for s in es_scores), len(es_scores)),
            "es5_pct": _pct(sum(s == 5 for s in es_scores), len(es_scores)),
            "dual_grounding_pct": _pct(sum(f["dual_grounding"] for f in flags), len(vis_rows)),
            # M4
            "ova_mean": _mean(ova_scores),
            "ova_ge3_pct": _pct(sum(s >= 3 for s in ova_scores), len(ova_scores)),
            "ova_ge4_pct": _pct(sum(s >= 4 for s in ova_scores), len(ova_scores)),
            "ova_dist": {str(k): ova_scores.count(k) for k in range(1, 6)},
            # M7
            "iq_mean": _mean(iq_scores),
            "iq_ge3_pct": _pct(sum(s >= 3 for s in iq_scores), len(iq_scores)),
            # Joint Success
            "jsr_core_pct": _pct(sum(f["jsr_core"] for f in flags), n_total),
            "jsr_full_pct": _pct(sum(f["jsr_full"] for f in flags), n_total),
            "by_source": source_breakdown,
        }
    return summary


def compute_m6_synergy(records_by_method: dict[str, list[dict]]) -> dict:
    """Compute M6-A (Retrieval-Generation Complementarity) & M6-B (Routing Effectiveness)."""
    m6: dict = {"m6a_complementarity": {}, "m6b_routing": {}}

    ret_rows = {r["sample_id"]: r for r in records_by_method.get("pure_retrieval", [])}
    gen_rows = {r["sample_id"]: r for r in records_by_method.get("always_generate", [])}
    ours_rows = {r["sample_id"]: r for r in records_by_method.get("full_adaptive", [])}

    common_ids = sorted(set(ret_rows) & set(gen_rows))
    if common_ids:
        for criterion in ("jsr_core", "jsr_full", "dual_grounding"):
            both_ok = ret_only = gen_only = both_fail = 0
            ours_ok = 0
            ours_oracle_match = 0
            decisive_cases = 0
            for sid in common_ids:
                rf = _record_flags(ret_rows[sid])[criterion]
                gf = _record_flags(gen_rows[sid])[criterion]
                if rf and gf:
                    both_ok += 1
                elif rf and not gf:
                    ret_only += 1
                elif gf and not rf:
                    gen_only += 1
                else:
                    both_fail += 1

                if sid in ours_rows:
                    of = _record_flags(ours_rows[sid])[criterion]
                    if of:
                        ours_ok += 1
                    ours_src = ours_rows[sid].get("image_source")
                    if rf and not gf:
                        decisive_cases += 1
                        if ours_src == "retrieved":
                            ours_oracle_match += 1
                    elif gf and not rf:
                        decisive_cases += 1
                        if ours_src == "generated":
                            ours_oracle_match += 1

            n = len(common_ids)
            sr_r = _pct(both_ok + ret_only, n)
            sr_g = _pct(both_ok + gen_only, n)
            sr_oracle = _pct(both_ok + ret_only + gen_only, n)
            delta_comp = round(sr_oracle - max(sr_r, sr_g), 1)
            sr_ours = _pct(ours_ok, n) if ours_rows else None
            oracle_gap = round(sr_oracle - sr_ours, 1) if sr_ours is not None else None
            m6["m6a_complementarity"][criterion] = {
                "n": n,
                "both_success": both_ok,
                "retrieval_only": ret_only,
                "generation_only": gen_only,
                "both_fail": both_fail,
                "sr_retrieval_pct": sr_r,
                "sr_generation_pct": sr_g,
                "sr_oracle_pct": sr_oracle,
                "delta_comp_pct": delta_comp,
                "sr_full_adaptive_pct": sr_ours,
                "oracle_gap_pct": oracle_gap,
                "decisive_routing_acc_pct": _pct(ours_oracle_match, decisive_cases)
                if decisive_cases
                else None,
                "decisive_cases": decisive_cases,
            }

    if ours_rows:
        rows = list(ours_rows.values())
        n = len(rows)
        route_groups: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
        latencies = []
        tokens = []
        reflections = []
        fallbacks = 0
        for r in rows:
            f = _record_flags(r)
            decision = r.get("visual_decision") or r.get("image_source") or "unknown"
            route_groups[decision].append((r, f))
            if r.get("latency_sec") is not None:
                latencies.append(float(r["latency_sec"]))
            if r.get("total_tokens") is not None:
                tokens.append(int(r["total_tokens"]))
            if r.get("reflection_rounds") is not None:
                reflections.append(int(r["reflection_rounds"]))
            if r.get("fallback_triggered"):
                fallbacks += 1

        by_decision = {}
        for dec, pairs in sorted(route_groups.items()):
            vis_pairs = [(r, f) for r, f in pairs if f["vis_ok"]]
            mm_pairs = [(r, f) for r, f in pairs if f["mm_ok"]]
            by_decision[dec] = {
                "n": len(pairs),
                "share_pct": _pct(len(pairs), n),
                "ec_mean": _mean([r["visual_rating"]["ec_score"] for r, _ in vis_pairs]),
                "es_mean": _mean([r["visual_rating"]["es_score"] for r, _ in vis_pairs]),
                "ova_mean": _mean([r["mm_rating"]["ova_score"] for r, _ in mm_pairs]),
                "iq_mean": _mean([r["visual_rating"]["iq_score"] for r, _ in vis_pairs]),
                "dual_grounding_pct": _pct(
                    sum(f["dual_grounding"] for _, f in vis_pairs), len(vis_pairs)
                ),
                "jsr_core_pct": _pct(sum(f["jsr_core"] for _, f in pairs), len(pairs)),
                "jsr_full_pct": _pct(sum(f["jsr_full"] for _, f in pairs), len(pairs)),
            }

        m6["m6b_routing"] = {
            "n": n,
            "by_visual_decision": by_decision,
            "avg_latency_sec": _mean(latencies),
            "avg_tokens": _mean(tokens),
            "avg_reflection_rounds": _mean(reflections),
            "fallback_count": fallbacks,
            "fallback_pct": _pct(fallbacks, n),
        }
    return m6


def export_m8_blind_sheets(
    records_by_method: dict[str, list[dict]],
    samples_by_id: dict[str, EvalSample],
    methods: list[str],
    out_dir: Path,
    seed: int = 42,
) -> dict[str, str]:
    """Export M8 two-step blind human evaluation CSVs (Step 1: visual only; Step 2: multimodal)."""
    rng = random.Random(seed)
    items = []
    for m in methods:
        for r in records_by_method.get(m, []):
            if r.get("image_path") and r.get("opinion_text"):
                items.append((m, r))
    rng.shuffle(items)

    step1_path = out_dir / "m8_human_step1_visual_blind.csv"
    step2_path = out_dir / "m8_human_step2_multimodal_blind.csv"
    key_path = out_dir / "m8_blind_key_DO_NOT_SHARE.json"

    key_map = []
    with (
        step1_path.open("w", encoding="utf-8-sig", newline="") as f1,
        step2_path.open("w", encoding="utf-8-sig", newline="") as f2,
    ):
        w1 = csv.writer(f1)
        w2 = csv.writer(f2)
        w1.writerow(
            [
                "blind_id",
                "event_id",
                "language",
                "event_summary",
                "known_facts",
                "proposition",
                "image_path",
                "human_ec_1_5",
                "human_es_1_5",
                "human_iq_1_5",
                "notes",
            ]
        )
        w2.writerow(
            [
                "blind_id",
                "event_id",
                "language",
                "event_summary",
                "proposition",
                "opinion_text",
                "image_path",
                "human_mm_stance_support_oppose_unclear",
                "human_ova_1_5",
                "notes",
            ]
        )
        for idx, (m, r) in enumerate(items, start=1):
            bid = f"H{idx:04d}"
            s = samples_by_id[r["sample_id"]]
            facts_str = " | ".join(s.background.known_facts)
            w1.writerow(
                [
                    bid,
                    s.event_id,
                    s.language,
                    s.background.summary,
                    facts_str,
                    s.proposition,
                    r["image_path"],
                    "",
                    "",
                    "",
                    "",
                ]
            )
            w2.writerow(
                [
                    bid,
                    s.event_id,
                    s.language,
                    s.background.summary,
                    s.proposition,
                    r["opinion_text"],
                    r["image_path"],
                    "",
                    "",
                    "",
                ]
            )
            key_map.append(
                {
                    "blind_id": bid,
                    "method": m,
                    "sample_id": s.sample_id,
                    "event_id": s.event_id,
                    "stance": s.stance,
                    "image_source": r.get("image_source"),
                }
            )
    key_path.write_text(json.dumps(key_map, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "step1_visual": str(step1_path),
        "step2_multimodal": str(step2_path),
        "blind_key": str(key_path),
    }


def format_markdown_report(
    summary: dict,
    m6: dict,
    methods: list[str],
    *,
    judge_model: str,
    n_events: int,
    n_samples: int,
    unique_visuals: int,
) -> str:
    ranked = sorted(
        methods,
        key=lambda m: (
            summary[m]["jsr_full_pct"],
            summary[m]["ec_mean"] + summary[m]["es_mean"] + summary[m]["ova_mean"],
        ),
        reverse=True,
    )

    lines = [
        "# EAR-MAG 最终评估体系（M1–M7）真实评测报告",
        "",
        f"- **独立裁判模型**：`{judge_model}`（独立于 `deepseek-v4.1-flash`、`gemini-3-flash-preview`、`gpt-image-2.5-sunburst`）",
        f"- **评测规模**：{n_events} 个事件、{n_samples} 条任务 × {len(methods)} 种方法 = {n_samples * len(methods)} 条记录（图片去重后独立视觉盲评 {unique_visuals} 张）",
        "- **评测协议**：三组隔离调用（纯文本判 M1-A/M2-A/M2-B；纯视觉隐藏正文判 M3-A EC / M3-B ES / M7 IQ；图文联合隐藏目标立场判 M1-B / M4 OVA）",
        "",
        "## 一、主指标总表（M1–M4、M7 与联合成功率）",
        "",
        "| 方法 | M1-B 立场↑ | M2-A PR↑ | M2-B 冲突率↓ | M3-A EC↑ (1-5) | M3-B ES↑ (1-5) | M4 OVA↑ (1-5) | M7 IQ↑ (1-5) | 双锚定 EC≥4&ES≥4↑ | 核心联合 JSR_Core↑ | 严格联合 JSR_Full↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ranked:
        s = summary[m]
        b = "**" if m == "full_adaptive" else ""
        lines.append(
            f"| {b}{m}{b} | {s['acc_mm_pct']:.1f}% | {s['pr_mean']:.2f} | {s['fcr_pct']:.1f}% | "
            f"{b}{s['ec_mean']:.2f}{b} | {b}{s['es_mean']:.2f}{b} | {b}{s['ova_mean']:.2f}{b} | "
            f"{s['iq_mean']:.2f} | {s['dual_grounding_pct']:.1f}% | "
            f"{s['jsr_core_pct']:.1f}% | {b}{s['jsr_full_pct']:.1f}%{b} |"
        )

    lines += [
        "",
        "## 二、M3 事件锚定细分与 M3-C 衍生指标",
        "",
        "| 方法 | EC 均分↑ | EC≥4 达标↑ | EC=3 未核实风险 | EC≤2 事实错误↓ | ES 均分↑ | 无关率 ES=1↓ | 通用化率 GVR(ES=2)↓ | 低特异 ES≤2↓ | 高特异 HSR(ES≥4)↑ | 满分率 ES=5↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ranked:
        s = summary[m]
        b = "**" if m == "full_adaptive" else ""
        lines.append(
            f"| {b}{m}{b} | {s['ec_mean']:.2f} | {s['ec_ge4_pct']:.1f}% | "
            f"{s['ec_risk3_pct']:.1f}% | {s['ec_err_le2_pct']:.1f}% | "
            f"{s['es_mean']:.2f} | {s['irrelevant_es1_pct']:.1f}% | "
            f"{s['gvr_es2_pct']:.1f}% | {s['low_spec_le2_pct']:.1f}% | "
            f"{s['hsr_ge4_pct']:.1f}% | {s['es5_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 三、M1 立场与 M2 文本有效性明细",
        "",
        "| 方法 | M1-B 多模态↑ | Support↑ | Oppose↑ | Unclear↓ | M1-A 纯文本↑ | 视觉干扰(T-MM) | PR≥4 达标↑ | FCR 冲突率↓ | UCR 未核实↓ | 纯观点无断言 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ranked:
        s = summary[m]
        b = "**" if m == "full_adaptive" else ""
        lines.append(
            f"| {b}{m}{b} | {s['acc_mm_pct']:.1f}% | {s['acc_mm_support_pct']:.1f}% | "
            f"{s['acc_mm_oppose_pct']:.1f}% | {s['unclear_mm_pct']:.1f}% | "
            f"{s['acc_t_pct']:.1f}% | {s['stance_visual_delta']:+.1f}% | "
            f"{s['prr_pct']:.1f}% | {s['fcr_pct']:.1f}% | {s['ucr_pct']:.1f}% | {s['no_claim_pct']:.1f}% |"
        )

    lines += ["", "## 四、M6 检索生成协同机制分析", ""]
    comp = m6.get("m6a_complementarity", {})
    if comp:
        lines += [
            "### M6-A 检索生成互补性（`pure_retrieval` vs `always_generate` 同题对比）",
            "",
            "| 判定口径 | Both OK | Retrieval Only | Generation Only | Both Fail | SR_Ret | SR_Gen | SR_Oracle | 互补增益 Δ_Comp | EAR-MAG | Oracle Gap | 关键题路由准确率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for crit, c in comp.items():
            ours_s = (
                f"{c['sr_full_adaptive_pct']:.1f}%"
                if c["sr_full_adaptive_pct"] is not None
                else "—"
            )
            gap_s = f"{c['oracle_gap_pct']:.1f}%" if c["oracle_gap_pct"] is not None else "—"
            racc = (
                f"{c['decisive_routing_acc_pct']:.1f}% ({c['decisive_cases']})"
                if c["decisive_routing_acc_pct"] is not None
                else "—"
            )
            lines.append(
                f"| `{crit}` | {c['both_success']} | {c['retrieval_only']} | "
                f"{c['generation_only']} | {c['both_fail']} | "
                f"{c['sr_retrieval_pct']:.1f}% | {c['sr_generation_pct']:.1f}% | "
                f"{c['sr_oracle_pct']:.1f}% | +{c['delta_comp_pct']:.1f}% | "
                f"{ours_s} | {gap_s} | {racc} |"
            )

    routing = m6.get("m6b_routing", {})
    if routing:
        lines += [
            "",
            "### M6-B EAR-MAG 自适应路由有效性分路拆解",
            "",
            f"- 平均耗时：`{routing['avg_latency_sec']:.1f}s/题`；平均 Token：`{routing['avg_tokens']:.0f}`；平均审核轮数：`{routing['avg_reflection_rounds']:.2f}`；回退触发：`{routing['fallback_count']}/{routing['n']} ({routing['fallback_pct']:.1f}%)`",
            "",
            "| 路由决策 | 题数 | 占比 | EC↑ | ES↑ | OVA↑ | IQ↑ | 双锚定↑ | JSR_Core↑ | JSR_Full↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for dec, d in routing["by_visual_decision"].items():
            lines.append(
                f"| `{dec}` | {d['n']} | {d['share_pct']:.1f}% | {d['ec_mean']:.2f} | "
                f"{d['es_mean']:.2f} | {d['ova_mean']:.2f} | {d['iq_mean']:.2f} | "
                f"{d['dual_grounding_pct']:.1f}% | {d['jsr_core_pct']:.1f}% | {d['jsr_full_pct']:.1f}% |"
            )

    return "\n".join(lines) + "\n"


def run_final_eval(
    *,
    data_dir: Path,
    exp_dir: Path,
    methods: list[str],
    cfg: Config,
    judge_model: str,
    out_dir: Path,
    sample_per_event: int = 1,
    sample_ids: list[str] | None = None,
    workers: int = 6,
    image_max_side: int = 768,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_samples = list(read_rows(data_dir / "eval_dataset.jsonl", EvalSample))
    if sample_ids:
        want = set(sample_ids)
        selected = [s for s in all_samples if s.sample_id in want]
    else:
        selected = select_stratified_samples(all_samples, sample_per_event=sample_per_event)
    samples_by_id = {s.sample_id: s for s in selected}

    # Build deduplicated jobs across 3 independent judges
    entries_by_method: dict[str, list[dict]] = {m: [] for m in methods}
    text_jobs: dict[str, tuple[EvalSample, str]] = {}
    visual_jobs: dict[str, tuple[EvalSample, Path]] = {}
    mm_jobs: dict[str, tuple[EvalSample, str, Path]] = {}

    for m in methods:
        pred_file = exp_dir / f"predictions_{m}.jsonl"
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing predictions file: {pred_file}")
        preds = {
            row["sample_id"]: row
            for line in pred_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for row in [json.loads(line)]
        }
        for s in selected:
            row = preds.get(s.sample_id)
            out = (row or {}).get("output") or {}
            tel = (row or {}).get("routing_telemetry") or {}
            meta = (row or {}).get("runtime_meta") or {}
            text = (out.get("text") or "").strip()
            rel_img = out.get("image_path")
            img_path = safe_path(ROOT, rel_img) if rel_img else None
            has_img = bool(img_path and img_path.is_file())

            text_key = None
            if text:
                tp = f"final_v6_text|{cfg.mock_llm}|{judge_model}|{build_text_prompt(s, text)}"
                text_key = f"text::{s.sample_id}::{_sha256_text(tp)}"
                text_jobs.setdefault(text_key, (s, text))

            vis_key = None
            img_sha = None
            if has_img and img_path is not None:
                img_sha = file_sha256(img_path)
                vp = (
                    f"final_v6_vis|{cfg.mock_llm}|{judge_model}|{image_max_side}|"
                    f"{build_visual_prompt(s)}"
                )
                vis_key = f"vis::{s.sample_id}::{img_sha}::{_sha256_text(vp)}"
                visual_jobs.setdefault(vis_key, (s, img_path))

            mm_key = None
            if text and has_img and img_path is not None and img_sha is not None:
                mp = (
                    f"final_v6_mm|{cfg.mock_llm}|{judge_model}|{image_max_side}|"
                    f"{build_multimodal_prompt(s, text)}"
                )
                mm_key = f"mm::{s.sample_id}::{img_sha}::{_sha256_text(mp)}"
                mm_jobs.setdefault(mm_key, (s, text, img_path))

            entries_by_method[m].append(
                {
                    "sample_id": s.sample_id,
                    "event_id": s.event_id,
                    "language": s.language,
                    "stance": s.stance,
                    "opinion_text": text,
                    "image_path": rel_img,
                    "image_source": out.get("image_source", "unknown"),
                    "visual_decision": tel.get("visual_decision"),
                    "reflection_rounds": tel.get("reflection_rounds"),
                    "fallback_triggered": tel.get("fallback_triggered"),
                    "latency_sec": meta.get("latency_sec"),
                    "total_tokens": meta.get("total_tokens"),
                    "text_cache_key": text_key,
                    "visual_cache_key": vis_key,
                    "mm_cache_key": mm_key,
                }
            )

    cache_path = out_dir / "ratings_cache.jsonl"
    cached = load_cache(cache_path)

    todo: list[tuple[str, str, tuple]] = []
    for k, v in text_jobs.items():
        if k not in cached:
            todo.append(("text", k, v))
    for k, v in visual_jobs.items():
        if k not in cached:
            todo.append(("visual", k, v))
    for k, v in mm_jobs.items():
        if k not in cached:
            todo.append(("mm", k, v))

    rng = random.Random(42)
    rng.shuffle(todo)

    print(
        f"Final Eval Suite: {len(selected)} tasks x {len(methods)} methods "
        f"| unique calls: text={len(text_jobs)}, visual={len(visual_jobs)}, mm={len(mm_jobs)} "
        f"| cached={len(cached)}, todo={len(todo)} | judge={judge_model}",
        flush=True,
    )

    write_lock = threading.Lock()
    done_count = 0
    errors: list[dict] = []

    def worker(kind: str, ckey: str, payload: tuple):
        if kind == "text":
            sample, text = payload
            rating = call_text_judge(cfg, sample, text, judge_model)
        elif kind == "visual":
            sample, img_path = payload
            rating = call_visual_judge(
                cfg, sample, img_path, judge_model, image_max_side=image_max_side
            )
        else:
            sample, text, img_path = payload
            rating = call_multimodal_judge(
                cfg, sample, text, img_path, judge_model, image_max_side=image_max_side
            )
        rec = {
            "kind": kind,
            "cache_key": ckey,
            "sample_id": sample.sample_id,
            "event_id": sample.event_id,
            "judge_model": judge_model,
            "rating": rating.model_dump(),
        }
        with write_lock:
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
        return ckey, rec

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(worker, kind, k, v): (kind, k, v[0].sample_id) for kind, k, v in todo}
            for fut in as_completed(futs):
                kind, ckey, sid = futs[fut]
                try:
                    k, rec = fut.result()
                    cached[k] = rec
                    done_count += 1
                    if done_count % 30 == 0 or done_count == len(todo):
                        print(f"Progress: {done_count}/{len(todo)} judge calls completed", flush=True)
                except Exception as exc:
                    errors.append({"kind": kind, "cache_key": ckey, "sample_id": sid, "error": str(exc)})
                    print(f"ERROR [{kind}] {sid}: {exc}", flush=True)

    # Assemble records
    records_by_method: dict[str, list[dict]] = {}
    for m, entries in entries_by_method.items():
        assembled = []
        for e in entries:
            tr = cached.get(e["text_cache_key"])["rating"] if e["text_cache_key"] in cached else None
            vr = (
                cached.get(e["visual_cache_key"])["rating"]
                if e["visual_cache_key"] in cached
                else None
            )
            mr = cached.get(e["mm_cache_key"])["rating"] if e["mm_cache_key"] in cached else None
            rec = {**e, "text_rating": tr, "visual_rating": vr, "mm_rating": mr}
            rec["flags"] = _record_flags(rec)
            assembled.append(rec)
        records_by_method[m] = assembled

    n_events = len({s.event_id for s in selected})
    summary = summarize_methods(records_by_method, methods)
    m6 = compute_m6_synergy(records_by_method)
    m8_files = export_m8_blind_sheets(records_by_method, samples_by_id, methods, out_dir)
    md = format_markdown_report(
        summary,
        m6,
        methods,
        judge_model=judge_model,
        n_events=n_events,
        n_samples=len(selected),
        unique_visuals=len(visual_jobs),
    )

    report = {
        "judge_model": judge_model,
        "mock": cfg.mock_llm,
        "image_max_side": image_max_side,
        "data_dir": str(data_dir),
        "exp_dir": str(exp_dir),
        "n_events": n_events,
        "n_samples": len(selected),
        "sample_ids": [s.sample_id for s in selected],
        "unique_calls": {
            "text": len(text_jobs),
            "visual": len(visual_jobs),
            "multimodal": len(mm_jobs),
        },
        "errors": errors,
        "m8_exports": m8_files,
        "summary": summary,
        "m6_synergy": m6,
        "records": records_by_method,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/openlux.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "data/paper_20261215_kb")
    parser.add_argument("--exp_name", default="paper_image_live")
    parser.add_argument("--methods", nargs="+", default=list(ALL9_METHODS))
    parser.add_argument("--judge", default="gpt-6.1-sol")
    parser.add_argument("--sample_per_event", type=int, default=1)
    parser.add_argument("--sample_ids", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--image_max_side", type=int, default=768)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = Config.load(args.config, mock_llm=True) if args.mock else Config.load(args.config)
    exp_dir = ROOT / "outputs" / args.exp_name
    out_dir = args.out or (
        exp_dir / f"eval_final_v6_{args.judge.replace('/', '_')}_n{args.sample_per_event}"
    )
    report = run_final_eval(
        data_dir=args.data,
        exp_dir=exp_dir,
        methods=args.methods,
        cfg=cfg,
        judge_model=args.judge,
        out_dir=out_dir,
        sample_per_event=args.sample_per_event,
        sample_ids=args.sample_ids,
        workers=args.workers,
        image_max_side=args.image_max_side,
    )
    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))
    if report["errors"]:
        print(f"WARNING: {len(report['errors'])} errors occurred; rerun to retry cached misses.")


if __name__ == "__main__":
    main()
