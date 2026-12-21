"""SCMAPR-Adapted standalone multi-agent video prompt refinement baseline (generated first frame + I2V)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from agents.executor import Written, check_text, mock_text
from agents.parser import inputs
from backends.i2v_engine import I2VEngine, check_video
from backends.llm_vlm import Chat
from backends.t2i_engine import DEFAULT_NEG, T2IEngine
from config import Config
from pipeline.image_video import ROUTE, audit_pair, motion_prompt, record_pair, video_manifest
from schemas.dataset_io import EvalSample, Identity, Nonempty, Strict, read_rows, safe_path, unique
from schemas.prediction_io import Output, RoutingTelemetry, RuntimeMeta, Trace

METHOD: Literal["scmapr_adapted"] = "scmapr_adapted"
DEFAULT_MAX_REVISIONS = 2
JUDGE_MODEL = "gpt-6.1-sol"

SCENARIO_TYPES = (
    "multi_entity_interaction",
    "causal_process_change",
    "social_conflict_contrast",
    "policy_mechanism_demo",
    "public_scene_dynamics",
)

_FORBIDDEN_STANCE_RE = re.compile(r"\b(supporting|opposing|opinion|protesting)\b", re.IGNORECASE)
_HAN_RE = re.compile(r"[\u4e00-\u9fff]")


class ScenarioRoutingResult(Strict):
    scenario_type: Nonempty
    complexity_factors: list[Nonempty]
    rationale: Nonempty


class PolicySynthesisResult(Strict):
    optimization_policies: list[Nonempty]
    scene_plan: Nonempty
    motion_plan: Nonempty


class RefinedVideoPrompt(Strict):
    video_prompt: Nonempty
    negative_prompt: Nonempty
    scene_count: int = Field(ge=1, le=2)
    primary_motion: Nonempty


class SemanticVerificationResult(Strict):
    passed: bool
    preserved_elements: list[str]
    missing_elements: list[str]
    contradictions: list[str]
    revision_guidance: str


class ScmaprTrace(Trace):
    scenario_type: str | None = None
    optimization_policies: list[str] = Field(default_factory=list)
    verification_passed: bool = False
    revision_rounds: int = Field(default=0, ge=0)


class ScmaprPredictionOutput(Identity):
    method: Literal["scmapr_adapted"] = METHOD
    output: Output
    routing_telemetry: RoutingTelemetry
    trace: ScmaprTrace
    runtime_meta: RuntimeMeta


def validate_max_revisions(value: int) -> int:
    if value < 0:
        raise ValueError("max_revisions must be >= 0")
    return value


def ensure_video_config(cfg: Config) -> Config:
    return cfg.model_copy(update={"target_modality": "video", "enable_video": True})


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def manifest(
    exp: Path,
    data: Path,
    cfg: Config,
    *,
    max_revisions: int = DEFAULT_MAX_REVISIONS,
) -> None:
    validate_max_revisions(max_revisions)
    cfg = ensure_video_config(cfg)
    exp.mkdir(parents=True, exist_ok=True)
    files = [data / "eval_dataset.jsonl"]
    if (data / "batch.json").exists():
        files.append(data / "batch.json")
    record = dict(
        **video_manifest(cfg, exp, METHOD),
        method=METHOD,
        max_revisions=max_revisions,
        config=cfg.model_dump(exclude={"workers", "sample_retries", "timeout"}),
        sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    path = exp / f"manifest_{METHOD}.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != record:
        raise ValueError("输入、配置或最大修订轮数已变化，请使用新的 --exp_name")
    save_text(path, json.dumps(record, ensure_ascii=False, indent=2))


def resume(path: Path) -> dict[str, ScmaprPredictionOutput]:
    if not path.exists():
        return {}
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                try:
                    ScmaprPredictionOutput.model_validate_json(line)
                except ValueError:
                    path.with_suffix(".partial").write_bytes(line)
                    f.truncate(f.tell() - len(line))
                else:
                    f.write(b"\n")
                break
    return unique(read_rows(path, ScmaprPredictionOutput))


def generate_opinion_text(chat: Chat, sample: EvalSample) -> str:
    if chat.cfg.mock_llm:
        return mock_text(sample)
    info = inputs(sample)
    prompt = (
        f"根据事件背景 {info['summary']} 和已知事实 {json.dumps(info['known_facts'], ensure_ascii=False)}，"
        f"围绕命题 {info['proposition']} 写一条独立、明确表达 {info['stance']} 立场的社媒观点短评，"
        f"{info['writing_rule']}。只允许使用已知事实，不得编造数字、日期或未发生结果，"
        '不得出现中立骑墙表达。只输出 JSON {"text": "..."}。'
    )
    return chat.ask(prompt, Written, check=lambda r: check_text(sample, r)).text


def check_video_prompt(result: RefinedVideoPrompt, *, language: str | None = None) -> None:
    if _FORBIDDEN_STANCE_RE.search(result.video_prompt):
        raise ValueError("Use concrete visual subjects and actions, no abstract stance terms")
    if language == "en" and (
        _HAN_RE.search(result.video_prompt) or _HAN_RE.search(result.primary_motion)
    ):
        raise ValueError("English tasks must not include Chinese characters in video prompts")


def build_initial_draft_intent(sample: EvalSample, text: str) -> str:
    facts = "; ".join(sample.background.known_facts[:4])
    aspect = sample.aspect_hint or sample.proposition
    return (
        f"Event: {sample.background.summary} | Facts: {facts} | "
        f"Proposition: {sample.proposition} | Stance: {sample.stance} | "
        f"Aspect: {aspect} | Opinion: {text}"
    )


def _encode_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


class ScmaprBaselineRunner:
    """Standalone SCMAPR-Adapted baseline: 5-stage self-correcting I2V prompt refinement."""

    def __init__(
        self,
        cfg: Config,
        data: Path,
        exp: Path,
        *,
        max_revisions: int = DEFAULT_MAX_REVISIONS,
    ):
        self.max_revisions = validate_max_revisions(max_revisions)
        self.cfg = ensure_video_config(cfg)
        self.data = Path(data)
        self.exp = Path(exp)
        self.dest = self.exp / METHOD
        self.dest.mkdir(parents=True, exist_ok=True)
        self.i2v = I2VEngine(self.cfg)

    def _model_name(self, role: str, mock: bool) -> str:
        if mock:
            return "mock-" + role
        return getattr(self.cfg, role + "_model")

    def _route_scenario(
        self, chat: Chat, sample: EvalSample, text: str, initial_draft: str
    ) -> ScenarioRoutingResult:
        if chat.cfg.mock_llm:
            scenario = (
                "policy_mechanism_demo" if sample.stance == "support" else "social_conflict_contrast"
            )
            return ScenarioRoutingResult(
                scenario_type=scenario,
                complexity_factors=[
                    "concrete event grounding",
                    "temporal cause-effect motion",
                    "visual stance clarity without slogans",
                ],
                rationale=(
                    "Mock routing selects a structured two-stage visual process illustrating "
                    f"the event scenario ({sample.event_id}) for a {self.cfg.video_duration}s clip."
                ),
            )
        prompt = (
            "You are the Scenario Routing agent in SCMAPR (Self-Correcting Multi-Agent Prompt Refinement) "
            "for Image-to-Video generation. Classify the complex scenario type of the target video and "
            "identify key visual/temporal complexity factors.\n"
            f"Preferred scenario_type values: {', '.join(SCENARIO_TYPES)}.\n"
            "Output ONLY JSON matching: "
            '{"scenario_type": "...", "complexity_factors": ["..."], "rationale": "..."}.\n'
            + _encode_json(
                dict(
                    event_summary=sample.background.summary,
                    known_facts=sample.background.known_facts,
                    proposition=sample.proposition,
                    stance=sample.stance,
                    aspect_hint=sample.aspect_hint,
                    opinion_text=text,
                    initial_draft=initial_draft,
                )
            )
        )
        return chat.ask(prompt, ScenarioRoutingResult)

    def _synthesize_policy(
        self,
        chat: Chat,
        sample: EvalSample,
        text: str,
        routing: ScenarioRoutingResult,
    ) -> PolicySynthesisResult:
        if chat.cfg.mock_llm:
            return PolicySynthesisResult(
                optimization_policies=[
                    "Anchor all visible subjects and objects strictly to the known event facts",
                    "Limit structure to one continuous shot suited for a short 16:9 clip",
                    "Show an explicit subject action and observable state transition instead of static frames",
                    "Avoid overlay text, banners, watermarks, or abstract stance labels",
                ],
                scene_plan=(
                    f"One continuous {self.cfg.video_aspect_ratio} shot spanning "
                    f"{self.cfg.video_duration}s: establishing public setting followed by "
                    "a focused medium shot of the core mechanism in action."
                ),
                motion_plan=(
                    "Smooth tracking shot following active participants completing a visible "
                    "operational state change from start to completion."
                ),
            )
        prompt = (
            "You are the Policy Synthesis agent in SCMAPR for Image-to-Video generation.\n"
            f"Target video spec: duration={self.cfg.video_duration}s (5-10s), "
            f"aspect_ratio={self.cfg.video_aspect_ratio}, resolution={self.cfg.video_resolution}.\n"
            "Synthesize concise scenario-specific prompt optimization policies, a single-shot scene plan, "
            "and an explicit motion plan describing meaningful subject action or state change "
            "(not a static slideshow or pure camera zoom on a frozen image).\n"
            "Do not invent facts outside the known_facts whitelist.\n"
            "Output ONLY JSON matching: "
            '{"optimization_policies": ["..."], "scene_plan": "...", "motion_plan": "..."}.\n'
            + _encode_json(
                dict(
                    scenario_routing=routing.model_dump(),
                    event_summary=sample.background.summary,
                    known_facts=sample.background.known_facts,
                    proposition=sample.proposition,
                    stance=sample.stance,
                    opinion_text=text,
                )
            )
        )
        return chat.ask(prompt, PolicySynthesisResult)

    def _refine_prompt(
        self,
        chat: Chat,
        sample: EvalSample,
        text: str,
        routing: ScenarioRoutingResult,
        policy: PolicySynthesisResult,
    ) -> RefinedVideoPrompt:
        if chat.cfg.mock_llm:
            direction = (
                "smooth coordinated operation showing practical efficiency"
                if sample.stance == "support"
                else "visible everyday friction and hesitation in the same public setting"
            )
            return RefinedVideoPrompt(
                video_prompt=(
                    f"Documentary-style {self.cfg.video_aspect_ratio} {self.cfg.video_resolution} "
                    f"{self.cfg.video_duration}-second continuous shot: "
                    f"The camera establishes the everyday public environment from {sample.event_id} "
                    "with natural daylight and realistic subjects in motion; "
                    f"then tracks the visible subjects depicting {direction}, "
                    "with clear foreground subject action and observable state change. "
                    "Clean cinematography, no text overlays, no slogans, no watermarks."
                ),
                negative_prompt=DEFAULT_NEG,
                scene_count=1,
                primary_motion=(
                    "Continuous tracking shot following everyday subjects completing a clear "
                    "physical action and observable state transition."
                ),
            )
        lang_guard = (
            "Target task language is English (en): write strictly in English and NEVER include "
            "any Chinese characters in video_prompt, primary_motion, or on-screen signage."
            if sample.language == "en"
            else "Write video_prompt and primary_motion in concrete, natural English for the I2V model, "
            "avoiding illegible text overlays or watermarks."
        )
        prompt = (
            "You are the Policy-Conditioned Prompt Refinement agent in SCMAPR.\n"
            f"Rewrite the draft video intent into a concrete English Image-to-Video prompt for a "
            f"{self.cfg.video_duration}s {self.cfg.video_aspect_ratio} {self.cfg.video_resolution} clip.\n"
            "Strict rules:\n"
            "1. Keep one continuous shot (scene_count must be 1).\n"
            "2. Depict explicit, observable subject action or state change (primary_motion).\n"
            "3. Express the visual perspective aligned with the stance through concrete everyday scenes, "
            "consequences, or contrasts; NEVER use abstract stance words such as "
            "supporting, opposing, opinion, or protesting.\n"
            "4. Stay strictly faithful to known_facts; never fabricate figures, dates, or unverified outcomes.\n"
            f"5. {lang_guard}\n"
            "Output ONLY JSON matching: "
            '{"video_prompt": "...", "negative_prompt": "...", "scene_count": 1, "primary_motion": "..."}.\n'
            + _encode_json(
                dict(
                    scenario_routing=routing.model_dump(),
                    policy_synthesis=policy.model_dump(),
                    event_summary=sample.background.summary,
                    known_facts=sample.background.known_facts,
                    proposition=sample.proposition,
                    stance=sample.stance,
                    opinion_text=text,
                )
            )
        )
        return chat.ask(
            prompt,
            RefinedVideoPrompt,
            check=lambda r: check_video_prompt(r, language=sample.language),
        )

    def _verify_semantics(
        self,
        chat: Chat,
        sample: EvalSample,
        text: str,
        routing: ScenarioRoutingResult,
        policy: PolicySynthesisResult,
        refined: RefinedVideoPrompt,
    ) -> SemanticVerificationResult:
        if chat.cfg.mock_llm:
            return SemanticVerificationResult(
                passed=True,
                preserved_elements=[
                    "event_facts_grounded",
                    "proposition_relevance",
                    "concrete_stance_alignment",
                    "explicit_subject_motion",
                    "language_and_scene_constraints",
                ],
                missing_elements=[],
                contradictions=[],
                revision_guidance="",
            )
        prompt = (
            "You are the Semantic Verification agent in SCMAPR.\n"
            "Audit the refined I2V prompt against the event background, known_facts whitelist, "
            "proposition, target stance, opinion text, and language constraints.\n"
            "Check:\n"
            "1. Event facts preserved without fabrication or contradiction.\n"
            "2. Clear proposition relevance and concrete visual alignment with target stance.\n"
            "3. Explicit subject action / state change within one continuous shot.\n"
            "4. No forbidden abstract stance terms (supporting/opposing/opinion/protesting) and "
            "no Chinese characters if task language is 'en'.\n"
            "Set passed=true ONLY if there are no material missing_elements and no contradictions.\n"
            "Output ONLY JSON matching: "
            '{"passed": true/false, "preserved_elements": [...], "missing_elements": [...], '
            '"contradictions": [...], "revision_guidance": "..."}.\n'
            + _encode_json(
                dict(
                    language=sample.language,
                    event_summary=sample.background.summary,
                    known_facts=sample.background.known_facts,
                    proposition=sample.proposition,
                    stance=sample.stance,
                    opinion_text=text,
                    scenario_routing=routing.model_dump(),
                    policy_synthesis=policy.model_dump(),
                    refined_prompt=refined.model_dump(),
                )
            )
        )
        return chat.ask(prompt, SemanticVerificationResult)

    def _revise_prompt(
        self,
        chat: Chat,
        sample: EvalSample,
        text: str,
        routing: ScenarioRoutingResult,
        policy: PolicySynthesisResult,
        previous: RefinedVideoPrompt,
        verification: SemanticVerificationResult,
        round_idx: int,
    ) -> RefinedVideoPrompt:
        if chat.cfg.mock_llm:
            return RefinedVideoPrompt(
                video_prompt=(
                    previous.video_prompt
                    + f" Revision {round_idx}: emphasize concrete observable action and state change."
                ),
                negative_prompt=previous.negative_prompt,
                scene_count=previous.scene_count,
                primary_motion=previous.primary_motion,
            )
        lang_guard = (
            "Target task language is English (en): strictly English only, zero Chinese characters."
            if sample.language == "en"
            else "Keep video_prompt and primary_motion in concrete English for I2V generation."
        )
        prompt = (
            f"You are the Conditional Revision agent in SCMAPR (revision round {round_idx}).\n"
            "Fix every missing element and contradiction flagged by the Semantic Verification agent "
            "while preserving all valid details, single-shot continuity, explicit subject action/state change, "
            "and strict factual grounding.\n"
            "NEVER use abstract stance words (supporting, opposing, opinion, protesting). "
            f"{lang_guard}\n"
            "Output ONLY JSON matching: "
            '{"video_prompt": "...", "negative_prompt": "...", "scene_count": 1, "primary_motion": "..."}.\n'
            + _encode_json(
                dict(
                    event_summary=sample.background.summary,
                    known_facts=sample.background.known_facts,
                    proposition=sample.proposition,
                    stance=sample.stance,
                    opinion_text=text,
                    scenario_routing=routing.model_dump(),
                    policy_synthesis=policy.model_dump(),
                    previous_prompt=previous.model_dump(),
                    verification_feedback=verification.model_dump(),
                )
            )
        )
        return chat.ask(
            prompt,
            RefinedVideoPrompt,
            check=lambda r: check_video_prompt(r, language=sample.language),
        )

    def run_sample(self, sample: EvalSample) -> ScmaprPredictionOutput:
        start = time.monotonic()
        chat = Chat(self.cfg)
        try:
            with tempfile.TemporaryDirectory(dir=self.dest) as tmp:
                work = Path(tmp)
                # Stage 0: Opinion text + initial draft intent.
                text = generate_opinion_text(chat, sample)
                initial_draft = build_initial_draft_intent(sample, text)

                # Stage 1: Scenario Routing.
                routing = self._route_scenario(chat, sample, text, initial_draft)

                # Stage 2: Policy Synthesis.
                policy = self._synthesize_policy(chat, sample, text, routing)

                # Stage 3: Policy-Conditioned Refinement.
                initial_refined = self._refine_prompt(chat, sample, text, routing, policy)
                refined = initial_refined

                # Stage 4: Semantic Verification.
                verification = self._verify_semantics(chat, sample, text, routing, policy, refined)
                verifications = [dict(round=0, **verification.model_dump())]

                # Stage 5: Conditional Revision loop.
                revision_rounds = 0
                revision_history: list[dict] = []
                while not verification.passed and revision_rounds < self.max_revisions:
                    revision_rounds += 1
                    refined = self._revise_prompt(
                        chat,
                        sample,
                        text,
                        routing,
                        policy,
                        refined,
                        verification,
                        revision_rounds,
                    )
                    verification = self._verify_semantics(
                        chat, sample, text, routing, policy, refined
                    )
                    verifications.append(dict(round=revision_rounds, **verification.model_dump()))
                    revision_history.append(
                        dict(
                            round=revision_rounds,
                            refined=refined.model_dump(),
                            verification=verification.model_dump(),
                        )
                    )

                # Stage 6: synthesize the opening still, then animate only that frame.
                image_prompt = (
                    "Draw only the opening instant of this shot, before the action begins. "
                    "One coherent still image, no montage, panels or text. " + refined.video_prompt
                )
                base = T2IEngine(self.cfg).generate(image_prompt, work / "base.png", refined.negative_prompt)
                prompt = motion_prompt(refined.primary_motion)
                generated = self.i2v.generate(base, work / "i2v.mp4", prompt)
                dest_image = self.dest / "images" / f"{sample.sample_id}.png"
                dest_image.parent.mkdir(parents=True, exist_ok=True)
                base.replace(dest_image)
                image_path = dest_image.relative_to(self.exp.parent.parent).as_posix()
                dest_video = self.dest / "videos" / f"{sample.sample_id}.mp4"
                dest_video.parent.mkdir(parents=True, exist_ok=True)
                generated.replace(dest_video)
                video_path = dest_video.relative_to(self.exp.parent.parent).as_posix()

                record_pair(self.exp, METHOD, sample.sample_id, dest_image, dest_video, prompt)
                # Stage 7: Persist full 5-stage SCMAPR trace.
                gen_log = dict(
                    sample_id=sample.sample_id,
                    method=METHOD,
                    max_revisions=self.max_revisions,
                    video_duration=self.cfg.video_duration,
                    video_resolution=self.cfg.video_resolution,
                    video_aspect_ratio=self.cfg.video_aspect_ratio,
                    initial_draft=initial_draft,
                    scenario_routing=routing.model_dump(),
                    policy_synthesis=policy.model_dump(),
                    initial_refinement=initial_refined.model_dump(),
                    verifications=verifications,
                    revision_history=revision_history,
                    final_refinement=refined.model_dump(),
                    verification_passed=verification.passed,
                    revision_rounds=revision_rounds,
                    reference_ids=[],
                    final_route=ROUTE,
                    image_path=image_path,
                    image_prompt=image_prompt,
                    video_path=video_path,
                )
                save_text(
                    self.dest / "generation" / f"{sample.sample_id}.json",
                    json.dumps(gen_log, ensure_ascii=False, indent=2),
                )

                return ScmaprPredictionOutput(
                    **sample.model_dump(include=set(Identity.model_fields)),
                    language=sample.language,
                    method=METHOD,
                    output=Output(
                        text=text,
                        image_path=image_path,
                        image_source="generated",
                        video_path=video_path,
                        video_source="i2v_generated",
                    ),
                    routing_telemetry=RoutingTelemetry(
                        output_modality="video",
                        image_initial_route="PLAN_GENERATE",
                        image_final_route="PLAN_GENERATE",
                        video_initial_route=ROUTE,
                        video_final_route=ROUTE,
                        visual_decision="text_only_generate",
                        visual_relation=None,
                        selected_kb_image_id=None,
                        selected_kb_video_id=None,
                        reference_media_ids=[],
                        fallback_triggered=False,
                        fallback_reason=None,
                        reflection_rounds=0,
                        internal_critic_passed=False,
                        leakage_check_passed=True,
                    ),
                    trace=ScmaprTrace(
                        chosen_aspect=sample.aspect_hint,
                        retrieved_text_ids=[],
                        retrieved_media_ids=[],
                        image_prompt=image_prompt,
                        video_prompt=prompt,
                        video_motion_prompt=refined.primary_motion,
                        critic_history=[],
                        scenario_type=routing.scenario_type,
                        optimization_policies=list(policy.optimization_policies),
                        verification_passed=verification.passed,
                        revision_rounds=revision_rounds,
                    ),
                    runtime_meta=RuntimeMeta(
                        llm_model=self._model_name("llm", self.cfg.mock_llm),
                        vlm_critic_model=self._model_name("vlm_critic", self.cfg.mock_llm),
                        t2i_model=self._model_name("t2i", self.cfg.mock_media),
                        i2v_model=self._model_name("i2v", self.cfg.mock_media),
                        latency_sec=round(time.monotonic() - start, 4),
                        total_tokens=chat.tokens,
                    ),
                )
        finally:
            chat.close()


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def audit_scmapr_adapted(
    data: Path,
    exp: Path,
    *,
    allow_incomplete: bool = False,
) -> dict[str, ScmaprPredictionOutput]:
    data = Path(data)
    exp = Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    _require(bool(samples), "empty evaluation set")
    manifest_path = exp / f"manifest_{METHOD}.json"
    single_image = False
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf8"))
        single_image = bool(saved.get("video_pipeline"))
        hashes = saved["sha256"]
        _require(
            hashlib.sha256((data / "eval_dataset.jsonl").read_bytes()).hexdigest()
            == hashes["eval_dataset.jsonl"],
            "Evaluation dataset changed",
        )
    rows = unique(read_rows(exp / f"predictions_{METHOD}.jsonl", ScmaprPredictionOutput))
    if allow_incomplete:
        _require(rows.keys() <= samples.keys(), "Unknown sample IDs")
    else:
        _require(rows.keys() == samples.keys(), f"Sample ID mismatch: {rows.keys() ^ samples.keys()}")
    for sid, row in rows.items():
        sample = samples[sid]
        _require(
            row.method == METHOD
            and all(getattr(row, k) == getattr(sample, k) for k in Identity.model_fields),
            f"{METHOD}/{sid}: identity mismatch",
        )
        telemetry = row.routing_telemetry
        _require(telemetry.leakage_check_passed, f"{METHOD}/{sid}: isolation flag false")
        _require(
            not any(JUDGE_MODEL in str(v).lower() for v in row.runtime_meta.model_dump().values()),
            f"{METHOD}/{sid}: judge overlap",
        )
        _require(
            not row.trace.retrieved_text_ids
            and not row.trace.retrieved_media_ids
            and not telemetry.reference_media_ids,
            f"{METHOD}/{sid}: pure generation baseline invoked retrieval",
        )
        if single_image or telemetry.video_final_route == ROUTE:
            audit_pair(exp, row)
            _require(row.output.image_source == "generated" and row.trace.image_prompt,
                     f"{METHOD}/{sid}: missing generated base")
        else:
            _require(row.output.image_source == "none" and row.output.video_source == "t2v_generated"
                     and telemetry.video_initial_route == telemetry.video_final_route == "T2V_DIRECT",
                     f"{METHOD}/{sid}: invalid legacy route")
        _require(
            telemetry.output_modality == "video"
            and telemetry.image_initial_route == "PLAN_GENERATE"
            and telemetry.image_final_route == "PLAN_GENERATE"
            and telemetry.visual_decision == "text_only_generate"
            and telemetry.selected_kb_image_id is None
            and telemetry.selected_kb_video_id is None
            and bool(row.trace.video_prompt),
            f"{METHOD}/{sid}: invalid video generation route/source",
        )
        video = safe_path(exp.parent.parent, row.output.video_path) if row.output.video_path else None
        _require(
            video is not None and video.suffix.lower() == ".mp4" and video.is_file(),
            f"{METHOD}/{sid}: missing generated MP4",
        )
        duration = check_video(video)
        _require(
            4.5 <= duration <= 10.5,
            f"{METHOD}/{sid}: generated video duration out of range ({duration:.2f}s)",
        )
        gen_path = exp / METHOD / "generation" / f"{sid}.json"
        _require(gen_path.is_file(), f"{METHOD}/{sid}: missing generation log")
        json.loads(gen_path.read_text(encoding="utf8"))
    return rows
