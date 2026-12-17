"""B2 (EAIG-Adapted) standalone multi-candidate generation baseline with 3D reranking."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import Field

from agents.candidates import select
from agents.executor import Written, check_text, mock_text
from agents.parser import inputs
from backends.clip_local import load_clip
from backends.llm_vlm import Chat
from backends.t2i_engine import T2IEngine
from config import Config
from schemas.dataset_io import EvalSample, Identity, read_rows, safe_path, unique
from schemas.prediction_io import Output, RoutingTelemetry, RuntimeMeta, Trace
from scripts.eaig_pair import variants
from scripts.run_eaig import base_prompts

METHOD: Literal["eaig_adapted"] = "eaig_adapted"
DEFAULT_BUDGET = 3
JUDGE_MODEL = "gpt-6.1-sol"
INSTRUCTION = (
    "Construct a concrete visual scene matching the slot fields. "
    "Use only facts from the event background. No watermarks, no gibberish text."
)


class EaigTrace(Trace):
    budget: int = Field(default=DEFAULT_BUDGET, ge=1)
    winner_slot: int | None = None
    selection_mode: str | None = None
    candidate_prompts: dict[str, str] = Field(default_factory=dict)


class EaigPredictionOutput(Identity):
    method: Literal["eaig_adapted"] = METHOD
    output: Output
    routing_telemetry: RoutingTelemetry
    trace: EaigTrace
    runtime_meta: RuntimeMeta


def validate_budget(value: int) -> int:
    if value not in (3, 9):
        raise ValueError("eaig_budget must be 3 or 9")
    return value


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def manifest(exp: Path, data: Path, cfg: Config, *, budget: int) -> None:
    exp.mkdir(parents=True, exist_ok=True)
    files = [data / "eval_dataset.jsonl"]
    if (data / "batch.json").exists():
        files.append(data / "batch.json")
    record = dict(
        method=METHOD,
        budget=budget,
        config=cfg.model_dump(exclude={"workers", "sample_retries", "timeout"}),
        sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    path = exp / f"manifest_{METHOD}.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != record:
        raise ValueError("输入、预算或配置已变化，请使用新的 --exp_name")
    save_text(path, json.dumps(record, ensure_ascii=False, indent=2))


def resume(path: Path) -> dict[str, EaigPredictionOutput]:
    if not path.exists():
        return {}
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                try:
                    EaigPredictionOutput.model_validate_json(line)
                except ValueError:
                    path.with_suffix(".partial").write_bytes(line)
                    f.truncate(f.tell() - len(line))
                else:
                    f.write(b"\n")
                break
    return unique(read_rows(path, EaigPredictionOutput))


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


def _slot_prompt(sample: EvalSample, base: str) -> str:
    lang_note = (
        " Use English only; do not include any Chinese characters or text labels."
        if sample.language == "en"
        else ""
    )
    return base + "\n" + INSTRUCTION + lang_note + "\n" + sample.background.model_dump_json()


class EaigBaselineRunner:
    """Standalone B2 (EAIG-Adapted): pure generation with K-candidate 3D reranking."""

    def __init__(self, cfg: Config, data: Path, exp: Path, *, budget: int = DEFAULT_BUDGET):
        validate_budget(budget)
        self.cfg = cfg
        self.data = Path(data)
        self.exp = Path(exp)
        self.budget = budget
        self.dest = self.exp / METHOD
        self.dest.mkdir(parents=True, exist_ok=True)
        if not (cfg.mock_llm or cfg.mock_media):
            load_clip(cfg.clip_dir)
        self.t2i = T2IEngine(cfg)

    def _model_name(self, role: str, mock: bool) -> str:
        return "mock-" + role if mock else getattr(self.cfg, role + "_model")

    def run_sample(self, sample: EvalSample) -> EaigPredictionOutput:
        start = time.monotonic()
        chat = Chat(self.cfg)
        try:
            with tempfile.TemporaryDirectory(dir=self.dest) as tmp:
                work = Path(tmp)
                text = generate_opinion_text(chat, sample)
                plan = {"slots": variants(sample, text, self.budget)}
                shared = base_prompts(chat, plan, text)

                prompts: dict[int, str] = {}
                images: dict[int, Path] = {}
                for raw_slot, prompt in shared.items():
                    slot = int(raw_slot)
                    full_prompt = _slot_prompt(sample, prompt)
                    prompts[slot] = full_prompt
                    candidate_path = work / f"slot_{slot}.png"
                    self.t2i.generate(full_prompt, candidate_path, seed=self.cfg.seed + slot)
                    images[slot] = candidate_path

                winner, report = select(chat, sample, text, images)
                dest_img = self.dest / "images" / f"{sample.sample_id}.png"
                dest_img.parent.mkdir(parents=True, exist_ok=True)
                images[winner].replace(dest_img)
                image_path = dest_img.relative_to(self.exp.parent.parent).as_posix()

                gen_log = dict(
                    sample_id=sample.sample_id,
                    method=METHOD,
                    budget=self.budget,
                    winner=winner,
                    reference_ids=[],
                    prompts={str(k): v for k, v in prompts.items()},
                    rounds=[
                        dict(
                            draft=0,
                            reference_ids=[],
                            prompts=[prompts[k] for k in sorted(prompts)],
                            winner=winner,
                            **report,
                        )
                    ],
                    final_route="PLAN_GENERATE",
                    final_draft=f"0-{winner}.png",
                    **report,
                )
                save_text(
                    self.dest / "generation" / f"{sample.sample_id}.json",
                    json.dumps(gen_log, ensure_ascii=False, indent=2),
                )

                return EaigPredictionOutput(
                    **sample.model_dump(include=set(Identity.model_fields)),
                    language=sample.language,
                    method=METHOD,
                    output=Output(
                        text=text,
                        image_path=image_path,
                        image_source="generated",
                        video_path=None,
                        video_source="none",
                    ),
                    routing_telemetry=RoutingTelemetry(
                        image_initial_route="PLAN_GENERATE",
                        image_final_route="PLAN_GENERATE",
                        video_final_route="NONE",
                        visual_relation=None,
                        selected_kb_image_id=None,
                        selected_kb_video_id=None,
                        fallback_triggered=False,
                        fallback_reason=None,
                        reflection_rounds=0,
                        internal_critic_passed=False,
                        leakage_check_passed=True,
                    ),
                    trace=EaigTrace(
                        chosen_aspect=sample.aspect_hint,
                        retrieved_text_ids=[],
                        retrieved_media_ids=[],
                        image_prompt=prompts[winner],
                        video_motion_prompt=None,
                        critic_history=[],
                        budget=self.budget,
                        winner_slot=winner,
                        selection_mode=report.get("selection"),
                        candidate_prompts={str(k): v for k, v in prompts.items()},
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


def audit_eaig_adapted(
    data: Path,
    exp: Path,
    *,
    allow_incomplete: bool = False,
) -> dict[str, EaigPredictionOutput]:
    data = Path(data)
    exp = Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    _require(bool(samples), "empty evaluation set")
    manifest_path = exp / f"manifest_{METHOD}.json"
    if manifest_path.exists():
        hashes = json.loads(manifest_path.read_text(encoding="utf8"))["sha256"]
        _require(
            hashlib.sha256((data / "eval_dataset.jsonl").read_bytes()).hexdigest()
            == hashes["eval_dataset.jsonl"],
            "Evaluation dataset changed",
        )
    rows = unique(read_rows(exp / f"predictions_{METHOD}.jsonl", EaigPredictionOutput))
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
        _require(row.routing_telemetry.leakage_check_passed, f"{METHOD}/{sid}: isolation flag false")
        _require(
            not any(JUDGE_MODEL in str(v).lower() for v in row.runtime_meta.model_dump().values()),
            f"{METHOD}/{sid}: judge overlap",
        )
        _require(
            not row.trace.retrieved_text_ids and not row.trace.retrieved_media_ids,
            f"{METHOD}/{sid}: pure generation baseline invoked retrieval",
        )
        _require(
            row.output.image_source == "generated"
            and row.routing_telemetry.image_initial_route == "PLAN_GENERATE"
            and row.routing_telemetry.image_final_route == "PLAN_GENERATE"
            and row.routing_telemetry.selected_kb_image_id is None,
            f"{METHOD}/{sid}: invalid generation route/source",
        )
        image = safe_path(exp.parent.parent, row.output.image_path) if row.output.image_path else None
        _require(
            image is not None and image.suffix.lower() == ".png" and image.is_file(),
            f"{METHOD}/{sid}: missing generated PNG",
        )
        with Image.open(image) as png:
            _require(png.format == "PNG", f"{METHOD}/{sid}: invalid generated PNG")
            png.verify()
        gen_path = exp / METHOD / "generation" / f"{sid}.json"
        _require(gen_path.is_file(), f"{METHOD}/{sid}: missing generation log")
    return rows
