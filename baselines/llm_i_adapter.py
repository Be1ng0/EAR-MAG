"""B8 adapter for native LLM-I tool calling and prediction conversion."""

from __future__ import annotations

import filecmp
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from math import sqrt
from pathlib import Path
from typing import Literal

from PIL import Image
from rank_bm25 import BM25Plus

from backends.llm_vlm import Chat
from backends.t2i_engine import T2IEngine
from config import Config
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, Identity, KBMediaItem, Strict, read_rows, safe_path, unique
from schemas.prediction_io import ImageRoute, Output, RoutingTelemetry, RuntimeMeta, Trace

METHOD = "llm_i_adapted"
DEFAULT_SYSTEM_PROMPT = "You are an assistant that creates interleaved text and images."
IMAGE_MODEL = "gpt-image-2.5-sunburst"
ALLOWED_IMAGE_MODELS = (IMAGE_MODEL, "qwen-image-3.0-pro")
JUDGE_MODEL = "gpt-6.1-sol"
DATASET = Path("eval_dataset.jsonl")
KB = Path("internal_media_kb")
MEDIA = KB / "kb_media.jsonl"
BATCH = Path("batch.json")
PREDICTIONS = f"predictions_{METHOD}.jsonl"
MANIFEST = f"manifest_{METHOD}.json"


class ToolCall(Strict):
    name: str
    call_id: str | None = None
    arguments: dict[str, str | int]
    retrieved_media_ids: list[str]
    error: str | None = None


class LlmITrace(Trace):
    tool_calls: list[ToolCall]


class LlmIRoutingTelemetry(RoutingTelemetry):
    # A model can finish with text alone, without making an image decision.
    image_initial_route: ImageRoute | None
    image_final_route: ImageRoute | None


class LlmIPredictionOutput(Identity):
    method: Literal["llm_i_adapted"] = METHOD
    output: Output
    routing_telemetry: LlmIRoutingTelemetry
    trace: LlmITrace
    runtime_meta: RuntimeMeta


def check_batch(data: Path, cfg: Config, mode: str) -> None:
    batch = Path(data) / BATCH
    if batch.exists() and mode == METHOD and not (cfg.mock_llm and cfg.mock_media):
        if json.loads(batch.read_bytes()).get("kb_ready") is not True:
            raise ValueError("kb_ready: false，论文评测缺少独立检索库，请用 --kb 重新导入")


def load_system_prompt(path: Path | None) -> str:
    return Path(path).read_bytes().decode("utf-8") if path is not None else DEFAULT_SYSTEM_PROMPT


def user_request(sample: EvalSample) -> str:
    background = "\n".join([sample.background.summary, *sample.background.known_facts])
    if sample.language == "zh":
        stance = "支持" if sample.stance == "support" else "反对"
        return f"{background}\n请用中文写一则{stance}「{sample.proposition}」的评论，并配一张图片。"
    return (
        f'{background}\nPlease write a comment in English taking the "{sample.stance}" position on '
        f'"{sample.proposition}" and include an image.'
    )


def _words(text: str) -> list[str]:
    return re.findall(r"[一-鿿]|[a-z0-9]+", text.lower())


def _cosine(a: Counter, b: Counter) -> float:
    norm = sqrt(sum(n * n for n in a.values()) * sum(n * n for n in b.values()))
    return sum(n * b[word] for word, n in a.items()) / norm if norm else 0.0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _readable_png(path: Path) -> None:
    with Image.open(path) as image:
        _require(image.format == "PNG", "Generated image must be PNG")
        image.verify()
    with Image.open(path) as image:
        image.load()


class ToolInputError(ValueError):
    """Invalid tool arguments can be reported to the calling model."""


class EventMediaToolbox:
    """Keep retrieval results and the selected visual private to one sample."""

    def __init__(self, sample: EvalSample, kb: Path, media, engine: T2IEngine, work: Path):
        self.kb = kb
        self.engine = engine
        self.work = work
        self.guard = IsolationFilter(sample.isolation_meta)
        self.eligible = {}
        for row in media:
            if row.event_id != sample.event_id or row.media_type != "image":
                continue
            if self.guard.allows(row) and Path(row.media_path).suffix:
                if safe_path(kb, row.media_path).is_file():
                    self.eligible[row.media_id] = row
        self.leakage_check_passed = self.guard.audit(self.eligible.values())
        self.latest = {}
        self.retrieved = {}
        self.tool_trace: list[ToolCall] = []
        self.selected: KBMediaItem | None = None
        self.image: Path | None = None
        self.image_prompt: str | None = None
        self.routes: list[ImageRoute] = []
        blocked = (self.guard.urls | self.guard.records | self.guard.media) - {""}
        pattern = [
            r"(?:https?://|www\.)\S+",
            *(re.escape(value) for value in sorted(blocked, key=lambda value: (-len(value), value))),
        ]
        self._redactions = re.compile("|".join(pattern), re.IGNORECASE)

    @staticmethod
    def tool_schemas() -> list[dict]:
        string = {"type": "string", "minLength": 1}
        tools = [
            (
                "search_event_images",
                "Find pictures in the local collection for this event.",
                {"query": string, "top_k": {"type": "integer", "minimum": 1, "default": 3}},
                ["query"],
            ),
            (
                "select_retrieved_image",
                "Use one picture from the latest search results.",
                {"media_id": string},
                ["media_id"],
            ),
            (
                "generate_image",
                "Create an image from a text description and use it in the response.",
                {"prompt": string},
                ["prompt"],
            ),
        ]
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
            }
            for name, description, properties, required in tools
        ]

    @staticmethod
    def _arguments(name: str, arguments) -> dict:
        required = {
            "search_event_images": "query",
            "select_retrieved_image": "media_id",
            "generate_image": "prompt",
        }.get(name)
        if required is None:
            raise ToolInputError("Unknown tool.")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError as exc:
                raise ToolInputError("Arguments must be valid JSON.") from exc
        allowed = {"query", "top_k"} if name == "search_event_images" else {required}
        if not isinstance(arguments, dict) or arguments.keys() - allowed:
            raise ToolInputError("Arguments must be an object containing only the declared fields.")
        value = arguments.get(required)
        if not isinstance(value, str) or not value.strip():
            raise ToolInputError(f"{required} must be a non-empty string.")
        if name == "search_event_images":
            top_k = arguments.get("top_k", 3)
            if type(top_k) is not int or top_k < 1:
                raise ToolInputError("top_k must be a positive integer.")
            return {"query": value, "top_k": top_k}
        return {required: value}

    def search_event_images(self, query: str, top_k: int = 3) -> list[dict]:
        candidates = list(self.eligible.values())
        self.latest = {}
        if candidates:
            docs = [
                _words(" ".join((r.visual_caption, r.ocr_text, *r.tags))) or ["_"] for r in candidates
            ]
            words = _words(query)
            counts = Counter(words)
            bm25 = BM25Plus(docs).get_scores(words)
            scale = max(float(max(bm25)), 1e-9)
            scores = [
                0.65 * float(score) / scale + 0.35 * _cosine(counts, Counter(doc))
                for score, doc in zip(bm25, docs, strict=True)
            ]
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].media_id))
            self.latest = {candidates[i].media_id: candidates[i] for i in order[:top_k]}

        self.leakage_check_passed = self.guard.audit(self.latest.values())
        self.retrieved.update(self.latest)
        return [
            {
                "media_id": row.media_id,
                "caption": self._redactions.sub("[redacted]", row.visual_caption)[:280],
            }
            for row in self.latest.values()
        ]

    def select_retrieved_image(self, media_id: str) -> dict:
        if media_id not in self.latest:
            raise ToolInputError("media_id must be one of the latest search results.")
        row = self.latest[media_id]
        self.leakage_check_passed = self.guard.audit([row])
        self.image = safe_path(self.kb, row.media_path)
        self.selected = row
        self.image_prompt = None
        self.routes.append("RETRIEVE_DISPLAY")
        return {"selected_media_id": media_id}

    def generate_image(self, prompt: str) -> dict:
        path = self.work / f"generated_{len(self.tool_trace)}.png"
        self.engine.generate(prompt, path)
        _readable_png(path)
        self.image = path
        self.selected = None
        self.image_prompt = prompt
        self.routes.append("PLAN_GENERATE")
        return {"generated": True}

    def execute(self, name: str, arguments, *, call_id: str | None = None) -> dict:
        validated = {}
        result_ids = []
        error = None
        try:
            validated = self._arguments(name, arguments)
            if name == "search_event_images":
                result = {"candidates": self.search_event_images(**validated)}
                result_ids = list(self.latest)
            elif name == "select_retrieved_image":
                result = self.select_retrieved_image(**validated)
            else:
                result = self.generate_image(**validated)
        except ToolInputError as exc:
            error = str(exc)
            result = {"error": error}
        self.tool_trace.append(
            ToolCall(
                name=name,
                call_id=call_id,
                arguments=validated,
                retrieved_media_ids=result_ids,
                error=error,
            )
        )
        return result


def _clean_final_text(text: str) -> str:
    """Strip inline Markdown image tags (which can leak internal media_ids) in output conversion."""
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned or text.strip()


class LlmIAdapter:
    def __init__(
        self,
        cfg: Config,
        data: Path,
        exp: Path,
        *,
        system_prompt_file: Path | None = None,
        max_tool_rounds: int = 4,
        client=None,
    ):
        self.cfg = cfg
        self.data = Path(data)
        self.exp = Path(exp)
        check_batch(self.data, cfg, METHOD)
        _require(
            type(max_tool_rounds) is int and max_tool_rounds >= 1, "max_tool_rounds must be positive"
        )
        _require(
            cfg.mock_media or cfg.t2i_model in ALLOWED_IMAGE_MODELS,
            f"B8 image generation requires one of {ALLOWED_IMAGE_MODELS}",
        )
        _require(JUDGE_MODEL not in cfg.llm_model.lower(), "B8 generator model overlaps with the judge")
        if not cfg.mock_llm and client is None and cfg.provider != "openlux":
            _require(
                bool(os.getenv(cfg.llm_base_env) and os.getenv(cfg.llm_key_env)),
                "B8 requires OpenLux or an OpenAI-compatible gateway configured through the LLM environment",
            )
        self.system_prompt = load_system_prompt(system_prompt_file)
        self.max_tool_rounds = max_tool_rounds
        self.client = client
        self.media = unique(read_rows(self.data / MEDIA, KBMediaItem), "media_id")

    def _native_completion(self, client, messages: list[dict], toolbox: EventMediaToolbox):
        total_tokens = 0
        tools = toolbox.tool_schemas()
        for round_no in range(self.max_tool_rounds + 1):
            response = client.chat.completions.create(
                model=self.cfg.llm_model, messages=messages, tools=tools, tool_choice="auto"
            )
            if response.usage:
                total_tokens += response.usage.total_tokens or 0
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) in {"length", "content_filter"}:
                raise ValueError("Model completion was interrupted")
            message = choice.message
            calls = message.tool_calls or []
            if not calls:
                _require(
                    bool(message.content and message.content.strip()), "Model returned no final text"
                )
                return message.content, total_tokens
            if round_no == self.max_tool_rounds:
                raise ValueError(f"Exceeded max_tool_rounds={self.max_tool_rounds}")
            assistant = {"role": "assistant", "content": message.content, "tool_calls": []}
            if reasoning := getattr(message, "reasoning_content", None):
                assistant["reasoning_content"] = reasoning
            for call in calls:
                _require(call.type == "function", "Unexpected tool call type")
                assistant["tool_calls"].append(
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                )
            messages.append(assistant)
            for call in calls:
                result = toolbox.execute(call.function.name, call.function.arguments, call_id=call.id)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

    def _mock_completion(self, sample: EvalSample, toolbox: EventMediaToolbox) -> str:
        if self.max_tool_rounds < 2:
            raise ValueError(f"Exceeded max_tool_rounds={self.max_tool_rounds}")
        candidates = toolbox.execute(
            "search_event_images", {"query": sample.background.summary}, call_id="mock-1"
        )["candidates"]
        if candidates:
            toolbox.execute(
                "select_retrieved_image", {"media_id": candidates[0]["media_id"]}, call_id="mock-2"
            )
        else:
            toolbox.execute("generate_image", {"prompt": sample.background.summary}, call_id="mock-2")
        if sample.language == "zh":
            stance = "支持" if sample.stance == "support" else "反对"
            background = sample.background.summary.rstrip("。！？.!?")
            return f"{background}。在这个背景下，我{stance}「{sample.proposition}」。"
        stance = "agree" if sample.stance == "support" else "disagree"
        background = sample.background.summary.rstrip(".!?")
        proposition = sample.proposition.rstrip(".!?")
        return f'{background}. In that context, I {stance} with the claim "{proposition}."'

    def _complete(self, sample: EvalSample, toolbox: EventMediaToolbox):
        if self.cfg.mock_llm:
            return self._mock_completion(sample, toolbox), 0
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_request(sample)},
        ]
        if self.client is not None:
            return self._native_completion(self.client, messages, toolbox)
        chat = Chat(self.cfg)
        try:
            return self._native_completion(chat.client("llm"), messages, toolbox)
        finally:
            chat.close()

    def run_sample(self, sample: EvalSample) -> LlmIPredictionOutput:
        started = time.monotonic()
        images = self.exp / METHOD / "images"
        images.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=images) as tmp:
            work = Path(tmp)
            toolbox = EventMediaToolbox(
                sample, self.data / KB, self.media.values(), T2IEngine(self.cfg), work
            )
            text, tokens = self._complete(sample, toolbox)
            text = _clean_final_text(text)
            selected = toolbox.selected
            image_path = None
            source = "none"
            if toolbox.image is not None:
                ext = Path(selected.media_path).suffix if selected else ".png"
                dest = images / (sample.sample_id + ext)
                staged = work / "final_image"
                shutil.copyfile(toolbox.image, staged)
                with staged.open("rb") as image_file:
                    os.fsync(image_file.fileno())
                staged.replace(dest)
                image_path = dest.relative_to(self.exp.parent.parent).as_posix()
                source = "retrieved" if selected else "generated"
        return LlmIPredictionOutput(
            **{key: getattr(sample, key) for key in Identity.model_fields},
            output=Output(
                text=text,
                image_path=image_path,
                image_source=source,
                video_path=None,
                video_source="none",
            ),
            routing_telemetry=LlmIRoutingTelemetry(
                image_initial_route=toolbox.routes[0] if toolbox.routes else None,
                image_final_route=toolbox.routes[-1] if toolbox.routes else None,
                video_final_route="NONE",
                visual_relation=None,
                selected_kb_image_id=selected.media_id if selected else None,
                selected_kb_video_id=None,
                fallback_triggered=False,
                fallback_reason=None,
                reflection_rounds=0,
                internal_critic_passed=False,
                leakage_check_passed=toolbox.leakage_check_passed,
            ),
            trace=LlmITrace(
                chosen_aspect=None,
                retrieved_text_ids=[],
                retrieved_media_ids=list(toolbox.retrieved),
                image_prompt=toolbox.image_prompt,
                video_motion_prompt=None,
                critic_history=[],
                tool_calls=toolbox.tool_trace,
            ),
            runtime_meta=RuntimeMeta(
                llm_model="mock-llm" if self.cfg.mock_llm else self.cfg.llm_model,
                vlm_critic_model="unused",
                t2i_model="mock-t2i" if self.cfg.mock_media else self.cfg.t2i_model,
                i2v_model="unused",
                latency_sec=round(time.monotonic() - started, 4),
                total_tokens=tokens,
            ),
        )


def data_hashes(data: Path, media, events: set[str]) -> dict[str, str]:
    files = [DATASET, MEDIA]
    if (data / BATCH).exists():
        files.append(BATCH)
    hashes = {p.name: hashlib.sha256((data / p).read_bytes()).hexdigest() for p in files}
    # Detect changes to the image bytes too, even when the KB index did not change.
    images = hashlib.sha256()
    for relative in sorted(
        {r.media_path for r in media if r.media_type == "image" and r.event_id in events}
    ):
        path = safe_path(data / KB, relative)
        digest = None
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        images.update(json.dumps([relative, digest], ensure_ascii=False).encode("utf-8"))
    hashes["kb_image_assets"] = images.hexdigest()
    return hashes


def _audit_row(data: Path, exp: Path, sample: EvalSample, row: LlmIPredictionOutput, media: dict):
    sid = sample.sample_id
    _require(
        all(getattr(row, key) == getattr(sample, key) for key in Identity.model_fields),
        f"{sid}: identity mismatch",
    )
    trace = row.trace
    routing = row.routing_telemetry
    guard = IsolationFilter(sample.isolation_meta)
    _require(routing.leakage_check_passed, f"{sid}: isolation audit did not pass")
    _require(
        all(
            JUDGE_MODEL not in value.lower()
            for value in row.runtime_meta.model_dump().values()
            if isinstance(value, str)
        ),
        f"{sid}: judge overlap",
    )
    latest = []
    retrieved = {}
    selected = None
    prompt = None
    routes = []
    for call in trace.tool_calls:
        if call.error is not None:
            _require(not call.retrieved_media_ids, f"{sid}: failed tool call produced results")
        elif call.name == "search_event_images":
            latest = call.retrieved_media_ids
            for mid in latest:
                item = media.get(mid)
                _require(
                    item is not None and item.event_id == sample.event_id and item.media_type == "image",
                    f"{sid}: candidate is unknown, outside event, or not an image",
                )
                retrieved[mid] = item
        elif call.name == "select_retrieved_image":
            selected = call.arguments.get("media_id")
            _require(selected in latest, f"{sid}: selected image is outside the latest search results")
            prompt = None
            routes.append("RETRIEVE_DISPLAY")
        elif call.name == "generate_image":
            prompt = call.arguments.get("prompt")
            _require(isinstance(prompt, str) and bool(prompt.strip()), f"{sid}: missing image prompt")
            selected = None
            routes.append("PLAN_GENERATE")
        else:
            raise ValueError(f"{sid}: unknown successful tool call")
    guard.audit(retrieved.values())
    _require(list(retrieved) == trace.retrieved_media_ids, f"{sid}: retrieval trace mismatch")
    _require(selected == routing.selected_kb_image_id, f"{sid}: selected image mismatch")
    _require(prompt == trace.image_prompt, f"{sid}: image prompt mismatch")
    _require(
        (routing.image_initial_route, routing.image_final_route)
        == ((routes[0], routes[-1]) if routes else (None, None)),
        f"{sid}: image route mismatch",
    )
    _require(
        not (
            routing.reflection_rounds
            or routing.internal_critic_passed
            or trace.critic_history
            or trace.retrieved_text_ids
            or row.output.video_path
        ),
        f"{sid}: disallowed baseline modules in trace",
    )
    if selected is not None:
        original = safe_path(data / KB, retrieved[selected].media_path)
        ext = Path(retrieved[selected].media_path).suffix
        expected_source = "retrieved"
    else:
        original = None
        ext = ".png"
        expected_source = "generated" if prompt else "none"
    _require(row.output.image_source == expected_source, f"{sid}: image source mismatch")
    if expected_source != "none":
        dest = exp / METHOD / "images" / (sid + ext)
        relative = dest.relative_to(exp.parent.parent).as_posix()
        _require(row.output.image_path == relative, f"{sid}: invalid image path")
        dest = safe_path(exp.parent.parent, relative)
        if original:
            _require(
                dest.is_file() and original.is_file() and filecmp.cmp(dest, original, shallow=False),
                f"{sid}: retrieved image bytes changed or file missing",
            )
        else:
            _readable_png(dest)


def audit_llm_i(data, exp, *, allow_incomplete=False) -> dict[str, LlmIPredictionOutput]:
    data, exp = Path(data), Path(exp)
    samples = unique(read_rows(data / DATASET, EvalSample))
    media = unique(read_rows(data / MEDIA, KBMediaItem), "media_id")
    _require(bool(samples), "Empty evaluation dataset")
    manifest = json.loads((exp / MANIFEST).read_bytes())
    hashes = data_hashes(data, media.values(), {sample.event_id for sample in samples.values()})
    _require(manifest["sha256"] == hashes, "B8 dataset drift")
    Config.model_validate(manifest["config"])
    _require(
        manifest["method"] == METHOD
        and bool(re.fullmatch(r"[0-9a-f]{64}", manifest["system_prompt_sha256"])),
        "Invalid B8 manifest",
    )
    rows = unique(read_rows(exp / PREDICTIONS, LlmIPredictionOutput))
    _require(rows.keys() <= samples.keys(), "Unknown sample IDs")
    _require(allow_incomplete or rows.keys() == samples.keys(), "Missing sample IDs")
    for sid, row in rows.items():
        _audit_row(data, exp, samples[sid], row, media)
    return rows
