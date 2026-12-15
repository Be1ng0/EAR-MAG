"""A local, inspectable run. Persist typed stage outputs, never clients or Python pickles."""

import json
import re
import shutil
import subprocess
import time
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from threading import Lock
from uuid import uuid4

from pydantic import TypeAdapter

from agents.executor import Script, ZeroShot
from agents.parser import Parsed
from agents.strategist_router import Plan
from backends.llm_vlm import Chat
from config import ROOT, Config
from pipeline.observer import observer
from pipeline.orchestrator import Pipeline
from retriever.internal_kb import Bundle
from schemas.dataset_io import EvalSample, read_rows, safe_path, unique
from schemas.prediction_io import MODES, BlindEval
from scripts.demo import fixture
from scripts.validate_outputs import audit

OUTPUT = ROOT / "outputs"
LABELS = dict(
    parse="命题解析",
    retrieve="内部检索",
    route="策略选图",
    write="文案生成",
    translate="视觉提示词",
    image="图片生成",
    review="图文盲审",
    zero="直接生成",
    video="生成视频",
)
TEMPLATES = dict(
    parse="01_parser",
    route="03_strategist_router",
    write="04_writer",
    translate="04_visual_translator",
    review="05_blind_critic",
    zero="00_zero_shot",
)
TYPES = dict(
    parse=Parsed,
    retrieve=Bundle,
    route=Plan,
    write=str,
    translate=Script,
    review=BlindEval,
    zero=ZeroShot,
)
MODES_ZH = dict(zip(MODES, ("直接生成", "纯检索", "检索增强生成", "自适应"), strict=True))


def prompts():
    return {
        name: (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf8")
        for name in TEMPLATES.values()
    }


def validate_prompt(original, edited):
    def fields(text):
        return set(re.findall(r"\{(\w+)\}", text))

    if not edited.strip() or fields(original) != fields(edited):
        raise ValueError("请保留模板中的变量，检查被删除或新加的花括号占位符。")


def datasets():
    demo = OUTPUT / "studio_fixture"
    if not (demo / "internal_media_kb/kb_media.jsonl").is_file():
        fixture(demo)
    extra = {
        d.name: d
        for d in sorted((ROOT / "data").glob("*"))
        if d.is_dir()
        and not d.is_symlink()
        and (d / "eval_dataset.jsonl").is_file()
        and (d / "internal_media_kb/kb_media.jsonl").is_file()
    }
    return {"synthetic": demo, **{k: v for k, v in extra.items() if k != "synthetic"}}


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def fingerprint(data):
    files = [
        data / "eval_dataset.jsonl",
        data / "internal_media_kb/kb_text.jsonl",
        data / "internal_media_kb/kb_media.jsonl",
        data / "icl_examples.json",
    ]
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}


def dump(path, value):
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def config(live=False, **options):
    path = ROOT / "configs" / ("openlux.yaml" if live else "base.yaml")
    return Config.load(
        path,
        mock_llm=not live,
        mock_media=not live,
        enable_web_search=False,
        workers=1,
        generation_candidates=1,
        sample_retries=0,
        **{"enable_video": False, **options},
    )


def create(data, sample, cfg, modes, templates, *, output=None, label="", parent=None):
    if not modes or not set(modes) <= set(MODES):
        raise ValueError("Unknown mode")
    for k, text in prompts().items():
        validate_prompt(text, templates[k])
    now = datetime.now()
    exp = (output or OUTPUT) / (now.strftime("studio_%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    exp.mkdir(mode=0o700, parents=True, exist_ok=False)
    meta = dict(
        label=label,
        created=now.isoformat(timespec="seconds"),
        code=revision(),
        dataset=data.name,
        fingerprint=fingerprint(data),
        sample=sample.model_dump(),
        config=cfg.model_dump(),
        templates=templates,
        parent=parent,
        modes=list(modes),
    )
    dump(exp / "experiment.json", meta)
    return exp


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def checkpoint(exp, mode):
    path = exp / mode / "steps.json"
    if path.is_file():
        return load(path)
    return dict(events=[], status="ready", next="zero" if mode == "zero_shot" else "parse")


def check_data(meta, data):
    if fingerprint(data) != meta["fingerprint"]:
        raise ValueError("数据已变化，请创建新实验。")
    s = EvalSample.model_validate(meta["sample"])
    if unique(read_rows(data / "eval_dataset.jsonl", EvalSample))[s.sample_id] != s:
        raise ValueError("样本与数据集不匹配")
    return s


def fork(exp, data, mode, index, templates):
    """Branch at or before the first changed prompt. Preserve the original run."""
    meta = load(exp / "experiment.json")
    if mode not in MODES or mode not in meta["modes"]:
        raise ValueError("Unknown mode")
    s = check_data(meta, data)
    events = checkpoint(exp, mode)["events"]
    if not 0 <= index <= len(events):
        raise ValueError("Invalid step")
    for i, event in enumerate(events[:index]):
        name = event.get("template")
        if name and templates[name] != meta["templates"][name]:
            index = i
            break
    dest = create(
        data,
        s,
        Config.model_validate(meta["config"]),
        [mode],
        templates,
        output=exp.parent,
        label="重调 · " + LABELS[events[index]["name"]] if index < len(events) else "继续实验",
        parent=exp.name,
    )
    work = dest / mode / "work"
    work.mkdir(parents=True)
    kept = deepcopy(events[:index])
    for ev in kept:
        ev["cached"] = True
        if ev["name"] in ("image", "video"):
            src = safe_path(exp / mode / "work", ev["output"])
            shutil.copyfile(src, safe_path(work, ev["output"]))
    dump(
        work.parent / "steps.json",
        dict(
            status="paused",
            events=kept,
            next=events[index]["name"] if index < len(events) else checkpoint(exp, mode).get("next"),
        ),
    )
    return dest


class Pause(Exception):
    pass


class Recorder:
    def __init__(self, directory, templates, single, notify):
        self.work = directory / "work"
        self.work.mkdir(exist_ok=True, parents=True)
        self.path = directory / "steps.json"
        self.state = checkpoint(directory.parent, directory.name)
        self.templates = templates
        self.events = self.state["events"]
        self.cursor = 0
        self.limit = len(self.events) + 1 if single else None
        self.notify = notify
        self.current = None

    def record(self, key, value):
        if key in ("calls", "rankings"):
            self.current.setdefault(key, []).append(value)
        else:
            self.current[key] = value

    def step(self, name, call):
        if self.cursor < len(self.events):
            self.current = self.events[self.cursor]
            self.cursor += 1
            if self.current["name"] != name:
                raise ValueError("执行顺序已变化，请创建新实验")
            value = self.current["output"]
            if name in ("image", "video"):
                return safe_path(self.work, value)
            return TypeAdapter(TYPES[name]).validate_python(value)
        self.state["next"] = name
        if self.limit is not None and self.cursor >= self.limit:
            raise Pause()
        self.notify(name)
        self.current = {"name": name}
        start = time.monotonic()
        value = call()
        self.current["seconds"] = round(time.monotonic() - start, 4)
        if name in ("image", "video"):
            self.current["output"] = value.relative_to(self.work).as_posix()
        else:
            self.current["output"] = TypeAdapter(TYPES[name]).dump_python(value, mode="json")
        self.events.append(self.current)
        self.cursor += 1
        dump(self.path, self.state)
        return value


# Two tabs on the same local server must not submit the same paid stage twice.
_running = set()
_guard = Lock()


def advance(exp, data, mode, *, single=False, allow_live=False, notify=lambda name: None):
    task = (exp.resolve(), mode)
    with _guard:
        if task in _running:
            raise RuntimeError("实验正在另一个窗口运行")
        _running.add(task)
    try:
        return _advance(exp, data, mode, single, allow_live, notify)
    finally:
        with _guard:
            _running.discard(task)


def _advance(exp, data, mode, single, allow_live, notify):
    meta = load(exp / "experiment.json")
    if mode not in MODES or mode not in meta["modes"]:
        raise ValueError("Unknown mode")
    cfg = Config.model_validate(meta["config"])
    if cfg.enable_web_search or cfg.embedding_model or cfg.generation_candidates != 1:
        raise ValueError("仅支持本地检索与单候选")
    if not (cfg.mock_llm and cfg.mock_media):
        if (
            not allow_live
            or cfg.provider != "openlux"
            or cfg.t2i_backend != "images_api"
            or cfg.i2v_backend != "api"
        ):
            raise PermissionError("需要明确启用 OpenLux")
    sample = check_data(meta, data)
    recorder = Recorder(exp / mode, meta["templates"], single, notify)
    state = recorder.state
    if state["status"] == "done":
        return state
    pipeline = Pipeline(cfg, data, exp, mode)
    chat = Chat(cfg)
    token = observer.set(recorder)
    state.update(status="running", error=None)
    dump(recorder.path, state)
    try:
        result = pipeline._run(sample, chat, recorder.work)
        active = [e for e in recorder.events if not e.get("cached")]
        result.runtime_meta.total_tokens = sum(
            c["tokens"] or 0 for e in active for c in e.get("calls", [])
        )
        result.runtime_meta.latency_sec = round(sum(e["seconds"] for e in active), 4)
        kb = getattr(pipeline, "retriever", None)
        audit(
            result,
            sample,
            mode,
            exp,
            pipeline.kb,
            kb.texts if kb else {},
            kb.media if kb else {},
            cfg.enable_video,
        )
        (exp / f"predictions_{mode}.jsonl").write_text(result.model_dump_json() + "\n", encoding="utf8")
        state.update(status="done", next=None)
    except Pause:
        state["status"] = "paused"
    except Exception as exc:
        state.update(status="failed", error=type(exc).__name__)
        if recorder.current and not any(e is recorder.current for e in recorder.events):
            state.setdefault("failures", []).append(recorder.current)
        raise
    finally:
        observer.reset(token)
        chat.close()
        dump(recorder.path, state)
    return state
