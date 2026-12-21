"""Single-image video stage shared by the paper methods."""

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from PIL import Image

from agents.blind_critic import DirectBlindCritic, compute_composite_score, decide_action
from backends.i2v_engine import I2VEngine, check_video
from backends.llm_vlm import Chat
from schemas.dataset_io import Nonempty, Strict, safe_path
from schemas.prediction_io import MODES

ROUTE = "I2V_FROM_IMAGE"
VERSION = "single_image_v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_experiment(cfg, exp, method):
    if cfg.target_modality != "video" or not cfg.video_image_exp or method == "scmapr_adapted":
        return None
    source = safe_path(exp.parent, cfg.video_image_exp)
    if source.parent != exp.parent.resolve() or source == exp.resolve():
        raise ValueError("底图与视频必须使用不同的实验目录")
    return source


def video_manifest(cfg, exp, method):
    if cfg.target_modality != "video":
        return {}
    for path in exp.glob("manifest_*.json"):
        if json.loads(path.read_text()).get("video_pipeline") != VERSION:
            raise ValueError("已有旧版视频或图文结果，请使用新的 --exp_name")
    source = image_experiment(cfg, exp, method)
    info = {"video_pipeline": VERSION}
    if source:
        info["video_image_exp"] = source.name
        info["image_predictions_sha256"] = digest(source / f"predictions_{method}.jsonl")
    return info


def load_image_rows(cfg, data, exp, method):
    """Run the same full isolation and media audits used for image delivery."""
    source = image_experiment(cfg, exp, method)
    if not source:
        return None
    manifest = json.loads((source / f"manifest_{method}.json").read_text())
    saved = manifest["config"]
    if saved.get("target_modality", "image") != "image":
        raise ValueError("底图来源必须是图文实验")
    if not (cfg.mock_media or cfg.mock_llm) and (saved["mock_media"] or saved["mock_llm"]):
        raise ValueError("正式视频不能使用模拟图文结果")
    for name, sha in manifest["sha256"].items():
        if name in ("eval_dataset.jsonl", "batch.json", "kb_text.jsonl", "kb_media.jsonl"):
            root = data / "internal_media_kb" if name.startswith("kb_") else data
            if digest(root / name) != sha:
                raise ValueError(f"图文实验输入不匹配: {name}")
    if method in MODES:
        from scripts.validate_outputs import validate

        rows = validate(data, source, method)
    else:
        from scripts.run_baselines import audit_baseline

        rows = audit_baseline(data, source, method)
    for sid, row in rows.items():
        if row.routing_telemetry.output_modality != "image" or not row.output.image_path:
            raise ValueError(f"{method}/{sid}: missing base image")
        image = safe_path(source.parent.parent, row.output.image_path)
        if image.parent != (source / method / "images").resolve() or image.stem != sid:
            raise ValueError(f"{method}/{sid}: misplaced base image")
    return rows


class Motion(Strict):
    motion: Nonempty


def describe_motion(chat, image, text, feedback):
    if chat.cfg.mock_llm:
        return (
            "The camera tracks smoothly from the opening frame as visible subjects perform a "
            "clear multi-step action, then widens to reveal surrounding activity in the scene."
        )
    prompt = (
        f"Write a dynamic, cinematic {chat.cfg.video_duration}-second Image-to-Video motion script "
        "starting from this exact first frame. Use the caption as narrative context. "
        "Avoid static or cinemagraph-like motion: plan 2 to 3 clear chronological beats with "
        "noticeable subject action, environmental movement, and purposeful camera motion "
        "(such as tracking, push-in, pan, tilt, pull-back reveal, or a smooth transition to a "
        "closely connected angle or surrounding scene detail). "
        "For editorial illustrations or conceptual visuals, actively animate the visual metaphor "
        "with progressive transformation and sweeping camera movement that reveals deeper space. "
        "Maintain consistent art style, subject identity, and factual grounding; never add "
        "fabricated numbers, subtitles, logos, or watermarks. "
        'Return only JSON {"motion":"2 to 3 concise English sentences describing the progression"}.\n'
        + json.dumps({"caption": text, "previous_motion_feedback": feedback}, ensure_ascii=False)
    )
    return chat.ask(prompt, Motion, image=image).motion


def motion_prompt(motion):
    return (
        "Start seamlessly from the supplied first frame and evolve it into a lively, cinematic "
        "short video with natural multi-beat progression, active subject motion, and dynamic "
        "camera movement or connected scene reveals. Maintain consistent visual style and "
        "subject identity without adding text overlays, subtitles, or watermarks. " + motion
    )


def record_pair(exp, method, sid, image, video, prompt, **details):
    log = exp / method / "i2v" / f"{sid}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        json.dumps(
            dict(image_sha256=digest(image), video_sha256=digest(video), prompt=prompt, **details),
            ensure_ascii=False,
            indent=2,
        )
    )


def audit_pair(exp, row):
    t, o = row.routing_telemetry, row.output
    if not (
        t.output_modality == "video"
        and t.video_initial_route == t.video_final_route == ROUTE
        and t.selected_kb_video_id is None
        and o.video_source == "i2v_generated"
        and o.image_path
        and o.video_path
        and row.trace.video_prompt
        and row.trace.video_motion_prompt
    ):
        raise ValueError("Expected a single base image and its generated I2V video")
    folder = exp / row.method
    image = safe_path(exp.parent.parent, o.image_path)
    video = safe_path(exp.parent.parent, o.video_path)
    if (
        image.parent != (folder / "images").resolve()
        or image.stem != row.sample_id
        or video != (folder / "videos" / f"{row.sample_id}.mp4").resolve()
    ):
        raise ValueError("Misplaced I2V media")
    log = json.loads((folder / "i2v" / f"{row.sample_id}.json").read_text())
    if (
        log["image_sha256"] != digest(image)
        or log["video_sha256"] != digest(video)
        or log["prompt"] != row.trace.video_prompt
    ):
        raise ValueError("I2V image, video or prompt changed")
    with Image.open(image) as im:
        im.verify()
    if not 4.5 <= check_video(video) <= 10.5:
        raise ValueError("I2V video duration out of range")


class ImageVideoStage:
    """Freeze the image and caption. A video repair can only change motion."""

    def __init__(self, cfg, data, exp, method):
        self.cfg, self.exp, self.method = cfg, Path(exp), method
        self.dest = self.exp / method
        self.dest.mkdir(parents=True, exist_ok=True)
        self.source = image_experiment(cfg, self.exp, method)
        self.rows = load_image_rows(cfg, Path(data), self.exp, method)

    def _copy_source(self, sid):
        row = self.rows[sid].model_copy(deep=True)
        src = safe_path(self.exp.parent.parent, row.output.image_path)
        image = self.dest / "images" / src.name
        image.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, image)
        row.output.image_path = image.relative_to(self.exp.parent.parent).as_posix()
        for folder in ("sources", "generation"):
            log = self.source / self.method / folder / f"{sid}.json"
            if log.is_file():
                (self.dest / folder).mkdir(exist_ok=True)
                shutil.copyfile(log, self.dest / folder / log.name)
        # Account only for this run, not the earlier image experiment.
        row.runtime_meta.total_tokens = 0
        row.runtime_meta.latency_sec = 0
        return row

    def run(self, sample, make_image):
        sid = sample.sample_id
        row = self._copy_source(sid) if self.source else make_image(sample)
        if not row.output.image_path:
            raise ValueError(f"{self.method}/{sid}: missing base image, cannot generate I2V")
        image = safe_path(self.exp.parent.parent, row.output.image_path)
        start = time.monotonic()
        chat = Chat(self.cfg)
        try:
            with tempfile.TemporaryDirectory(dir=self.dest) as tmp:
                self._animate(sample, row, image, chat, Path(tmp))
            row.runtime_meta.latency_sec += round(time.monotonic() - start, 4)
            row.runtime_meta.total_tokens += chat.tokens
            row.runtime_meta.vlm_critic_model = (
                "mock-vlm_critic" if self.cfg.mock_llm else self.cfg.vlm_critic_model
            )
            row.runtime_meta.i2v_model = "mock-i2v" if self.cfg.mock_media else self.cfg.i2v_model
            return row
        finally:
            chat.close()

    def _animate(self, sample, row, image, chat, work):
        engine = I2VEngine(self.cfg)
        reviewed = self.method in ("full_adaptive", "always_generate")
        history, feedback = [], ""
        candidates = []
        for n in range(1, (self.cfg.max_reflection_rounds if reviewed else 1) + 1):
            motion = describe_motion(chat, image, row.output.text, feedback)
            prompt = motion_prompt(motion)
            path = engine.generate(image, work / f"{n}.mp4", prompt)
            score = 0
            if reviewed:
                blind = DirectBlindCritic(chat).blind_evaluate_video(
                    background=sample.background,
                    proposition=sample.proposition,
                    language=sample.language,
                    text=row.output.text,
                    video_path=path,
                    work_dir=work / f"review_{n}",
                )
                score = compute_composite_score(blind, sample.stance)
                verdict = decide_action(blind, sample.stance, "PLAN_GENERATE", modality="video")
                history.append(
                    dict(
                        round=n,
                        prompt=prompt,
                        score=score,
                        review=blind.model_dump(),
                        passed=verdict.action == "PASS",
                    )
                )
                feedback = (blind.critique_media or verdict.reason) if verdict.media_needs_fix else ""
            candidates.append((score, n, path, prompt, motion))
            if not feedback:
                break
        _, selected, path, prompt, motion = max(candidates, key=lambda item: item[0])
        video = self.dest / "videos" / f"{sample.sample_id}.mp4"
        video.parent.mkdir(exist_ok=True)
        path.replace(video)
        row.output.video_path = video.relative_to(self.exp.parent.parent).as_posix()
        row.output.video_source = "i2v_generated"
        t = row.routing_telemetry
        t.output_modality = "video"
        t.video_initial_route = t.video_final_route = ROUTE
        t.selected_kb_video_id = None
        row.trace.video_prompt = prompt
        row.trace.video_motion_prompt = motion
        record_pair(
            self.exp,
            self.method,
            sample.sample_id,
            image,
            video,
            prompt,
            image_experiment=self.cfg.video_image_exp,
            reviews=history,
            selected=selected,
        )
