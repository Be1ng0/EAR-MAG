import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageOps

from pipeline.observer import stage

from .llm_vlm import image_uri
from .media import frozen_pipeline, generate_api, local_lock

_RESOLUTION_DIMS = {
    ("16:9", "540p"): (960, 540),
    ("16:9", "720p"): (1280, 720),
    ("16:9", "1080p"): (1920, 1080),
    ("9:16", "540p"): (540, 960),
    ("9:16", "720p"): (720, 1280),
    ("9:16", "1080p"): (1080, 1920),
    ("1:1", "540p"): (540, 540),
    ("1:1", "720p"): (720, 720),
    ("1:1", "1080p"): (1080, 1080),
}


def check_video_meta(path) -> tuple[float, int, int]:
    """Return (duration_sec, width, height) after decoding at least one frame."""
    frames = imageio_ffmpeg.read_frames(str(path))
    try:
        info = next(frames)
        next(frames)
        width, height = info.get("size", (0, 0))
        return float(info["duration"]), int(width), int(height)
    finally:
        frames.close()


def check_video(path) -> float:
    duration, _, _ = check_video_meta(path)
    return duration


def extract_video_frames(video_path, out_dir, count: int = 3) -> list[Path]:
    """Extract evenly spaced JPEG keyframes from a video for VLM review."""
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = max(check_video(video_path), 0.2)
    count = max(1, count)
    if count == 1:
        timestamps = [duration * 0.5]
    else:
        timestamps = [duration * (0.15 + 0.70 * i / (count - 1)) for i in range(count)]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    extracted: list[Path] = []
    for idx, ts in enumerate(timestamps, 1):
        frame_path = out_dir / f"frame_{idx}.jpg"
        subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{max(0.0, min(ts, max(duration - 0.1, 0.0))):.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(frame_path),
            ],
            check=False,
            timeout=30,
        )
        if frame_path.is_file() and frame_path.stat().st_size > 0:
            extracted.append(frame_path)
    if not extracted:
        fallback = out_dir / "frame_1.jpg"
        subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(fallback),
            ],
            check=True,
            timeout=30,
        )
        extracted.append(fallback)
    return extracted


def _video_dims(aspect_ratio: str, resolution: str) -> tuple[int, int]:
    return _RESOLUTION_DIMS.get((aspect_ratio, resolution), (1280, 720))


class I2VEngine:
    """Unified video generation engine supporting I2V, Reference2Video, and T2V."""

    def __init__(self, cfg):
        self.cfg = cfg

    def _video_params(self, duration=None, aspect_ratio=None, resolution=None):
        cfg = self.cfg
        return (
            int(duration if duration is not None else cfg.video_duration),
            aspect_ratio or cfg.video_aspect_ratio,
            resolution or cfg.video_resolution,
        )

    def _mock_video_from_image(self, image_path, path, duration: int, width: int, height: int):
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-loop",
                "1",
                "-framerate",
                "8",
                "-i",
                str(image_path),
                "-t",
                str(duration),
                "-vf",
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            check=True,
            timeout=self.cfg.timeout,
        )

    def _mock_t2v(self, path, duration: int, width: int, height: int):
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size={width}x{height}:rate=8:duration={duration}",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            check=True,
            timeout=self.cfg.timeout,
        )

    @stage("video")
    def generate(self, image_path, path, motion, *, duration=None, resolution=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        dur, aspect, res = self._video_params(duration=duration, resolution=resolution)
        if not image_path or not Path(image_path).is_file():
            raise ValueError("I2V requires one readable base image")
        # Decode AVIF/WebP and EXIF rotation consistently across all backends.
        # I2V infers aspect ratio from this frame. Keep the archived original untouched.
        with Image.open(image_path) as original:
            frame = ImageOps.exif_transpose(original).convert("RGB")
        if cfg.target_modality == "video":
            size = _video_dims(aspect, res)
            frame = ImageOps.pad(frame, size, method=Image.Resampling.LANCZOS, color="black")
        if cfg.mock_media:
            width, height = frame.size if cfg.target_modality == "video" else (640, 384)
            mock_dur = dur if cfg.target_modality == "video" else 4
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                still = Path(tmp) / "frame.png"
                frame.save(still)
                self._mock_video_from_image(still, path, mock_dur, width, height)
        elif cfg.i2v_backend == "diffusers":
            from diffusers.utils import export_to_video

            with local_lock:
                pipe = frozen_pipeline(cfg.i2v_model)
                frames = pipe(image=frame, prompt=motion, num_frames=49).frames[0]
                export_to_video(frames, str(path), fps=len(frames) / dur)
        else:
            payload = dict(
                model=cfg.i2v_model,
                image=image_uri(frame, max_side=max(frame.size) if cfg.target_modality == "video" else 1600),
                prompt=motion,
                duration=dur,
                resolution=res,
            )
            raw = generate_api(cfg, "i2v", payload)
            path.write_bytes(raw)
        actual = check_video(path)
        min_dur = 4.5 if cfg.target_modality == "video" else 3.0
        if not min_dur <= actual <= 10.5:
            raise ValueError(f"Generated video duration out of range: {actual:.2f}s")
        return path

    @stage("video")
    def generate_reference_video(
        self,
        reference_paths,
        prompt,
        path,
        *,
        duration=None,
        aspect_ratio=None,
        resolution=None,
    ):
        """Generate a 16:9 720p 5-10s video conditioned on 1-3 real reference images/keyframes."""
        refs = [Path(p) for p in reference_paths if p is not None and Path(p).is_file()][:3]
        if not refs:
            return self.generate_t2v(
                prompt,
                path,
                duration=duration,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
            )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        dur, aspect, res = self._video_params(
            duration=duration, aspect_ratio=aspect_ratio, resolution=resolution
        )
        if cfg.mock_media:
            width, height = _video_dims(aspect, res)
            self._mock_video_from_image(refs[0], path, dur, width, height)
        elif cfg.i2v_backend == "diffusers":
            return self.generate(refs[0], path, prompt, duration=dur, resolution=res)
        else:
            payload = dict(
                model=cfg.i2v_model,
                images=[image_uri(r) for r in refs],
                prompt=prompt,
                duration=dur,
                aspect_ratio=aspect,
                resolution=res,
            )
            raw = generate_api(cfg, "ref2v", payload)
            path.write_bytes(raw)
        actual = check_video(path)
        if not 4.5 <= actual <= 10.5:
            raise ValueError(f"Reference video duration out of range: {actual:.2f}s")
        return path

    @stage("video")
    def generate_t2v(
        self,
        prompt,
        path,
        *,
        duration=None,
        aspect_ratio=None,
        resolution=None,
    ):
        """Generate a 16:9 720p 5-10s video directly from text prompt (T2V)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        dur, aspect, res = self._video_params(
            duration=duration, aspect_ratio=aspect_ratio, resolution=resolution
        )
        if cfg.mock_media:
            width, height = _video_dims(aspect, res)
            self._mock_t2v(path, dur, width, height)
        elif cfg.i2v_backend == "diffusers":
            from diffusers.utils import export_to_video

            with local_lock:
                pipe = frozen_pipeline(cfg.t2v_model or cfg.i2v_model)
                frames = pipe(prompt=prompt, num_frames=49).frames[0]
                export_to_video(frames, str(path), fps=12)
        else:
            payload = dict(
                model=cfg.t2v_model or cfg.i2v_model,
                prompt=prompt,
                duration=dur,
                aspect_ratio=aspect,
                resolution=res,
            )
            raw = generate_api(cfg, "t2v", payload)
            path.write_bytes(raw)
        actual = check_video(path)
        if not 4.5 <= actual <= 10.5:
            raise ValueError(f"T2V duration out of range: {actual:.2f}s")
        return path
