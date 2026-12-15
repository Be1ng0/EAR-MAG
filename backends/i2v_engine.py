import subprocess

import imageio_ffmpeg
from PIL import Image

from pipeline.observer import stage

from .llm_vlm import image_uri
from .media import frozen_pipeline, generate_api, local_lock


def check_video(path):
    frames = imageio_ffmpeg.read_frames(str(path))
    try:
        info = next(frames)
        next(frames)
        return info["duration"]
    finally:
        frames.close()


class I2VEngine:
    def __init__(self, cfg):
        self.cfg = cfg

    @stage("video")
    def generate(self, image_path, path, motion):
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.cfg
        if cfg.mock_media:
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
                    "4",
                    "-vf",
                    "scale=640:384:force_original_aspect_ratio=decrease,pad=640:384:(ow-iw)/2:(oh-ih)/2",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    str(path),
                ],
                check=True,
                timeout=cfg.timeout,
            )
        elif cfg.i2v_backend == "diffusers":
            from diffusers.utils import export_to_video

            with local_lock, Image.open(image_path) as im:
                pipe = frozen_pipeline(cfg.i2v_model)
                frames = pipe(image=im.convert("RGB"), prompt=motion, num_frames=49).frames[0]
                export_to_video(frames, str(path), fps=12)
        else:
            raw = generate_api(
                cfg,
                "i2v",
                dict(model=cfg.i2v_model, image=image_uri(image_path), prompt=motion, duration=4),
            )
            path.write_bytes(raw)
        if not 3 <= check_video(path) <= 5:
            raise ValueError("I2V must last 3–5 seconds")
        return path
