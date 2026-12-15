import inspect
import io

from PIL import Image, ImageDraw

from pipeline.observer import stage

from .media import frozen_pipeline, generate_api, local_lock

DEFAULT_NEG = (
    "gibberish, misspelled words, watermark, logo, distorted hands, extra fingers, blurry, clutter"
)


class T2IEngine:
    def __init__(self, cfg):
        self.cfg = cfg

    @stage("image")
    def generate(self, prompt, path, neg_prompt=DEFAULT_NEG, *, seed=None):
        cfg = self.cfg
        path.parent.mkdir(parents=True, exist_ok=True)
        if cfg.mock_media:
            image = Image.new("RGB", (640, 384), "#e5edf1")
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((44, 40, 596, 344), 18, fill="#12374c")
            draw.text((76, 106), "MOCK", font_size=76, fill="#8fefdc")
            draw.text((80, 222), "EAR-MAG   /   OFFLINE TEST", font_size=24, fill="white")
        elif cfg.t2i_backend == "diffusers":
            with local_lock:
                pipe = frozen_pipeline(cfg.t2i_model)
                kw = (
                    {"negative_prompt": neg_prompt}
                    if "negative_prompt" in inspect.signature(pipe.__call__).parameters
                    else {}
                )
                if seed is not None:
                    import torch

                    kw["generator"] = torch.Generator(device="cpu").manual_seed(seed)
                image = pipe(prompt=prompt, **kw).images[0]
        else:
            payload = {"model": cfg.t2i_model, "prompt": prompt}
            if cfg.t2i_backend == "images_api":
                payload["prompt"] += "\nAvoid: " + neg_prompt
            else:
                payload["negative_prompt"] = neg_prompt
            raw = generate_api(cfg, "t2i", payload)
            image = Image.open(io.BytesIO(raw))
        image.convert("RGB").save(path, "PNG")
        return path
