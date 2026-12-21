import inspect
import io

from PIL import Image, ImageDraw, ImageOps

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
        target_dims = cfg.t2i_dimensions() if hasattr(cfg, "t2i_dimensions") else None
        if cfg.mock_media:
            width, height = target_dims or (1024, 512)
            image = Image.new("RGB", (width, height), "#e5edf1")
            draw = ImageDraw.Draw(image)
            pad_x, pad_y = max(24, width // 15), max(24, height // 10)
            draw.rounded_rectangle((pad_x, pad_y, width - pad_x, height - pad_y), 18, fill="#12374c")
            draw.text((pad_x + 32, pad_y + 66), "MOCK", font_size=76, fill="#8fefdc")
            draw.text(
                (pad_x + 36, pad_y + 182),
                f"EAR-MAG   /   OFFLINE TEST ({width}x{height})",
                font_size=24,
                fill="white",
            )
        elif cfg.t2i_backend == "diffusers":
            with local_lock:
                pipe = frozen_pipeline(cfg.t2i_model)
                sig_params = inspect.signature(pipe.__call__).parameters
                kw = {"negative_prompt": neg_prompt} if "negative_prompt" in sig_params else {}
                if target_dims and "width" in sig_params and "height" in sig_params:
                    kw["width"], kw["height"] = target_dims
                if seed is not None:
                    import torch

                    kw["generator"] = torch.Generator(device="cpu").manual_seed(seed)
                image = pipe(prompt=prompt, **kw).images[0]
        else:
            payload = {"model": cfg.t2i_model, "prompt": prompt}
            if getattr(cfg, "t2i_size", None):
                payload["size"] = cfg.t2i_size
            if cfg.t2i_backend == "images_api":
                payload["prompt"] += "\nAvoid: " + neg_prompt
            else:
                payload["negative_prompt"] = neg_prompt
            raw = generate_api(cfg, "t2i", payload)
            image = Image.open(io.BytesIO(raw))
        image = image.convert("RGB")
        if target_dims and image.size != target_dims:
            image = ImageOps.fit(image, target_dims, method=Image.Resampling.LANCZOS)
        image.save(path, "PNG")
        return path
