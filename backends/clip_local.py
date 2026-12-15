"""Optional local-only CLIP encoder for ranking. No automatic checkpoint download."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

from PIL import Image


class LocalClip:
    def __init__(self, directory):
        if not directory or not Path(directory).is_dir():
            raise ValueError("Set clip_dir to a local CLIP checkpoint for multi-candidate scoring")
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(directory, local_files_only=True)
        self.model = CLIPModel.from_pretrained(directory, local_files_only=True, use_safetensors=True)
        self.model.requires_grad_(False).eval()

    def encode(self, text, path):
        with Image.open(path) as image, self.torch.inference_mode():
            inputs = self.processor(
                text=[text],
                images=image.convert("RGB"),
                padding=True,
                truncation=True,
                max_length=self.model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            )
            out = self.model(**inputs)
            similarity = (out.image_embeds[0] @ out.text_embeds[0]).clamp(-1, 1)
            return float(similarity), out.image_embeds[0].tolist()


@lru_cache(maxsize=1)
def _load(directory):
    return LocalClip(directory)


_lock = Lock()


def load_clip(directory):
    with _lock:
        return _load(directory)
