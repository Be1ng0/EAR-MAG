"""Optional local-only CLIP encoder for ranking. No automatic checkpoint download."""

from functools import lru_cache
from pathlib import Path
from threading import Lock

from PIL import Image

from config import ROOT


def resolve_clip_dir(directory) -> Path:
    if not directory:
        raise ValueError("Set clip_dir to a local CLIP checkpoint for multi-candidate scoring")
    path = Path(directory).expanduser()
    if not path.is_dir():
        candidate = ROOT / path
        if candidate.is_dir():
            path = candidate
    if not path.is_dir():
        raise ValueError("Set clip_dir to a local CLIP checkpoint for multi-candidate scoring")
    return path.resolve()


class LocalClip:
    def __init__(self, directory):
        resolved = resolve_clip_dir(directory)
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(str(resolved), local_files_only=True)
        self.model = CLIPModel.from_pretrained(
            str(resolved), local_files_only=True, use_safetensors=True
        )
        self.model.requires_grad_(False).eval()
        self._encode_lock = Lock()

    def encode(self, text, path):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        with self._encode_lock, self.torch.inference_mode():
            inputs = self.processor(
                text=[text],
                images=rgb,
                padding=True,
                truncation=True,
                max_length=self.model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            )
            out = self.model(**inputs)
            similarity = (out.image_embeds[0] @ out.text_embeds[0]).clamp(-1, 1)
            return float(similarity), out.image_embeds[0].tolist()


@lru_cache(maxsize=1)
def _load(resolved_dir: str):
    return LocalClip(resolved_dir)


_lock = Lock()


def load_clip(directory):
    key = str(resolve_clip_dir(directory))
    with _lock:
        return _load(key)
