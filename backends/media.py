import base64
import os
import time
from functools import lru_cache
from threading import Lock
from urllib.parse import urljoin, urlsplit

import httpx

from . import openlux

_OPENLUX_VIDEO_ENDPOINTS = {
    "i2v": "/ent/v2/img2video",
    "ref2v": "/ent/v2/reference2video",
    "t2v": "/ent/v2/text2video",
}


def generate_api(cfg, role, payload):
    vidu = cfg.provider == "openlux" and role in _OPENLUX_VIDEO_ENDPOINTS
    if cfg.provider == "openlux":
        url = openlux.BASE + (
            _OPENLUX_VIDEO_ENDPOINTS[role] if vidu else "/v1/images/generations"
        )
        headers = openlux.headers()
        if vidu:
            payload = payload.copy()
            if role == "i2v" and "image" in payload:
                payload["images"] = [payload.pop("image")]
        session = openlux.client(cfg.timeout)
    else:
        env_role = "i2v" if role in ("t2v", "ref2v") else role
        url = os.environ[getattr(cfg, env_role + "_url_env")]
        key = os.getenv(getattr(cfg, env_role + "_key_env"))
        headers = {"Authorization": "Bearer " + key} if key else {}
        session = httpx.Client(timeout=cfg.timeout)
    with session as client:
        task_id = ""
        response = client.post(url, headers=headers, json=payload)
        deadline = time.monotonic() + cfg.timeout
        while True:
            response.raise_for_status()
            if response.headers.get("content-type", "").startswith(("image/", "video/")):
                return response.content
            body = response.json()
            if vidu:
                task_id = task_id or str(body.get("task_id", ""))
                body = openlux.video_result(body, task_id)
            if body.get("status") in ("failed", "cancelled", "error"):
                raise RuntimeError(f"{role} generation failed")
            if body.get("status") not in ("pending", "queued", "running", "processing"):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(role)
            poll = urljoin(url, body["status_url"])
            if urlsplit(poll)[:2] != urlsplit(url)[:2]:
                raise ValueError("Cross-origin job poll refused")
            time.sleep(2)
            for attempt in range(3):
                try:
                    response = client.get(poll, headers=headers)
                    break
                except httpx.TransportError:
                    if attempt == 2 or time.monotonic() >= deadline:
                        raise
                    time.sleep(2 * (attempt + 1))
        data = body["data"][0] if isinstance(body.get("data"), list) else body
        if data.get("b64_json"):
            return base64.b64decode(data["b64_json"], validate=True)
        # Never forward API credentials to media storage.
        download = data["url"]
        if urlsplit(download).scheme != "https":
            raise ValueError("Media URL must be HTTPS")
        for attempt in range(3):
            try:
                r = client.get(download)
                r.raise_for_status()
                return r.content
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))


local_lock = Lock()


@lru_cache(maxsize=2)
def frozen_pipeline(model):
    import torch
    from diffusers import DiffusionPipeline

    device = (
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    dtype = torch.float16 if device != "cpu" else torch.float32
    pipe = DiffusionPipeline.from_pretrained(model, torch_dtype=dtype).to(device)
    for module in pipe.components.values():
        if isinstance(module, torch.nn.Module):
            module.eval().requires_grad_(False)
    return pipe
