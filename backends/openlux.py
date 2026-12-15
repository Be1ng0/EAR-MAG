"""OpenLux credentials stay out of serializable configs and generic gateways."""

import os
import re
import ssl
import sys
from pathlib import Path

import httpx

from config import ROOT

BASE = "https://api.openlux.ai"
KEY_PATH = ROOT / ".env.openlux-path"


def api_key():
    key = os.getenv("OPENLUX_API_KEY", "").strip()
    if not key and KEY_PATH.is_file():
        source = Path(KEY_PATH.read_text(encoding="utf8").strip()).expanduser()
        # Read only the required assignment. Never execute the dotenv file.
        for line in source.read_text(encoding="utf8").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENLUX_API_KEY":
                key = value.strip().strip("'\"")
                break
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise RuntimeError("请配置 OPENLUX_API_KEY 或检查本机 .env.openlux-path")
    return key


def client(timeout):
    options = {}
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        options["verify"] = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return httpx.Client(timeout=timeout, follow_redirects=False, **options)


def headers():
    return {"Authorization": "Bearer " + api_key()}


def embeddings(payload, timeout):
    with client(timeout) as http:
        response = http.post(BASE + "/v1/embeddings", headers=headers(), json=payload)
        response.raise_for_status()
        return response.json()


def video_result(body, task_id):
    """Return either a completed media URL or a same-service poll path."""
    state = body.get("state") or body.get("status")
    if state in ("success", "succeeded", "completed"):
        return {"url": body["creations"][0]["url"]}
    if state not in (None, "created", "queued", "queueing", "pending", "processing", "running"):
        raise RuntimeError("OpenLux 视频生成失败或状态未知")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", task_id):
        raise ValueError("Invalid Vidu task ID")
    return {"status": "pending", "status_url": f"/ent/v2/tasks/{task_id}/creations"}
