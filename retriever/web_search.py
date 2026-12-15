"""Optional gateway. Web media must already be cached by the gateway inside the KB."""

import os

import httpx

from schemas.dataset_io import KBMediaItem, KBTextItem


def post(cfg, url_env, key_env, payload):
    key = os.getenv(key_env)
    headers = {"Authorization": "Bearer " + key} if key else {}
    response = httpx.post(os.environ[url_env], headers=headers, json=payload, timeout=cfg.timeout)
    response.raise_for_status()
    return response.json()


def search(cfg, event_id, text_query, visual_query):
    raw = post(
        cfg,
        cfg.web_url_env,
        cfg.web_key_env,
        dict(event_id=event_id, text_query=text_query, visual_query=visual_query),
    )
    rows = [
        schema.model_validate(row)
        for key, schema in (("texts", KBTextItem), ("media", KBMediaItem))
        for row in raw.get(key, [])
    ]
    if any(not r.source_url or not r.source_url.startswith(("https://", "http://")) for r in rows):
        raise ValueError("Missing web provenance")
    return rows
