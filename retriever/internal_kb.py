import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from rank_bm25 import BM25Plus

from backends import openlux
from pipeline.observer import note, stage
from schemas.dataset_io import KBMediaItem, KBTextItem, read_rows, safe_path, unique

from . import web_search
from .isolation_filter import IsolationFilter


def tokenize(text):
    tokens = []
    for part in re.findall(r"[一-鿿]+|[a-z0-9]+", text.lower()):
        if "一" <= part[0] <= "鿿":
            tokens.extend(part)
            tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
        else:
            tokens.append(part)
    return tokens or ["_"]


def cosine(a, b):
    denom = sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(n * b[k] for k, n in a.items()) / denom if denom else 0


def rank(cfg, items, query, limit, sample):
    if not items:
        return []
    docs = [
        r.text if isinstance(r, KBTextItem) else " ".join([r.visual_caption, r.ocr_text, *r.tags])
        for r in items
    ]
    words = [tokenize(doc) for doc in docs]
    q = tokenize(query)
    bm = BM25Plus(words, delta=0).get_scores(q)
    if cfg.embedding_model:
        payload = {"model": cfg.embedding_model, "input": [query, *docs]}
        if cfg.provider == "openlux":
            raw = openlux.embeddings(payload, cfg.timeout)
        else:
            raw = web_search.post(cfg, cfg.embedding_url_env, cfg.embedding_key_env, payload)
        vectors = np.asarray([r["embedding"] for r in sorted(raw["data"], key=lambda x: x["index"])])
        if len(vectors) != len(docs) + 1 or not np.isfinite(vectors).all():
            raise ValueError("Embedding response mismatch")
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-10)
        sim = vectors[1:] @ vectors[0]
    else:
        sim = np.array([cosine(Counter(q), Counter(doc)) for doc in words])
    scores = 0.65 * bm / max(float(max(bm)), 1e-9) + 0.35 * sim
    for i, item in enumerate(items):
        hint = item.stance_by_proposition.get(sample.proposition, getattr(item, "stance_hint", None))
        if hint in ("support", "oppose"):
            scores[i] += 0.25 if hint == sample.stance else -0.4
    order = np.argsort(-scores, kind="stable")[:limit]
    note(
        "rankings",
        dict(
            query=query,
            size=len(items),
            hits=[
                dict(id=getattr(items[i], "media_id", items[i].record_id), score=float(scores[i]))
                for i in order
            ],
        ),
    )
    return [items[i] for i in order]


@dataclass
class Bundle:
    texts: list[KBTextItem] = field(default_factory=list)
    images: list[KBMediaItem] = field(default_factory=list)
    videos: list[KBMediaItem] = field(default_factory=list)
    leakage_check_passed: bool = False

    @property
    def media(self):
        return self.images + self.videos


class StrictIsolatedRetriever:
    def __init__(self, root, cfg):
        self.root, self.cfg = root, cfg
        self.texts = unique(read_rows(root / "kb_text.jsonl", KBTextItem), "record_id")
        self.media = unique(read_rows(root / "kb_media.jsonl", KBMediaItem), "media_id")
        self.index = defaultdict(list)
        for row in [*self.texts.values(), *self.media.values()]:
            self.index[row.event_id].append(row)

    @stage("retrieve")
    def retrieve(self, sample, parsed, enable_web=False):
        cfg = self.cfg
        guard = IsolationFilter(sample.isolation_meta)
        texts, images, videos = [], [], []

        def include(rows):
            for row in rows:
                if row.event_id != sample.event_id or not guard.allows(row):
                    continue
                if isinstance(row, KBTextItem):
                    texts.append(row)
                elif safe_path(self.root, row.media_path).is_file():
                    (videos if row.media_type == "video" else images).append(row)

        include(self.index.get(sample.event_id, []))
        tq, vq = parsed.text_evidence_query, parsed.visual_intent_query
        if enable_web and (
            len(images) < 2
            or len(texts) < 2
            or not sample.background.known_facts
            or (cfg.enable_video and len(videos) < 2)
        ):
            extra = web_search.search(cfg, sample.event_id, tq, vq)
            include(
                [
                    r
                    for r in extra
                    if (
                        r.media_id not in self.media
                        if isinstance(r, KBMediaItem)
                        else r.record_id not in self.texts
                    )
                ]
            )
        bundle = Bundle(
            rank(cfg, texts, tq, cfg.top_k_text, sample),
            rank(cfg, images, vq, cfg.top_k_image, sample),
            rank(cfg, videos, vq, cfg.top_k_video, sample) if cfg.enable_video else [],
        )
        bundle.leakage_check_passed = guard.audit(bundle.texts + bundle.media)
        return bundle
