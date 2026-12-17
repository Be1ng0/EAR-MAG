import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from rank_bm25 import BM25Plus

from backends import openlux
from backends.clip_local import load_clip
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
    ranked, _, _ = rank_with_scores(cfg, items, query, limit, sample)
    return ranked


def rank_with_scores(
    cfg, items, query, limit, sample, *, kb_root=None, clip_scorer=None, video_keyframes=None
) -> tuple[list, dict[str, float], str]:
    if not items:
        return [], {}, "lexical"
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
    scorer_name = "lexical"
    if kb_root is not None:
        keyframe_map = video_keyframes or {}
        visual_targets = []
        for i, item in enumerate(items):
            if not isinstance(item, KBMediaItem):
                continue
            if item.media_type != "video":
                visual_targets.append((i, safe_path(kb_root, item.media_path)))
            elif item.media_id in keyframe_map:
                visual_targets.append((i, safe_path(kb_root, keyframe_map[item.media_id].media_path)))
        if (
            visual_targets
            and clip_scorer is None
            and cfg.clip_dir
            and not (cfg.mock_llm and cfg.mock_media)
        ):
            try:
                clip_scorer = load_clip(cfg.clip_dir)
            except (ImportError, ValueError, OSError):
                pass
        if clip_scorer is not None:
            weight = cfg.visual_vector_weight
            for i, path in visual_targets:
                if path.is_file():
                    clip_cos, _ = clip_scorer.encode(query, path)
                    visual_similarity = (max(-1.0, min(1.0, float(clip_cos))) + 1.0) / 2.0
                    scores[i] = (1.0 - weight) * scores[i] + weight * visual_similarity
                    scorer_name = "clip_hybrid"
    for i, item in enumerate(items):
        hint = item.stance_by_proposition.get(sample.proposition, getattr(item, "stance_hint", None))
        if hint in ("support", "oppose"):
            scores[i] += 0.25 if hint == sample.stance else -0.4
    order = np.argsort(-scores, kind="stable")[:limit]
    hits = [
        dict(id=getattr(items[i], "media_id", items[i].record_id), score=float(scores[i])) for i in order
    ]
    note(
        "rankings",
        dict(
            query=query,
            size=len(items),
            hits=hits,
        ),
    )
    return [items[i] for i in order], {hit["id"]: hit["score"] for hit in hits}, scorer_name


@dataclass
class Bundle:
    texts: list[KBTextItem] = field(default_factory=list)
    images: list[KBMediaItem] = field(default_factory=list)
    videos: list[KBMediaItem] = field(default_factory=list)
    leakage_check_passed: bool = False
    image_scores: dict[str, float] = field(default_factory=dict)
    video_scores: dict[str, float] = field(default_factory=dict)
    video_keyframes: dict[str, KBMediaItem] = field(default_factory=dict)
    visual_scorer: str = "lexical"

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
    def retrieve(self, sample, parsed, enable_web=False, *, clip_scorer=None):
        cfg = self.cfg
        guard = IsolationFilter(sample.isolation_meta)
        texts, images, videos = [], [], []
        keyframes_by_video: dict[str, KBMediaItem] = {}

        def include(rows):
            for row in rows:
                if row.event_id != sample.event_id or not guard.allows(row):
                    continue
                if isinstance(row, KBTextItem):
                    texts.append(row)
                elif safe_path(self.root, row.media_path).is_file():
                    if row.media_type == "video":
                        videos.append(row)
                    else:
                        images.append(row)
                        if row.media_type == "video_keyframe" and row.parent_video_id:
                            keyframes_by_video.setdefault(row.parent_video_id, row)

        include(self.index.get(sample.event_id, []))
        tq, vq = parsed.text_evidence_query, parsed.visual_intent_query
        aspect = (getattr(parsed, "stance_aspect", None) or "").strip()
        if aspect and aspect not in vq:
            vq = f"{vq} {aspect}"
        want_video = cfg.enable_video or getattr(cfg, "target_modality", "image") == "video"
        if enable_web and (
            len(images) < 2
            or len(texts) < 2
            or not sample.background.known_facts
            or (want_video and len(videos) < 2)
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
        ranked_texts = rank(cfg, texts, tq, cfg.top_k_text, sample)
        ranked_images, image_scores, visual_scorer = rank_with_scores(
            cfg, images, vq, cfg.top_k_image, sample, kb_root=self.root, clip_scorer=clip_scorer
        )
        if want_video:
            ranked_videos, video_scores, video_scorer = rank_with_scores(
                cfg,
                videos,
                vq,
                cfg.top_k_video,
                sample,
                kb_root=self.root,
                clip_scorer=clip_scorer,
                video_keyframes=keyframes_by_video,
            )
            if visual_scorer == "lexical" and video_scorer == "clip_hybrid":
                visual_scorer = "clip_hybrid"
        else:
            ranked_videos, video_scores = [], {}
        retrieved_keyframes = {
            v.media_id: keyframes_by_video[v.media_id]
            for v in ranked_videos
            if v.media_id in keyframes_by_video
        }
        bundle = Bundle(
            texts=ranked_texts,
            images=ranked_images,
            videos=ranked_videos,
            image_scores=image_scores,
            video_scores=video_scores,
            video_keyframes=retrieved_keyframes,
            visual_scorer=visual_scorer,
        )
        bundle.leakage_check_passed = guard.audit(
            bundle.texts + bundle.media + list(bundle.video_keyframes.values())
        )
        return bundle
