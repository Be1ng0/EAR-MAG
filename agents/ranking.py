from typing import Literal

import numpy as np
from pydantic import Field

from schemas.dataset_io import Strict

StanceRelation = Literal["aligned", "neutral", "conflict"]
STANCE_RELATION_SCORE = {"aligned": 1.0, "neutral": 0.8, "conflict": 0.0}


class Candidate(Strict):
    slot: int = Field(ge=1, le=9)
    clip_cosine: float = Field(ge=-1, le=1, allow_inf_nan=False)
    target_image: bool
    target_caption: bool
    stance_image: bool
    stance_caption: bool
    image_embedding: list[float] = Field(min_length=1)
    stance_relation: StanceRelation | None = None


def _stance_score(item: Candidate) -> float:
    if item.stance_relation is not None:
        return STANCE_RELATION_SCORE[item.stance_relation]
    return (item.stance_image + item.stance_caption) / 2


def rerank(items):
    """Adaptation: normalize criteria and retain them as a personalized restart distribution."""
    if not items or len({r.slot for r in items}) != len(items):
        raise ValueError("Empty or duplicate slots")
    x = np.array([r.image_embedding for r in items], dtype=float)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("Invalid image embedding")
    x = x / norm
    weights = np.maximum(x @ x.T, 0)
    np.fill_diagonal(weights, 0)
    quality = np.array(
        [
            (
                (1 + r.clip_cosine) / 2
                + (r.target_image + r.target_caption) / 2
                + _stance_score(r)
            )
            / 3
            for r in items
        ]
    )
    prior = quality / quality.sum() if quality.sum() else np.full(len(items), 1 / len(items))
    weights[weights.sum(axis=1) == 0] = prior
    transition = weights / weights.sum(axis=1, keepdims=True)
    prob = prior.copy()
    for _ in range(500):
        updated = 0.15 * prior + 0.85 * (transition.T @ prob)
        delta = np.max(np.abs(updated - prob))
        prob = updated
        if delta < 1e-6:
            break
    else:
        raise RuntimeError("Graph did not converge")
    results = [
        dict(slot=r.slot, quality=float(q), rank_score=float(p))
        for r, q, p in zip(items, quality, prob, strict=True)
    ]
    return sorted(results, key=lambda r: (-r["rank_score"], -r["quality"], r["slot"]))
