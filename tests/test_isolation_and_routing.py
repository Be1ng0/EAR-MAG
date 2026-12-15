from types import SimpleNamespace

import pytest

from agents.blind_critic import decide_action
from config import Config
from retriever.internal_kb import StrictIsolatedRetriever
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem
from schemas.prediction_io import BlindEval


def sample(**changes):
    fields = dict(
        sample_id="s1",
        event_id="e",
        subset="core_dual_en",
        language="en",
        proposition="Bus stops should be optional",
        stance="support",
        background={"summary": "A bus trial", "known_facts": ["A bus trial"]},
        isolation_meta=dict(
            blocked_record_ids=["bad"], blocked_image_ids=["i"], blocked_video_ids=["v"]
        ),
    )
    return EvalSample(**(fields | changes))


def test_isolation(tmp_path, monkeypatch):
    text = KBTextItem(
        record_id="bad", event_id="e", text="bus", record_type="comment_arg", language="en"
    )
    rows = [
        KBMediaItem(
            record_id=rid,
            event_id="e",
            media_type=kind,
            media_id=mid,
            media_path="a",
            visual_caption="bus",
            parent_video_id=parent,
        )
        for rid, kind, mid, parent in [
            ("bad", "image", "x", None),
            ("ok", "image", "i", None),
            ("ok", "video", "v", None),
            ("ok", "video_keyframe", "kf", "v"),
            ("ok", "image", "safe", None),
            ("ok", "video", "good", None),
        ]
    ]
    (tmp_path / "a").touch()
    (tmp_path / "kb_text.jsonl").write_text(text.model_dump_json())
    (tmp_path / "kb_media.jsonl").write_text("\n".join(r.model_dump_json() for r in rows))
    retriever = StrictIsolatedRetriever(tmp_path, Config.load(enable_video=True))
    monkeypatch.setattr(
        "retriever.web_search.search", lambda *a: [text.model_copy(update={"record_id": "bad"})]
    )
    result = retriever.retrieve(
        sample(), SimpleNamespace(text_evidence_query="bus", visual_intent_query="bus"), True
    )
    assert not result.texts and result.leakage_check_passed
    assert [r.media_id for r in result.media] == ["safe", "good"]
    with pytest.raises(ValueError):
        IsolationFilter(sample().isolation_meta).audit(rows)


def test_judge_excluded():
    with pytest.raises(ValueError):
        Config.load(vlm_critic_model="vendor/GPT-6.1-SOL")


def evaluation(**changes):
    base = dict(
        relevance_ok=True,
        blind_text_stance="support",
        blind_media_stance="neutral",
        factual_score=5,
        factual_violations=[],
        coord_score=4,
        media_quality_ok=True,
        language_ok=True,
        critique_text="",
        critique_media="",
    )
    return BlindEval(**(base | changes))


@pytest.mark.parametrize(
    ("changes", "route", "action"),
    [
        ({}, "PLAN_GENERATE", "PASS"),
        ({"blind_text_stance": "unclear"}, "PLAN_GENERATE", "REVISE_TEXT_ONLY"),
        ({"factual_score": 3}, "RETRIEVE_DISPLAY", "REVISE_TEXT_ONLY"),
        ({"factual_violations": ["date"]}, "PLAN_GENERATE", "REVISE_TEXT_ONLY"),
        ({"relevance_ok": False}, "PLAN_GENERATE", "REVISE_TEXT_ONLY"),
        ({"language_ok": False}, "PLAN_GENERATE", "REVISE_TEXT_ONLY"),
        ({"coord_score": 2}, "PLAN_GENERATE", "REVISE_MEDIA_ONLY"),
        ({"blind_media_stance": "irrelevant"}, "PLAN_GENERATE", "REVISE_MEDIA_ONLY"),
        ({"media_quality_ok": False}, "RETRIEVE_DISPLAY", "FALLBACK_TO_GENERATE"),
        ({"blind_media_stance": "oppose"}, "RETRIEVE_DISPLAY", "FALLBACK_TO_GENERATE"),
        ({"factual_score": 1, "coord_score": 2}, "PLAN_GENERATE", "FALLBACK_TO_GENERATE"),
    ],
)
def test_decisions(changes, route, action):
    assert decide_action(evaluation(**changes), "support", route).action == action
