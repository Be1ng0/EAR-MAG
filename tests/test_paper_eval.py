import json

import pytest

from config import Config
from pipeline.orchestrator import check_batch
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import EvalSample, IsolationMeta, KBTextItem


def test_blocked_urls_survive_changed_ids():
    guard = IsolationFilter(
        IsolationMeta(
            blocked_record_ids=[],
            blocked_image_ids=[],
            blocked_source_urls=["https://example.org/post"],
            blocked_media_source_urls=["https://example.org/image"],
        )
    )
    for name in ("post", "image", "other"):
        row = KBTextItem(
            record_id="new",
            event_id="event",
            text="text",
            language="en",
            record_type="comment_arg",
            source_url=f"https://example.org/{name}#fragment",
        )
        assert guard.allows(row) == (name == "other")


def test_missing_kb_preflight(tmp_path):
    (tmp_path / "batch.json").write_text(json.dumps({"kb_ready": False}))
    live = Config.load(mock_llm=False, mock_media=False)
    check_batch(tmp_path, live, "zero_shot")
    check_batch(tmp_path, Config.load(), "all")
    for mode in ("all", "full_adaptive", "pure_retrieval", "always_generate"):
        with pytest.raises(ValueError, match="独立检索库"):
            check_batch(tmp_path, live, mode)


@pytest.mark.parametrize(
    "background, claim, expected",
    [
        ("2026 年，iPhone Duo 进入量产。", "苹果应调整定价。", "zh"),
        ("2026 — COP31 opened today.", "Funding should increase.", "en"),
        ("2026...", "AI短剧能降低成本。", "zh"),
    ],
)
def test_language_from_prefix(background, claim, expected):
    fields = dict(
        sample_id="task",
        event_id="event",
        subset="imbalanced_probe",
        proposition=claim,
        stance="support",
        background={"summary": background, "known_facts": []},
        isolation_meta={"blocked_record_ids": [], "blocked_image_ids": []},
    )
    sample = EvalSample(**fields)
    assert sample.language == expected
    assert "language" not in sample.model_dump()
    wrong = "zh" if expected == "en" else "en"
    assert EvalSample(**fields, language=wrong).language == expected
