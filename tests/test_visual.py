import json
from unittest.mock import Mock

import pytest

from agents.candidates import Caption, Match, Specificity, select
from agents.visual_evidence import cue_prompt, visual_evidence
from config import Config
from schemas.dataset_io import KBMediaItem
from scripts.demo import demo
from scripts.run_eaig import run_pair
from scripts.specificity import assess

from .test_isolation_and_routing import sample


def test_filter_separates_reference_and_display():
    s = sample()

    def image(i, **kwargs):
        return KBMediaItem(
            **(
                dict(
                    media_id=i,
                    record_id=i,
                    event_id=s.event_id,
                    media_type="image",
                    media_path="file.png",
                    visual_caption="desk " + i,
                    parent_text="secret",
                    ocr_text="unknown",
                )
                | kwargs
            )
        )

    rejected = image("rejected")
    pool = [
        image("bad"),
        image("other", event_id="another"),
        rejected,
        image("sibling", record_id="rejected"),
        image("contrary", stance_by_proposition={s.proposition: "oppose"}),
        image("ad", tags=["advertisement"]),
        image("allowed", tags=["watermark"]),
    ]
    cues = visual_evidence(s, pool, rejected)
    assert cues == [{"media_id": "allowed", "caption": "desk allowed"}]
    assert "secret" not in cue_prompt(cues) and "unknown" not in cue_prompt(cues)


def test_real_selection_with_stub(monkeypatch, tmp_path):
    clip = Mock()
    clip.encode.side_effect = [(0.2, [1.0, 0.0]), (0.9, [1.0, 0.0])]
    monkeypatch.setattr("agents.candidates.load_clip", lambda path: clip)
    chat = Mock(cfg=Config.load(mock_media=False, mock_llm=False))
    chat.ask.side_effect = [
        Caption(caption="irrelevant"),
        Match(target=False, stance=False),
        Match(target=False, stance=False),
        Caption(caption="bus"),
        Match(target=True, stance=True),
        Match(target=True, stance=True),
        Specificity(level=2, evidence="stop request"),
    ]
    paths = {1: tmp_path / "1.png", 2: tmp_path / "2.png"}
    winner, r = select(chat, sample(), "hidden comment", paths)
    assert winner == 2 and r["specificity"]["level"] == 2
    prompt = chat.ask.call_args.args[0]
    assert "hidden comment" not in prompt and "support" not in prompt
    assert chat.ask.call_args.kwargs["image"] == paths[2]


def test_synthetic_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr("socket.socket.connect", Mock(side_effect=AssertionError))
    out = tmp_path / "outputs" / "sample"
    rows = demo(out)
    assert len(rows) == 4
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["text"] == b["text"] and a["scores"] is None
        assert not a["reference_ids"] and b["reference_ids"] == ["desks"]
        assert "桌面左上角" not in a["prompts"][2] and "桌面左上角" in b["prompts"][2]

    def ids(mode):
        path = out / mode / "generation/library_oppose.json"
        return json.loads(path.read_text())["rounds"][0]["reference_ids"]

    assert ids("full_adaptive") == ["desks"] and not ids("always_generate")
    cfg = Config.load()
    report = assess(out / "fixture", out, "full_adaptive", cfg)
    assert report["counts"] == {"offline": 1, "placeholder": 1} and report["mean"] is None
    with pytest.raises(ValueError):
        run_pair(cfg, out / "fixture", out / "predictions_zero_shot.jsonl", out / "paired", 9)
    with pytest.raises(ValueError):
        run_pair(cfg, out / "fixture", out / "predictions_zero_shot.jsonl", out / "new", 3, True)
