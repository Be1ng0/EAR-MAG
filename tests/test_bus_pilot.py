import json

import pytest

from schemas.prediction_io import MODES
from scripts.build_bus_pilot import clean, near_text
from scripts.bus_evidence import DATA, EXP, main
from scripts.validate_outputs import validate


def test_holdout_matching():
    original = "杭州市区公交将实行响应式停靠，乘客需要提前发出下车信号"
    normal = clean(original)
    assert near_text(clean("#微博#" + original + "。https://example.test"), normal) == 1
    assert near_text(normal, clean(original.replace("将", "要"))) >= 0.9
    assert near_text(clean("公交"), clean("杭州公交")) == 0
    assert near_text("", "") == 0


@pytest.mark.skipif(
    not (EXP / "predictions_full_adaptive.jsonl").exists(), reason="pilot output not built"
)
def test_offline_bus(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("External connections forbidden")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    for mode in MODES:
        predictions = validate(DATA, EXP, mode)
        assert len(predictions) == 2
        assert all(
            r.runtime_meta.total_tokens == 0 and not r.output.video_path for r in predictions.values()
        )
    main()
    rows = json.loads((EXP / "evidence.json").read_text())
    assert {r["stance"] for r in rows} == {"support", "oppose"}
    for row in rows:
        assert row["image"] in row["focused"]["media"]
        assert row["image"] not in row["exclusion_test"]["new_image_ids"]
        assert all(c["id"] in row["focused"]["matched"] for c in row["comments"])
        assert row["comments"][0]["id"] not in row["exclusion_test"]["new_text_ids"]
    assert (EXP / "杭州公交_正反立场对照.html").read_text().count("data:image/jpeg;base64,") == 2
