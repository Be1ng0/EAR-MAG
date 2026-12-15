import json

import pytest

from config import ROOT
from scripts.eaig_pair import Candidate, prepare, rerank, score, variants

from .test_isolation_and_routing import sample


def candidate(slot, match, vector):
    return Candidate(
        slot=slot,
        clip_cosine=0.0,
        target_image=match,
        target_caption=match,
        stance_image=match,
        stance_caption=match,
        image_embedding=vector,
    )


def test_ranking():
    a, b = candidate(1, False, [1.0, 0.0]), candidate(2, True, [1.0, 0.0])
    assert rerank([a, b])[0]["slot"] == 2
    assert rerank([b, a])[0]["slot"] == 2
    assert rerank([a])[0]["rank_score"] == pytest.approx(1)
    c = candidate(3, True, [-1.0, 0.0])
    assert sum(r["rank_score"] for r in rerank([a, b, c])) == pytest.approx(1)
    with pytest.raises(ValueError):
        rerank([a, a])
    with pytest.raises(ValueError):
        rerank([candidate(4, True, [0.0, 0.0])])


def test_budget():
    assert [r["slot"] for r in variants(sample(), "fixed", 3)] == [2, 3, 8]
    slots = variants(sample(), "fixed", 9)
    assert len(slots) == 9 and sum(v["enhance"] for v in slots) == 4


@pytest.mark.skipif(not (ROOT / "data/bus_pilot").exists(), reason="pilot data not installed")
def test_paired_inputs(tmp_path):
    plans = list(
        prepare(ROOT / "data/bus_pilot", ROOT / "outputs/bus_pilot/predictions_zero_shot.jsonl", {}, 3)
    )
    for a, b in zip(plans[::2], plans[1::2], strict=True):
        assert a["slots"] == b["slots"] and a["background"] == b["background"]
        assert not a["visual_evidence"] and b["visual_evidence"]
        assert "visual_query" not in a and "IMG_" not in json.dumps(a)
    f = tmp_path / "ratings.jsonl"
    f.write_text("")
    with pytest.raises(ValueError):
        list(score(plans, f))
    f.write_text(
        "".join(
            json.dumps(
                dict(
                    sample_id=p["sample_id"],
                    arm=p["arm"],
                    candidates=[candidate(i, i == 8, [1.0, 0.0]).model_dump() for i in (2, 3, 8)],
                )
            )
            + "\n"
            for p in plans
        )
    )
    assert [r["winner"] for r in score(plans, f)] == [8] * 4
