import pytest

from config import ROOT, Config
from schemas.dataset_io import EvalSample, read_rows
from scripts.eval_event_metrics import build_prompt, select_stratified_samples, summarize
from scripts.event_pairs import choose, pairs
from scripts.run_batch import run


def row(sid, ec, es):
    return {"sample_id": sid, "status": "rated",
            "rating": {"consistency_score": ec, "specificity_score": es}}


def test_dual_thresholds_and_missing():
    rows = [row("a", 3, 2), row("b", 3, 3), row("c", 1, 3), {"status": "missing"}]
    summary = summarize({"m": rows}, ["m"])["m"]
    assert summary["dual_pass_pct"] == 66.7
    assert summary["strict_gold_pct"] == 33.3
    assert summary["n_total"] == 4 and summary["n_rated"] == 3


def test_matched_cases():
    rows = [row("z", 3, 3), row("a", 3, 1), row("b", 1, 2), row("c", 1, 1)]
    assert choose(rows) == ["a", "b", "c"]
    assert choose(rows[:3]) == ["a", "b", "z"]
    assert pairs([0, 0])["interval"] == [0, 0]


def test_blinding_and_selection(tmp_path):
    data = ROOT / "data/mock"
    samples = list(read_rows(data / "eval_dataset.jsonl", EvalSample))
    selection = select_stratified_samples(samples)
    assert len(selection) == len({s.event_id for s in samples})
    s = selection[0]
    assert build_prompt(s) == build_prompt(s.model_copy(update={"stance": "hidden", "sample_id": "hidden"}))
    with pytest.raises(ValueError, match="sample IDs"):
        run(Config.load(), data, tmp_path, "full_adaptive", sample_ids=["bad-id"])


@pytest.mark.parametrize("ec,es,action", [(3, 1, "REVISE_MEDIA_ONLY"), (1, 2, "REVISE_MEDIA_ONLY"), (2, 2, "PASS")])
def test_event_review(ec, es, action):
    from agents.blind_critic import decide_action
    from tests.test_isolation_and_routing import evaluation

    blind = evaluation(event_consistency=ec, event_specificity=es)
    verdict = decide_action(blind, "support", "PLAN_GENERATE")
    assert verdict.action == action
    assert not verdict.text_needs_fix
    if action != "PASS":
        assert decide_action(blind, "support", "RETRIEVE_DISPLAY").action == "FALLBACK_TO_GENERATE"


def test_internal_critic_requires_both_scores_and_actionable_evidence():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from agents.blind_critic import DirectBlindCritic
    from tests.test_isolation_and_routing import evaluation

    chat = SimpleNamespace(cfg=Config.load(mock_llm=False), ask=Mock())
    critic = DirectBlindCritic(chat, event_review=True)
    s = next(iter(read_rows(ROOT / "data/mock/eval_dataset.jsonl", EvalSample)))
    critic.blind_evaluate(background=s.background, proposition=s.proposition, language=s.language,
                          text="Comment", image_path=ROOT / "dummy.png")
    check = chat.ask.call_args.kwargs["check"]
    with pytest.raises(ValueError, match="scores"):
        check(evaluation())
    with pytest.raises(ValueError, match="anchors"):
        check(evaluation(event_consistency=3, event_specificity=1))
    with pytest.raises(ValueError, match="conflicts"):
        check(evaluation(event_consistency=1, event_specificity=3))
    check(evaluation(event_consistency=3, event_specificity=1, missing_visual_anchors=["show action"]))
