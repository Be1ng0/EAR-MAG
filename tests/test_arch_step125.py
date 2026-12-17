import json
import re
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from pydantic import TypeAdapter

from agents.blind_critic import DirectBlindCritic, decide_action, diagnose_error_sources
from agents.executor import CoModalExecutor, Draft, Script, Written
from agents.parser import ConstraintQueryParser, Parsed
from agents.strategist_router import Plan
from config import ROOT, Config
from retriever import internal_kb
from retriever.internal_kb import Bundle, StrictIsolatedRetriever
from schemas.dataset_io import KBMediaItem
from scripts.demo import fixture
from scripts.run_batch import run
from scripts.validate_outputs import validate

from .test_isolation_and_routing import evaluation, sample


@pytest.mark.parametrize("aspect_hint", ["boarding access", None])
def test_mock_parser_grounds_stance_before_visual_query(aspect_hint):
    facts = ["The bus trial uses two stops", "Passengers register before boarding"]
    event = sample(
        aspect_hint=aspect_hint,
        stance="oppose",
        background={"summary": "A bus trial", "known_facts": facts},
    )
    parser = ConstraintQueryParser(SimpleNamespace(cfg=Config.load()))
    parsed = parser.run(event, [])
    assert parsed == parser.run(event, [])
    assert parsed.stance_aspect == (aspect_hint or f"{facts[0]} (Case against {event.proposition})")
    assert len(parsed.stance_arguments) == 2
    assert all(fact in argument for fact, argument in zip(facts, parsed.stance_arguments))
    assert parsed.stance_aspect in parsed.visual_intent_query
    assert parsed.stance_aspect in parsed.text_evidence_query


def test_parser_template_and_legacy_stage_payloads():
    template = (ROOT / "prompts/01_parser.txt").read_text()
    assert set(re.findall(r"\{(\w+)\}", template)) == {
        "summary",
        "known_facts",
        "proposition",
        "stance",
        "aspect_hint",
        "target_modality",
        "style",
        "examples",
    }
    fields = [
        "atomic_facts",
        "forbidden_assumptions",
        "stance_aspect",
        "stance_arguments",
        "text_evidence_query",
        "visual_intent_query",
    ]
    assert [template.index(field) for field in fields] == sorted(
        template.index(field) for field in fields
    )
    parsed = Parsed.model_validate_json(
        '{"atomic_facts":["A bus trial"],"forbidden_assumptions":[],"text_evidence_query":"bus",'
        '"visual_intent_query":"bus stop","style_seed":"plain"}'
    )
    assert parsed.stance_aspect is None and parsed.stance_arguments == []
    bundle = TypeAdapter(Bundle).validate_json(
        '{"texts":[],"images":[],"videos":[],"leakage_check_passed":true}'
    )
    assert bundle.image_scores == {} and bundle.visual_scorer == "lexical"


@pytest.fixture
def image_kb(tmp_path):
    rows = [
        KBMediaItem(
            media_id=mid,
            record_id=record,
            event_id=event,
            media_type=kind,
            media_path=f"{mid}.dat",
            visual_caption=caption,
            parent_video_id=parent,
        )
        for mid, record, event, kind, caption, parent in [
            ("lexical", "r1", "e", "image", "bus boarding", None),
            ("visual", "r2", "e", "image", "depot", None),
            ("foreign", "r3", "other", "image", "bus boarding", None),
            ("i", "r4", "e", "image", "bus boarding", None),
            ("blocked_record", "bad", "e", "image", "bus boarding", None),
            ("frame", "r5", "e", "video_keyframe", "bus boarding", "v"),
            ("video", "r6", "e", "video", "bus boarding", None),
            ("missing", "r7", "e", "image", "bus boarding", None),
        ]
    ]
    for row in rows:
        if row.media_id != "missing":
            (tmp_path / row.media_path).touch()
    (tmp_path / "kb_media.jsonl").write_text("\n".join(row.model_dump_json() for row in rows))
    (tmp_path / "kb_text.jsonl").touch()
    return tmp_path


def test_visual_fusion_changes_image_ranking_after_isolation(image_kb):
    cfg = Config.load(visual_vector_weight=0.75)
    retriever = StrictIsolatedRetriever(image_kb, cfg)
    query = SimpleNamespace(
        text_evidence_query="bus", visual_intent_query="bus", stance_aspect="boarding"
    )
    lexical = retriever.retrieve(sample(), query)
    clip = SimpleNamespace(encode=Mock(side_effect=[(-2, []), (2, [])]))
    hybrid = retriever.retrieve(sample(), query, clip_scorer=clip)
    assert clip.encode.call_args_list == [
        call("bus boarding", image_kb / "lexical.dat"),
        call("bus boarding", image_kb / "visual.dat"),
    ]
    assert lexical.leakage_check_passed and hybrid.leakage_check_passed
    assert [item.media_id for item in lexical.images] == ["lexical", "visual"]
    assert lexical.visual_scorer == "lexical"
    assert lexical.image_scores == pytest.approx({"lexical": 1.0, "visual": 0.0})
    assert [item.media_id for item in hybrid.images] == ["visual", "lexical"]
    assert hybrid.visual_scorer == "clip_hybrid"
    assert hybrid.image_scores == pytest.approx({"visual": 0.75, "lexical": 0.25})
    assert [item.media_id for item in hybrid.videos] == ["video"]


def test_missing_clip_dependency_falls_back_and_mock_skips_loading(image_kb, monkeypatch):
    load = Mock(side_effect=ModuleNotFoundError("torch"))
    monkeypatch.setattr(internal_kb, "load_clip", load)
    legacy_query = SimpleNamespace(text_evidence_query="bus", visual_intent_query="bus boarding")
    cfg = Config.load(clip_dir=str(image_kb), enable_video=False, top_k_image=1)
    mock_bundle = StrictIsolatedRetriever(image_kb, cfg).retrieve(sample(), legacy_query)
    load.assert_not_called()
    real = StrictIsolatedRetriever(image_kb, cfg.model_copy(update={"mock_llm": False}))
    real_bundle = real.retrieve(sample(), legacy_query)
    load.assert_called_once_with(str(image_kb))
    assert real_bundle == mock_bundle
    assert real_bundle.leakage_check_passed and real_bundle.visual_scorer == "lexical"
    assert real_bundle.image_scores == pytest.approx({"lexical": 1.0})


@pytest.mark.parametrize("name", ["base.yaml", "openlux.yaml", "openlux_alt.yaml"])
def test_existing_configs_default_visual_weight(name):
    assert Config.load(ROOT / "configs" / name).visual_vector_weight == 0.35


@pytest.fixture
def joint_defect():
    return evaluation(
        relevance_ok=False,
        blind_text_stance="oppose",
        blind_media_stance="oppose",
        factual_violations=["invented ridership"],
        language_ok=False,
        media_quality_ok=False,
        coord_score=2,
    )


def test_error_sources_report_all_independent_defects(joint_defect):
    labels = [
        "text_off_topic",
        "text_stance_mismatch",
        "text_factual_violation",
        "text_language_mismatch",
        "media_stance_conflict",
        "media_quality_or_watermark",
        "cross_modal_mismatch",
    ]
    assert diagnose_error_sources(joint_defect, "support", "RETRIEVE_DISPLAY") == labels
    assert decide_action(joint_defect, "support", "PLAN_GENERATE").error_sources == labels
    irrelevant = joint_defect.model_copy(update={"blind_media_stance": "irrelevant"})
    assert diagnose_error_sources(irrelevant, "support", "PLAN_GENERATE") == (
        labels[:4] + ["media_irrelevant"] + labels[5:]
    )
    assert decide_action(evaluation(), "support", "PLAN_GENERATE").error_sources == []


def test_revision_labels_reach_both_model_prompts(tmp_path, joint_defect):
    event = sample(aspect_hint="boarding")
    cfg = Config.load(mock_llm=False)
    chat = SimpleNamespace(
        cfg=cfg,
        ask=Mock(
            side_effect=[
                Written(text="Revised text"),
                Script(
                    image_prompt="Bus at a stop",
                    negative_prompt="watermark",
                    video_motion_prompt="Slow pan",
                ),
            ]
        ),
    )
    executor = CoModalExecutor(chat, tmp_path, tmp_path)
    previous = Draft("Previous text", None)
    executor.t2i = SimpleNamespace(generate=Mock(return_value=tmp_path / "new.png"))
    parsed = ConstraintQueryParser(SimpleNamespace(cfg=Config.load())).run(event, [])
    plan = Plan(
        chosen_aspect="boarding",
        supporting_points=[],
        image_route="PLAN_GENERATE",
        selected_media_id=None,
        route_reason="testing",
        visual_relation=None,
        visual_concept="Bus at a stop",
    )
    verdict = decide_action(joint_defect, event.stance, plan.image_route)
    critique = SimpleNamespace(**joint_defect.model_dump(), **verdict.model_dump())
    text = executor.revise_text(event, parsed, plan, None, previous, critique)
    executor.revise_image(event, plan, text, 1, critique)
    assert chat.ask.call_count == 2
    for invocation in chat.ask.call_args_list:
        assert json.dumps(verdict.error_sources) in invocation.args[0]


def test_validate_outputs_accepts_legacy_and_exact_current_error_sources(
    tmp_path, monkeypatch, joint_defect
):
    data = fixture(tmp_path / "data")
    exp = tmp_path / "outputs/arch"
    mode = "always_generate"
    monkeypatch.setattr(DirectBlindCritic, "blind_evaluate", Mock(return_value=joint_defect))
    cfg = Config.load(enable_video=False, max_reflection_rounds=1)
    assert run(cfg, data, exp, mode) == 0
    path = exp / f"predictions_{mode}.jsonl"
    stored = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(validate(data, exp, mode)) == len(stored) == 2
    assert all(row["trace"]["critic_history"][0]["error_sources"] for row in stored)
    labels = stored[0]["trace"]["critic_history"][0].pop("error_sources")
    stored[1]["trace"]["critic_history"][0]["error_sources"] = []
    path.write_text("".join(json.dumps(row) + "\n" for row in stored))
    assert len(validate(data, exp, mode)) == len(stored)
    stored[0]["trace"]["critic_history"][0]["error_sources"] = labels[::-1]
    path.write_text("".join(json.dumps(row) + "\n" for row in stored))
    with pytest.raises(ValueError, match="verdict error_sources"):
        validate(data, exp, mode)
