import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import OpenAI
from PIL import Image

from agents.blind_critic import DirectBlindCritic, decide_action
from agents.candidates import Caption, Match, Specificity, select
from agents.executor import CoModalExecutor
from agents.ranking import Candidate, rerank
from agents.strategist_router import (
    Plan,
    StrategistRouter,
    can_direct_display,
    can_use_as_reference,
    eligible,
    watermark_level,
)
from agents.visual_evidence import VisualCue, visual_evidence
from backends.llm_vlm import Chat
from backends.t2i_engine import T2IEngine
from config import Config
from pipeline.orchestrator import Pipeline
from retriever.internal_kb import Bundle
from schemas.dataset_io import EventBackground, KBMediaItem
from scripts.run_batch import run
from scripts.validate_outputs import audit_history, validate

from .test_isolation_and_routing import evaluation, sample


def _media(mid, *, record_id=None, event_id="e", caption=None, tags=(), stance=None, path="img.jpg"):
    return KBMediaItem(
        media_id=mid,
        record_id=record_id or mid,
        event_id=event_id,
        media_type="image",
        media_path=path,
        visual_caption=caption if caption is not None else f"bus stop scene {mid}",
        tags=list(tags),
        stance_by_proposition=stance or {},
    )


def _parsed():
    return SimpleNamespace(
        model_dump=lambda: dict(
            atomic_facts=["A bus trial"],
            forbidden_assumptions=["dates"],
            text_evidence_query="bus",
            visual_intent_query="bus",
            style_seed="direct",
        )
    )


def test_watermark_grading_and_display_vs_reference():
    s = sample()
    assert watermark_level([]) == "none"
    assert watermark_level(["Minor_Watermark"]) == "minor_watermark"
    assert watermark_level(["moderate_watermark"]) == "moderate_watermark"
    assert watermark_level(["watermark"]) == "moderate_watermark"
    assert watermark_level(["minor_watermark", "severe_watermark"]) == "severe_watermark"

    clean = _media("clean", tags=["neutral"])
    minor = _media("minor", tags=["minor_watermark"])
    moderate = _media("moderate", tags=["moderate_watermark"])
    legacy = _media("legacy", tags=["watermark"])
    severe = _media("severe", tags=["severe_watermark"])
    ad = _media("ad", tags=["advertisement"])
    unusable = _media("unusable", tags=["unusable"])
    conflict_item = _media("conflict", stance={s.proposition: "oppose"})

    pool = [clean, minor, moderate, legacy, severe, ad, unusable, conflict_item]
    assert [r.media_id for r in eligible(pool, s)] == ["clean", "minor"]
    assert can_direct_display(clean, s) and can_direct_display(minor, s)
    assert not can_direct_display(moderate, s) and not can_direct_display(legacy, s)
    assert not can_direct_display(severe, s) and not can_direct_display(conflict_item, s)

    assert can_use_as_reference(clean, s) and can_use_as_reference(minor, s)
    assert can_use_as_reference(moderate, s) and can_use_as_reference(legacy, s)
    assert not can_use_as_reference(severe, s)
    assert not can_use_as_reference(ad, s)
    assert not can_use_as_reference(unusable, s)
    assert not can_use_as_reference(conflict_item, s)

    cues = visual_evidence(s, pool, limit=10)
    assert [c["media_id"] for c in cues] == ["clean", "minor", "moderate", "legacy"]


def test_chat_ask_multi_images_and_role_routing(tmp_path):
    calls = []
    roles = []

    def make_client(role_name):
        def handler(req):
            roles.append(role_name)
            calls.append(json.loads(req.content))
            return httpx.Response(
                200,
                json={
                    "id": "1",
                    "model": "m",
                    "created": 1,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "content": '{"summary":"ok","known_facts":[]}',
                                "role": "assistant",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"total_tokens": 10, "prompt_tokens": 6, "completion_tokens": 4},
                },
            )

        return OpenAI(
            base_url="https://example.test/v1",
            api_key="test",
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    chat = Chat(Config.load())
    chat.clients = {"llm": make_client("llm"), "vlm": make_client("vlm")}
    imgs = []
    for i, color in enumerate(("red", "green", "blue"), 1):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (32, 32), color).save(p)
        imgs.append(p)

    # Empty images list stays on LLM role
    chat.ask("text only", EventBackground, images=[])
    assert roles[-1] == "llm"
    assert calls[-1]["model"] == chat.cfg.llm_model
    assert len(calls[-1]["messages"][1]["content"]) == 1

    # Multiple images attach in order and route to VLM
    chat.ask("multi vision", EventBackground, images=imgs)
    assert roles[-1] == "vlm"
    assert calls[-1]["model"] == chat.cfg.vlm_critic_model
    content = calls[-1]["messages"][1]["content"]
    assert len(content) == 4
    uris = [part["image_url"]["url"] for part in content[1:]]
    assert all(u.startswith("data:image/jpeg;base64,") for u in uris)
    assert len(set(uris)) == 3
    chat.close()


def test_router_three_way_mock_and_online_vlm(tmp_path):
    s = sample()
    for name, color in [("c1.jpg", "red"), ("c2.jpg", "green"), ("c3.jpg", "blue"), ("c4.jpg", "yellow")]:
        Image.new("RGB", (40, 40), color).save(tmp_path / name)

    # 1. Mock mode three-way consistency
    mock_router = StrategistRouter(Chat(Config.load(mock_llm=True)))
    b_display = Bundle(leakage_check_passed=True, images=[_media("c1", path="c1.jpg")])
    p_disp = mock_router.plan(s, _parsed(), b_display, True, kb_root=tmp_path)
    assert p_disp.image_route == "RETRIEVE_DISPLAY"
    assert p_disp.visual_decision == "direct_display"
    assert p_disp.selected_media_id == "c1" and p_disp.reference_media_ids == []

    b_ref_only = Bundle(
        leakage_check_passed=True,
        images=[_media("mod1", tags=["moderate_watermark"], path="c2.jpg")],
    )
    p_ref = mock_router.plan(s, _parsed(), b_ref_only, True, kb_root=tmp_path)
    assert p_ref.image_route == "PLAN_GENERATE"
    assert p_ref.visual_decision == "reference_guided"
    assert p_ref.reference_media_ids == ["mod1"]

    b_severe_only = Bundle(
        leakage_check_passed=True,
        images=[_media("sev1", tags=["severe_watermark"], path="c3.jpg")],
    )
    p_text = mock_router.plan(s, _parsed(), b_severe_only, True, kb_root=tmp_path)
    assert p_text.image_route == "PLAN_GENERATE"
    assert p_text.visual_decision == "text_only_generate"
    assert p_text.reference_media_ids == []

    # 2. Online mode: sends at most 3 real images to VLM and validates three-way check()
    captured = {}

    def fake_ask(prompt, schema, image=None, check=None, images=None):
        captured["images"] = images
        captured["prompt"] = prompt
        # Verify invalid combinations are rejected by check()
        bad_plans = [
            Plan(
                chosen_aspect="stops",
                supporting_points=["p"],
                image_route="PLAN_GENERATE",
                selected_media_id=None,
                route_reason="bad ref",
                visual_relation="mechanism",
                visual_concept="bus stop diagram",
                visual_decision="reference_guided",
                reference_media_ids=[],
            ),
            Plan(
                chosen_aspect="stops",
                supporting_points=["p"],
                image_route="PLAN_GENERATE",
                selected_media_id=None,
                route_reason="severe ref",
                visual_relation="mechanism",
                visual_concept="bus stop diagram",
                visual_decision="reference_guided",
                reference_media_ids=["sev1"],
            ),
            Plan(
                chosen_aspect="stops",
                supporting_points=["p"],
                image_route="PLAN_GENERATE",
                selected_media_id=None,
                route_reason="text only with ref",
                visual_relation="mechanism",
                visual_concept="bus stop diagram",
                visual_decision="text_only_generate",
                reference_media_ids=["c2"],
            ),
            Plan(
                chosen_aspect="stops",
                supporting_points=["p"],
                image_route="RETRIEVE_DISPLAY",
                selected_media_id="c2",  # moderate_watermark cannot direct display
                route_reason="bad display",
                visual_relation=None,
                visual_concept=None,
                visual_decision="direct_display",
                reference_media_ids=[],
            ),
        ]
        for bad in bad_plans:
            with pytest.raises(ValueError):
                check(bad)
        good = Plan(
            chosen_aspect="stops",
            supporting_points=["p"],
            image_route="PLAN_GENERATE",
            selected_media_id=None,
            route_reason="use moderate watermark image as structural reference",
            visual_relation="scene",
            visual_concept="bus stop sign and waiting commuters",
            visual_decision="reference_guided",
            reference_media_ids=["c2"],
        )
        check(good)
        return good

    online_chat = SimpleNamespace(cfg=Config.load(mock_llm=False), ask=fake_ask)
    online_router = StrategistRouter(online_chat)
    bundle_four = Bundle(
        leakage_check_passed=True,
        images=[
            _media("c1", path="c1.jpg"),
            _media("c2", tags=["moderate_watermark"], path="c2.jpg"),
            _media("c3", tags=["minor_watermark"], path="c3.jpg"),
            _media("c4", path="c4.jpg"),
            _media("sev1", tags=["severe_watermark"], path="c4.jpg"),
        ],
    )
    plan = online_router.plan(s, _parsed(), bundle_four, True, kb_root=tmp_path)
    assert len(captured["images"]) == 3
    assert [p.name for p in captured["images"]] == ["c1.jpg", "c3.jpg", "c4.jpg"]
    assert plan.visual_decision == "reference_guided" and plan.reference_media_ids == ["c2"]

    # Calling without kb_root stays backward compatible (no images passed)
    captured.clear()
    online_router.plan(s, _parsed(), bundle_four, True)
    assert captured["images"] is None


def test_visual_evidence_preferred_relevance_and_vlm(tmp_path):
    s = sample()
    Image.new("RGB", (40, 40), "blue").save(tmp_path / "ref.jpg")

    rejected = _media("rej", record_id="rec_rej", caption="bus stop rejected")
    pool = [
        _media("bad", record_id="bad", caption="bus stop leaked"),  # blocked_record_ids
        _media("rej_sib", record_id="rec_rej", caption="bus stop sibling"),
        _media("sev", tags=["severe_watermark"], caption="bus stop severe watermark"),
        _media("cat", caption="a fluffy orange cat sleeping on green grass"),
        _media("bus1", tags=["moderate_watermark"], caption="bus stop bench", path="ref.jpg"),
        _media("bus2", tags=["minor_watermark"], caption="bus stop route map", path="ref.jpg"),
    ]

    # 1. Preferred ordering + strict security/watermark/rejected checks + relevance drop of unrelated cat
    cues = visual_evidence(
        s,
        pool,
        rejected=rejected,
        limit=3,
        preferred_ids=["bad", "rej_sib", "sev", "bus2", "bus1"],
        aspect="optional bus stop timing",
    )
    assert [c["media_id"] for c in cues] == ["bus2", "bus1"]

    # 2. Completely unrelated pool with explicit aspect returns empty rather than forcing noise
    unrelated_only = [_media("cat", caption="a fluffy orange cat sleeping on green grass")]
    assert visual_evidence(s, unrelated_only, aspect="optional bus stop timing") == []

    # 3. Non-mock VLM visual cue extraction
    vlm_calls = []

    def fake_ask(prompt, schema, image=None):
        vlm_calls.append((schema, image, prompt))
        return VisualCue(
            subjects=["commuter"],
            objects=["bus stop pole", "bench"],
            actions=["waiting"],
            spatial_relations="bench next to pole on sidewalk",
            summary="A commuter waits beside a bus stop pole and wooden bench @ignored https://x.test",
        )

    chat = SimpleNamespace(cfg=Config.load(mock_llm=False), ask=fake_ask)
    vlm_cues = visual_evidence(
        s,
        pool,
        rejected=rejected,
        limit=1,
        preferred_ids=["bus1"],
        aspect="waiting time at stops",
        chat=chat,
        kb_root=tmp_path,
    )
    assert len(vlm_calls) == 1
    assert vlm_calls[0][0] is VisualCue and vlm_calls[0][1] == (tmp_path / "ref.jpg").resolve()
    assert vlm_cues == [
        {"media_id": "bus1", "caption": "A commuter waits beside a bus stop pole and wooden bench"}
    ]

    # 4. Executor skips cue extraction when plan chooses text_only_generate
    exec_chat = Chat(Config.load(mock_llm=True))
    executor = CoModalExecutor(exec_chat, tmp_path, tmp_path, adaptive=True)
    text_only_plan = Plan(
        chosen_aspect="timing",
        supporting_points=["fewer stops"],
        image_route="PLAN_GENERATE",
        selected_media_id=None,
        route_reason="no useful refs",
        visual_relation="mechanism",
        visual_concept="simple bus stop flow",
        visual_decision="text_only_generate",
        reference_media_ids=[],
    )
    executor.generate_text_and_image(
        s, _parsed(), Bundle(leakage_check_passed=True, images=pool), text_only_plan
    )
    assert executor.cues == []


def test_neutral_candidate_scoring_and_selection(monkeypatch, tmp_path):
    # 1. Direct rerank scoring: aligned(1.0) > neutral(0.8) > conflict(0.0)
    c_conflict = Candidate(
        slot=1,
        clip_cosine=0.5,
        target_image=True,
        target_caption=True,
        stance_image=False,
        stance_caption=False,
        stance_relation="conflict",
        image_embedding=[1.0, 0.0],
    )
    c_neutral = Candidate(
        slot=2,
        clip_cosine=0.5,
        target_image=True,
        target_caption=True,
        stance_image=False,  # Even if legacy bool is False, stance_relation="neutral" gives 0.8
        stance_caption=False,
        stance_relation="neutral",
        image_embedding=[1.0, 0.0],
    )
    c_aligned = Candidate(
        slot=3,
        clip_cosine=0.5,
        target_image=True,
        target_caption=True,
        stance_image=True,
        stance_caption=True,
        stance_relation="aligned",
        image_embedding=[1.0, 0.0],
    )
    ranked = rerank([c_conflict, c_neutral, c_aligned])
    assert [r["slot"] for r in ranked] == [3, 2, 1]
    by_slot = {r["slot"]: r["quality"] for r in ranked}
    assert by_slot[3] == pytest.approx((0.75 + 1.0 + 1.0) / 3)
    assert by_slot[2] == pytest.approx((0.75 + 1.0 + 0.8) / 3)
    assert by_slot[1] == pytest.approx((0.75 + 1.0 + 0.0) / 3)

    # 2. Legacy Candidate without stance_relation keeps exact old formula
    legacy = Candidate(
        slot=4,
        clip_cosine=0.0,
        target_image=True,
        target_caption=False,
        stance_image=True,
        stance_caption=False,
        image_embedding=[0.0, 1.0],
    )
    assert rerank([legacy])[0]["quality"] == pytest.approx((0.5 + 0.5 + 0.5) / 3)

    # 3. End-to-end select() picks neutral cooperating image over conflicting image
    clip = Mock()
    clip.encode.side_effect = [(0.6, [1.0, 0.0]), (0.6, [1.0, 0.0])]
    monkeypatch.setattr("agents.candidates.load_clip", lambda path: clip)
    chat = Mock(cfg=Config.load(mock_media=False, mock_llm=False))
    chat.ask.side_effect = [
        Caption(caption="angry protest poster against bus change"),
        Match(target=True, stance=False, stance_relation="conflict"),
        Match(target=True, stance=False, stance_relation="conflict"),
        Caption(caption="clean city bus stop sign and schedule"),
        Match(target=True, stance=True, stance_relation="neutral"),
        Match(target=True, stance=True, stance_relation="neutral"),
        Specificity(level=2, evidence="bus stop sign"),
    ]
    paths = {1: tmp_path / "1.png", 2: tmp_path / "2.png"}
    winner, report = select(chat, sample(), "I favor optional stops.", paths)
    assert winner == 2
    assert report["scores"][0]["stance_relation"] == "conflict"
    assert report["scores"][1]["stance_relation"] == "neutral"


def _make_multi_image_dataset(tmp_path):
    data = tmp_path / "data"
    exp = tmp_path / "outputs/demo"
    kb = data / "internal_media_kb"
    kb.mkdir(parents=True)
    (data / "eval_dataset.jsonl").write_text(sample().model_dump_json() + "\n")
    (kb / "kb_text.jsonl").touch()
    for name, color in [("i1.jpg", "red"), ("i1_sib.jpg", "orange"), ("i_mod.jpg", "gray"), ("i2.jpg", "green")]:
        Image.new("RGB", (64, 64), color).save(kb / name)
    rows = [
        _media("i1", record_id="rec1", caption="bus stop first", path="i1.jpg"),
        _media("i1_sib", record_id="rec1", caption="bus stop sibling", path="i1_sib.jpg"),
        _media("i_mod", record_id="rec_mod", caption="bus stop watermarked", tags=["moderate_watermark"], path="i_mod.jpg"),
        _media("i2", record_id="rec2", caption="bus stop second", tags=["minor_watermark"], path="i2.jpg"),
    ]
    (kb / "kb_media.jsonl").write_text("\n".join(r.model_dump_json() for r in rows) + "\n")
    return data, exp


def test_switch_retrieved_image_before_fallback_and_audit(tmp_path, monkeypatch):
    data, exp = _make_multi_image_dataset(tmp_path)
    cfg = Config.load(enable_video=False, max_reflection_rounds=2)

    # Round 1 (i1) fails media quality -> skips i1_sib (same record_id) and i_mod (moderate_watermark) -> tries i2 -> PASS
    monkeypatch.setattr(
        DirectBlindCritic,
        "blind_evaluate",
        Mock(side_effect=[evaluation(media_quality_ok=False), evaluation()]),
    )
    monkeypatch.setattr(T2IEngine, "generate", Mock(side_effect=AssertionError("Should not generate")))

    assert run(cfg, data, exp, "full_adaptive") == 0
    row = validate(data, exp, "full_adaptive")["s1"]
    assert row.routing_telemetry.image_initial_route == "RETRIEVE_DISPLAY"
    assert row.routing_telemetry.image_final_route == "RETRIEVE_DISPLAY"
    assert row.routing_telemetry.selected_kb_image_id == "i2"
    assert not row.routing_telemetry.fallback_triggered
    assert row.routing_telemetry.fallback_reason is None
    assert row.routing_telemetry.internal_critic_passed
    assert [h.action for h in row.trace.critic_history] == ["SWITCH_RETRIEVED_IMAGE", "PASS"]
    assert row.trace.critic_history[0].reason == "retrieved_image_low_quality"


def test_switch_then_second_failure_falls_back_to_generate_and_audits(tmp_path, monkeypatch):
    data, exp = _make_multi_image_dataset(tmp_path)
    cfg = Config.load(enable_video=False, max_reflection_rounds=3)

    # Round 1 (i1): low quality -> SWITCH_RETRIEVED_IMAGE to i2
    # Round 2 (i2): low coordination -> FALLBACK_TO_GENERATE (with i_mod allowed as visual ref, i1/i2 excluded!)
    # Round 3 (generated): PASS
    monkeypatch.setattr(
        DirectBlindCritic,
        "blind_evaluate",
        Mock(
            side_effect=[
                evaluation(media_quality_ok=False),
                evaluation(coord_score=2),
                evaluation(),
            ]
        ),
    )
    assert run(cfg, data, exp, "full_adaptive") == 0
    row = validate(data, exp, "full_adaptive")["s1"]
    assert row.routing_telemetry.image_initial_route == "RETRIEVE_DISPLAY"
    assert row.routing_telemetry.image_final_route == "PLAN_GENERATE"
    assert row.routing_telemetry.fallback_triggered
    assert row.routing_telemetry.fallback_reason == "retrieved_image_low_coordination"
    assert row.routing_telemetry.internal_critic_passed
    assert row.output.image_source == "generated"
    assert [h.action for h in row.trace.critic_history] == [
        "SWITCH_RETRIEVED_IMAGE",
        "FALLBACK_TO_GENERATE",
        "PASS",
    ]
    assert [h.route for h in row.trace.critic_history] == [
        "RETRIEVE_DISPLAY",
        "RETRIEVE_DISPLAY",
        "PLAN_GENERATE",
    ]
    gen_log = json.loads((exp / "full_adaptive/generation/s1.json").read_text())
    ref_ids = gen_log["rounds"][0]["reference_ids"]
    assert "i1" not in ref_ids and "i1_sib" not in ref_ids and "i2" not in ref_ids
    assert ref_ids == ["i_mod"]


def test_refined_reasons_and_legacy_audit_compatibility(tmp_path, monkeypatch):
    assert decide_action(evaluation(media_quality_ok=False), "support", "RETRIEVE_DISPLAY").reason == "retrieved_image_low_quality"
    assert decide_action(evaluation(coord_score=2), "support", "RETRIEVE_DISPLAY").reason == "retrieved_image_low_coordination"
    assert decide_action(evaluation(blind_media_stance="irrelevant"), "support", "RETRIEVE_DISPLAY").reason == "retrieved_image_irrelevant"
    assert decide_action(evaluation(blind_media_stance="oppose"), "support", "RETRIEVE_DISPLAY").reason == "retrieved_image_stance_conflict"
    assert decide_action(evaluation(media_quality_ok=False), "support", "PLAN_GENERATE").reason == "generated_media_low_quality"
    assert decide_action(evaluation(factual_score=3), "support", "PLAN_GENERATE").reason == "text_factual_defect"
    assert decide_action(evaluation(blind_text_stance="unclear"), "support", "PLAN_GENERATE").reason == "text_stance_mismatch"
    assert decide_action(evaluation(relevance_ok=False), "support", "PLAN_GENERATE").reason == "text_off_topic"
    assert decide_action(evaluation(language_ok=False), "support", "PLAN_GENERATE").reason == "text_language_mismatch"

    # Legacy reason in historical prediction still passes audit_history
    data, exp = _make_multi_image_dataset(tmp_path)
    monkeypatch.setattr(
        DirectBlindCritic,
        "blind_evaluate",
        Mock(side_effect=[evaluation(factual_score=2), evaluation()]),
    )
    row = Pipeline(Config.load(enable_video=False), data, exp, "always_generate").run_sample(sample())
    row.trace.critic_history[0].reason = "text_stance_fact_or_relevance_defect"
    audit_history(row)
