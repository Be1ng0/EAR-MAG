import json
from unittest.mock import Mock

import pytest
from PIL import Image

from agents.blind_critic import DirectBlindCritic
from agents.executor import MediaAnchoredWriter
from backends.llm_vlm import Chat
from backends.t2i_engine import T2IEngine
from config import Config
from pipeline.orchestrator import Pipeline
from schemas.dataset_io import KBMediaItem
from schemas.prediction_io import MODES
from scripts.export_blind_eval import export
from scripts.run_batch import run
from scripts.validate_outputs import summarize, validate

from .test_isolation_and_routing import evaluation, sample


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    exp = tmp_path / "outputs/demo"
    kb = data / "internal_media_kb"
    kb.mkdir(parents=True)
    (data / "eval_dataset.jsonl").write_text(sample().model_dump_json() + "\n")
    (data / "human_reference.jsonl").write_text(
        json.dumps(
            dict(sample_id="s1", record_id="bad", text="@reader Human reference https://example.com")
        )
    )
    (kb / "kb_text.jsonl").touch()
    Image.new("RGB", (80, 90), "blue").save(kb / "image.jpg")
    image = KBMediaItem(
        record_id="ok",
        event_id="e",
        media_type="image",
        media_id="x",
        media_path="image.jpg",
        visual_caption="bus",
    )
    (kb / "kb_media.jsonl").write_text(image.model_dump_json())
    return data, exp


def test_batch_resume_and_export(dataset):
    data, exp = dataset
    cfg = Config.load(enable_video=False)
    for mode in MODES:
        assert run(cfg, data, exp, mode) == 0
        path = exp / f"predictions_{mode}.jsonl"
        before = path.read_bytes()
        path.write_bytes(before + b'{"sample')
        assert run(cfg, data, exp, mode) == 0
        assert path.read_bytes() == before and path.with_suffix(".partial").exists()
        row = validate(data, exp, mode)["s1"]
        assert not row.output.video_path
    with pytest.raises(ValueError, match="exp_name"):
        run(Config.load(enable_video=True), data, exp, "full_adaptive")
    export(data, exp, data / "human_reference.jsonl", 7)
    public = exp / "blind/public"
    content = (public / "items.jsonl").read_text()
    assert len(content.splitlines()) == 5
    assert not any(
        k in content for k in ["sample_id", "method", 'stance"', "@reader", "https://", *MODES]
    )
    assert not (public / "private_key.jsonl").exists()
    assert all(
        (public / row["image"]).exists() for row in map(json.loads, content.splitlines()) if row["image"]
    )


def test_retrieval_conflict_and_blind_fields(dataset, monkeypatch):
    data, exp = dataset
    pipeline = Pipeline(Config.load(), data, exp, "full_adaptive")
    blind = Mock(side_effect=[evaluation(blind_media_stance="oppose"), evaluation()])
    monkeypatch.setattr(DirectBlindCritic, "blind_evaluate", blind)
    row = pipeline.run_sample(sample())
    for call in blind.call_args_list:
        assert not call.args
        assert set(call.kwargs) == {"background", "proposition", "language", "text", "image_path"}
    assert blind.call_args_list[0].kwargs["text"] == blind.call_args_list[1].kwargs["text"]
    assert row.routing_telemetry.fallback_reason == "retrieved_image_stance_conflict"
    assert row.output.image_source == "generated" and not row.routing_telemetry.selected_kb_image_id
    assert summarize([row])["repaired"] == 1
    row.trace.critic_history[-1].factual_score = 2
    assert summarize([row])["repaired"] == 0


def test_best_snapshot_and_skip_video(dataset, monkeypatch):
    data, exp = dataset
    pipeline = Pipeline(Config.load(enable_video=True), data, exp, "always_generate")
    painted = []

    def paint(self, prompt, path, neg):
        painted.append(path)
        Image.new("RGB", (20, 20), "red" if len(painted) == 1 else "blue").save(path)
        return path

    monkeypatch.setattr(T2IEngine, "generate", paint)
    monkeypatch.setattr(
        DirectBlindCritic,
        "blind_evaluate",
        Mock(side_effect=[evaluation(media_quality_ok=False), evaluation(relevance_ok=False)]),
    )
    row = pipeline.run_sample(sample())
    assert not row.output.video_path and len(painted) == 2
    assert row.trace.critic_history[0].selected
    with Image.open(exp.parent.parent / row.output.image_path) as im:
        assert im.getpixel((0, 0)) == (255, 0, 0)


def test_text_only_no_redraw(dataset, monkeypatch):
    data, exp = dataset
    pipeline = Pipeline(Config.load(), data, exp, "full_adaptive")
    monkeypatch.setattr(
        DirectBlindCritic,
        "blind_evaluate",
        Mock(side_effect=[evaluation(factual_score=2), evaluation()]),
    )
    monkeypatch.setattr(
        MediaAnchoredWriter, "write_media_anchored", Mock(side_effect=["initial", "revised"])
    )
    monkeypatch.setattr(T2IEngine, "generate", Mock(side_effect=AssertionError))
    row = pipeline.run_sample(sample())
    assert row.output.text == "revised" and row.output.image_source == "retrieved"


def test_empty_retrieval(dataset):
    data, exp = dataset
    (data / "internal_media_kb/kb_media.jsonl").write_text("")
    row = Pipeline(Config.load(enable_video=True), data, exp, "pure_retrieval").run_sample(sample())
    assert row.output.image_source == row.output.video_source == "none"


def test_audit_rejects_leaked_parent(dataset):
    data, exp = dataset
    run(Config.load(), data, exp, "pure_retrieval")
    path = data / "internal_media_kb/kb_media.jsonl"
    path.write_text(path.read_text().replace('"ok"', '"bad"'))
    with pytest.raises(ValueError, match="Isolation"):
        validate(data, exp, "pure_retrieval")


def test_real_prompt_chain_with_stub(dataset, monkeypatch):
    data, exp = dataset
    stages = []

    def ask(self, prompt, schema, image=None, check=None):
        stages.append(schema.__name__)
        raw = {
            "Parsed": dict(
                atomic_facts=["A bus trial", "invented"],
                forbidden_assumptions=["dates"],
                text_evidence_query="trial",
                visual_intent_query="bus",
                style_seed="direct",
            ),
            "Plan": dict(
                chosen_aspect="timing",
                supporting_points=["fewer stops"],
                image_route="PLAN_GENERATE",
                selected_media_id=None,
                route_reason="mechanism",
                visual_relation="mechanism",
                visual_concept="stops",
            ),
            "Written": dict(text="I favor optional bus stops. " * 9),
            "Script": dict(
                image_prompt="An empty bus stop", negative_prompt="bad text", video_motion_prompt="Pan"
            ),
            "BlindEval": evaluation().model_dump(),
        }[schema.__name__]
        if image:
            assert image.is_file() and "timing" not in prompt and "指定立场" not in prompt
        assert "invented" not in prompt
        obj = schema.model_validate(raw)
        if check:
            check(obj)
        return obj

    monkeypatch.setattr(Chat, "ask", ask)
    row = Pipeline(Config.load(mock_llm=False), data, exp, "full_adaptive").run_sample(sample())
    assert (
        stages == ["Parsed", "Plan", "Written", "Script", "BlindEval"]
        and row.routing_telemetry.internal_critic_passed
    )


def test_last_round_does_not_generate(dataset, monkeypatch):
    data, exp = dataset
    pipeline = Pipeline(Config.load(max_reflection_rounds=1), data, exp, "full_adaptive")
    monkeypatch.setattr(
        DirectBlindCritic, "blind_evaluate", Mock(return_value=evaluation(blind_media_stance="oppose"))
    )
    monkeypatch.setattr(T2IEngine, "generate", Mock(side_effect=AssertionError))
    row = pipeline.run_sample(sample())
    assert row.output.image_source == "retrieved" and row.output.video_path is None
    assert not row.routing_telemetry.fallback_triggered and len(row.trace.critic_history) == 1


def test_web_isolation_and_provenance(dataset, monkeypatch):
    data, exp = dataset

    def response(*args):
        fields = dict(
            record_type="comment_arg", language="en", source_url="https://example.test", text="bus stops"
        )
        return {
            "media": [],
            "texts": [
                fields | dict(record_id=rid, event_id=event)
                for rid, event in [("bad", "e"), ("foreign", "different"), ("safe", "e")]
            ],
        }

    monkeypatch.setattr("retriever.web_search.post", response)
    cfg = Config.load(enable_web_search=True, enable_video=False)
    run(cfg, data, exp, "full_adaptive")
    row = validate(data, exp, "full_adaptive")["s1"]
    assert row.trace.retrieved_text_ids == ["safe"]
    assert "example.test" in (exp / "full_adaptive/sources/s1.json").read_text()
    row = Pipeline(cfg, data, exp, "always_generate").run_sample(sample())
    assert not row.trace.retrieved_text_ids


def test_retry_only_failed_samples(dataset, monkeypatch):
    data, exp = dataset
    actual = Pipeline.run_sample
    calls = []

    def transient(self, s):
        calls.append(s.sample_id)
        if len(calls) == 1:
            raise TimeoutError
        return actual(self, s)

    monkeypatch.setattr(Pipeline, "run_sample", transient)
    monkeypatch.setattr("scripts.run_batch.time.sleep", lambda delay: None)
    cfg = Config.load(enable_video=False)
    assert run(cfg, data, exp, "zero_shot") == 0
    assert calls == ["s1", "s1"] and len(validate(data, exp, "zero_shot")) == 1
