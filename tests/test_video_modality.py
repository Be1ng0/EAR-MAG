import json
import shutil
import socket
from pathlib import Path

import pytest
from PIL import Image

from agents.executor import Written
from backends.i2v_engine import I2VEngine, check_video_meta, extract_video_frames
from baselines import scmapr_baseline as scmapr
from config import ROOT, Config
from schemas.dataset_io import EvalSample, read_rows
from scripts import (
    export_eval,
    run_baselines,
    run_batch,
    run_scmapr,
    validate_outputs,
)
from scripts import run_paper_deliverables as deliver

MOCK = ROOT / "data/mock"


def unexpected_call(*args, **kwargs):
    pytest.fail("Network access was attempted during offline tests")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", unexpected_call)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected_call)


@pytest.fixture
def scored_mock(tmp_path):
    data = tmp_path / "mock"
    shutil.copytree(MOCK, data)
    (data / "batch.json").write_text('{"kb_ready": true}', encoding="utf-8")
    index = {
        sample.sample_id: {"target_id": f"target_{i}"}
        for i, sample in enumerate(read_rows(data / "eval_dataset.jsonl", EvalSample))
    }
    scoring = tmp_path / "mock_scoring"
    scoring.mkdir()
    (scoring / "task_index.json").write_text(json.dumps(index), encoding="utf-8")
    return data, index


def test_video_config_constraints_and_openlux_video_yaml():
    cfg = Config.load(ROOT / "configs/openlux_video.yaml")
    assert cfg.target_modality == "video"
    assert cfg.enable_video is True
    assert 5 <= cfg.video_duration <= 10
    assert cfg.video_resolution == "720p"
    assert cfg.video_aspect_ratio == "16:9"
    assert cfg.t2v_model == "viduq2-turbo"

    with pytest.raises(ValueError):
        Config.load(ROOT / "configs/base.yaml", video_duration=3)
    with pytest.raises(ValueError):
        Config.load(ROOT / "configs/base.yaml", video_duration=12)
    with pytest.raises(ValueError):
        Config.load(ROOT / "configs/base.yaml", t2v_model="gpt-6.1-sol")


def test_i2v_engine_mock_t2v_ref2v_and_frame_extraction(tmp_path):
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        target_modality="video",
        mock_llm=True,
        mock_media=True,
        video_duration=5,
        video_resolution="720p",
        video_aspect_ratio="16:9",
    )
    engine = I2VEngine(cfg)

    t2v_path = engine.generate_t2v("Bus pulls up to curb as commuters board smoothly.", tmp_path / "t2v.mp4")
    dur, width, height = check_video_meta(t2v_path)
    assert 4.5 <= dur <= 5.5
    assert (width, height) == (1280, 720)

    frames = extract_video_frames(t2v_path, tmp_path / "frames", count=3)
    assert len(frames) == 3
    for frame in frames:
        assert frame.is_file()
        with Image.open(frame) as im:
            im.verify()

    ref_img = tmp_path / "ref.png"
    Image.new("RGB", (200, 300), color=(40, 110, 180)).save(ref_img, format="PNG")
    ref_path = engine.generate_reference_video(
        [ref_img], "Camera pans across workshop inspection lane.", tmp_path / "ref2v.mp4"
    )
    rdur, rwidth, rheight = check_video_meta(ref_path)
    assert 4.5 <= rdur <= 5.5
    assert (rwidth, rheight) == (1280, 720)


def test_i2v_engine_live_openlux_payloads(tmp_path, monkeypatch):
    cfg = Config.load(ROOT / "configs/openlux_video.yaml")
    calls = []

    sample_mp4 = tmp_path / "sample.mp4"
    I2VEngine(Config.load(ROOT / "configs/base.yaml", target_modality="video")).generate_t2v(
        "test", sample_mp4
    )
    mp4_bytes = sample_mp4.read_bytes()

    def fake_generate_api(c, role, payload):
        calls.append((role, payload))
        return mp4_bytes

    monkeypatch.setattr("backends.i2v_engine.generate_api", fake_generate_api)
    engine = I2VEngine(cfg)

    engine.generate_t2v("Commuters board electric bus at dusk.", tmp_path / "live_t2v.mp4")
    ref_img = tmp_path / "ref.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(ref_img, format="PNG")
    engine.generate_reference_video([ref_img], "Inspector checks modified axle.", tmp_path / "live_ref.mp4")

    assert [role for role, _ in calls] == ["t2v", "ref2v"]
    t2v_payload = calls[0][1]
    assert t2v_payload["model"] == "viduq2-turbo"
    assert t2v_payload["duration"] == 5
    assert t2v_payload["aspect_ratio"] == "16:9"
    assert t2v_payload["resolution"] == "720p"
    ref_payload = calls[1][1]
    assert ref_payload["aspect_ratio"] == "16:9"
    assert ref_payload["resolution"] == "720p"
    assert len(ref_payload["images"]) == 1


def test_main4_video_modality_end_to_end_and_audit(tmp_path):
    exp = tmp_path / "outputs" / "main4_video"
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        target_modality="video",
        enable_video=True,
        mock_llm=True,
        mock_media=True,
        workers=1,
    )
    for mode in ("zero_shot", "pure_retrieval", "always_generate", "full_adaptive"):
        assert run_batch.run(cfg, MOCK, exp, mode, limit=2) == 0
        rows = validate_outputs.validate(MOCK, exp, mode, allow_incomplete=True)
        assert len(rows) == 2
        for row in rows.values():
            assert row.routing_telemetry.output_modality == "video"
            assert row.output.image_path is None
            assert row.output.image_source == "none"
            if mode in ("zero_shot", "always_generate"):
                assert row.output.video_source == "t2v_generated"
                assert row.routing_telemetry.video_final_route == "T2V_DIRECT"
            elif mode == "pure_retrieval":
                assert row.output.video_source in ("retrieved", "none")

    adaptive_rows = validate_outputs.validate(MOCK, exp, "full_adaptive", allow_incomplete=True)
    sources = {r.output.video_source for r in adaptive_rows.values()}
    assert "retrieved" in sources
    assert any(s in sources for s in ("i2v_generated", "t2v_generated"))
    guided = [r for r in adaptive_rows.values() if r.routing_telemetry.visual_decision == "reference_guided"]
    assert guided and guided[0].trace.visual_reference_notes


def test_scmapr_five_stage_live_stub_with_conditional_revision(tmp_path, monkeypatch):
    exp = tmp_path / "outputs" / "scmapr_stub"
    cfg = Config.load(
        ROOT / "configs/openlux_video.yaml",
        mock_llm=False,
        mock_media=True,
        workers=1,
    )
    verify_calls = {"n": 0}

    class StubChat:
        def __init__(self, c):
            self.cfg = c
            self.tokens = 88

        def close(self):
            pass

        def ask(self, prompt, schema, image=None, check=None):
            if schema is Written:
                return Written(text="围绕汽车改装分类管理，我认为分级监管既守住安全底线又给合法改装留出空间，关键在落细标准。")
            if schema is scmapr.ScenarioRoutingResult:
                return scmapr.ScenarioRoutingResult(
                    scenario_type="policy_mechanism_demo",
                    complexity_factors=["multi-stage inspection", "vehicle detail clarity"],
                    rationale="Policy classification requires clear visual contrast of authorized workshop inspection.",
                )
            if schema is scmapr.PolicySynthesisResult:
                return scmapr.PolicySynthesisResult(
                    optimization_policies=[
                        "Split into two clear 2.5s shots",
                        "Show concrete mechanic inspection action",
                    ],
                    scene_plan="Scene 1: authorized workshop bay; Scene 2: technician verifying safety checklist.",
                    motion_plan="Technician lowers hood and attaches compliance inspection tag.",
                )
            if schema is scmapr.RefinedVideoPrompt:
                return scmapr.RefinedVideoPrompt(
                    video_prompt=(
                        "16:9 720p documentary clip. Scene 1: authorized auto workshop bay, "
                        "mechanic inspects suspension bolts. Scene 2: technician closes hood and logs safety check."
                    ),
                    negative_prompt="watermark, gibberish text, blurry",
                    scene_count=2,
                    primary_motion="Mechanic inspects suspension bolts and logs compliance check",
                )
            if schema is scmapr.SemanticVerificationResult:
                verify_calls["n"] += 1
                if verify_calls["n"] == 1:
                    return scmapr.SemanticVerificationResult(
                        passed=False,
                        preserved_elements=["authorized workshop", "mechanic action"],
                        missing_elements=["two-tier classification chart"],
                        contradictions=[],
                        revision_guidance="Make the authorized tier inspection workflow visually clearer.",
                    )
                return scmapr.SemanticVerificationResult(
                    passed=True,
                    preserved_elements=["authorized workshop", "mechanic action", "safety workflow"],
                    missing_elements=[],
                    contradictions=[],
                    revision_guidance="",
                )
            raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(scmapr, "Chat", StubChat)
    assert run_scmapr.run_scmapr_adapted(cfg, MOCK, exp, limit=1, max_revisions=2) == 0
    rows = scmapr.audit_scmapr_adapted(MOCK, exp, allow_incomplete=True)
    row = next(iter(rows.values()))
    assert row.output.image_path is None
    assert row.output.video_source == "t2v_generated"
    assert row.trace.scenario_type == "policy_mechanism_demo"
    assert row.trace.verification_passed is True
    assert row.trace.revision_rounds == 1
    assert row.trace.retrieved_text_ids == []
    assert row.trace.retrieved_media_ids == []
    gen_log = json.loads((exp / "scmapr_adapted" / "generation" / f"{row.sample_id}.json").read_text())
    assert gen_log["scenario_routing"]["scenario_type"] == "policy_mechanism_demo"
    assert len(gen_log["revision_history"]) == 1
    assert len(gen_log["verifications"]) == 2


def test_deliverables_video_all_suite_and_d2_export(scored_mock, tmp_path, monkeypatch):
    data, index = scored_mock
    exp = tmp_path / "outputs" / "video_all_check"
    monkeypatch.setattr(deliver.run_batch, "experiment", lambda name: exp)
    monkeypatch.setattr(export_eval, "experiment", lambda name: exp)

    rc = deliver.main(
        [
            "--data",
            str(data),
            "--exp_name",
            "video_all_check",
            "--suite",
            "video_all",
            "--mock_llm",
            "--mock_media",
            "--export-d2",
        ]
    )
    assert rc == 0
    manifest = json.loads((exp / "deliverable_manifest.json").read_text(encoding="utf-8"))
    assert manifest["modality"] == "video"
    assert set(manifest["methods"]) == set(deliver.SUITES["video_all"])
    assert len(manifest["methods"]) == 7
    for method, entry in manifest["methods"].items():
        assert entry["status"] == "ok", (method, entry)
        assert entry["audit_passed"] is True
        d2_path = Path(entry["d2_export_file"])
        assert d2_path.is_file()
        exported = [json.loads(line) for line in d2_path.read_text(encoding="utf-8").splitlines()]
        assert [r["task_id"] for r in exported] == list(index)
        for row in exported:
            assert row["output"]["image_path"] is None
            assert row["output"]["image_source"] == "none"


def test_video_baselines_direct_cli_audit(tmp_path):
    exp = tmp_path / "outputs" / "video_baselines_cli"
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        target_modality="video",
        enable_video=True,
        mock_llm=True,
        mock_media=True,
        workers=1,
    )
    for name in ("caption_rag", "rule_based_hybrid"):
        assert run_baselines.run_baseline(cfg, MOCK, exp, name, limit=2) == 0
        rows = run_baselines.audit_baseline(MOCK, exp, name, allow_incomplete=True)
        assert len(rows) == 2
        for row in rows.values():
            assert row.routing_telemetry.output_modality == "video"
            assert row.output.image_path is None
            assert row.output.video_path is not None
