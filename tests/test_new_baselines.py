import filecmp
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from config import ROOT, Config
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem
from schemas.prediction_io import MODES
from scripts import export_eval
from scripts import run_baselines as rb
from scripts.run_batch import run


def _make_image(path: Path, color: str, size: tuple[int, int] = (96, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    fmt = "JPEG" if path.suffix.lower() in (".jpg", ".jpeg") else "PNG"
    img.save(path, fmt)
    return path


def _make_sample(**overrides) -> EvalSample:
    base = dict(
        sample_id="E_DEMO_01_support",
        event_id="E_DEMO_01",
        subset="core_dual_zh",
        proposition="市区公交应在无上下客需求时实行响应式停靠。",
        stance="support",
        background=dict(
            summary="杭州公布在市区公交线路实行响应式停靠，按站台候车与车内按铃需求停靠。",
            known_facts=[
                "杭州在市区公交线路实行响应式停靠",
                "车辆根据站台候车情况和车内下车需求决定停靠",
            ],
        ),
        aspect_hint="站台候车",
        isolation_meta=dict(
            blocked_record_ids=["R_BLOCKED"],
            blocked_image_ids=["IMG_BLOCKED"],
            blocked_video_ids=["VID_BLOCKED"],
            blocked_source_urls=["https://example.invalid/blocked-post"],
            blocked_media_source_urls=["https://example.invalid/blocked-img.jpg"],
        ),
    )
    return EvalSample(**(base | overrides))


def _build_fixture(
    root: Path,
    samples: list[EvalSample],
    media_items: list[KBMediaItem],
    *,
    batch_meta: dict | None = None,
) -> Path:
    kb = root / "internal_media_kb"
    kb.mkdir(parents=True, exist_ok=True)
    (root / "eval_dataset.jsonl").write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n", encoding="utf8"
    )
    text_row = KBTextItem(
        record_id="T_OK_1",
        event_id=samples[0].event_id,
        text="公交响应式停靠可减少空站无效停车。",
        record_type="no_stance_bg",
        language="zh",
    )
    (kb / "kb_text.jsonl").write_text(text_row.model_dump_json() + "\n", encoding="utf8")
    (kb / "kb_media.jsonl").write_text(
        "\n".join(m.model_dump_json() for m in media_items) + ("\n" if media_items else ""),
        encoding="utf8",
    )
    if batch_meta is not None:
        (root / "batch.json").write_text(json.dumps(batch_meta), encoding="utf8")
    return root


def test_openlux_alt_config_and_judge_isolation():
    alt = Config.load(ROOT / "configs/openlux_alt.yaml")
    default_openlux = Config.load(ROOT / "configs/openlux.yaml")

    assert alt.provider == "openlux"
    assert alt.mock_llm is False
    assert alt.mock_media is False
    assert alt.enable_video is False
    assert alt.enable_web_search is False
    assert alt.workers == 1
    assert alt.sample_retries == 1
    assert alt.timeout == 300
    assert alt.generation_candidates == 1
    assert alt.llm_model == "claude-sonnet-4-6"
    assert alt.vlm_critic_model == "gemini-3-flash-preview"
    assert alt.t2i_backend == "images_api"
    assert alt.t2i_model == "qwen-image-3.0-pro"
    assert alt.t2i_size == "1024x512"
    assert alt.i2v_backend == "api"
    assert alt.i2v_model == "viduq2-turbo"

    assert alt.llm_model != default_openlux.llm_model
    for model_name in (alt.llm_model, alt.vlm_critic_model, alt.t2i_model, alt.i2v_model):
        assert "gpt-6.1-sol" not in model_name.lower()

    with pytest.raises(ValueError, match="裁判"):
        Config.load(ROOT / "configs/openlux_alt.yaml", llm_model="gpt-6.1-sol")
    with pytest.raises(ValueError, match="裁判"):
        Config.load(ROOT / "configs/openlux_alt.yaml", vlm_critic_model="vendor/GPT-6.1-SOL")


def test_newsimages_order_isolation_copy_and_lexical_fallback(tmp_path, monkeypatch):
    sample = _make_sample()
    data = tmp_path / "data"
    kb = data / "internal_media_kb"
    img_low = _make_image(kb / "E_DEMO_01/low.jpg", "#224466")
    img_high = _make_image(kb / "E_DEMO_01/high.jpg", "#cc5533")
    _make_image(kb / "E_DEMO_01/blocked.jpg", "#111111")

    media = [
        KBMediaItem(
            media_id="IMG_REC_BLOCKED",
            record_id="R_BLOCKED",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="杭州公交响应式停靠站台候车按铃高清实拍",
        ),
        KBMediaItem(
            media_id="IMG_BLOCKED",
            record_id="R_OK_1",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="杭州公交响应式停靠站台候车按铃高清实拍",
        ),
        KBMediaItem(
            media_id="IMG_URL_BLOCKED",
            record_id="R_OK_2",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="杭州公交响应式停靠站台候车按铃高清实拍",
            source_url="https://example.invalid/blocked-img.jpg#frag",
        ),
        KBMediaItem(
            media_id="IMG_OTHER_EVENT",
            record_id="R_OK_3",
            event_id="E_OTHER",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="杭州公交响应式停靠站台候车",
        ),
        KBMediaItem(
            media_id="IMG_AD",
            record_id="R_OK_4",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="杭州公交响应式停靠广告横幅",
            tags=["advertisement"],
        ),
        KBMediaItem(
            media_id="IMG_LOW",
            record_id="R_OK_5",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/low.jpg",
            visual_caption="城市傍晚道路远景",
            tags=["scene", "neutral"],
        ),
        KBMediaItem(
            media_id="IMG_HIGH",
            record_id="R_OK_6",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/high.jpg",
            visual_caption="杭州公交车厢内响应式停靠下车按铃与站台候车乘客",
            tags=["scene", "neutral"],
        ),
    ]
    _build_fixture(data, [sample], media)

    order_log = []
    orig_gen_text = rb.generate_opinion_text
    orig_retrieve = rb.retrieve_isolated_images

    def spy_gen_text(chat, s):
        order_log.append("generate_text")
        return orig_gen_text(chat, s)

    def spy_retrieve(retriever, s, **kw):
        order_log.append("retrieve_images")
        return orig_retrieve(retriever, s, **kw)

    monkeypatch.setattr(rb, "generate_opinion_text", spy_gen_text)
    monkeypatch.setattr(rb, "retrieve_isolated_images", spy_retrieve)

    exp = tmp_path / "outputs" / "b4_exp"
    cfg = Config.load(workers=1)
    assert rb.run_baseline(cfg, data, exp, "newsimages_adapted") == 0
    assert order_log == ["generate_text", "retrieve_images"]

    rows = rb.resume(exp / "predictions_newsimages_adapted.jsonl")
    row = rows[sample.sample_id]
    assert row.method == "newsimages_adapted"
    assert row.output.image_source == "retrieved"
    assert row.routing_telemetry.selected_kb_image_id == "IMG_HIGH"
    assert row.routing_telemetry.leakage_check_passed is True
    assert row.trace.retrieval_scorer == "lexical_fallback"
    assert row.output.text in (row.trace.visual_query or "")
    assert set(row.trace.retrieved_media_ids) == {"IMG_HIGH", "IMG_LOW"}

    copied = tmp_path / row.output.image_path
    assert copied.is_file() and copied.suffix == ".jpg"
    assert filecmp.cmp(copied, img_high, shallow=False)
    assert not filecmp.cmp(copied, img_low, shallow=False)


def test_newsimages_no_eligible_image_tolerance(tmp_path):
    sample = _make_sample()
    data = tmp_path / "data"
    kb = data / "internal_media_kb"
    _make_image(kb / "E_DEMO_01/blocked.jpg", "#111111")
    media = [
        KBMediaItem(
            media_id="IMG_BLOCKED",
            record_id="R_OK",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="被隔离图片",
        ),
        KBMediaItem(
            media_id="IMG_UNUSABLE",
            record_id="R_OK_2",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/blocked.jpg",
            visual_caption="不可用图片",
            tags=["unusable"],
        ),
    ]
    _build_fixture(data, [sample], media)
    exp = tmp_path / "outputs" / "b4_empty"
    assert rb.run_baseline(Config.load(workers=1), data, exp, "newsimages_adapted") == 0

    row = rb.resume(exp / "predictions_newsimages_adapted.jsonl")[sample.sample_id]
    assert row.output.image_path is None
    assert row.output.image_source == "none"
    assert row.routing_telemetry.selected_kb_image_id is None
    assert row.routing_telemetry.leakage_check_passed is True
    assert row.trace.retrieved_media_ids == []
    assert row.trace.retrieval_scorer == "lexical_fallback"


def test_newsimages_clip_scorer_injection_and_require_clip(tmp_path, monkeypatch):
    sample = _make_sample()
    data = tmp_path / "data"
    kb = data / "internal_media_kb"
    img_low = _make_image(kb / "E_DEMO_01/low.jpg", "#224466")
    _make_image(kb / "E_DEMO_01/high.jpg", "#cc5533")
    media = [
        KBMediaItem(
            media_id="IMG_HIGH_LEX",
            record_id="R_1",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/high.jpg",
            visual_caption="杭州公交响应式停靠站台候车按铃",
        ),
        KBMediaItem(
            media_id="IMG_CLIP_WIN",
            record_id="R_2",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/low.jpg",
            visual_caption="站台细节",
        ),
    ]
    _build_fixture(data, [sample], media)

    clip_stub = Mock()

    def encode_fn(query, path):
        score = 0.92 if Path(path).name == "low.jpg" else 0.14
        return score, [score, 0.0]

    clip_stub.encode.side_effect = encode_fn

    exp = tmp_path / "outputs" / "b4_clip"
    assert (
        rb.run_baseline(
            Config.load(workers=1),
            data,
            exp,
            "newsimages_adapted",
            clip_scorer=clip_stub,
        )
        == 0
    )
    row = rb.resume(exp / "predictions_newsimages_adapted.jsonl")[sample.sample_id]
    assert row.trace.retrieval_scorer == "clip_local"
    assert row.routing_telemetry.selected_kb_image_id == "IMG_CLIP_WIN"
    assert filecmp.cmp(tmp_path / row.output.image_path, img_low, shallow=False)
    assert clip_stub.encode.call_count == 2

    # Non-mock --require-clip without clip_dir must fail with explicit error.
    live_cfg = Config.load(mock_llm=False, mock_media=False, clip_dir=None, workers=1)
    with pytest.raises(ValueError, match="OpenCLIP"):
        rb.run_baseline(live_cfg, data, tmp_path / "outputs" / "b4_req_clip", "newsimages_adapted", require_clip=True)

    # Non-mock with clip_dir calls load_clip and uses clip_local.
    monkeypatch.setattr(rb, "load_clip", lambda directory: clip_stub)
    monkeypatch.setattr(
        rb,
        "generate_opinion_text",
        lambda chat, s: "杭州公交推行响应式停靠后，无上下客需求的站点无需硬性停车，有助于减少中途无效延误，提高整体通勤效率。",
    )
    monkeypatch.setattr(rb, "build_visual_query", lambda chat, s, text: "bus stop bell commuter")
    exp_live_clip = tmp_path / "outputs" / "b4_live_clip"
    cfg_with_dir = Config.load(mock_llm=False, mock_media=False, clip_dir=str(tmp_path), workers=1)
    assert rb.run_baseline(cfg_with_dir, data, exp_live_clip, "newsimages_adapted", require_clip=True) == 0
    live_row = rb.resume(exp_live_clip / "predictions_newsimages_adapted.jsonl")[sample.sample_id]
    assert live_row.trace.retrieval_scorer == "clip_local"
    assert live_row.routing_telemetry.selected_kb_image_id == "IMG_CLIP_WIN"


def test_caption_rag_top2_injection_no_copy_and_generation_log(tmp_path):
    sample = _make_sample()
    data = tmp_path / "data"
    kb = data / "internal_media_kb"
    src_a = _make_image(kb / "E_DEMO_01/a.jpg", "#113355")
    src_b = _make_image(kb / "E_DEMO_01/b.jpg", "#335511")
    src_c = _make_image(kb / "E_DEMO_01/c.jpg", "#551133")
    _make_image(kb / "E_DEMO_01/bad.jpg", "#000000")

    media = [
        KBMediaItem(
            media_id="IMG_BLOCKED",
            record_id="R_OK",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/bad.jpg",
            visual_caption="被屏蔽的公交按铃图片",
        ),
        KBMediaItem(
            media_id="IMG_STANCE",
            record_id="R_STANCE",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/bad.jpg",
            visual_caption="带立场的公交海报",
            stance_by_proposition={sample.proposition: "oppose"},
        ),
        KBMediaItem(
            media_id="IMG_AD",
            record_id="R_AD",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/bad.jpg",
            visual_caption="商业广告",
            tags=["advertisement"],
        ),
        KBMediaItem(
            media_id="IMG_REF_1",
            record_id="R_1",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/a.jpg",
            visual_caption="红色车厢扶手旁安装醒目的下车按铃按钮",
            tags=["scene", "neutral"],
        ),
        KBMediaItem(
            media_id="IMG_REF_2",
            record_id="R_2",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/b.jpg",
            visual_caption="杭州公交站台候车亭电子站牌与招手乘客",
            tags=["scene", "neutral", "watermark"],
        ),
        KBMediaItem(
            media_id="IMG_REF_3",
            record_id="R_3",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/c.jpg",
            visual_caption="普通街道远景",
            tags=["scene", "neutral"],
        ),
    ]
    _build_fixture(data, [sample], media)
    exp = tmp_path / "outputs" / "b5_exp"
    assert rb.run_baseline(Config.load(workers=1), data, exp, "caption_rag") == 0

    row = rb.resume(exp / "predictions_caption_rag.jsonl")[sample.sample_id]
    assert row.method == "caption_rag"
    assert row.output.image_source == "generated"
    assert row.output.image_path is not None and row.output.image_path.endswith(".png")
    assert row.routing_telemetry.image_initial_route == "PLAN_GENERATE"
    assert row.routing_telemetry.image_final_route == "PLAN_GENERATE"
    assert row.routing_telemetry.selected_kb_image_id is None
    assert row.routing_telemetry.reflection_rounds == 0
    assert row.trace.critic_history == []
    assert len(row.trace.reference_ids) == 2
    assert set(row.trace.reference_ids) <= {"IMG_REF_1", "IMG_REF_2", "IMG_REF_3"}
    assert "IMG_BLOCKED" not in row.trace.reference_ids
    assert "IMG_STANCE" not in row.trace.reference_ids
    assert "IMG_AD" not in row.trace.reference_ids

    out_img = tmp_path / row.output.image_path
    assert out_img.is_file()
    for src in (src_a, src_b, src_c):
        assert not filecmp.cmp(out_img, src, shallow=False)

    gen_log_path = exp / "caption_rag" / "generation" / f"{sample.sample_id}.json"
    assert gen_log_path.is_file()
    gen_log = json.loads(gen_log_path.read_text(encoding="utf8"))
    assert gen_log["reference_ids"] == row.trace.reference_ids
    assert len(gen_log["prompts"]) == 1
    assert gen_log["prompts"][0] == row.trace.image_prompt
    assert "事实白名单" in gen_log["prompt_input"]
    assert gen_log["rounds"][0]["reference_ids"] == row.trace.reference_ids
    assert rb.baseline_route(exp, row, out_img) == "guided"


def test_caption_rag_fallback_when_no_references(tmp_path):
    sample = _make_sample()
    data = tmp_path / "data"
    kb = data / "internal_media_kb"
    _make_image(kb / "E_DEMO_01/only_stance.jpg", "#333333")
    media = [
        KBMediaItem(
            media_id="IMG_ONLY_STANCE",
            record_id="R_S",
            event_id="E_DEMO_01",
            media_type="image",
            media_path="E_DEMO_01/only_stance.jpg",
            visual_caption="带立场标语图",
            stance_by_proposition={sample.proposition: "support"},
        )
    ]
    _build_fixture(data, [sample], media)
    exp = tmp_path / "outputs" / "b5_noref"
    assert rb.run_baseline(Config.load(workers=1), data, exp, "caption_rag") == 0

    row = rb.resume(exp / "predictions_caption_rag.jsonl")[sample.sample_id]
    assert row.output.image_source == "generated"
    assert row.trace.reference_ids == []
    assert "visual_cues" not in (row.trace.image_prompt or "")

    gen_log = json.loads(
        (exp / "caption_rag" / "generation" / f"{sample.sample_id}.json").read_text(encoding="utf8")
    )
    assert gen_log["reference_ids"] == []
    assert rb.baseline_route(exp, row, tmp_path / row.output.image_path) == "direct"


def test_check_batch_blocks_unready_kb_for_non_mock(tmp_path):
    sample = _make_sample()
    data = tmp_path / "data"
    _build_fixture(data, [sample], [], batch_meta={"kb_ready": False})

    for baseline in rb.BASELINES:
        for cfg in (
            Config.load(mock_llm=False, mock_media=False),
            Config.load(mock_llm=False, mock_media=True),
            Config.load(mock_llm=True, mock_media=False),
        ):
            with pytest.raises(ValueError, match="独立检索库"):
                rb.run_baseline(cfg, data, tmp_path / "outputs" / f"blocked_{baseline}", baseline)

    # Full offline mock is permitted even when kb_ready is false.
    assert rb.run_baseline(Config.load(workers=1), data, tmp_path / "outputs" / "mock_ok", "caption_rag") == 0


def test_resume_and_manifest_drift_protection(tmp_path):
    sample = _make_sample()
    data = tmp_path / "data"
    _build_fixture(data, [sample], [])
    exp = tmp_path / "outputs" / "resume_test"
    cfg = Config.load(workers=1)

    assert rb.run_baseline(cfg, data, exp, "newsimages_adapted") == 0
    assert (exp / "manifest_newsimages_adapted.json").is_file()

    # Re-running with identical config resumes cleanly (0 pending).
    assert rb.run_baseline(cfg, data, exp, "newsimages_adapted") == 0

    # Partial corrupted trailing line is quarantined to .partial and resumed.
    pred_path = exp / "predictions_newsimages_adapted.jsonl"
    pred_path.write_bytes(pred_path.read_bytes() + b'{"truncated": true')
    resumed = rb.resume(pred_path)
    assert set(resumed) == {sample.sample_id}
    assert pred_path.with_suffix(".partial").is_file()

    # Changing config triggers anti-drift error.
    with pytest.raises(ValueError, match="已变化"):
        rb.run_baseline(Config.load(workers=1, seed=999), data, exp, "newsimages_adapted")


def test_baselines_audit_offline_on_data_mock(tmp_path):
    data = ROOT / "data/mock"
    exp = tmp_path / "outputs" / "baselines_mock_unit"
    cfg = Config.load(workers=2)
    for baseline in rb.BASELINES:
        assert rb.run_baseline(cfg, data, exp, baseline) == 0

    ni_rows = rb.audit_baseline(data, exp, "newsimages_adapted")
    cr_rows = rb.audit_baseline(data, exp, "caption_rag")
    assert len(ni_rows) == 10
    assert len(cr_rows) == 10
    assert all(
        rb.baseline_route(exp, row, tmp_path / row.output.image_path) == "retrieved"
        for row in ni_rows.values()
    )
    assert all(
        rb.baseline_route(exp, row, tmp_path / row.output.image_path) == "guided"
        for row in cr_rows.values()
    )


@pytest.fixture
def hybrid_data(tmp_path):
    sample = _make_sample()
    data = tmp_path / "data"
    media = []
    for idx, caption, tags in (
        (1, "杭州公交响应式停靠，站台候车乘客", []),
        (2, "杭州公交车厢内下车按铃", ["moderate_watermark"]),
        (3, "杭州公交响应式停靠站台候车", ["severe_watermark"]),
    ):
        media_path = f"{sample.event_id}/{idx}.jpg"
        _make_image(data / "internal_media_kb" / media_path, f"#{idx}24466")
        media.append(
            KBMediaItem(
                media_id=f"IMG_{idx}",
                record_id=f"R_{idx}",
                event_id=sample.event_id,
                media_type="image",
                media_path=media_path,
                visual_caption=caption,
                ocr_text="公交站牌",
                tags=tags,
            )
        )
    _build_fixture(data, [sample], media, batch_meta={"kb_ready": True})
    return data, sample, media


@pytest.mark.parametrize("threshold, expected_route", [(0.05, "retrieved"), (0.99, "guided")])
def test_hybrid_routes(tmp_path, hybrid_data, threshold, expected_route):
    data, sample, media = hybrid_data
    exp = tmp_path / "outputs" / "hybrid"
    method = "rule_based_hybrid"
    cfg = Config.load(workers=1, top_k_image=1)
    assert rb.run_baseline(cfg, data, exp, method, hybrid_threshold=threshold) == 0

    row = rb.audit_baseline(data, exp, method)[sample.sample_id]
    image = tmp_path / row.output.image_path
    assert rb.baseline_route(exp, row, image) == expected_route
    assert row.trace.hybrid_threshold == threshold
    assert row.trace.retrieval_scorer == "lexical_fallback"
    assert row.routing_telemetry.reflection_rounds == 0
    assert row.trace.critic_history == []
    generation = exp / method / "generation" / f"{sample.sample_id}.json"
    if expected_route == "retrieved":
        assert row.trace.top_image_score >= threshold
        assert row.routing_telemetry.selected_kb_image_id == media[0].media_id
        assert row.routing_telemetry.image_initial_route == "RETRIEVE_DISPLAY"
        assert image.read_bytes() == (data / "internal_media_kb" / media[0].media_path).read_bytes()
        assert not generation.exists()
        image.write_bytes(b"modified")
        with pytest.raises(ValueError, match="retrieved image altered"):
            rb.audit_baseline(data, exp, method)
    else:
        assert row.trace.top_image_score < threshold
        assert row.routing_telemetry.selected_kb_image_id is None
        assert row.routing_telemetry.image_initial_route == "PLAN_GENERATE"
        with Image.open(image) as png:
            assert png.format == "PNG"
        report = json.loads(generation.read_text(encoding="utf8"))
        assert set(report["reference_ids"]) == {media[0].media_id, media[1].media_id}
        assert report["reference_ids"] == row.trace.reference_ids
        assert report["prompts"] == [row.trace.image_prompt]
        assert report["hybrid_threshold"] == threshold
        assert report["top_image_score"] == row.trace.top_image_score
        generation.unlink()
        with pytest.raises(ValueError, match="missing generation log"):
            rb.audit_baseline(data, exp, method)
        image.unlink()
        assert rb.baseline_route(exp, row, image) == "missing"
        with pytest.raises(ValueError, match="missing generated PNG"):
            rb.audit_baseline(data, exp, method)


def test_hybrid_direct_without_candidates(tmp_path):
    sample = _make_sample()
    data = _build_fixture(tmp_path / "data", [sample], [])
    exp = tmp_path / "outputs" / "direct"
    method = "rule_based_hybrid"
    assert rb.run_baseline(Config.load(workers=1), data, exp, method, hybrid_threshold=0.0) == 0
    row = rb.audit_baseline(data, exp, method)[sample.sample_id]
    assert row.trace.top_image_score is None
    assert row.trace.reference_ids == []
    assert rb.baseline_route(exp, row, tmp_path / row.output.image_path) == "direct"
    report = json.loads((exp / method / "generation" / f"{sample.sample_id}.json").read_text())
    assert report["reference_ids"] == []
    assert report["top_image_score"] is None


def test_hybrid_normalizes_clip_and_zero_lexical_scores(hybrid_data):
    data, _, media = hybrid_data
    scorer = Mock()
    scorer.encode.side_effect = [(-0.6, []), (0.6, [])]
    ranked, source = rb.rank_hybrid_images(
        media[:2], "公交", data / "internal_media_kb", clip_scorer=scorer
    )
    assert source == "clip_local"
    assert [item.media_id for item, _ in ranked] == ["IMG_2", "IMG_1"]
    assert [score for _, score in ranked] == pytest.approx([0.8, 0.2])
    ranked, source = rb.rank_hybrid_images(media[:2], "unmatched", data / "internal_media_kb")
    assert source == "lexical_fallback"
    assert ranked == [(media[0], 0.0), (media[1], 0.0)]


def test_hybrid_anchors_live_writer_to_selected_image(tmp_path, hybrid_data, monkeypatch):
    data, sample, media = hybrid_data
    exp = tmp_path / "outputs" / "anchored"
    cfg = Config.load(workers=1, mock_llm=False)
    draft = rb.Written(text=rb.mock_text(sample))
    chat = Mock(cfg=cfg, tokens=0)
    chat.ask.return_value = draft
    monkeypatch.setattr(rb, "Chat", lambda cfg: chat)
    scorer = Mock()
    scorer.encode.return_value = (0.1, [])
    runner = rb.BaselineRunner(
        cfg, data, exp, "rule_based_hybrid", clip_scorer=scorer, hybrid_threshold=0.55
    )
    row = runner.run_sample(sample)
    assert row.output.text == draft.text
    assert row.output.image_source == "retrieved"
    assert row.trace.top_image_score == 0.55
    prompt, response_type = chat.ask.call_args.args
    assert response_type is rb.Written
    assert media[0].visual_caption in prompt and media[0].ocr_text in prompt
    assert all(fact in prompt for fact in sample.background.known_facts)
    chat.ask.call_args.kwargs["check"](draft)


def test_hybrid_cli_threshold_manifest_drift(tmp_path, hybrid_data, monkeypatch):
    data, _, _ = hybrid_data
    exp = tmp_path / "outputs" / "drift"
    monkeypatch.setattr(rb, "experiment", lambda name: exp)
    args = ["--data", str(data), "--baseline", "rule_based_hybrid", "--workers", "1"]
    rb.main(args)
    manifest = json.loads((exp / "manifest_rule_based_hybrid.json").read_text())
    assert manifest["hybrid_threshold"] == 0.55
    with pytest.raises(ValueError, match="已变化"):
        rb.main([*args, "--hybrid_threshold", "0.99"])
    for invalid in ("-0.01", "1.01", "nan"):
        with pytest.raises(SystemExit, match="2"):
            rb.main([*args, "--hybrid_threshold", invalid])


def test_export_all_present_unifies_d2(tmp_path, hybrid_data, monkeypatch):
    data, sample, _ = hybrid_data
    scoring = data.with_name(data.name + "_scoring")
    scoring.mkdir()
    sid = sample.sample_id
    (scoring / "task_index.json").write_text(json.dumps({sid: {"target_id": "original-target"}}))
    exp = tmp_path / "outputs" / "d2"
    cfg = Config.load(workers=1)
    assert run(cfg, data, exp, "zero_shot") == 0
    for method in rb.BASELINES:
        assert rb.run_baseline(cfg, data, exp, method) == 0

    # B8 fixture follows the shared prediction schema and adds private method-specific fields.
    b8 = "llm_i_adapted"
    manifest = dict(
        config={"mock_llm": True, "mock_media": False},
        sha256={
            name: hashlib.sha256((data / name).read_bytes()).hexdigest()
            for name in ("eval_dataset.jsonl", "batch.json")
        },
    )
    manifest_path = exp / f"manifest_{b8}.json"
    manifest_path.write_text(json.dumps(manifest))
    prediction = json.loads((exp / "predictions_caption_rag.jsonl").read_text())
    prediction.update(method=b8, trace={"private": "private B8 trace"})
    predictions_path = exp / f"predictions_{b8}.jsonl"
    predictions_path.write_text(json.dumps(prediction) + "\n")
    (exp / "predictions_unsupported.jsonl").touch()
    monkeypatch.setattr(export_eval, "experiment", lambda name: exp)

    methods = ("zero_shot", *rb.BASELINES, b8)
    for method in methods:
        export_eval.export(data, exp, method)
        assert (exp / f"evaluation_simulation_{method}.jsonl").is_file()
    for path in exp.glob("evaluation_*.jsonl"):
        path.unlink()
    export_eval.main(["--data", str(data), "--mode", "all_present"])
    assert {p.stem for p in exp.glob("evaluation_*.jsonl")} == {
        f"evaluation_simulation_{method}" for method in methods
    }
    for method in methods:
        row = json.loads((exp / f"evaluation_simulation_{method}.jsonl").read_text())
        original = json.loads((exp / f"predictions_{method}.jsonl").read_text())
        assert row == dict(
            task_id=sid,
            target_id="original-target",
            event_id=sample.event_id,
            subset=sample.subset,
            language=sample.language,
            stance=sample.stance,
            method=method,
            backend="simulation",
            output=original["output"],
        )

    manifest["config"]["mock_llm"] = False
    manifest_path.write_text(json.dumps(manifest))
    export_eval.export(data, exp, b8)
    assert (exp / f"evaluation_live_{b8}.jsonl").is_file()

    predictions_path.write_text("")
    with pytest.raises(ValueError, match="Sample ID mismatch"):
        export_eval.export(data, exp, b8)
    prediction["routing_telemetry"]["leakage_check_passed"] = False
    predictions_path.write_text(json.dumps(prediction))
    with pytest.raises(ValueError, match="isolation flag false"):
        export_eval.export(data, exp, b8)
    prediction["routing_telemetry"]["leakage_check_passed"] = True
    prediction["output"]["image_path"] = "missing.png"
    predictions_path.write_text(json.dumps(prediction))
    with pytest.raises(ValueError, match="Missing saved media"):
        export_eval.export(data, exp, b8)
    (data / "batch.json").write_text('{"kb_ready": false}')
    for method in methods:
        with pytest.raises(ValueError, match="Dataset changed: batch.json"):
            export_eval.export(data, exp, method)


def test_export_all_retains_original_modes(monkeypatch):
    export = Mock()
    monkeypatch.setattr(export_eval, "export", export)
    export_eval.main(["--mode", "all"])
    assert [call.args[2] for call in export.call_args_list] == list(MODES)
