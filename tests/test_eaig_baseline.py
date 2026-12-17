import json
import shutil
import socket
from pathlib import Path

import pytest
from PIL import Image

from agents.candidates import Caption, Match, Specificity
from agents.executor import Written
from backends.clip_local import load_clip, resolve_clip_dir
from baselines import eaig_baseline as eaig
from config import ROOT, Config
from retriever.internal_kb import StrictIsolatedRetriever
from schemas.dataset_io import EvalSample, read_rows
from scripts import export_eval, run_baselines, run_eaig_baseline
from scripts import run_paper_deliverables as deliver
from scripts.run_eaig import Affect, Enhanced

MOCK = ROOT / "data/mock"
LOCAL_CLIP_REL = "models/openclip-vit-b-32"
LOCAL_CLIP_ABS = ROOT / LOCAL_CLIP_REL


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


def test_resolve_clip_dir_relative_and_missing(tmp_path):
    clip_dir = tmp_path / "clip_stub"
    clip_dir.mkdir()
    assert resolve_clip_dir(str(clip_dir)) == clip_dir.resolve()
    with pytest.raises(ValueError, match="clip_dir"):
        resolve_clip_dir(None)
    with pytest.raises(ValueError, match="clip_dir"):
        resolve_clip_dir(str(tmp_path / "does_not_exist"))
    if LOCAL_CLIP_ABS.is_dir():
        assert resolve_clip_dir(LOCAL_CLIP_REL) == LOCAL_CLIP_ABS.resolve()


def test_eaig_offline_run_audit_resume_and_manifest_guard(tmp_path):
    exp = tmp_path / "outputs" / "eaig_check"
    cfg = Config.load(
        ROOT / "configs/base.yaml", mock_llm=True, mock_media=True, enable_video=False, workers=1
    )
    assert run_eaig_baseline.run_eaig_adapted(cfg, MOCK, exp, limit=2, budget=3) == 0

    rows = eaig.audit_eaig_adapted(MOCK, exp, allow_incomplete=True)
    assert len(rows) == 2
    for sid, row in rows.items():
        assert row.method == "eaig_adapted"
        assert row.output.image_source == "generated"
        assert row.trace.retrieved_text_ids == []
        assert row.trace.retrieved_media_ids == []
        assert row.trace.budget == 3
        assert row.trace.selection_mode == "mock_first"
        assert len(row.trace.candidate_prompts) == 3
        gen_log = json.loads((exp / "eaig_adapted" / "generation" / f"{sid}.json").read_text())
        assert gen_log["budget"] == 3
        assert gen_log["final_route"] == "PLAN_GENERATE"

    # English samples get the English-only prompt constraint.
    first_sample = next(iter(read_rows(MOCK / "eval_dataset.jsonl", EvalSample)))
    en_sample = first_sample.model_copy(
        update={
            "subset": "core_dual_en",
            "proposition": "Expanded bus routes improve commuter reliability.",
            "background": first_sample.background.model_copy(
                update={
                    "summary": "City transit agency proposed expanding weekday bus routes.",
                    "known_facts": ["Public consultation opened this month."],
                }
            ),
        }
    )
    assert en_sample.language == "en"
    assert "do not include any Chinese characters" in eaig._slot_prompt(en_sample, "Street scene")

    # Resuming with a truncated trailing line quarantines it into .partial and continues cleanly.
    pred_path = exp / "predictions_eaig_adapted.jsonl"
    with pred_path.open("ab") as handle:
        handle.write(b'{"truncated": true')
    recovered = eaig.resume(pred_path)
    assert len(recovered) == 2
    assert pred_path.with_suffix(".partial").read_bytes() == b'{"truncated": true'
    assert run_eaig_baseline.run_eaig_adapted(cfg, MOCK, exp, limit=3, budget=3) == 0
    assert len(eaig.audit_eaig_adapted(MOCK, exp, allow_incomplete=True)) == 3

    # Changing budget on the same experiment triggers manifest drift protection.
    with pytest.raises(ValueError, match="预算"):
        run_eaig_baseline.run_eaig_adapted(cfg, MOCK, exp, limit=3, budget=9)


def test_eaig_live_stub_uses_3d_graph_reranking(tmp_path, monkeypatch):
    exp = tmp_path / "outputs" / "eaig_live_stub"
    fake_clip_dir = tmp_path / "fake_clip"
    fake_clip_dir.mkdir()
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        mock_llm=False,
        mock_media=False,
        enable_video=False,
        workers=1,
        clip_dir=str(fake_clip_dir),
    )

    class StubClip:
        def encode(self, text, path):
            slot = int(Path(path).stem.split("_")[1])
            vec = [1.0, 0.0, 0.0] if slot in (2, 3) else [0.0, 1.0, 0.0]
            return (0.95 if slot == 2 else 0.15), vec

    class StubChat:
        def __init__(self, c):
            self.cfg = c
            self.tokens = 42

        def close(self):
            pass

        def ask(self, prompt, schema, image=None, check=None):
            if schema is Written:
                return Written(text="清晰支持该公共政策并列出已知事实依据。")
            if schema is Affect:
                return Affect(sentiment="positive")
            if schema is Enhanced:
                return Enhanced(prompt="concrete editorial scene without text")
            if schema is Caption:
                slot = int(Path(image).stem.split("_")[1])
                return Caption(caption=f"caption for slot {slot}")
            if schema is Match:
                if image is not None:
                    slot = int(Path(image).stem.split("_")[1])
                    aligned = slot == 2
                else:
                    aligned = "slot 2" in prompt
                return Match(
                    target=aligned,
                    stance=aligned,
                    stance_relation="aligned" if aligned else "conflict",
                )
            if schema is Specificity:
                return Specificity(level=3, evidence="clear mechanism and event details")
            raise AssertionError(f"Unexpected schema: {schema}")

    class StubT2I:
        def __init__(self, c):
            self.cfg = c

        def generate(self, prompt, path, *, negative="", seed=0):
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), color=(seed % 255, 120, 200)).save(path, format="PNG")
            return path

    monkeypatch.setattr(eaig, "load_clip", lambda d: StubClip())
    monkeypatch.setattr("agents.candidates.load_clip", lambda d: StubClip())
    monkeypatch.setattr(eaig, "Chat", StubChat)
    monkeypatch.setattr(eaig, "T2IEngine", StubT2I)

    assert run_eaig_baseline.run_eaig_adapted(cfg, MOCK, exp, limit=1, budget=3) == 0
    rows = eaig.audit_eaig_adapted(MOCK, exp, allow_incomplete=True)
    row = next(iter(rows.values()))
    assert row.trace.selection_mode == "graph"
    assert row.trace.winner_slot == 2
    assert row.runtime_meta.total_tokens == 42
    gen_log = json.loads((exp / "eaig_adapted" / "generation" / f"{row.sample_id}.json").read_text())
    assert gen_log["selection"] == "graph"
    assert gen_log["winner"] == 2
    assert gen_log["specificity"]["level"] == 3
    assert len(gen_log["scores"]) == 3


def test_deliverables_all9_and_d2_export(scored_mock, tmp_path, monkeypatch):
    data, index = scored_mock
    exp = tmp_path / "outputs" / "all9_check"
    monkeypatch.setattr(deliver.run_batch, "experiment", lambda name: exp)
    monkeypatch.setattr(export_eval, "experiment", lambda name: exp)

    rc = deliver.main(
        [
            "--data",
            str(data),
            "--exp_name",
            "all9_check",
            "--suite",
            "all9",
            "--mock_llm",
            "--mock_media",
            "--no-enable_video",
            "--export-d2",
        ]
    )
    assert rc == 0
    manifest = json.loads((exp / "deliverable_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["methods"]) == set(deliver.SUITES["all9"])
    assert len(manifest["methods"]) == 9
    for method, entry in manifest["methods"].items():
        assert entry["status"] == "ok", (method, entry)
        assert entry["audit_passed"] is True
        d2_path = Path(entry["d2_export_file"])
        assert d2_path.is_file()
        exported = [json.loads(line) for line in d2_path.read_text(encoding="utf-8").splitlines()]
        assert [r["task_id"] for r in exported] == list(index)

    # Also verify standalone export_eval --mode all_present picks up eaig_adapted.
    (exp / "evaluation_simulation_eaig_adapted.jsonl").unlink()
    export_eval.main(["--data", str(data), "--exp_name", "all9_check", "--mode", "all_present"])
    assert (exp / "evaluation_simulation_eaig_adapted.jsonl").is_file()


def test_deliverables_eaig_live_preflight_checks_clip_dir(scored_mock, tmp_path, monkeypatch):
    data, _ = scored_mock
    exp = tmp_path / "outputs" / "preflight_check"
    monkeypatch.setattr(deliver.run_batch, "experiment", lambda name: exp)

    with pytest.raises(SystemExit):
        deliver.main(
            [
                "--data",
                str(data),
                "--exp_name",
                "preflight_check",
                "--config",
                str(ROOT / "configs/openlux.yaml"),
                "--methods",
                "eaig_adapted",
                "--dry-run",
            ]
        )

    fake_clip = tmp_path / "clip_dir"
    fake_clip.mkdir()
    assert (
        deliver.main(
            [
                "--data",
                str(data),
                "--exp_name",
                "preflight_check",
                "--config",
                str(ROOT / "configs/openlux.yaml"),
                "--methods",
                "eaig_adapted,newsimages_adapted",
                "--clip_dir",
                str(fake_clip),
                "--require-clip",
                "--dry-run",
            ]
        )
        == 0
    )


@pytest.mark.skipif(not LOCAL_CLIP_ABS.is_dir(), reason="Local OpenCLIP checkpoint not installed")
def test_real_local_openclip_smoke_across_b2_b4_and_retriever():
    from types import SimpleNamespace

    clip_a = load_clip(LOCAL_CLIP_REL)
    clip_b = load_clip(LOCAL_CLIP_ABS)
    assert clip_a is clip_b

    sample = next(iter(read_rows(MOCK / "eval_dataset.jsonl", EvalSample)))
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        mock_llm=True,
        mock_media=True,
        enable_video=False,
        clip_dir=LOCAL_CLIP_REL,
    )
    kb_root = MOCK / "internal_media_kb"
    retriever = StrictIsolatedRetriever(kb_root, cfg)
    parsed = SimpleNamespace(
        text_evidence_query="city public transit bus",
        visual_intent_query="city public transit bus",
        stance_aspect="public transit",
    )
    res = retriever.retrieve(sample, parsed, clip_scorer=clip_a)
    assert res.visual_scorer == "clip_hybrid"
    assert res.images
    assert res.images[0].media_id in res.image_scores

    ranked, scorer = run_baselines.rank_newsimages(
        res.images, "city public transit bus", kb_root, clip_scorer=clip_a
    )
    assert scorer == "clip_local"
    assert len(ranked) == len(res.images)
