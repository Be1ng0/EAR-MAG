import json
import shutil
import socket
from collections import Counter

import pytest

from config import ROOT
from schemas.dataset_io import EvalSample, read_rows
from scripts import run_paper_deliverables as deliver

METHODS = (
    "zero_shot",
    "pure_retrieval",
    "always_generate",
    "full_adaptive",
    "newsimages_adapted",
    "caption_rag",
    "rule_based_hybrid",
    "llm_i_adapted",
)
MOCK = ROOT / "data/mock"


def unexpected_call(*args, **kwargs):
    pytest.fail("Network access or generation was attempted")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", unexpected_call)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected_call)


@pytest.fixture
def exp(tmp_path, monkeypatch):
    path = tmp_path / "outputs" / "delivery"
    monkeypatch.setattr(deliver.run_batch, "experiment", lambda name: path)
    return path


@pytest.fixture
def scored_data(tmp_path):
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


def invoke(data, *flags):
    return deliver.main(
        [
            "--data",
            str(data),
            "--exp_name",
            "delivery",
            "--mock_llm",
            "--mock_media",
            "--no-enable_video",
            *flags,
        ]
    )


def manifest(exp):
    return json.loads((exp / "deliverable_manifest.json").read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_exports(exp, report, index):
    names = {f"evaluation_simulation_{method}.jsonl" for method in METHODS}
    assert {path.name for path in exp.glob("evaluation_*.jsonl")} == names
    for method, entry in report["methods"].items():
        path = exp / f"evaluation_simulation_{method}.jsonl"
        assert entry["d2_export_file"] == str(path)
        exported = rows(path)
        assert [row["task_id"] for row in exported] == list(index)
        for row in exported:
            assert set(row) == {
                "task_id",
                "target_id",
                "event_id",
                "subset",
                "language",
                "stance",
                "method",
                "backend",
                "output",
            }
            assert row["target_id"] == index[row["task_id"]]["target_id"]
            assert row["method"] == method and row["backend"] == "simulation"


def test_dry_run_and_live_kb_gate(exp, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(deliver, "run_method", unexpected_call)
    monkeypatch.setattr(deliver.export_eval, "export", unexpected_call)
    count = len(list(read_rows(MOCK / "eval_dataset.jsonl", EvalSample)))
    assert invoke(MOCK, "--dry-run") == 0
    plan = capsys.readouterr().out.splitlines()[1:]
    assert plan == [f"  {name}: {count} tasks" for name in METHODS]
    assert not exp.parent.exists()

    data = tmp_path / "not_ready"
    shutil.copytree(MOCK, data)
    (data / "batch.json").write_text('{"kb_ready": false}', encoding="utf-8")
    with pytest.raises(SystemExit) as failure:
        deliver.main(
            [
                "--data",
                str(data),
                "--exp_name",
                "delivery",
                "--dry-run",
                "--config",
                str(ROOT / "configs/openlux.yaml"),
            ]
        )
    assert failure.value.code == 2
    assert "独立检索库" in capsys.readouterr().err
    assert not exp.parent.exists()


def test_all8_simulation(exp):
    assert invoke(MOCK, "--suite", "all8") == 0
    report = manifest(exp)
    count = len(list(read_rows(MOCK / "eval_dataset.jsonl", EvalSample)))
    assert report["exp_name"] == "delivery"
    assert report["data_dir"] == str(MOCK)
    assert report["config_path"] == str(ROOT / "configs/base.yaml")
    assert report["backend"] == "simulation" and report["limit"] is None
    assert report["total_tasks"] == count
    assert tuple(report["methods"]) == METHODS
    for method, entry in report["methods"].items():
        predictions = exp / f"predictions_{method}.jsonl"
        outputs = rows(predictions)
        images = Counter(row["output"]["image_source"] for row in outputs)
        assert entry["audit_passed"] is True and entry["status"] == "ok"
        assert entry["completed"] == count
        assert entry["predictions_file"] == str(predictions)
        assert entry["d2_export_file"] is None
        assert entry["image_sources"] == {
            source: images[source] for source in ("retrieved", "generated", "none")
        }
        assert entry["video_sources"] == {
            "retrieved": 0,
            "i2v_generated": 0,
            "t2v_generated": 0,
            "none": count,
        }
        assert entry["fallback_count"] == sum(
            row["routing_telemetry"]["fallback_triggered"] for row in outputs
        )
        assert entry["avg_latency_sec"] == pytest.approx(
            sum(row["runtime_meta"]["latency_sec"] for row in outputs) / count
        )
        assert entry["total_tokens"] == sum(row["runtime_meta"]["total_tokens"] for row in outputs)

    for method in ("zero_shot", "always_generate", "caption_rag"):
        assert report["methods"][method]["image_sources"] == {
            "retrieved": 0,
            "generated": count,
            "none": 0,
        }
    for method in ("pure_retrieval", "newsimages_adapted"):
        assert report["methods"][method]["image_sources"]["generated"] == 0


def test_exports_all8(exp, scored_data):
    data, index = scored_data
    assert invoke(data, "--suite", "all8", "--export-d2") == 0
    report = manifest(exp)
    assert tuple(report["methods"]) == METHODS
    assert_exports(exp, report, index)


def test_audit_only_exports_existing_predictions(exp, scored_data, monkeypatch):
    data, index = scored_data
    assert invoke(data, "--suite", "all8") == 0
    old = manifest(exp)
    predictions = {
        path: (path.read_bytes(), path.stat().st_mtime_ns) for path in exp.glob("predictions_*.jsonl")
    }
    monkeypatch.setattr(deliver, "run_method", unexpected_call)
    assert (
        deliver.main(
            [
                "--data",
                str(data),
                "--exp_name",
                "delivery",
                "--suite",
                "all8",
                "--config",
                str(ROOT / "configs/openlux.yaml"),
                "--audit-only",
                "--export-d2",
            ]
        )
        == 0
    )
    report = manifest(exp)
    assert report["backend"] == "simulation"
    assert report["config_path"] == old["config_path"]
    assert_exports(exp, report, index)
    for method, entry in report["methods"].items():
        assert entry["audit_passed"] is True
        assert old["methods"][method]["d2_export_file"] is None
    for path, previous in predictions.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == previous


def test_method_subset_with_limit(exp, scored_data, capsys):
    data, index = scored_data
    methods = ("full_adaptive", "rule_based_hybrid")
    flags = ("--suite", "main4", "--methods", ",".join(methods), "--limit", "2", "--export-d2")
    assert invoke(data, *flags) == 0
    assert "Skipping D2 export because --limit" in capsys.readouterr().out
    report = manifest(exp)
    assert report["total_tasks"] == len(index) and report["limit"] == 2
    assert tuple(report["methods"]) == methods
    for method, entry in report["methods"].items():
        assert entry["audit_passed"] is True and entry["completed"] == 2
        assert entry["d2_export_file"] is None
        assert {row["sample_id"] for row in rows(exp / f"predictions_{method}.jsonl")} == set(
            list(index)[:2]
        )
    assert not list(exp.glob("evaluation_*.jsonl"))


def test_missing_scoring_index_keeps_predictions(exp, tmp_path, capsys):
    data = tmp_path / "unscored"
    shutil.copytree(MOCK, data)
    assert invoke(data, "--methods", "zero_shot", "--export-d2") == 0
    assert "the scoring index is missing" in capsys.readouterr().out
    assert (exp / "predictions_zero_shot.jsonl").is_file()
    assert manifest(exp)["methods"]["zero_shot"]["d2_export_file"] is None


def test_audit_only_reports_incomplete_method(exp, monkeypatch):
    assert invoke(MOCK, "--methods", "zero_shot", "--limit", "1") == 0
    monkeypatch.setattr(deliver, "run_method", unexpected_call)
    assert invoke(MOCK, "--methods", "zero_shot", "--limit", "2", "--audit-only") == 1
    entry = manifest(exp)["methods"]["zero_shot"]
    assert entry["status"] == "failed" and entry["audit_passed"] is False
    assert entry["completed"] == 1 and entry["image_sources"]["generated"] == 1
    assert "Missing 1 requested task" in entry["errors"][0]
