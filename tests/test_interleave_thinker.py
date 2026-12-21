import json
import shutil
import socket
from pathlib import Path

import pytest
from PIL import Image

from baselines import interleave_thinker_baseline as itb
from config import ROOT, Config
from schemas.dataset_io import EvalSample, read_rows
from scripts import demo as demo_mod
from scripts import export_eval, run_interleave_thinker
from scripts import run_paper_deliverables as deliver

MOCK = ROOT / "data/mock"


def _make_dataset(tmp_path: Path) -> Path:
    if (MOCK / "eval_dataset.jsonl").is_file():
        data = tmp_path / "mock"
        shutil.copytree(MOCK, data)
    else:
        data = demo_mod.fixture(tmp_path / "mock")
        # Add a 3rd sample so limit=2 -> limit=3 resume tests always work.
        rows = list(read_rows(data / "eval_dataset.jsonl", EvalSample))
        extra = rows[0].model_copy(update={"sample_id": "library_support_extra"})
        with (data / "eval_dataset.jsonl").open("a", encoding="utf-8") as f:
            f.write(extra.model_dump_json() + "\n")
    return data


def unexpected_call(*args, **kwargs):
    pytest.fail("Network access was attempted during offline tests")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", unexpected_call)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected_call)


@pytest.fixture
def mock_data(tmp_path):
    return _make_dataset(tmp_path)


@pytest.fixture
def scored_mock(tmp_path):
    data = _make_dataset(tmp_path)
    (data / "batch.json").write_text('{"kb_ready": true}', encoding="utf-8")
    index = {
        sample.sample_id: {"target_id": f"target_{i}"}
        for i, sample in enumerate(read_rows(data / "eval_dataset.jsonl", EvalSample))
    }
    scoring = tmp_path / "mock_scoring"
    scoring.mkdir()
    (scoring / "task_index.json").write_text(json.dumps(index), encoding="utf-8")
    return data, index


def test_parse_llm_json_variants():
    # Single-quoted Python-style dict inside <answer>
    raw = "<think>reason</think>\n<answer>{'previous_step_success': False, 'refine_prompt': 'better scene'}</answer>"
    parsed = itb.parse_llm_json(raw)
    assert parsed == {"previous_step_success": False, "refine_prompt": "better scene"}

    # Fenced JSON
    raw2 = "<answer>\n```json\n{\"execution_plan\": [{\"step_number\": 1, \"prompt\": \"p1\", \"auxiliary_text\": \"t1\"}]}\n```\n</answer>"
    parsed2 = itb.parse_llm_json(raw2)
    assert parsed2["execution_plan"][0]["prompt"] == "p1"
    assert itb.parse_llm_json("") is None


def test_resolve_ckpt_dir_validation(tmp_path):
    ckpt = tmp_path / "planner_ckpt"
    ckpt.mkdir()
    assert itb.resolve_ckpt_dir(str(ckpt), "planner") == ckpt.resolve()
    with pytest.raises(ValueError, match="planner_ckpt"):
        itb.resolve_ckpt_dir(None, "planner")
    with pytest.raises(ValueError, match="Missing local critic"):
        itb.resolve_ckpt_dir(str(tmp_path / "missing"), "critic")


def test_b3_offline_run_audit_resume_and_manifest_guard(mock_data, tmp_path):
    exp = tmp_path / "outputs" / "b3_check"
    cfg = Config.load(
        ROOT / "configs/base.yaml", mock_llm=True, mock_media=True, enable_video=False, workers=1
    )
    assert run_interleave_thinker.run_interleave_thinker(cfg, mock_data, exp, limit=2, max_iterations=2) == 0

    rows = itb.audit_interleave_thinker(mock_data, exp, allow_incomplete=True)
    assert len(rows) == 2
    for sid, row in rows.items():
        assert row.method == "interleave_thinker_adapted"
        assert row.output.image_source == "generated"
        assert row.output.video_source == "none"
        assert row.trace.retrieved_text_ids == []
        assert row.trace.retrieved_media_ids == []
        assert row.trace.max_iterations == 2
        assert row.trace.iterations_used == 1
        assert row.routing_telemetry.internal_critic_passed is True
        assert row.routing_telemetry.reflection_rounds == 1
        gen_log = json.loads(
            (exp / "interleave_thinker_adapted" / "generation" / f"{sid}.json").read_text()
        )
        assert gen_log["final_route"] == "PLAN_GENERATE"
        assert gen_log["internal_critic_passed"] is True

    # Resume with truncated trailing line quarantines it into .partial
    pred_path = exp / "predictions_interleave_thinker_adapted.jsonl"
    with pred_path.open("ab") as handle:
        handle.write(b'{"truncated": true')
    recovered = itb.resume(pred_path)
    assert len(recovered) == 2
    assert pred_path.with_suffix(".partial").read_bytes() == b'{"truncated": true'
    assert run_interleave_thinker.run_interleave_thinker(cfg, mock_data, exp, limit=3, max_iterations=2) == 0
    assert len(itb.audit_interleave_thinker(mock_data, exp, allow_incomplete=True)) == 3

    # Changing max_iterations triggers manifest drift guard
    with pytest.raises(ValueError, match="迭代轮数"):
        run_interleave_thinker.run_interleave_thinker(cfg, mock_data, exp, limit=3, max_iterations=3)


def test_b3_live_stub_refines_prompt_on_critic_reject(mock_data, tmp_path, monkeypatch):
    exp = tmp_path / "outputs" / "b3_live_stub"
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        mock_llm=False,
        mock_media=False,
        enable_video=False,
        workers=1,
    )

    seen_prompts: list[str] = []

    class StubBackend:
        def __init__(self):
            self.critic_calls = 0

        def plan(self, prompt: str):
            payload = {
                "execution_plan": [
                    {
                        "step_number": 1,
                        "step_name": "Editorial photo",
                        "instruction": "Show commuters using stop-request button on a bus.",
                        "prompt": "Initial bus scene prompt v1",
                        "auxiliary_text": "支持响应式停靠，减少空站等待时间，提高通勤效率。",
                    }
                ]
            }
            return f"<think>plan</think><answer>{json.dumps(payload, ensure_ascii=False)}</answer>", 120

        def critique(self, prompt: str, before_img: Path, after_img: Path):
            self.critic_calls += 1
            assert before_img.is_file() and after_img.is_file()
            payload = {
                "previous_step_success": False,
                "refine_prompt": "Refined bus interior scene with passenger pressing stop bell v2",
            }
            return f"<think>needs detail</think><answer>{json.dumps(payload)}</answer>", 85

    class StubT2I:
        def __init__(self, c):
            self.cfg = c

        def generate(self, prompt, path, *, negative="", seed=0):
            seen_prompts.append(prompt)
            path.parent.mkdir(parents=True, exist_ok=True)
            color = (40, 120, 200) if len(seen_prompts) == 1 else (200, 90, 40)
            Image.new("RGB", (32, 32), color=color).save(path, format="PNG")
            return path

    monkeypatch.setattr(itb, "T2IEngine", StubT2I)
    backend = StubBackend()
    assert (
        run_interleave_thinker.run_interleave_thinker(
            cfg,
            mock_data,
            exp,
            planner_ckpt="InterleaveThinker-Planner-8B",
            critic_ckpt="InterleaveThinker-Critic-8B",
            max_iterations=2,
            limit=1,
            backend=backend,
        )
        == 0
    )

    assert backend.critic_calls == 1
    assert seen_prompts == [
        "Initial bus scene prompt v1",
        "Refined bus interior scene with passenger pressing stop bell v2",
    ]
    rows = itb.audit_interleave_thinker(mock_data, exp, allow_incomplete=True)
    row = next(iter(rows.values()))
    assert row.output.text == "支持响应式停靠，减少空站等待时间，提高通勤效率。"
    assert row.trace.iterations_used == 2
    assert row.trace.step_prompts == seen_prompts
    assert row.trace.image_prompt == seen_prompts[-1]
    assert row.routing_telemetry.reflection_rounds == 1
    assert row.routing_telemetry.internal_critic_passed is False
    assert row.runtime_meta.total_tokens == 205
    assert row.runtime_meta.llm_model == "InterleaveThinker-Planner-8B"
    assert row.runtime_meta.vlm_critic_model == "InterleaveThinker-Critic-8B"


def test_deliverables_all10_and_b3_preflight_and_d2_export(scored_mock, tmp_path, monkeypatch):
    data, index = scored_mock
    exp = tmp_path / "outputs" / "all10_check"
    monkeypatch.setattr(deliver.run_batch, "experiment", lambda name: exp)
    monkeypatch.setattr(export_eval, "experiment", lambda name: exp)

    rc = deliver.main(
        [
            "--data",
            str(data),
            "--exp_name",
            "all10_check",
            "--suite",
            "all10",
            "--mock_llm",
            "--mock_media",
            "--no-enable_video",
            "--export-d2",
        ]
    )
    assert rc == 0
    manifest = json.loads((exp / "deliverable_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["methods"]) == set(deliver.SUITES["all10"])
    assert len(manifest["methods"]) == 10
    entry = manifest["methods"]["interleave_thinker_adapted"]
    assert entry["status"] == "ok" and entry["audit_passed"] is True
    d2_path = Path(entry["d2_export_file"])
    assert d2_path.is_file()
    exported = [json.loads(line) for line in d2_path.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in exported] == list(index)

    # Live preflight requires local planner_ckpt and critic_ckpt
    with pytest.raises(SystemExit):
        deliver.main(
            [
                "--data",
                str(data),
                "--exp_name",
                "preflight_b3",
                "--config",
                str(ROOT / "configs/openlux.yaml"),
                "--methods",
                "interleave_thinker_adapted",
                "--dry-run",
            ]
        )

    p_dir = tmp_path / "planner"
    c_dir = tmp_path / "critic"
    p_dir.mkdir()
    c_dir.mkdir()
    assert (
        deliver.main(
            [
                "--data",
                str(data),
                "--exp_name",
                "preflight_b3",
                "--config",
                str(ROOT / "configs/openlux.yaml"),
                "--methods",
                "interleave_thinker_adapted",
                "--planner_ckpt",
                str(p_dir),
                "--critic_ckpt",
                str(c_dir),
                "--dry-run",
            ]
        )
        == 0
    )


def test_b3_staged_hpc_pipeline_matches_full_audit(scored_mock, tmp_path, monkeypatch):
    data, index = scored_mock
    exp = tmp_path / "outputs" / "b3_staged"
    cfg = Config.load(
        ROOT / "configs/base.yaml",
        mock_llm=False,
        mock_media=False,
        enable_video=False,
        workers=2,
    )

    gen_calls: list[tuple[str, int]] = []

    class StubBackend:
        def __init__(self):
            self.n_crit = 0

        def plan(self, prompt: str):
            payload = {
                "execution_plan": [
                    {
                        "step_number": 1,
                        "step_name": "Scene",
                        "instruction": "Generate event scene.",
                        "prompt": "Stage1 prompt v1",
                        "auxiliary_text": "支持该举措，能显著提升公共服务效率。",
                    }
                ]
            }
            return f"<answer>{json.dumps(payload, ensure_ascii=False)}</answer>", 50

        def critique(self, prompt: str, before_img: Path, after_img: Path):
            self.n_crit += 1
            # Reject first sample, pass remaining samples.
            passed = self.n_crit > 1
            payload = {
                "previous_step_success": passed,
                "refine_prompt": "Stage1 prompt v1" if passed else "Refined prompt v2",
            }
            return f"<answer>{json.dumps(payload)}</answer>", 40

    class StubT2I:
        def __init__(self, c):
            self.cfg = c

        def generate(self, prompt, path, *, negative="", seed=0):
            gen_calls.append((prompt, seed))
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), color=(seed % 255, 100, 150)).save(path, format="PNG")
            return path

    monkeypatch.setattr(itb, "T2IEngine", StubT2I)
    backend = StubBackend()

    assert itb.run_stage_plan(
        cfg, data, exp, planner_ckpt="Planner-8B", critic_ckpt="Critic-8B", max_iterations=2, backend=backend
    ) == 0
    assert itb.run_stage_gen1(cfg, data, exp) == 0
    assert itb.run_stage_critique(cfg, data, exp, critic_ckpt="Critic-8B", backend=backend) == 0
    assert itb.run_stage_finalize(
        cfg, data, exp, planner_ckpt="Planner-8B", critic_ckpt="Critic-8B", max_iterations=2
    ) == 0

    rows = itb.audit_interleave_thinker(data, exp)
    assert len(rows) == len(index)
    # 3 samples: 3 round-1 gens + 1 round-2 gen (only the 1 rejected sample)
    assert len(gen_calls) == 4
    rejected = [r for r in rows.values() if not r.routing_telemetry.internal_critic_passed]
    passed = [r for r in rows.values() if r.routing_telemetry.internal_critic_passed]
    assert len(rejected) == 1 and len(passed) == 2
    assert rejected[0].trace.iterations_used == 2
    assert rejected[0].trace.image_prompt == "Refined prompt v2"
    assert all(r.trace.iterations_used == 1 for r in passed)

    # Verify D2 export works cleanly on staged outputs
    export_eval.export(data, exp, itb.METHOD)
    d2 = exp / "evaluation_live_interleave_thinker_adapted.jsonl"
    assert d2.is_file()
    exported = [json.loads(line) for line in d2.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in exported] == list(index)

