import json
from types import SimpleNamespace

import pytest

from backends.llm_vlm import Chat
from config import ROOT
from dashboard import engine as eng
from dashboard import reports
from pipeline.observer import observer
from schemas.dataset_io import EvalSample, read_rows
from schemas.prediction_io import MODES
from scripts.demo import fixture

FULL = "full_adaptive"


@pytest.fixture
def studio(tmp_path, monkeypatch):
    data = fixture(tmp_path / "data")
    rows = list(read_rows(data / "eval_dataset.jsonl", EvalSample))
    out = tmp_path / "outputs"
    monkeypatch.setattr(eng, "OUTPUT", out)
    monkeypatch.setattr(reports, "ROOT", tmp_path)
    monkeypatch.setattr(reports, "OUTPUT", out)
    monkeypatch.setattr(eng, "datasets", lambda: {"synthetic": data})
    return data, rows


@pytest.mark.parametrize("index", [0, 1])
def test_step_all_modes_and_export(studio, index):
    data, rows = studio
    exp = eng.create(data, rows[index], eng.config(), MODES, eng.prompts())
    for mode in MODES:
        names = []
        for _ in range(12):
            v = eng.advance(exp, data, mode, single=True, notify=names.append)
            if v["status"] == "done":
                break
        assert v["status"] == "done"
        assert len(v["events"]) == len(names)
        assert all(not e.get("calls") for e in v["events"])
        eng.advance(exp, data, mode, notify=lambda _: pytest.fail("executed twice"))
        assert observer.get() is None
    results = reports.results(exp)
    assert len(results) == 4
    assert all(r.runtime_meta.total_tokens == 0 for r in results)
    assert reports.history() == [exp]
    results[0].output.text = "<script>alert(1)</script>"
    html = reports.report(exp, results)
    assert "<script>" not in html and "&lt;script&gt;" in html and "data:image/" in html
    assert len(reports.table_csv(results).splitlines()) == 5
    with pytest.raises(ValueError):
        reports.artifact(exp, "../../outside.jpg")


def test_fork_snapshot_and_selective_replay(studio):
    data, rows = studio
    exp = eng.create(data, rows[1], eng.config(), [FULL], eng.prompts())
    original = eng.advance(exp, data, FULL)
    assert original["events"][1]["rankings"][0]["size"] == 2
    assert "held" not in str(original["events"][1]["output"])
    assert original["events"][-1]["verdict"]["action"] == "PASS"
    edited = eng.prompts()
    edited["04_writer"] += "\n写作分支测试"
    branch = eng.fork(exp, data, FULL, 6, edited)
    names = []
    state = eng.advance(branch, data, FULL, single=True, notify=names.append)
    assert names == ["write"] and state["next"] == "translate"
    assert "写作分支测试" in state["events"][-1]["preview"]
    assert all(e["cached"] for e in state["events"][:3])
    assert "写作分支测试" not in eng.prompts()["04_writer"]
    assert eng.checkpoint(exp, FULL) == original
    child = eng.fork(exp, data, FULL, 6, eng.prompts())
    assert eng.advance(child, data, FULL)["status"] == "done"
    assert reports.results(child)[0].output.image_source == "generated"
    with pytest.raises(ValueError):
        eng.validate_prompt("{summary}", "bad")
    (data / "eval_dataset.jsonl").write_text("")
    with pytest.raises(ValueError, match="数据已变化"):
        eng.advance(branch, data, FULL)


def test_real_guard_and_stubbed_chat(studio, monkeypatch):
    data, rows = studio
    cfg = eng.config(True)
    exp = eng.create(data, rows[0], cfg, [FULL], eng.prompts())
    with pytest.raises(PermissionError):
        eng.advance(exp, data, FULL)
    requests = []

    def reply(**kw):
        requests.append(kw)
        text = json.dumps(
            dict(
                atomic_facts=["到场扫码签到"],
                forbidden_assumptions=[],
                text_evidence_query="座位",
                visual_intent_query="书桌",
                style_seed="简短",
            )
        )
        return SimpleNamespace(
            usage=SimpleNamespace(total_tokens=123),
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=reply)))
    monkeypatch.setattr(Chat, "client", lambda *_: fake)
    v = eng.advance(exp, data, FULL, single=True, allow_live=True)
    assert v["events"][0]["calls"][0]["tokens"] == 123
    assert len(requests) == 1
    eng.advance(exp, data, FULL, single=True, allow_live=True)
    assert len(requests) == 1 and observer.get() is None


def test_app(studio):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()

    def click(label):
        next(b for b in app.button if label in b.label).click().run()
        assert not app.error and not app.exception

    click("单步调试")
    click("下一步")
    click("继续到结束")
    assert len(app.get("download_button")) >= 3
    click("新建分支")
    assert len(reports.history()) == 2
    app.segmented_control[0].set_value("实验控制台").run()
    next(s for s in app.selectbox if s.label == "实验模式").select("all").run()
    click("开始运行")
    assert len(reports.results(reports.history()[0])) == 4
    app.segmented_control[0].set_value("实验历史").run()
    assert not app.exception and not app.error
