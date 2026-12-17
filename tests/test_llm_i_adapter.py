import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from baselines import llm_i_adapter as b8
from config import ROOT, Config
from schemas.dataset_io import EvalSample, KBMediaItem
from scripts import run_llm_i as cli


@pytest.fixture
def cfg():
    return Config.load(ROOT / "configs/base.yaml", mock_llm=True, mock_media=True)


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    kb = data / b8.KB
    kb.mkdir(parents=True)
    sample = EvalSample.model_validate(
        {
            "sample_id": "task-a",
            "event_id": "event-a",
            "subset": "core_dual_en",
            "proposition": "The bus route should run later.",
            "stance": "support",
            "background": {
                "summary": "The city is reviewing its evening bus service.",
                "known_facts": ["The current bus service ends at nine."],
            },
            "isolation_meta": {
                "blocked_record_ids": ["blocked-record"],
                "blocked_image_ids": ["blocked-image"],
                "blocked_source_urls": ["https://blocked.example/item#source"],
                "blocked_media_source_urls": ["https://blocked.example/media"],
            },
        }
    )
    common = {
        "event_id": sample.event_id,
        "media_type": "image",
        "visual_caption": "Evening bus at a city stop.",
    }
    rows = []
    for mid, extras in [
        ("bus", {"visual_caption": "Evening bus. https://blocked.example/item#caption blocked-record"}),
        ("park", {"visual_caption": "Trees and flowers in the park."}),
        ("blocked-by-record", {"record_id": "blocked-record"}),
        ("blocked-image", {}),
        ("blocked-by-source", {"source_url": "https://blocked.example/item#media"}),
        ("blocked-by-media-url", {"source_url": "https://blocked.example/media#preview"}),
        ("other-event", {"event_id": "event-b"}),
    ]:
        path = f"{mid}.JPG"
        row = KBMediaItem.model_validate(
            common | {"media_id": mid, "record_id": mid + "-record", "media_path": path} | extras
        )
        Image.new("RGB", (10, 10), "green").save(kb / path, "JPEG")
        rows.append(row)
    (data / b8.DATASET).write_text(sample.model_dump_json() + "\n", encoding="utf-8")
    (data / b8.MEDIA).write_text("".join(row.model_dump_json() + "\n" for row in rows), encoding="utf-8")
    return data, sample, rows


def test_source_has_no_forbidden_imports_or_icl_access():
    sources = [ROOT / "baselines/llm_i_adapter.py", ROOT / "scripts/run_llm_i.py"]
    forbidden = {"agents", "pipeline", "pipeline.orchestrator"}
    for path in sources:
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                assert all(
                    alias.name not in forbidden
                    and not alias.name.startswith(("agents.", "pipeline.orchestrator."))
                    for alias in node.names
                )
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert module not in forbidden and not module.startswith(
                    ("agents.", "pipeline.orchestrator.")
                )
        assert "icl_examples" not in source


def test_toolbox_filters_before_ranking_and_never_selects_hidden_ids(cfg, dataset, tmp_path):
    data, sample, rows = dataset
    toolbox = b8.EventMediaToolbox(sample, data / b8.KB, rows, b8.T2IEngine(cfg), tmp_path)
    result = toolbox.execute("search_event_images", {"query": "evening bus", "top_k": 20})
    assert [row["media_id"] for row in result["candidates"]] == ["bus", "park"]
    assert "blocked" not in json.dumps(result)
    for mid in (
        "blocked-by-record",
        "blocked-image",
        "blocked-by-source",
        "blocked-by-media-url",
        "other-event",
    ):
        response = toolbox.execute("select_retrieved_image", {"media_id": mid})
        assert response == {"error": "media_id must be one of the latest search results."}
    assert toolbox.selected is None
    assert toolbox.leakage_check_passed
    assert toolbox.execute("select_retrieved_image", {"media_id": "bus"}) == {"selected_media_id": "bus"}
    toolbox.execute("search_event_images", {"query": "flowers park", "top_k": 1})
    assert "error" in toolbox.execute("select_retrieved_image", {"media_id": "bus"})
    assert toolbox.selected.media_id == "bus"
    assert toolbox.tool_trace[-1].error


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("search_event_images", '{"query": '),
        ("search_event_images", {"query": "bus", "top_k": True}),
        ("search_event_images", {"query": "bus", "top_k": 0}),
        ("search_event_images", {"query": 5}),
        ("search_event_images", {"query": "bus", "unexpected": True}),
        ("select_retrieved_image", ["bus"]),
        ("generate_image", {"prompt": " "}),
        ("unexpected_tool", {}),
    ],
)
def test_invalid_tool_arguments_are_reported(cfg, dataset, tmp_path, name, arguments):
    data, sample, rows = dataset
    toolbox = b8.EventMediaToolbox(sample, data / b8.KB, rows, b8.T2IEngine(cfg), tmp_path)
    assert toolbox.execute(name, arguments)["error"]
    assert toolbox.tool_trace[-1].error
    assert toolbox.image is None


def _call(call_id, name, **arguments):
    function = SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False))
    return SimpleNamespace(id=call_id, type="function", function=function)


class StubCompletions:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        text, calls = next(self.replies)
        message = SimpleNamespace(content=text, tool_calls=calls)
        choice = SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")
        return SimpleNamespace(choices=[choice], usage=SimpleNamespace(total_tokens=7))


@pytest.mark.parametrize("source", ["retrieved", "generated"])
def test_native_tools_and_unmodified_prompt_via_cli(cfg, dataset, tmp_path, monkeypatch, source):
    data, sample, _ = dataset
    prompt_file = tmp_path / "original.txt"
    raw_prompt = b"\xef\xbb\xbf  Official prompt\r\n\r\n\tOriginal spacing.  \r\n"
    prompt_file.write_bytes(raw_prompt)
    (data / "icl_examples.json").write_text("Invalid JSON containing a sentinel.", encoding="utf-8")
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name != "icl_examples.json"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    second = (
        _call("b", "select_retrieved_image", media_id="bus")
        if source == "retrieved"
        else _call("b", "generate_image", prompt="Draw an evening bus stop.")
    )
    stub = StubCompletions(
        [
            (None, [_call("a", "search_event_images", query="evening bus", top_k=1)]),
            (None, [second]),
            ("Extending service gives evening riders another way home.", []),
        ]
    )

    class StubChat:
        def __init__(self, config):
            assert not config.mock_llm
            assert config.mock_media

        def client(self, role):
            assert role == "llm"
            return stub

        def close(self):
            self.closed = True

    monkeypatch.setattr(b8, "Chat", StubChat)
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setenv(cfg.llm_base_env, "https://gateway.example/v1")
    monkeypatch.setenv(cfg.llm_key_env, "test-key")
    cli.main(
        [
            "--data",
            str(data),
            "--config",
            str(ROOT / "configs/base.yaml"),
            "--exp_name",
            "real_protocol",
            "--system-prompt-file",
            str(prompt_file),
            "--no-mock_llm",
            "--mock_media",
            "--workers",
            "1",
            "--audit",
        ]
    )
    exp = tmp_path / "outputs/real_protocol"
    row = b8.audit_llm_i(data, exp)[sample.sample_id]
    assert row.output.image_source == source
    assert row.trace.retrieved_media_ids == ["bus"]
    assert [call.call_id for call in row.trace.tool_calls] == ["a", "b"]
    assert row.runtime_meta.total_tokens == 21
    assert row.output.text == "Extending service gives evening riders another way home."
    for request in stub.requests:
        assert request["tool_choice"] == "auto"
        assert request["tools"] == b8.EventMediaToolbox.tool_schemas()
        assert request["messages"][0] == {"role": "system", "content": raw_prompt.decode("utf-8")}
    user = stub.requests[0]["messages"][1]
    assert user["role"] == "user"
    for phrase in [
        sample.background.summary,
        *sample.background.known_facts,
        sample.proposition,
        "support",
        "English",
    ]:
        assert phrase in user["content"]
    final_exchange = stub.requests[-1]["messages"]
    assert final_exchange[2]["tool_calls"][0]["id"] == "a"
    assert final_exchange[3]["tool_call_id"] == "a"
    assert final_exchange[5]["tool_call_id"] == "b"
    assert json.loads(final_exchange[3]["content"])["candidates"][0]["media_id"] == "bus"
    assert (
        json.loads((exp / b8.MANIFEST).read_bytes())["system_prompt_sha256"]
        == hashlib.sha256(raw_prompt).hexdigest()
    )
    file = tmp_path / row.output.image_path
    if source == "retrieved":
        assert file.suffix == ".JPG"
        assert file.read_bytes() == (data / b8.KB / "bus.JPG").read_bytes()
        assert row.trace.image_prompt is None
    else:
        with Image.open(file) as image:
            assert image.format == "PNG"
        assert row.trace.image_prompt == "Draw an evening bus stop."
    file.write_bytes(b"invalid")
    with pytest.raises((ValueError, OSError)):
        b8.audit_llm_i(data, exp)


def test_native_tool_cap_prevents_extra_tool_effect(cfg, dataset, tmp_path):
    data, sample, _ = dataset
    stub = StubCompletions(
        [
            (None, [_call("first", "search_event_images", query="bus")]),
            (None, [_call("excess", "generate_image", prompt="This exceeds the tool round limit.")]),
        ]
    )
    exp = tmp_path / "outputs/cap"
    adapter = b8.LlmIAdapter(
        cfg.model_copy(update={"mock_llm": False}), data, exp, max_tool_rounds=1, client=stub
    )
    with pytest.raises(ValueError, match="max_tool_rounds=1"):
        adapter.run_sample(sample)
    assert len(stub.requests) == 2
    assert not list(exp.rglob("*.png"))


def test_native_model_can_finish_without_image_after_invalid_selection(cfg, dataset, tmp_path):
    data, sample, _ = dataset
    stub = StubCompletions(
        [
            (None, [_call("unavailable", "select_retrieved_image", media_id="blocked-image")]),
            ("Evening service would help bus riders.", []),
        ]
    )
    row = b8.LlmIAdapter(
        cfg.model_copy(update={"mock_llm": False}), data, tmp_path / "outputs/text_only", client=stub
    ).run_sample(sample)
    reply = stub.requests[1]["messages"][-1]
    assert reply["tool_call_id"] == "unavailable"
    assert json.loads(reply["content"]) == {
        "error": "media_id must be one of the latest search results."
    }
    assert row.output.image_source == "none"
    assert row.routing_telemetry.image_final_route is None
    assert row.trace.tool_calls[0].error


@pytest.mark.parametrize(
    "overrides", [{"mock_llm": False}, {"mock_media": False}, {"mock_llm": False, "mock_media": False}]
)
def test_kb_ready_blocks_every_non_fully_mocked_run(cfg, dataset, tmp_path, overrides):
    data, _, _ = dataset
    exp = tmp_path / "outputs/batch_check"
    (data / "batch.json").write_text('{"kb_ready": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="kb_ready: false"):
        cli.run_llm_i(cfg.model_copy(update=overrides), data, exp)
    assert not exp.exists()
    assert cli.run_llm_i(cfg, data, exp) == 0


def test_mock_no_eligible_image_generates_and_failed_attempt_is_logged(cfg, dataset, tmp_path):
    data, sample, _ = dataset
    exp = tmp_path / "outputs/empty"
    (data / b8.MEDIA).write_bytes(b"")
    assert cli.run_llm_i(cfg, data, exp, max_tool_rounds=1) == 1
    assert not (exp / b8.PREDICTIONS).read_bytes()
    error = json.loads((exp / cli.ERRORS).read_bytes())
    assert error["sample_id"] == sample.sample_id
    assert "max_tool_rounds=1" in error["reason"]

    exp = tmp_path / "outputs/mock_generate"
    assert cli.run_llm_i(cfg, data, exp) == 0
    row = b8.audit_llm_i(data, exp)[sample.sample_id]
    assert row.output.image_source == "generated"
    assert row.language == "en"
    assert "I agree with the claim" in row.output.text
    assert row.trace.retrieved_media_ids == []
    assert [call.name for call in row.trace.tool_calls] == ["search_event_images", "generate_image"]


def test_mock_cli_full_resume_manifest_drift_and_audit(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    data = ROOT / "data/mock"
    cli_args = [
        "--data",
        str(data),
        "--config",
        str(ROOT / "configs/base.yaml"),
        "--mock_llm",
        "--mock_media",
        "--exp_name",
        "offline",
        "--workers",
        "2",
        "--audit",
    ]
    cli.main([*cli_args, "--limit", "1"])
    exp = tmp_path / "outputs/offline"
    path = exp / b8.PREDICTIONS
    first = path.read_bytes()
    tail = b'{"sample_id": "unfinished'
    with path.open("ab") as stream:
        stream.write(tail)

    cli.main(cli_args)
    all_results = path.read_bytes()
    rows = b8.audit_llm_i(data, exp)
    assert all_results.startswith(first)
    assert path.with_suffix(".partial").read_bytes() == tail
    assert len(rows) == len((data / b8.DATASET).read_bytes().splitlines())
    assert all(row.language == "zh" and "在这个背景下" in row.output.text for row in rows.values())
    assert all(row.runtime_meta.total_tokens == 0 for row in rows.values())
    assert not (exp / cli.ERRORS).read_bytes()

    path.write_bytes(all_results[:-1])
    cli.main(cli_args)
    assert path.read_bytes() == all_results
    prompt = tmp_path / "changed.txt"
    prompt.write_bytes(b"Changed system prompt.")
    with pytest.raises(ValueError, match="manifest drift"):
        cli.main([*cli_args, "--system-prompt-file", str(prompt)])
    assert path.read_bytes() == all_results


def test_audit_rejects_judge_overlap_and_data_drift(cfg, dataset, tmp_path):
    data, _, _ = dataset
    exp = tmp_path / "outputs/audit"
    assert cli.run_llm_i(cfg, data, exp) == 0
    path = exp / b8.PREDICTIONS
    original = path.read_bytes()
    row = json.loads(original)
    row["runtime_meta"]["llm_model"] = "GPT-6.1-SOL"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="judge overlap"):
        b8.audit_llm_i(data, exp)
    path.write_bytes(original)
    with (data / b8.KB / "bus.JPG").open("ab") as stream:
        stream.write(b"changed bytes")
    with pytest.raises(ValueError, match="dataset drift"):
        b8.audit_llm_i(data, exp)
