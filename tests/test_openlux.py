import base64
import json

import httpx
import pytest

from backends import openlux
from backends.llm_vlm import Chat
from backends.media import generate_api
from backends.t2i_engine import T2IEngine
from config import ROOT, Config
from schemas.dataset_io import EventBackground
from scripts.check_openlux import check


@pytest.fixture
def live(monkeypatch, tmp_path):
    env = tmp_path / "source"
    env.write_text("UNRELATED=x\nOPENLUX_API_KEY='fixture-token'\n")
    link = tmp_path / "path"
    link.write_text(str(env))
    monkeypatch.setattr(openlux, "KEY_PATH", link)
    monkeypatch.delenv("OPENLUX_API_KEY", raising=False)
    monkeypatch.setenv("EAR_LLM_BASE", "https://other.invalid/v1")
    monkeypatch.setenv("EAR_T2I_URL", "https://other.invalid/img")
    return Config.load(ROOT / "configs/openlux.yaml")


def mock_service(monkeypatch, handler):
    def factory(timeout):
        def checked(request):
            if request.url.host == "api.openlux.ai":
                assert request.url.scheme == "https"
                assert request.headers["authorization"] == "Bearer fixture-token"
            else:
                assert request.url.host == "storage.invalid"
                assert "authorization" not in request.headers
            return handler(request)

        return httpx.Client(transport=httpx.MockTransport(checked), timeout=timeout)

    monkeypatch.setattr(openlux, "client", factory)


def test_settings(live, monkeypatch, capsys):
    assert Config.load().mock_llm and Config.load().mock_media
    assert not any([live.enable_video, live.enable_web_search, live.embedding_model])
    assert "fixture-token" not in live.model_dump_json()
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path))
        models = [live.llm_model, live.vlm_critic_model, live.t2i_model, live.i2v_model]
        return httpx.Response(200, json={"data": [{"id": m} for m in models]})

    mock_service(monkeypatch, handler)
    check()
    assert not seen
    check(True)
    assert seen == [("GET", "/v1/models")]
    assert "fixture-token" not in capsys.readouterr().out
    monkeypatch.setenv("OPENLUX_API_KEY", "override")
    assert openlux.api_key() == "override"


def test_chat_and_images(live, monkeypatch, tmp_path):
    image = T2IEngine(Config.load()).generate("mock", tmp_path / "mock.png")
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body["model"])
        if req.url.path == "/v1/images/generations":
            assert set(body) == {"model", "prompt", "size"}
            assert body["size"] == "1024x512"
            encoded = base64.b64encode(image.read_bytes()).decode()
            return httpx.Response(200, json={"data": [{"b64_json": encoded}]})
        assert req.url.path == "/v1/chat/completions"
        assert ("data:image/jpeg;base64," in str(body)) == (body["model"] == live.vlm_critic_model)
        answer = {"role": "assistant", "content": '{"summary":"ok","known_facts":[]}'}
        return httpx.Response(200, json={"choices": [{"index": 0, "message": answer}]})

    mock_service(monkeypatch, handler)
    chat = Chat(live)
    try:
        assert chat.ask("test", EventBackground).summary == "ok"
        img = T2IEngine(live).generate("test", tmp_path / "out.png")
        assert chat.ask("test", EventBackground, img).summary == "ok"
    finally:
        chat.close()
    assert seen == [live.llm_model, live.t2i_model, live.vlm_critic_model]


def test_video(live, monkeypatch):
    def handler(req):
        if req.method == "POST":
            assert req.url.path == "/ent/v2/img2video"
            payload = json.loads(req.content)
            assert payload["images"] == ["frame"] and "image" not in payload
            return httpx.Response(200, json={"task_id": "123", "state": "created"})
        if req.url.path == "/ent/v2/tasks/123/creations":
            data = {"state": "success", "creations": [{"url": "https://storage.invalid/a.mp4"}]}
            return httpx.Response(200, json=data)
        assert req.url.path == "/a.mp4"
        return httpx.Response(200, content=b"video")

    mock_service(monkeypatch, handler)
    monkeypatch.setattr("backends.media.time.sleep", lambda _: None)
    assert generate_api(live, "i2v", {"image": "frame", "model": live.i2v_model}) == b"video"
    with pytest.raises(ValueError):
        openlux.video_result({"state": "processing"}, "../untrusted")
    with pytest.raises(RuntimeError):
        openlux.video_result({"state": "failed"}, "123")


def test_embeddings(live, monkeypatch):
    def handler(req):
        assert req.url.path == "/v1/embeddings"
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})

    mock_service(monkeypatch, handler)
    payload = {"model": "text-embedding-3-small", "input": ["test"]}
    assert openlux.embeddings(payload, live.timeout)["data"][0]["embedding"] == [0.1]
