import base64
import json

import httpx
import pytest
from openai import OpenAI
from PIL import Image

from backends.i2v_engine import I2VEngine, check_video
from backends.llm_vlm import Chat, ModelJSONError
from backends.t2i_engine import T2IEngine
from config import Config
from schemas.dataset_io import EventBackground


def test_media(tmp_path, monkeypatch):
    cfg = Config.load()
    img = T2IEngine(cfg).generate("test", tmp_path / "mock.png")
    vid = I2VEngine(cfg).generate(img, tmp_path / "mock.mp4", "slow pan")
    assert check_video(vid) == 4

    def post(self, url, **kw):
        path = img if url.endswith("image") else vid
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"data": [{"b64_json": base64.b64encode(path.read_bytes()).decode()}]},
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    monkeypatch.setenv(cfg.t2i_url_env, "https://example.test/image")
    monkeypatch.setenv(cfg.i2v_url_env, "https://example.test/video")
    cfg.mock_media = False
    out = T2IEngine(cfg).generate("test", tmp_path / "result.png")
    assert Image.open(out).size == (640, 384)
    assert I2VEngine(cfg).generate(out, tmp_path / "result.mp4", "pan").is_file()


@pytest.mark.parametrize("vision", [False, True])
def test_chat(tmp_path, vision):
    calls = []

    def handler(req):
        calls.append(json.loads(req.content))
        good = '{"summary":"a","known_facts":[]}'
        return httpx.Response(
            200,
            json={
                "id": "1",
                "model": "x",
                "created": 1,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"content": good if len(calls) == 3 else "bad", "role": "assistant"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 12, "prompt_tokens": 8, "completion_tokens": 4},
            },
        )

    client = OpenAI(
        base_url="https://example.test/v1",
        api_key="test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    chat = Chat(Config.load())
    chat.clients = {"llm": client, "vlm": client}
    img = T2IEngine(chat.cfg).generate("test", tmp_path / "mock.png") if vision else None
    assert chat.ask("test", EventBackground, img).summary == "a"
    assert len(calls) == 3 and chat.tokens == 36
    assert ("data:image/jpeg;base64," in json.dumps(calls)) == vision
    with pytest.raises(ModelJSONError):
        chat.ask("test", EventBackground, img)
    assert len(calls) == 6
    chat.close()
