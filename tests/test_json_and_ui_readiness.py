from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from backends.llm_vlm import Chat, ModelJSONError, _extract_json_payload
from config import ROOT, Config
from dashboard.app import DATA_NAMES, PAGES
from pipeline.observer import observer
from schemas.dataset_io import EventBackground

PAYLOAD = r'{"summary":"大括号 } 与转义引号 \"","known_facts":[]}'


@pytest.fixture
def chat_response(monkeypatch):
    chat = Chat(Config.load())
    client = Mock()
    monkeypatch.setattr(chat, "client", client)
    create = client.return_value.chat.completions.create

    def configure(raw):
        create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw))], usage=None
        )
        return chat, client, create

    return configure


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (PAYLOAD, PAYLOAD),
        (f" \n{PAYLOAD}\t", f" \n{PAYLOAD}\t"),
        (f"\u3000{PAYLOAD}\u3000", PAYLOAD),
        (f"```json\n{PAYLOAD}\n```", PAYLOAD),
        (f"```\n{PAYLOAD}\n```", PAYLOAD),
        (f"先给出结果 {PAYLOAD} 以上是分析", PAYLOAD),
        ('结果 {"outer":{"inner":[1,2]}} 完毕', '{"outer":{"inner":[1,2]}}'),
        ('```json\n[{"key":"value"}]\n```', '[{"key":"value"}]'),
        ('结果 {"outer":{"inner":[1,2]}', '结果 {"outer":{"inner":[1,2]}'),
        ('结果 {"first":1} 或 {"second":2}', '结果 {"first":1} 或 {"second":2}'),
    ],
)
def test_extract_json_payload(raw, expected):
    assert _extract_json_payload(raw) == expected


@pytest.mark.parametrize("raw", [PAYLOAD, f"```json\n{PAYLOAD}\n```", f"结果如下 {PAYLOAD} 完毕"])
def test_chat_recovers_payload(chat_response, raw):
    chat, client, create = chat_response(raw)
    assert chat.ask("test", EventBackground).summary == '大括号 } 与转义引号 "'
    client.assert_called_once_with("llm")
    create.assert_called_once()


def test_chat_sends_all_images_with_vision_role(tmp_path, chat_response):
    chat, client, create = chat_response(PAYLOAD)
    images = [tmp_path / "candidate-1.png", tmp_path / "candidate-2.png"]
    for path, color in zip(images, ["red", "blue"], strict=True):
        Image.new("RGB", (2, 2), color=color).save(path)
    alias = tmp_path / "same-candidate.png"
    alias.symlink_to(images[0])
    scope = Mock()
    token = observer.set(scope)
    try:
        chat.ask("test", EventBackground, images=images)
        chat.ask("test", EventBackground, image=images[0], images=[alias, *images])
    finally:
        observer.reset(token)

    assert [call.args for call in client.call_args_list] == [("vlm",), ("vlm",)]
    requests = [call.kwargs for call in create.call_args_list]
    for request in requests:
        assert request["model"] == chat.cfg.vlm_critic_model
        content = request["messages"][1]["content"]
        assert [part["type"] for part in content] == ["text", "image_url", "image_url"]
        urls = [part["image_url"]["url"] for part in content[1:]]
        assert all(url.startswith("data:image/jpeg;base64,") for url in urls)
        assert len(set(urls)) == 2
    assert requests[0]["messages"] == requests[1]["messages"]
    assert [call.args[1]["image"] for call in scope.record.call_args_list] == [
        "candidate-1.png, candidate-2.png",
        "candidate-1.png, candidate-2.png",
    ]


@pytest.mark.parametrize("raw", ["系统返回了一段说明", '结果 {"outer":{"inner":[1,2]}'])
def test_bad_json_exhausts_retries(chat_response, raw):
    chat, _, create = chat_response(raw)
    with pytest.raises(ModelJSONError, match="after 3 attempts"):
        chat.ask("test", EventBackground)
    assert create.call_count == 3


def test_dashboard_labels_complete_kb_and_has_no_v5_page():
    assert DATA_NAMES["paper_20261215_kb"] == "论文评测 · 24事件完整库"
    assert "V5 评估" not in PAGES


def test_readme_has_no_removed_evaluation_entries():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for entry in ("evaluate_v5", "blind_v5", "collect_v5", "prompts/v5"):
        assert entry not in readme


def test_check_prompt_blocks_chinese_in_english_tasks():
    from agents.executor import Script, check_prompt

    bad = Script(
        image_prompt="Editorial illustration with label 第一份工作, no watermark",
        negative_prompt="watermark",
        video_motion_prompt="Slow steady camera push in",
    )
    with pytest.raises(ValueError, match="Chinese"):
        check_prompt(bad, language="en")
    # Chinese tasks remain allowed
    check_prompt(bad, language="zh")


def test_image_uri_respects_custom_max_side(tmp_path):
    import base64
    import io

    from backends.llm_vlm import image_uri

    src = tmp_path / "big.png"
    Image.new("RGB", (2000, 1000), color="navy").save(src)
    uri = image_uri(src, max_side=768)
    raw = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as out:
        assert max(out.size) == 768


def test_llm_i_clean_final_text_strips_markdown_images():
    from baselines.llm_i_adapter import _clean_final_text

    text = "I oppose the claim.\n\n![Career roadmap](IMG_VP_AIJOBS_002_0029_0001)\n"
    assert _clean_final_text(text) == "I oppose the claim."
    assert _clean_final_text("![only image](IMG_1)") == "![only image](IMG_1)"
